"""Command-line interface for tokbench."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any

from . import __version__
from .client import OpenAISSEClient
from .compare import (
    evaluate_regression,
    format_baseline_delta,
    format_comparison,
    format_regression_verdict,
    format_single_summary,
    load_artifact,
    parse_regression_threshold,
    should_use_color,
)
from .engine import parse_duration_seconds, run_benchmark
from .report import write_html_report
from .scenarios import SCENARIOS, load_scenario, select_default_mixed_scenario
from .telemetry import discover_model
from .tui import should_use_tui
from .tui_launcher import run_interactive_launcher


def _make_progress_printer(quiet: bool) -> Any:
    if quiet:
        return None
    last_print = [0.0]

    def cb(phase: str, elapsed: float, total: float, inflight: int, completed: int) -> None:
        now = time.perf_counter()
        if now - last_print[0] < 1.0:
            return
        last_print[0] = now
        pct = min(100.0, (elapsed / max(0.001, total)) * 100.0)
        msg = f"\r[{phase:<14}] {elapsed:5.1f}s / {total:5.1f}s ({pct:5.1f}%) | inflight={inflight:<3} | completed={completed:<4}"
        sys.stderr.write(msg)
        sys.stderr.flush()

    return cb


def _make_checkpoint_printer(quiet: bool) -> Any:
    if quiet:
        return None

    def cb(cp: dict[str, Any]) -> None:
        t50 = f"{cp['interval_ttft_p50_ms']:.0f}ms" if cp.get("interval_ttft_p50_ms") is not None else "-"
        t99 = f"{cp['interval_ttft_p99_ms']:.0f}ms" if cp.get("interval_ttft_p99_ms") is not None else "-"
        i50 = f"{cp['interval_itl_p50_ms']:.1f}ms" if cp.get("interval_itl_p50_ms") is not None else "-"
        kv = f" | KV={cp['kv_pct']:.0f}%" if cp.get("kv_pct") is not None else ""
        sys.stderr.write(
            f"\r\x1b[K[CHECKPOINT {cp['at_label']}] ({cp['label']}) "
            f"interval={cp['interval_output_tok_s']:.1f} tok/s (cum={cp['cumulative_output_tok_s']:.1f}) | "
            f"TTFT p50={t50} p99={t99} | ITL p50={i50} | "
            f"stalls>250={cp['interval_stalls_gt_250ms']}{kv}\n"
        )
        sys.stderr.flush()

    return cb


def cmd_scenarios(_args: argparse.Namespace) -> int:
    print("Built-in scenarios:\n")
    for name, spec in SCENARIOS.items():
        mode = spec["mode"]
        if mode == "suite":
            shape = f"{len(spec['suite_stages'])}-stage diagnostic gauntlet (~{spec['duration_seconds']:.0f}s/stage)"
            classes = " → ".join(f"{s['name']}(C={s['concurrency']})" for s in spec["suite_stages"])
        elif mode == "sweep":
            if spec.get("rps_stages"):
                shape = f"open-sweep rps={spec['rps_stages']}, cap={spec['concurrency']}, {spec['duration_seconds']:.0f}s/stage"
            else:
                shape = f"stages={spec['stages']}, {spec['duration_seconds']:.0f}s/stage"
            classes = ", ".join(f"{c['name']}(w={c['weight']})" for c in spec["classes"])
        elif mode in ("find-max", "find-knee"):
            start_rps = float(spec.get("knee_start_rps", spec.get("rps", 1.0)))
            max_rps = float(spec.get("knee_max_rps", 64.0))
            target_slo = float(spec.get("knee_target_slo_pct", 90.0))
            shape = f"find-max {start_rps:g}->{max_rps:g} rps, target SLO>={target_slo:.0f}%"
            classes = ", ".join(f"{c['name']}(w={c['weight']})" for c in spec["classes"])
        elif mode == "open-loop":
            shape = f"open-loop rps={spec['rps']}, cap={spec['concurrency']}, {spec['duration_seconds']:.0f}s"
            classes = ", ".join(f"{c['name']}(w={c['weight']})" for c in spec["classes"])
        else:
            shape = f"C={spec['concurrency']}, warmup={spec['warmup_seconds']:.0f}s + measure={spec['duration_seconds']:.0f}s"
            classes = ", ".join(f"{c['name']}(w={c['weight']})" for c in spec["classes"])
        print(f"  {name:<18} [{shape}]")
        print(f"    {spec['description']}")
        print(f"    {'Stages' if mode == 'suite' else 'Mix'}: {classes}\n")
    return 0


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", text.strip()).strip("-")
    return cleaned[:48] or "run"


def _ensure_http_url(raw: str | None) -> str:
    if not raw:
        return "http://127.0.0.1:8000"
    s = raw.strip()
    return s if "://" in s else "http://" + s


def _osc8_link(path: Path, display: str, *, enabled: bool) -> str:
    """Wrap display text in an ANSI OSC-8 terminal hyperlink when enabled."""
    if not enabled:
        return display
    uri = path.resolve().as_uri()
    return f"\x1b]8;;{uri}\x1b\\{display}\x1b]8;;\x1b\\"


def _open_in_browser(html_path: Path) -> bool:
    """Open an HTML file in the system default browser (never raises)."""
    try:
        return bool(webbrowser.open(html_path.resolve().as_uri(), new=2))
    except Exception:
        return False


def _list_recent_run_jsons(runs_dir: Path | None = None) -> list[Path]:
    """Return *.json files in runs_dir sorted newest-first by mtime."""
    target = runs_dir if runs_dir is not None else Path("tokbench-runs")
    if not target.is_dir():
        return []
    entries: list[tuple[float, Path]] = []
    for p in target.glob("*.json"):
        try:
            if p.is_file():
                entries.append((p.stat().st_mtime, p))
        except OSError:
            continue
    entries.sort(key=lambda item: item[0], reverse=True)
    return [p for _, p in entries]


def _find_latest_run_json(runs_dir: Path | None = None) -> Path | None:
    """Scan runs_dir (default ./tokbench-runs) newest-first and return the newest valid JSON file."""
    for p in _list_recent_run_jsons(runs_dir):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return p
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
    return None


def _find_latest_run_html(runs_dir: Path | None = None) -> Path | None:
    """Scan runs_dir (default ./tokbench-runs) newest-first and return the newest HTML file."""
    target = runs_dir if runs_dir is not None else Path("tokbench-runs")
    if not target.is_dir():
        return None
    entries: list[tuple[float, Path]] = []
    for p in target.glob("*.html"):
        try:
            if p.is_file() and p.stat().st_size > 0:
                entries.append((p.stat().st_mtime, p))
        except OSError:
            continue
    if not entries:
        return None
    entries.sort(key=lambda item: item[0], reverse=True)
    return entries[0][1]


def _open_graphs_from_json_paths(
    paths: list[Path],
    *,
    output: Path | None,
    no_browser: bool,
    use_col: bool,
    compare_filename_fmt: str = "{stamp}_compare_{count}runs.html",
) -> int:
    artifacts: list[dict[str, Any]] = []
    for p in paths:
        if not p.is_file():
            raise SystemExit(f"Error: file not found: {p}")
        try:
            artifacts.append(load_artifact(p))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise SystemExit(f"Error: failed to load {p}: {exc}")

    if output is not None:
        html_path = output
    elif len(paths) == 1:
        html_path = paths[0].with_suffix(".html")
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        fname = compare_filename_fmt.format(stamp=stamp, count=len(artifacts))
        html_path = Path("tokbench-runs") / fname

    write_html_report(artifacts, html_path)
    resolved = html_path.resolve()
    disp = _osc8_link(resolved, str(resolved), enabled=use_col)
    if no_browser:
        print(disp)
        return 0
    opened = _open_in_browser(html_path)
    if opened:
        print(f"Opened HTML graphs ({len(artifacts)} run(s)): {disp}")
    else:
        print(f"HTML graphs ready (open manually): {disp}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    # Validate --prompts, --replay-timing, --corpus-dir, and --template before running
    prompts_file = getattr(args, "prompts", None)
    replay_timing = bool(getattr(args, "replay_timing", False))
    corpus_dir = getattr(args, "corpus_dir", None)
    prompt_template = getattr(args, "template", None)
    if corpus_dir and prompts_file:
        raise SystemExit("Error: --corpus-dir cannot be combined with --prompts.")
    if prompt_template and not corpus_dir:
        raise SystemExit("Error: --template requires --corpus-dir <folder>.")
    if replay_timing and not prompts_file:
        raise SystemExit("Error: --replay-timing requires --prompts <file>.")
    if prompts_file and not Path(prompts_file).is_file():
        raise SystemExit(f"Error: --prompts file not found: {prompts_file}")
    if corpus_dir and not Path(corpus_dir).is_dir():
        raise SystemExit(f"Error: --corpus-dir folder not found: {corpus_dir}")

    # Validate --baseline and --fail-on-regression before running the benchmark
    baseline_path = getattr(args, "baseline", None)
    fail_on_reg_raw = getattr(args, "fail_on_regression", None)
    if fail_on_reg_raw is not None and not baseline_path:
        raise SystemExit("Error: --fail-on-regression on `run` requires --baseline <path>.")

    regression_threshold: float | None = None
    if fail_on_reg_raw is not None:
        try:
            regression_threshold = parse_regression_threshold(fail_on_reg_raw)
        except ValueError as exc:
            raise SystemExit(f"Error: {exc}")

    baseline_artifact: dict[str, Any] | None = None
    if baseline_path:
        try:
            baseline_artifact = load_artifact(baseline_path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise SystemExit(f"Error: failed to load --baseline {baseline_path!r}: {exc}")

    base_url = _ensure_http_url(args.base_url or args.url)
    scenario_explicit = args.scenario is not None

    # Interactive menu if explicitly requested via --menu (or zero-arg TTY launch)
    launched_from_menu = False
    if getattr(args, "menu", False):
        if not sys.stdin.isatty() or not sys.stderr.isatty():
            sys.stderr.write("Note: --menu requires an interactive terminal; running directly.\n")
        else:
            launched_from_menu = True
            choice = run_interactive_launcher(
                initial_url=base_url,
                initial_scenario=args.scenario or "mixed-c32",
                initial_concurrency=args.concurrency,
                initial_duration=args.duration,
                initial_checkpoint=args.checkpoint,
                initial_api_key=args.api_key,
                initial_model=args.model,
                initial_label=args.label,
                insecure_tls=args.insecure,
                url_explicit=bool(args.base_url or args.url),
                scenario_explicit=scenario_explicit,
            )
            if choice.action == "quit":
                return 0
            if choice.action == "compare" and choice.compare_files:
                artifacts = [load_artifact(p) for p in choice.compare_files]
                use_col = should_use_color(force_no_color=getattr(args, "no_color", False))
                print(format_comparison(artifacts, color=use_col))
                return 0
            if choice.action == "graphs" and choice.compare_files:
                use_col = should_use_color(force_no_color=getattr(args, "no_color", False))
                return _open_graphs_from_json_paths(
                    [Path(p) for p in choice.compare_files],
                    output=None,
                    no_browser=False,
                    use_col=use_col,
                    compare_filename_fmt="{stamp}_compare.html",
                )
            base_url = choice.base_url
            args.scenario = choice.scenario
            if choice.concurrency is not None:
                args.concurrency = choice.concurrency
            if choice.duration is not None:
                args.duration = choice.duration
            if choice.checkpoint is not None:
                args.checkpoint = choice.checkpoint
            if choice.label is not None:
                args.label = choice.label
            if choice.api_key is not None:
                args.api_key = choice.api_key
            if choice.model is not None:
                args.model = choice.model

    if args.scenario is None:
        if corpus_dir:
            args.scenario = "doc-analysis"
            if args.concurrency is None:
                caps: dict[str, Any] = {}
                probe_client = OpenAISSEClient(
                    base_url,
                    api_key=args.api_key,
                    timeout_seconds=min(3.0, max(0.5, float(args.timeout))),
                    insecure_tls=args.insecure,
                    keep_alive=False,
                )
                try:
                    _, _, caps = discover_model(probe_client)
                except Exception:
                    caps = {}
                finally:
                    probe_client.close()
                mc = caps.get("max_concurrency")
                if isinstance(mc, int) and 0 < mc < SCENARIOS["doc-analysis"]["concurrency"]:
                    args.concurrency = mc
        elif args.concurrency is not None and args.concurrency > 0:
            args.scenario, _ = select_default_mixed_scenario(args.concurrency)
        else:
            caps: dict[str, Any] = {}
            probe_client = OpenAISSEClient(
                base_url,
                api_key=args.api_key,
                timeout_seconds=min(3.0, max(0.5, float(args.timeout))),
                insecure_tls=args.insecure,
                keep_alive=False,
            )
            try:
                _, _, caps = discover_model(probe_client)
            except Exception:
                caps = {}
            finally:
                probe_client.close()
            mc = caps.get("max_concurrency")
            auto_scen, auto_c = select_default_mixed_scenario(mc if isinstance(mc, int) else None)
            args.scenario = auto_scen
            if auto_c is not None:
                args.concurrency = auto_c
            if isinstance(mc, int) and mc > 0 and not args.quiet:
                eff_c = auto_c or SCENARIOS[auto_scen]["concurrency"]
                src = caps.get("max_concurrency_source") or "server"
                sys.stderr.write(
                    f"Auto-selected {auto_scen} (C={eff_c}, server max_concurrency={mc} via {src})\n"
                )
                sys.stderr.flush()

    scenario = load_scenario(args.scenario)
    extra_body: dict[str, Any] | None = None
    if args.extra_body:
        parsed_extra = json.loads(args.extra_body)
        if not isinstance(parsed_extra, dict):
            raise SystemExit("Error: --extra-body must be a JSON object (e.g. '{\"chat_template_kwargs\":{...}}').")
        if parsed_extra.get("stream") is False:
            raise SystemExit("Error: --extra-body cannot set \"stream\": false (SSE streaming is required).")
        extra_body = parsed_extra

    if args.concurrency is not None and args.concurrency <= 0:
        raise SystemExit("Error: --concurrency must be > 0.")
    if args.timeout <= 0:
        raise SystemExit("Error: --timeout must be > 0.")
    if args.repeats < 1:
        raise SystemExit("Error: --repeats must be >= 1.")
    target_slo_arg = getattr(args, "target_slo", None)
    max_rps_arg = getattr(args, "max_rps", None)
    max_steps_arg = getattr(args, "max_steps", None)
    if target_slo_arg is not None and (not math.isfinite(target_slo_arg) or not (0.0 < target_slo_arg <= 100.0)):
        raise SystemExit("Error: --target-slo must be in (0, 100].")
    if max_rps_arg is not None and (not math.isfinite(max_rps_arg) or max_rps_arg <= 0.0):
        raise SystemExit("Error: --max-rps must be > 0.")
    if max_steps_arg is not None and max_steps_arg < 2:
        raise SystemExit("Error: --max-steps must be >= 2.")

    rps_stages: list[float] | None = None
    if args.rps_stages is not None:
        raw_parts = [p.strip() for p in args.rps_stages.split(",") if p.strip()]
        if not raw_parts:
            raise SystemExit("Error: --rps-stages must be a comma-separated list of positive numbers (e.g. '2,4,6,8').")
        rps_stages = []
        for part in raw_parts:
            try:
                val = float(part)
            except ValueError as exc:
                raise SystemExit(f"Error: --rps-stages value {part!r} is not a valid number.") from exc
            if not math.isfinite(val) or val <= 0.0:
                raise SystemExit(f"Error: --rps-stages value {part!r} must be > 0.")
            rps_stages.append(val)

    mode_override = args.mode
    if rps_stages is not None and mode_override is None and scenario.get("mode") != "sweep":
        mode_override = "sweep"

    use_tui = should_use_tui(force_tui=args.tui, no_tui=args.no_tui, quiet=args.quiet)

    if not args.quiet and not use_tui:
        sys.stderr.write(
            f"Starting tokbench v{__version__} | target={base_url} | scenario={scenario.get('name')}\n"
        )
        sys.stderr.flush()

    warmup_s = parse_duration_seconds(args.warmup) if args.warmup is not None else None
    duration_s = parse_duration_seconds(args.duration) if args.duration is not None else None
    drain_s = parse_duration_seconds(args.drain) if args.drain is not None else None
    checkpoint_s = parse_duration_seconds(args.checkpoint) if args.checkpoint is not None else None
    if duration_s is not None and duration_s <= 0:
        raise SystemExit("Error: --duration must be > 0.")
    if drain_s is not None and drain_s <= 0:
        raise SystemExit("Error: --drain must be > 0.")

    artifact = run_benchmark(
        base_url=base_url,
        scenario=scenario,
        model=args.model,
        api_key=args.api_key,
        label=args.label,
        hardware=args.hardware,
        notes=args.notes,
        mode_override=mode_override,
        concurrency_override=args.concurrency,
        rps_override=args.rps,
        rps_stages_override=rps_stages,
        warmup_override=warmup_s,
        duration_override=duration_s,
        drain_override=drain_s,
        seed=args.seed,
        run_nonce=args.run_nonce,
        prompt_scale=args.prompt_scale,
        output_scale=args.output_scale,
        temperature_override=args.temperature,
        echo_assistant=args.echo_assistant,
        insecure_tls=args.insecure,
        include_stream_options=not args.no_stream_options,
        timeout_seconds=args.timeout,
        extra_body=extra_body,
        progress_cb=None if use_tui else _make_progress_printer(args.quiet),
        use_tui=use_tui,
        checkpoint_seconds=checkpoint_s,
        checkpoint_cb=None if use_tui else _make_checkpoint_printer(args.quiet),
        repeats=args.repeats,
        discard_first=args.discard_first,
        prompts_file=prompts_file,
        replay_timing=replay_timing,
        corpus_dir=corpus_dir,
        prompt_template=prompt_template,
        transport=getattr(args, "transport", "auto"),
        run_canary=bool(getattr(args, "canary", False)),
        target_slo_pct=target_slo_arg,
        knee_max_rps=max_rps_arg,
        knee_max_steps=max_steps_arg,
    )

    if not args.quiet and not use_tui:
        sys.stderr.write("\r" + " " * 96 + "\r")
        sys.stderr.flush()

    out_path: Path | None = Path(args.output) if args.output else None
    html_path: Path | None = Path(args.html) if args.html else None
    want_open = bool(getattr(args, "open", False))

    if not args.no_save and out_path is None and html_path is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        eng = _slug(artifact["meta"].get("engine_detected", "server"))
        scen_slug = _slug(artifact["config"].get("scenario_name", "bench"))
        auto_dir = Path("tokbench-runs")
        base_stem = f"{stamp}_{eng}_{scen_slug}"
        out_path = auto_dir / f"{base_stem}.json"
        if out_path.exists():
            ms_suffix = datetime.now().strftime("%f")[:3]
            base_stem = f"{base_stem}-{ms_suffix}"
            out_path = auto_dir / f"{base_stem}.json"
        html_path = auto_dir / f"{base_stem}.html"

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")

    if html_path is None and want_open:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        if args.no_save:
            html_path = Path(tempfile.gettempdir()) / f"tokbench_{stamp}_graphs.html"
        elif out_path is not None:
            html_path = out_path.with_suffix(".html")
        else:
            html_path = Path("tokbench-runs") / f"{stamp}_graphs.html"

    if html_path is not None:
        write_html_report([artifact], html_path)

    use_col = should_use_color(force_no_color=getattr(args, "no_color", False))
    print(format_single_summary(artifact, color=use_col))
    if out_path is not None or html_path is not None:
        dim = "\x1b[90m" if use_col else ""
        cyn = "\x1b[36m" if use_col else ""
        rst = "\x1b[0m" if use_col else ""
        saved_parts: list[str] = []
        if out_path is not None:
            saved_parts.append(f"{dim}Saved JSON{rst} {cyn}{out_path}{rst}")
        if html_path is not None:
            html_disp = _osc8_link(html_path, str(html_path), enabled=use_col)
            saved_parts.append(f"{dim}HTML{rst} {cyn}{html_disp}{rst}")
            if not want_open:
                saved_parts.append(f"{dim}open: tokbench open{rst}")
        print("  " + f" {dim}·{rst} ".join(saved_parts))

    exit_code = 0
    if baseline_artifact is not None:
        delta_txt, passed = format_baseline_delta(
            baseline_artifact,
            artifact,
            max_regression_pct=regression_threshold,
            color=use_col,
        )
        print("")
        print(delta_txt)
        if not passed:
            exit_code = 1

    if want_open and html_path is not None:
        opened = _open_in_browser(html_path)
        html_disp = _osc8_link(html_path, str(html_path), enabled=use_col)
        if opened:
            print(f"  Opened HTML graphs in browser: {html_disp}")
        else:
            print(f"  HTML graphs ready (open manually): {html_disp}")
    elif (
        launched_from_menu
        and html_path is not None
        and sys.stdin.isatty()
        and sys.stdout.isatty()
        and not args.quiet
    ):
        ans = ""
        try:
            ans = input(
                "  Press [G] + Enter to open interactive graphs in browser (Enter to skip): "
            ).strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = ""
        if ans in ("g", "o"):
            opened = _open_in_browser(html_path)
            if not opened:
                print(f"  Could not auto-launch browser; open manually: {html_path.resolve()}")

    return exit_code


def cmd_compare(args: argparse.Namespace) -> int:
    if len(args.files) < 2:
        raise SystemExit("Error: `compare` requires at least 2 JSON artifact files.")
    regression_threshold: float | None = None
    fail_on_reg_raw = getattr(args, "fail_on_regression", None)
    if fail_on_reg_raw is not None:
        try:
            regression_threshold = parse_regression_threshold(fail_on_reg_raw)
        except ValueError as exc:
            raise SystemExit(f"Error: {exc}")

    artifacts = [load_artifact(p) for p in args.files]
    use_col = False if args.markdown else should_use_color(force_no_color=getattr(args, "no_color", False))
    print(format_comparison(artifacts, markdown=args.markdown, color=use_col))

    passed = True
    if regression_threshold is not None:
        reg = evaluate_regression(artifacts[0], artifacts[-1], max_regression_pct=regression_threshold)
        passed = bool(reg["passed"])
        verdict = format_regression_verdict(
            reg,
            baseline_label=str(artifacts[0]["meta"].get("label") or "baseline"),
            candidate_label=str(artifacts[-1]["meta"].get("label") or "candidate"),
            markdown=args.markdown,
            color=use_col,
        )
        print("")
        print(verdict)

    html_path: Path | None = Path(args.html) if args.html else None
    want_open = bool(getattr(args, "open", False))
    if html_path is None and want_open:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        html_path = Path("tokbench-runs") / f"compare_{stamp}.html"

    if html_path is not None:
        write_html_report(artifacts, html_path)
        html_disp = _osc8_link(html_path, str(html_path), enabled=use_col)
        sys.stderr.write(f"\nSaved comparison HTML report: {html_disp}\n")
        if want_open:
            opened = _open_in_browser(html_path)
            if opened:
                sys.stderr.write(f"Opened comparison HTML graphs in browser: {html_disp}\n")
            else:
                sys.stderr.write(f"Could not auto-launch browser; open manually: {html_path.resolve()}\n")
    return 0 if passed else 1


def cmd_report(args: argparse.Namespace) -> int:
    artifacts = [load_artifact(p) for p in args.files]
    out = Path(args.output)
    write_html_report(artifacts, out)
    use_col = should_use_color(force_no_color=getattr(args, "no_color", False))
    out_disp = _osc8_link(out, str(out), enabled=use_col)
    print(f"Wrote self-contained HTML report ({len(artifacts)} run(s)) to {out_disp}")
    if getattr(args, "open", False):
        opened = _open_in_browser(out)
        if opened:
            print(f"Opened HTML graphs in browser: {out_disp}")
        else:
            print(f"Could not auto-launch browser; open manually: {out.resolve()}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    src = Path(args.file)
    artifact = load_artifact(src)
    use_col = should_use_color(force_no_color=getattr(args, "no_color", False))
    print(format_single_summary(artifact, color=use_col))
    if getattr(args, "open", False):
        html_path = src.with_suffix(".html")
        write_html_report([artifact], html_path)
        html_disp = _osc8_link(html_path, str(html_path), enabled=use_col)
        opened = _open_in_browser(html_path)
        if opened:
            print(f"  Opened HTML graphs in browser: {html_disp}")
        else:
            print(f"  HTML graphs ready (open manually): {html_disp}")
    return 0


def cmd_open(args: argparse.Namespace) -> int:
    use_col = should_use_color(force_no_color=getattr(args, "no_color", False))
    output_path = Path(args.output) if getattr(args, "output", None) else None
    no_browser = bool(getattr(args, "no_browser", False))
    latest_n = getattr(args, "latest", None)
    raw_files: list[str] = list(getattr(args, "files", None) or [])

    if latest_n is not None and raw_files:
        raise SystemExit("Error: cannot combine positional files with --latest.")

    if latest_n is not None:
        if latest_n < 1:
            raise SystemExit("Error: --latest must be >= 1.")
        valid_jsons: list[Path] = []
        for p in _list_recent_run_jsons():
            try:
                load_artifact(p)
                valid_jsons.append(p)
            except Exception:
                continue
            if len(valid_jsons) >= latest_n:
                break
        if not valid_jsons:
            raise SystemExit(
                "Error: no saved runs found in ./tokbench-runs/. Run a benchmark first or pass a JSON/HTML path."
            )
        valid_jsons.reverse()
        return _open_graphs_from_json_paths(
            valid_jsons,
            output=output_path,
            no_browser=no_browser,
            use_col=use_col,
            compare_filename_fmt="{stamp}_compare_{count}runs.html",
        )

    if not raw_files:
        latest_json = _find_latest_run_json()
        if latest_json is not None:
            return _open_graphs_from_json_paths(
                [latest_json],
                output=output_path,
                no_browser=no_browser,
                use_col=use_col,
                compare_filename_fmt="{stamp}_compare_{count}runs.html",
            )
        latest_html = _find_latest_run_html()
        if latest_html is None:
            raise SystemExit(
                "Error: no saved runs found in ./tokbench-runs/. Run a benchmark first or pass a JSON/HTML path."
            )
        resolved = latest_html.resolve()
        disp = _osc8_link(resolved, str(resolved), enabled=use_col)
        if no_browser:
            print(disp)
            return 0
        opened = _open_in_browser(latest_html)
        if opened:
            print(f"Opened HTML graphs: {disp}")
        else:
            print(f"HTML graphs ready (open manually): {disp}")
        return 0

    paths = [Path(f) for f in raw_files]
    if len(paths) == 1 and paths[0].suffix.lower() in (".html", ".htm"):
        html_path = paths[0]
        if not html_path.is_file():
            raise SystemExit(f"Error: file not found: {html_path}")
        resolved = html_path.resolve()
        disp = _osc8_link(resolved, str(resolved), enabled=use_col)
        if no_browser:
            print(disp)
            return 0
        opened = _open_in_browser(html_path)
        if opened:
            print(f"Opened HTML graphs: {disp}")
        else:
            print(f"HTML graphs ready (open manually): {disp}")
        return 0

    if any(p.suffix.lower() in (".html", ".htm") for p in paths):
        raise SystemExit("Error: multi-file `open` accepts JSON run artifacts (not HTML files).")

    return _open_graphs_from_json_paths(
        paths,
        output=output_path,
        no_browser=no_browser,
        use_col=use_col,
        compare_filename_fmt="{stamp}_compare_{count}runs.html",
    )


def cmd_find_max(args: argparse.Namespace) -> int:
    if getattr(args, "scenario", None) is None:
        args.scenario = "find-max"
    if getattr(args, "mode", None) is None:
        args.mode = "find-max"
    return cmd_run(args)


def _add_run_arguments(sp: argparse.ArgumentParser, *, is_find_max: bool = False) -> None:
    sp.add_argument("url", nargs="?", default=None, help="Optional positional server URL (default: http://127.0.0.1:8000)")
    sp.add_argument("--base-url", default=None, help="Server base URL (overrides positional url; default: http://127.0.0.1:8000)")
    sp.add_argument("--model", help="Model ID (auto-discovered from GET /v1/models if omitted)")
    sp.add_argument("--api-key", help="Optional Bearer API key")
    sp.add_argument(
        "--scenario",
        default=("find-max" if is_find_max else None),
        help=(
            "Built-in scenario name or path to custom scenario JSON providing traffic mix (default: find-max)"
            if is_find_max
            else "Built-in scenario name or path to custom scenario JSON (default: auto-match server max concurrency, fallback mixed-c32)"
        ),
    )
    sp.add_argument(
        "--mode",
        choices=("closed-loop", "open-loop", "sweep", "suite", "find-max", "find-knee"),
        default=("find-max" if is_find_max else None),
        help="Override scenario driving mode",
    )
    sp.add_argument(
        "-c",
        "--concurrency",
        type=int,
        help="Override concurrency (or max in-flight cap in open-loop / find-max)",
    )
    sp.add_argument(
        "--rps",
        type=float,
        help=(
            "Starting arrival rate (req/s) for find-max adaptive ramp (default: 1.0)"
            if is_find_max
            else "Override request arrival rate (req/s) for open-loop or find-max start"
        ),
    )
    sp.add_argument(
        "--target-slo",
        type=float,
        default=None,
        help="Target SLO goodput %% for find-max mode (default: 90)",
    )
    sp.add_argument(
        "--max-rps",
        type=float,
        default=None,
        help="Upper RPS ceiling for find-max adaptive ramp (default: 64)",
    )
    sp.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum probe stages for find-max search (default: 7)",
    )
    sp.add_argument(
        "--rps-stages",
        type=str,
        default=None,
        help="Comma-separated RPS values for open-loop sweep (e.g. '2,4,6,8')",
    )
    sp.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Number of measured repeats to run (reports median [min..max]; default: 1)",
    )
    sp.add_argument(
        "--discard-first",
        action="store_true",
        help="Discard Run 1 as an extra cold-cache warmup pass before measured repeats",
    )
    sp.add_argument("--warmup", type=str, help="Override warmup duration (e.g. '15s', '30', '1m')")
    sp.add_argument("-d", "--duration", type=str, help="Override steady-state measurement duration (e.g. '90s', '2m', '5m', '1m30s')")
    sp.add_argument("--drain", type=str, help="Override max drain time after window closes (e.g. '15s')")
    sp.add_argument(
        "--checkpoint",
        type=str,
        help="Rolling checkpoint interval (e.g. '1m', '30s', '2m'; auto='1m' when duration >= 90s; '0' disables)",
    )
    sp.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed (default: 42)")
    sp.add_argument(
        "--run-nonce",
        default="auto",
        help="Nonce for cold prompts ('auto' prevents cross-run cache leakage; pass a fixed string to test warm cross-run cache)",
    )
    sp.add_argument("--prompt-scale", type=float, default=1.0, help="Multiply scenario prompt token targets (e.g. 0.5 or 2.0)")
    sp.add_argument("--output-scale", type=float, default=1.0, help="Multiply scenario output token targets")
    sp.add_argument("--temperature", type=float, help="Override sampling temperature (default: 0.0 for deterministic comparability)")
    sp.add_argument("--echo-assistant", action="store_true", help="Echo real server replies in multi-turn sessions (enabled by default on built-in agentic classes)")
    sp.add_argument("--extra-body", help="Optional JSON object merged into every chat completion request body")
    sp.add_argument(
        "--prompts",
        default=None,
        help="Replay real prompts from a JSONL/JSON trace (OpenAI chat, ShareGPT, or simple prompt format)",
    )
    sp.add_argument(
        "--replay-timing",
        action="store_true",
        help="Replay trace timestamp_s arrival offsets in open-loop mode (requires --prompts)",
    )
    sp.add_argument(
        "--corpus-dir",
        default=None,
        help="Recursively load local text documents/reports from a folder as one-shot analysis prompts",
    )
    sp.add_argument(
        "--template",
        default=None,
        help="Prompt template for --corpus-dir supporting {{doc}}/{{this}} and {{filename}}",
    )
    sp.add_argument(
        "--transport",
        choices=("auto", "async", "threads"),
        default="auto",
        help="HTTP client transport (auto switches to asyncio at C>=64 for high concurrency)",
    )
    sp.add_argument(
        "--canary",
        action="store_true",
        help="Run deterministic pre/post integrity canary probes to detect load-induced output corruption",
    )
    sp.add_argument("--no-stream-options", action="store_true", help="Do not send stream_options={include_usage:true}")
    sp.add_argument("--insecure", action="store_true", help="Skip TLS certificate verification for self-signed HTTPS servers")
    sp.add_argument("--timeout", type=float, default=180.0, help="Per-request HTTP socket timeout in seconds")
    sp.add_argument("--label", help="Human-readable label for this run (e.g. 'Flare TP4 RAM-PLE' or 'KK TP4')")
    sp.add_argument("--hardware", help="Optional hardware tag stored in artifact metadata (e.g. '4x RTX 6000 Pro')")
    sp.add_argument("--notes", help="Optional freeform notes stored in artifact metadata")
    sp.add_argument("-o", "--output", help="Path to write full JSON result artifact (auto-saved under ./tokbench-runs/ if omitted)")
    sp.add_argument("--html", help="Path to write a self-contained HTML visual report (auto-saved alongside JSON if omitted)")
    sp.add_argument(
        "--open",
        action="store_true",
        help="Open the generated HTML graphs report in your default browser",
    )
    sp.add_argument("--no-save", action="store_true", help="Do not auto-save JSON/HTML artifacts to ./tokbench-runs/")
    sp.add_argument("--baseline", help="Path to an existing tokbench JSON artifact to compare against immediately after the run")
    sp.add_argument(
        "--fail-on-regression",
        help="Return exit code 1 if key metrics regress beyond this threshold (e.g. '5%%' or '5'; requires --baseline)",
    )
    sp.add_argument("--menu", action="store_true", help="Open interactive scenario/settings launcher menu before running")
    sp.add_argument("--tui", action="store_true", help="Force live ANSI TUI dashboard (auto-enabled on TTYs)")
    sp.add_argument("--no-tui", action="store_true", help="Disable live TUI and use simple single-line progress")
    sp.add_argument("--no-color", action="store_true", help="Disable ANSI color in terminal summary output")
    sp.add_argument("-q", "--quiet", action="store_true", help="Suppress live TUI and progress output on stderr")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tokbench",
        description=(
            "Realistic, repeatable, 1-2 minute cross-engine LLM mixed-load benchmark "
            "(works against Flare, KK, vLLM, SGLang, llama.cpp, and any OpenAI-compatible server)."
        ),
    )
    p.add_argument("--version", action="version", version=f"tokbench {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    # scenarios
    sp_scen = sub.add_parser("scenarios", help="List built-in mixed-load scenarios.")
    sp_scen.set_defaults(func=cmd_scenarios)

    # run
    sp_run = sub.add_parser("run", help="Run a repeatable mixed-load benchmark against an OpenAI-compatible server (default command).")
    _add_run_arguments(sp_run, is_find_max=False)
    sp_run.set_defaults(func=cmd_run)

    # find-max
    sp_find = sub.add_parser(
        "find-max",
        help="Adaptively ramp & bisect open-loop RPS to find max sustainable goodput under SLO.",
    )
    _add_run_arguments(sp_find, is_find_max=True)
    sp_find.set_defaults(func=cmd_find_max)

    # compare
    sp_cmp = sub.add_parser("compare", help="Compare two or more saved JSON run artifacts side by side.")
    sp_cmp.add_argument("files", nargs="+", help="Two or more JSON artifacts produced by `run -o`")
    sp_cmp.add_argument("--markdown", action="store_true", help="Format comparison table as GitHub/Discord Markdown")
    sp_cmp.add_argument("--no-color", action="store_true", help="Disable ANSI color in terminal output")
    sp_cmp.add_argument("--html", help="Also generate a side-by-side self-contained HTML visual comparison report")
    sp_cmp.add_argument(
        "--open",
        action="store_true",
        help="Open the generated HTML graphs report in your default browser",
    )
    sp_cmp.add_argument(
        "--fail-on-regression",
        help="Return exit code 1 if the final artifact regresses beyond this threshold vs the first (e.g. '5%%' or '5')",
    )
    sp_cmp.set_defaults(func=cmd_compare)

    # report
    sp_rep = sub.add_parser("report", help="Generate a self-contained HTML report from 1+ JSON artifacts.")
    sp_rep.add_argument("files", nargs="+", help="One or more JSON artifacts")
    sp_rep.add_argument("-o", "--output", required=True, help="Output HTML file path")
    sp_rep.add_argument(
        "--open",
        action="store_true",
        help="Open the generated HTML graphs report in your default browser",
    )
    sp_rep.set_defaults(func=cmd_report)

    # inspect
    sp_ins = sub.add_parser("inspect", help="Print the terminal summary for an existing JSON artifact.")
    sp_ins.add_argument("file", help="Path to a saved JSON artifact")
    sp_ins.add_argument("--no-color", action="store_true", help="Disable ANSI color in terminal output")
    sp_ins.add_argument(
        "--open",
        action="store_true",
        help="Open the generated HTML graphs report in your default browser",
    )
    sp_ins.set_defaults(func=cmd_inspect)

    # open
    sp_open = sub.add_parser(
        "open",
        help="Open interactive HTML graphs for the latest run or specified JSON/HTML run file(s).",
    )
    sp_open.add_argument(
        "files",
        nargs="*",
        help="Optional JSON/HTML run file(s); omit to open the newest run in ./tokbench-runs/",
    )
    sp_open.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional output HTML path when generating/comparing from JSON",
    )
    sp_open.add_argument(
        "--latest",
        type=int,
        default=None,
        help="Open a side-by-side comparison graph of the N newest runs in ./tokbench-runs/ (e.g. --latest 2)",
    )
    sp_open.add_argument(
        "--no-browser",
        action="store_true",
        help="Write/locate the HTML graphs file and print its path without launching a browser",
    )
    sp_open.add_argument("--no-color", action="store_true", help="Disable ANSI color/hyperlinks in terminal output")
    sp_open.set_defaults(func=cmd_open)

    return p


_SUBCOMMANDS = frozenset({"run", "find-max", "compare", "report", "scenarios", "inspect", "open"})
_ROOT_FLAGS = frozenset({"-h", "--help", "--version"})


def _normalize_argv(argv: list[str], *, is_tty: bool | None = None) -> list[str]:
    """Allow zero-flag / positional-URL invocation without typing `run`.

    Examples:
        tokbench.pyz                     -> interactive menu on TTY, else run localhost:8000
        tokbench.pyz 127.0.0.1:8000      -> run http://127.0.0.1:8000
        tokbench.pyz -d 2m               -> run -d 2m
    """
    if not argv:
        tty_mode = (sys.stdin.isatty() and sys.stderr.isatty()) if is_tty is None else is_tty
        return ["run", "--menu"] if tty_mode else ["run"]
    first = argv[0]
    if first == "menu":
        return ["run", "--menu", *argv[1:]]
    if first in _SUBCOMMANDS or first in _ROOT_FLAGS:
        return argv
    return ["run", *argv]


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(_normalize_argv(raw_argv))
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        sys.stderr.write("\nInterrupted by user.\n")
        return 130
