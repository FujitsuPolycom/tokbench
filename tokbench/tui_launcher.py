"""Interactive zero-dependency TUI launcher menu for tokbench.

Shows a clean scenario picker with a plain-English Scenario Card explaining what
each workload simulates and how it runs, a live background server probe, single-key
parameter editing (URL, Concurrency, Duration, Checkpoints, Label), and one-key
launch into the live benchmark TUI. Works on Windows (msvcrt) and Unix (termios).
"""

from __future__ import annotations

import json
import os
import select
import shlex
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .client import OpenAISSEClient
from .engine import format_duration_short, parse_duration_seconds
from .scenarios import SCENARIOS, select_default_mixed_scenario
from .telemetry import TelemetrySidecar, discover_model
from .tui import (
    _BLUE,
    _BOLD,
    _BRIGHT_CYAN,
    _CYAN,
    _DIM,
    _ESC,
    _GRAY,
    _GREEN,
    _MAGENTA,
    _RED,
    _RESET,
    _WHITE,
    _YELLOW,
    ansi_truncate,
    enable_windows_vt100,
)

# Concise plain-English "What it catches" blurb for each built-in scenario
_SCENARIO_CATCHES: dict[str, str] = {
    "mixed-c32": "Realistic C=32 mixed load: shared-prefix coding agents, heavy-prefill HoL decode stalls, KV & admission pressure.",
    "realistic-prod": "Full production simulation with 2K org-wide shared tool prefixes, real assistant echo, log-skewed prompts & tool think times.",
    "soak-5m": "5-min all-in-one proving ground (30s warmup + 5m soak w/ 1m checkpoints): mixes Chat, Code, Long & 24K-96K Docs to prove speed + thermal/KV stability.",
    "full-diagnostic": "7-stage dev-regression gauntlet: C=4 chat, C=32 decode, prefix reuse, prefill storm, mixed C=32, KV pressure & 32K-96K long context.",
    "mixed-c4": "Low-concurrency C=4 mixed check (1 per class) — ideal for single-GPU, GB10/Spark, and snappy interactive dev validation.",
    "mixed-c8": "Moderate C=8 mixed workload (3 interactive, 3 agents, 1 heavy prefill, 1 long decode) — great for TP1/TP2/Spark dev builds.",
    "mixed-c16": "Same 4-class mixed serving profile scaled to C=16 for single-GPU or smaller KV pools.",
    "mixed-c64": "Heavy C=64 saturation to expose admission queueing, KV page exhaustion, and scheduler fairness.",
    "decode-saturation": "Pure C=32 decode ceiling without heavy prefills — isolates raw decode/speculation speed from prefill interference.",
    "prefill-storm": "12 decode lanes hammered by 4 cold 14K-28K prefills — immediately exposes chunked-prefill decode freezes.",
    "agentic-coding": "24 multi-turn coding agents with real assistant echo & 2K shared tool prefix — tests KV prefix caching & eviction.",
    "agentic-open": "Open-loop Poisson coding-agent swarm (default 5 req/s, cap 96) — exposes external arrival queue buildup & tail TTFT collapse.",
    "agentic-open-sweep": "Open-loop arrival-rate sweep (2 → 4 → 6 → 8 req/s) on the coding-agent mix — pinpoints the RPS knee before queueing collapse.",
    "kv-pressure": "32 long-context lanes (8K-18K) pushing KV pool saturation — tests eviction & host-cache offload.",
    "long-context-mixed": "C=20 long-context stress (32K-128K cold prefills + 12K-24K agents + short canaries) — exposes multi-chunk HoL stalls & KV offload.",
    "cold-heavy-mix": "50/50 C=16 heavy-mix (8× 150K-250K 0%-cache cold prefills + 8× multi-turn agents) — tests HoL queueing, aged SRPT & decode floors.",
    "mixed-open": "Open-loop Poisson arrivals with explicit client queue-wait tracking — reveals true queueing & TTFT collapse under load.",
    "sweep-quick": "Staircase (C=1 → 4 → 8 → 16 → 32) mapping throughput scaling vs latency degradation.",
    "structured-json": "C=24 constrained decoding (16 strict JSON Schema lanes + 8 Chat canaries) — exposes CPU grammar-mask overhead & JSON validity rate.",
    "vision-mixed": "C=8 multimodal mix (4 synthetic-PNG Vision lanes up to 1024x768 + 4 Chat canaries) — exposes vision encoder HoL decode stalls.",
    "doc-analysis": "C=16 pure one-shot cold document/TTP/report analysis (1.2K-64K docs, 0% prefix reuse) — exposes bimodal prefill HoL & sustained summary decode.",
    "high-c128": "High-concurrency C=128 mixed load (40 Chat, 48 Code, 12 Docs, 28 Long) built for large multi-GPU clusters via asyncio client.",
    "tool-calling": "C=24 OpenAI function-calling mix (16 required tool-call lanes + 8 Chat canaries) — exposes streaming delta.tool_calls parser bugs, argument JSON corruption & raw tool-tag leaks.",
    "find-max": "Adaptive max-goodput finder: ramps open-loop RPS up (or steps down on smaller GPUs) to bracket target SLO (default 90%), then bisects max sustainable goodput.",
}

_CLASS_META = {
    "interactive": ("Chat", "Interactive Chat", _BRIGHT_CYAN),
    "agentic_multiturn": ("Code", "Multi-Turn Coding Agent", _MAGENTA),
    "heavy_prefill": ("Docs", "Heavy Prefill", _YELLOW),
    "long_decode": ("Long", "Long Output", _BLUE),
    "structured_json": ("JSON", "Structured JSON", _GREEN),
    "tool_calling": ("Tool", "Tool Calling", _GREEN),
    "vision": ("Vis", "Multimodal Vision", _CYAN),
    "doc_small": ("DocS", "Small Doc/Rule (1-5K)", _BRIGHT_CYAN),
    "doc_medium": ("DocM", "Medium Report (6-20K)", _YELLOW),
    "doc_large": ("DocL", "Large Bundle (22-64K)", _MAGENTA),
}


@dataclass
class LaunchConfig:
    action: str  # "run" | "compare" | "graphs" | "quit"
    base_url: str = "http://127.0.0.1:8000"
    scenario: str = "mixed-c32"
    concurrency: int | None = None
    duration: str | None = None
    checkpoint: str | None = None
    label: str | None = None
    api_key: str | None = None
    model: str | None = None
    compare_files: list[str] | None = None


def _normalize_url_input(raw: str) -> str:
    s = raw.strip()
    if not s:
        return "http://127.0.0.1:8000"
    if "://" not in s:
        s = "http://" + s
    return s


def _config_path() -> Path:
    """Return path to launcher preference file (~/.tokbench.json or $TOKBENCH_CONFIG)."""
    override = os.environ.get("TOKBENCH_CONFIG", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".tokbench.json"


def load_saved_prefs() -> dict[str, Any]:
    """Load saved launcher preferences from ~/.tokbench.json (never raises)."""
    try:
        path = _config_path()
        if not path.is_file():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, RuntimeError, ValueError):
        return {}


def save_saved_prefs(prefs: dict[str, Any]) -> None:
    """Persist non-sensitive launcher preferences to ~/.tokbench.json (never raises)."""
    tmp: Path | None = None
    try:
        safe = {k: v for k, v in prefs.items() if k != "api_key"}
        path = _config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(safe, indent=2) + "\n"
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(payload, encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    except (OSError, RuntimeError, ValueError, TypeError):
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def _read_key(timeout_s: float | None = None) -> str:
    """Read one logical key ('UP', 'DOWN', 'LEFT', 'RIGHT', 'ENTER', 'ESC', or char) cross-platform.

    When ``timeout_s`` is provided, returns ``""`` if no key arrives within the timeout.
    """
    if os.name == "nt":
        import msvcrt

        if timeout_s is not None:
            deadline = time.monotonic() + max(0.0, timeout_s)
            while not msvcrt.kbhit():
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return ""
                time.sleep(min(0.025, remaining))

        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):
            ext = msvcrt.getwch()
            return {"H": "UP", "P": "DOWN", "K": "LEFT", "M": "RIGHT"}.get(ext, "")
        if ch in ("\r", "\n"):
            return "ENTER"
        if ch == "\x1b":
            return "ESC"
        if ch == "\x03":
            raise KeyboardInterrupt
        return ch

    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        if timeout_s is not None:
            rlist, _, _ = select.select([fd], [], [], max(0.0, timeout_s))
            if not rlist:
                return ""
        raw = os.read(fd, 1)
        if not raw:
            return ""
        ch = raw.decode("utf-8", errors="replace")
        if ch == "\x03":
            raise KeyboardInterrupt
        if ch in ("\r", "\n"):
            return "ENTER"
        if ch == "\x1b":
            # Non-blocking check for escape-sequence continuation bytes so bare ESC never hangs!
            rlist, _, _ = select.select([fd], [], [], 0.05)
            if not rlist:
                return "ESC"
            b2 = os.read(fd, 1).decode("utf-8", errors="replace")
            if b2 in ("[", "O"):
                rlist2, _, _ = select.select([fd], [], [], 0.05)
                if rlist2:
                    b3 = os.read(fd, 1).decode("utf-8", errors="replace")
                    return {"A": "UP", "B": "DOWN", "C": "RIGHT", "D": "LEFT"}.get(b3, "ESC")
            return "ESC"
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _prompt_line(prompt_text: str, current: str = "") -> str | None:
    """Temporarily restore normal cursor to read one clean line of input."""
    sys.stderr.write(f"{_ESC}[?25h\n {_BOLD}{_BRIGHT_CYAN}{prompt_text}{_RESET}")
    if current:
        sys.stderr.write(f" {_DIM}[current: {current}]{_RESET}")
    sys.stderr.write(": ")
    sys.stderr.flush()
    try:
        val = input()
    except (EOFError, KeyboardInterrupt):
        return None
    finally:
        sys.stderr.write(f"{_ESC}[?25l")
        sys.stderr.flush()
    return val.strip()


def _parse_graphs_selection(raw: str, recent: list[Path]) -> tuple[list[str] | None, bool]:
    """Parse user selection for [G] Graphs picker.

    Returns (selected_paths, cancelled):
      - empty string -> ([latest], False)
      - q / Esc      -> (None, True)
      - '1' / '1,2' / '1 2' -> (selected_paths, False)
      - invalid      -> (None, False)
    """
    text = raw.strip()
    if text == "":
        return ([str(recent[0])] if recent else None), False
    low = text.lower()
    if low in ("q", "quit", "esc", "cancel") or "\x1b" in text:
        return None, True
    tokens = [tok for tok in text.replace(",", " ").split() if tok]
    if not tokens:
        return None, False
    picked: list[str] = []
    seen: set[int] = set()
    for tok in tokens:
        if not tok.isdigit():
            return None, False
        idx = int(tok) - 1
        if not (0 <= idx < len(recent)):
            return None, False
        if idx not in seen:
            seen.add(idx)
            picked.append(str(recent[idx]))
    return (picked if picked else None), False


def _prompt_graphs_selection(recent: list[Path]) -> tuple[list[str] | None, bool]:
    """Prompt user to open the latest run or compare numbered recent runs."""
    show = recent[:8]
    sys.stderr.write(f"{_ESC}[?25h\n {_BOLD}Recent saved runs{_RESET} {_DIM}(1 = newest):{_RESET}\n")
    for idx, p in enumerate(show, start=1):
        sys.stderr.write(f"   {_YELLOW}[{idx}]{_RESET} {p.name}\n")
    if len(recent) > len(show):
        sys.stderr.write(f"   {_DIM}... and {len(recent) - len(show)} older run(s){_RESET}\n")
    sys.stderr.write(
        f" {_BOLD}{_BRIGHT_CYAN}Open graphs — Enter for latest, or pick run #(s) e.g. 1 or 1,2{_RESET}"
        f" {_DIM}(q to cancel){_RESET}: "
    )
    sys.stderr.flush()
    try:
        val = input()
    except (EOFError, KeyboardInterrupt):
        return None, True
    finally:
        sys.stderr.write(f"{_ESC}[?25l")
        sys.stderr.flush()
    return _parse_graphs_selection(val, recent)


def _wrap_plain(text: str, max_w: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for w in words:
        add = len(w) + (1 if cur else 0)
        if cur and cur_len + add > max_w:
            lines.append(" ".join(cur))
            cur = [w]
            cur_len = len(w)
        else:
            cur.append(w)
            cur_len += add
    if cur:
        lines.append(" ".join(cur))
    return lines or [""]


def _scenario_tag(spec: dict[str, Any]) -> str:
    mode = spec["mode"]
    if mode == "suite":
        return f"{len(spec['suite_stages'])}-stage gauntlet"
    if mode in ("find-max", "find-knee"):
        lo_r = f"{float(spec.get('knee_start_rps', spec.get('rps', 1.0))):g}"
        hi_r = f"{float(spec.get('knee_max_rps', 64.0)):g}"
        slo_t = f"{float(spec.get('knee_target_slo_pct', 90.0)):g}"
        return f"find-max {lo_r}-{hi_r}rps ≥{slo_t}%"
    if mode == "sweep":
        rps_stages = spec.get("rps_stages")
        if rps_stages:
            lo_r = f"{float(rps_stages[0]):g}"
            hi_r = f"{float(rps_stages[-1]):g}"
            return f"open sweep {lo_r}-{hi_r}rps" if len(rps_stages) > 1 else f"open sweep {lo_r}rps"
        return f"sweep C={spec['stages']}"
    if mode == "open-loop":
        return f"open {spec['rps']}rps"
    return f"C={spec['concurrency']} · {format_duration_short(spec['duration_seconds'])}"


def render_launcher_frame(
    *,
    scenario_names: list[str],
    selected_idx: int,
    cfg: LaunchConfig,
    probe_state: dict[str, Any],
    recent_runs: list[Path],
    width: int = 104,
    height: int = 34,
    status_notice: str = "",
) -> str:
    """Render one responsive frame of the interactive TUI launcher menu."""
    w = max(44, min(124, int(width)))
    max_lines = max(16, int(height) - 1)
    narrow = w < 78
    clr = f"{_ESC}[K"
    lines: list[str] = []

    def push(text: str) -> None:
        lines.append(ansi_truncate(text, w) + clr)

    # 1. Title & Live Server Status
    push(f"{_BOLD}{_WHITE} TOKBENCH {_RESET}{_DIM}│{_RESET} {_CYAN}Interactive Workload Launcher{_RESET}")
    st = probe_state.get("status", "probing")
    if st == "online":
        eng = probe_state.get("engine", "generic").upper()
        eng_col = _BRIGHT_CYAN if eng == "FLARE" else _GREEN
        mdl = probe_state.get("model") or "(set --model)"
        mc = probe_state.get("max_concurrency")
        mc_txt = f"  max_c={_WHITE}{mc}{_RESET}" if isinstance(mc, int) and mc > 0 else ""
        status_line = (
            f"{_GREEN}● ONLINE{_RESET}  url={_WHITE}{cfg.base_url}{_RESET}  "
            f"engine={eng_col}{_BOLD}{eng}{_RESET}  model={_CYAN}{mdl}{_RESET}{mc_txt}"
        )
    elif st == "probing":
        status_line = f"{_YELLOW}◌ PROBING{_RESET} url={_WHITE}{cfg.base_url}{_RESET} ..."
    else:
        status_line = f"{_YELLOW}○ OFFLINE{_RESET} url={_WHITE}{cfg.base_url}{_RESET} {_DIM}(press U to set URL, R to retry){_RESET}"
    push(" " + status_line)
    push(f"{_GRAY}{'─' * w}{_RESET}")

    # 2. Scenario Picker List (2-column compact if >10 scenarios on wide terminal, else scrollable)
    two_col = not narrow and len(scenario_names) > 10
    if two_col:
        push(f" {_BOLD}Scenarios{_RESET} {_DIM}(↑/↓/←/→ or j/k to select, Enter to launch){_RESET}")
        half = (len(scenario_names) + 1) // 2
        col_w = max(36, (w - 4) // 2)
        for r in range(half):
            cells = []
            for idx in (r, r + half):
                if idx >= len(scenario_names):
                    continue
                name = scenario_names[idx]
                tag = _scenario_tag(SCENARIOS[name])
                if idx == selected_idx:
                    cell = f"{_BRIGHT_CYAN}{_BOLD}▸ {name:<18}{_RESET} {_WHITE}{tag}{_RESET}"
                else:
                    cell = f"  {name:<18} {_DIM}{tag}{_RESET}"
                pad = max(1, col_w - len(f"  {name:<18} {tag}"))
                cells.append(cell + (" " * pad))
            push(" " + "".join(cells))
    else:
        max_visible = max(5, max_lines - 20)
        total_scen = len(scenario_names)
        if total_scen > max_visible:
            win_start = max(0, min(selected_idx - max_visible // 2, total_scen - max_visible))
            win_end = win_start + max_visible
            nav_hint = f"{win_start + 1}-{win_end}/{total_scen} · ↑/↓ or j/k"
        else:
            win_start, win_end = 0, total_scen
            nav_hint = "↑/↓ or j/k to select, Enter to launch"
        push(f" {_BOLD}Scenarios{_RESET} {_DIM}({nav_hint}){_RESET}")
        for idx in range(win_start, win_end):
            name = scenario_names[idx]
            tag = _scenario_tag(SCENARIOS[name])

            if idx == selected_idx:
                pointer = f"{_BRIGHT_CYAN}{_BOLD}▸ {name:<18}{_RESET}"
                meta_txt = f"{_WHITE}{tag}{_RESET}"
            else:
                pointer = f"  {name:<18}"
                meta_txt = f"{_DIM}{tag}{_RESET}"
            push(f" {pointer} {meta_txt}")

    push(f"{_GRAY}{'─' * w}{_RESET}")

    # 3. Clean, Concise Scenario Card ("What it simulates" + "How it runs")
    sel_name = scenario_names[selected_idx]
    spec = SCENARIOS[sel_name]
    is_multistage = spec["mode"] in ("sweep", "suite", "find-max", "find-knee")
    eff_c = cfg.concurrency if (cfg.concurrency is not None and not is_multistage) else spec.get("concurrency", 32)
    eff_dur_s = parse_duration_seconds(cfg.duration) if cfg.duration else float(spec.get("duration_seconds", 90.0))
    warm_s = float(spec.get("warmup_seconds", 15.0))
    drain_s = float(spec.get("drain_seconds", 12.0))
    if cfg.checkpoint is not None:
        cp_s = parse_duration_seconds(cfg.checkpoint)
        cp_lbl = "off" if cp_s <= 0 else f"every {format_duration_short(cp_s)}"
    else:
        cp_lbl = "every 1m (auto)" if (not is_multistage and eff_dur_s >= 90.0) else "off (auto)"

    push(f" {_BOLD}{_BRIGHT_CYAN}Selected: {sel_name}{_RESET}")

    catch = _SCENARIO_CATCHES.get(sel_name) or spec.get("description", "")
    for wl in _wrap_plain(catch, max(32, w - 4)):
        push(f"  {_WHITE}{wl}{_RESET}")

    if spec["mode"] == "suite":
        st_names = " → ".join(f"{s['name']}(C={s['concurrency']})" for s in spec["suite_stages"])
        for sl in _wrap_plain("Stages: " + st_names, max(32, w - 4)):
            push(f"  {_CYAN}{sl}{_RESET}")
        how_str = (
            f"6 sequential diagnostic stages · ~{format_duration_short(eff_dur_s)}/stage "
            f"(override with [D]) · outputs Strengths/Weaknesses Scorecard"
        )
    else:
        classes = spec["classes"]
        total_w = sum(c["weight"] for c in classes)
        bar_total = min(36, max(16, w - 26))
        bar_segs: list[str] = []
        legend_parts: list[str] = []
        used_chars = 0
        for ci, c in enumerate(classes):
            tag, _long_lbl, col = _CLASS_META.get(c["name"], (c["name"][:3].upper(), c["name"], _WHITE))
            frac = c["weight"] / max(1, total_w)
            seg_len = max(1, int(round(frac * bar_total))) if ci < len(classes) - 1 else max(1, bar_total - used_chars)
            used_chars += seg_len
            bar_segs.append(f"{col}{'█' * seg_len}{_RESET}")
            p_lo, p_hi = c["prompt_tokens"]
            o_lo, o_hi = c["output_tokens"]
            if narrow:
                legend_parts.append(f"{col}{tag}{_RESET} {frac * 100:.0f}%")
            else:
                legend_parts.append(
                    f"{col}{tag}{_RESET} {frac * 100:.0f}% {_DIM}({p_lo // 1000 if p_lo >= 1000 else p_lo}"
                    f"{'K' if p_lo >= 1000 else ''}-{p_hi // 1000 if p_hi >= 1000 else p_hi}"
                    f"{'K' if p_hi >= 1000 else ''}→{o_lo}-{o_hi}){_RESET}"
                )
        push(f"  {_DIM}Mix:{_RESET} [{''.join(bar_segs)}]")
        push(f"  " + "  ".join(legend_parts))

        if spec["mode"] in ("find-max", "find-knee"):
            lo_r = f"{float(spec.get('knee_start_rps', spec.get('rps', 1.0))):g}"
            hi_r = f"{float(spec.get('knee_max_rps', 64.0)):g}"
            slo_t = f"{float(spec.get('knee_target_slo_pct', 90.0)):g}"
            max_st = int(spec.get("knee_max_steps", 7))
            how_str = (
                f"Adaptive max-goodput search {lo_r}→{hi_r} req/s (steps down if needed; target ≥{slo_t}% SLO, ≤{max_st} steps, cap {eff_c}) · "
                f"each: {format_duration_short(warm_s)} warmup → {format_duration_short(eff_dur_s)} measure → "
                f"{format_duration_short(drain_s)} drain"
            )
        elif spec["mode"] == "sweep":
            if spec.get("rps_stages"):
                rps_lbl = ", ".join(f"{float(r):g}" for r in spec["rps_stages"])
                cap_c = spec.get("concurrency", 96)
                how_str = (
                    f"Open-loop arrival-rate sweep [{rps_lbl}] req/s (cap {cap_c}) · each: "
                    f"{format_duration_short(warm_s)} warmup → {format_duration_short(eff_dur_s)} measure → "
                    f"{format_duration_short(drain_s)} drain"
                )
            else:
                how_str = (
                    f"Staircase stages {spec['stages']} · each: {format_duration_short(warm_s)} warmup → "
                    f"{format_duration_short(eff_dur_s)} measure → {format_duration_short(drain_s)} drain"
                )
        elif spec["mode"] == "open-loop":
            how_str = (
                f"Open-loop Poisson @ {spec.get('rps', 3.0)} req/s (cap {eff_c}) · "
                f"{format_duration_short(warm_s)} warmup → {format_duration_short(eff_dur_s)} measure · checkpoints {cp_lbl}"
            )
        else:
            how_str = (
                f"Closed-loop C={eff_c} · {format_duration_short(warm_s)} warmup → "
                f"{format_duration_short(eff_dur_s)} measure → {format_duration_short(drain_s)} drain · checkpoints {cp_lbl}"
            )

    for hl in _wrap_plain("How it runs: " + how_str, max(32, w - 4)):
        push(f"  {_DIM}{hl}{_RESET}")

    push(f"{_GRAY}{'─' * w}{_RESET}")

    # 4. Current Run Settings + Single-Key Controls
    lbl_show = cfg.label or "(auto)"
    key_show = "set" if cfg.api_key else "none"
    c_disp = "(auto-max)" if spec["mode"] in ("find-max", "find-knee") else ("(stages)" if is_multistage else str(eff_c))
    if narrow:
        auth_flag = "*" if cfg.api_key else ""
        push(
            f" {_YELLOW}[U]{_RESET}URL  {_YELLOW}[C]{_RESET}C={c_disp}  "
            f"{_YELLOW}[D]{_RESET}Dur={format_duration_short(eff_dur_s)}  {_YELLOW}[P]{_RESET}CP={cp_lbl.split()[0]}"
        )
        push(
            f" {_YELLOW}[L]{_RESET}Lbl:{lbl_show[:8]} {_YELLOW}[A]{_RESET}Auth{auth_flag} "
            f"{_YELLOW}[R]{_RESET}Prb {_YELLOW}[V]{_RESET}Cmp({len(recent_runs)}) {_YELLOW}[G]{_RESET}Graphs"
        )
    else:
        fixed_len = 63 + len(key_show) + len(str(len(recent_runs)))
        lbl_max = max(6, w - fixed_len)
        lbl_wide = lbl_show if len(lbl_show) <= lbl_max else lbl_show[: lbl_max - 1] + "…"
        push(
            f" {_YELLOW}[U]{_RESET} URL  {_YELLOW}[C]{_RESET} Concurrency={_WHITE}{c_disp}{_RESET}  "
            f"{_YELLOW}[D]{_RESET} Duration={_WHITE}{format_duration_short(eff_dur_s)}{_RESET}  "
            f"{_YELLOW}[P]{_RESET} Checkpoints={_WHITE}{cp_lbl}{_RESET}"
        )
        push(
            f" {_YELLOW}[L]{_RESET} Label={_WHITE}{lbl_wide}{_RESET}  "
            f"{_YELLOW}[A]{_RESET} Auth={_WHITE}{key_show}{_RESET}  "
            f"{_YELLOW}[R]{_RESET} Re-probe  "
            f"{_YELLOW}[V]{_RESET} Compare({len(recent_runs)})  "
            f"{_YELLOW}[G]{_RESET} Graphs"
        )

    # Equivalent CLI command (shell-quoted)
    cli_parts = ["python", "tokbench.pyz", cfg.base_url]
    if sel_name != "mixed-c32":
        cli_parts += ["--scenario", sel_name]
    if cfg.concurrency is not None and not is_multistage:
        cli_parts += ["-c", str(cfg.concurrency)]
    if cfg.duration:
        cli_parts += ["-d", cfg.duration]
    if cfg.checkpoint:
        cli_parts += ["--checkpoint", cfg.checkpoint]
    if cfg.model:
        cli_parts += ["--model", shlex.quote(cfg.model)]
    if cfg.label:
        cli_parts += ["--label", shlex.quote(cfg.label)]
    push(f" {_DIM}CLI:{_RESET} {_CYAN}{' '.join(cli_parts)}{_RESET}")
    notice_txt = f"  {_YELLOW}{status_notice}{_RESET}" if status_notice else ""
    push(f" {_GREEN}{_BOLD}[Enter] Launch Benchmark{_RESET}    {_DIM}[Q] Quit{_RESET}{notice_txt}")

    return "\n".join(lines[:max_lines])


def run_interactive_launcher(
    *,
    initial_url: str = "http://127.0.0.1:8000",
    initial_scenario: str = "mixed-c32",
    initial_concurrency: int | None = None,
    initial_duration: str | None = None,
    initial_checkpoint: str | None = None,
    initial_api_key: str | None = None,
    initial_model: str | None = None,
    initial_label: str | None = None,
    insecure_tls: bool = False,
    url_explicit: bool = False,
    scenario_explicit: bool = False,
) -> LaunchConfig:
    """Run the interactive TUI launcher menu and return the chosen LaunchConfig."""
    enable_windows_vt100()
    scenario_names = list(SCENARIOS.keys())
    selected_idx = scenario_names.index(initial_scenario) if initial_scenario in scenario_names else 0
    user_picked_scenario = bool(scenario_explicit)
    user_picked_concurrency = initial_concurrency is not None

    effective_url = initial_url
    raw_url = (initial_url or "").strip()
    if not url_explicit and (not raw_url or _normalize_url_input(raw_url) == "http://127.0.0.1:8000"):
        saved_url = load_saved_prefs().get("last_url")
        if isinstance(saved_url, str) and saved_url.strip():
            effective_url = saved_url

    cfg = LaunchConfig(
        action="quit",
        base_url=_normalize_url_input(effective_url),
        scenario=scenario_names[selected_idx],
        concurrency=initial_concurrency,
        duration=initial_duration,
        checkpoint=initial_checkpoint,
        label=initial_label,
        api_key=initial_api_key,
        model=initial_model,
    )

    def _save_last_url(url: str) -> None:
        prefs = load_saved_prefs()
        prefs["last_url"] = url
        save_saved_prefs(prefs)

    probe_state: dict[str, Any] = {
        "status": "probing",
        "engine": "generic",
        "model": initial_model,
        "max_concurrency": None,
    }
    probe_lock = threading.Lock()
    probe_seq = [0]
    probe_version = [0]

    def trigger_probe() -> None:
        with probe_lock:
            probe_seq[0] += 1
            my_seq = probe_seq[0]
            probe_state["status"] = "probing"
            probe_state["max_concurrency"] = None
            probe_version[0] += 1
            target_url = cfg.base_url
            target_key = cfg.api_key

        def _worker() -> None:
            client = OpenAISSEClient(
                target_url, api_key=target_key, timeout_seconds=3.0, insecure_tls=insecure_tls
            )
            try:
                mdl, _, caps = discover_model(client)
                tel = TelemetrySidecar(client)
                eng = tel.probe()
                online = mdl is not None or eng != "generic"
                with probe_lock:
                    if probe_seq[0] == my_seq:
                        probe_state["status"] = "online" if online else "offline"
                        probe_state["engine"] = eng
                        probe_state["model"] = cfg.model or mdl
                        probe_state["max_concurrency"] = caps.get("max_concurrency")
                        probe_version[0] += 1
            except Exception:
                with probe_lock:
                    if probe_seq[0] == my_seq:
                        probe_state["status"] = "offline"
                        probe_state["max_concurrency"] = None
                        probe_version[0] += 1
            finally:
                client.close()

        threading.Thread(target=_worker, name="launcher-probe", daemon=True).start()

    trigger_probe()

    def list_recent_runs() -> list[Path]:
        runs_dir = Path("tokbench-runs")
        if not runs_dir.is_dir():
            return []
        return sorted(runs_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)

    dur_cycle = ["30s", "1m", "90s", "2m", "3m", "5m"]
    c_cycle = [4, 8, 16, 32, 64]
    cp_cycle = [None, "30s", "1m", "2m", "0"]

    dirty = True
    last_probe_version = -1
    last_size: tuple[int, int] = (-1, -1)
    recent: list[Path] = []
    status_notice = ""

    sys.stderr.write(f"{_ESC}[?1049h{_ESC}[?25l{_ESC}[2J")
    sys.stderr.flush()
    try:
        while True:
            cols, rows = shutil.get_terminal_size((104, 34))
            with probe_lock:
                cur_probe_version = probe_version[0]
                ps = dict(probe_state)
            if cur_probe_version != last_probe_version and ps.get("status") == "online":
                mc = ps.get("max_concurrency")
                if not user_picked_scenario and isinstance(mc, int) and mc > 0:
                    auto_scen, auto_c = select_default_mixed_scenario(mc)
                    if auto_scen in scenario_names:
                        selected_idx = scenario_names.index(auto_scen)
                        cfg.scenario = auto_scen
                        if not user_picked_concurrency:
                            cfg.concurrency = auto_c
                        dirty = True
            if dirty or cur_probe_version != last_probe_version or (cols, rows) != last_size:
                recent = list_recent_runs()
                frame = render_launcher_frame(
                    scenario_names=scenario_names,
                    selected_idx=selected_idx,
                    cfg=cfg,
                    probe_state=ps,
                    recent_runs=recent,
                    width=cols,
                    height=rows,
                    status_notice=status_notice,
                )
                sys.stderr.write(f"{_ESC}[H" + frame + f"{_ESC}[J")
                sys.stderr.flush()
                dirty = False
                last_probe_version = cur_probe_version
                last_size = (cols, rows)

            try:
                key = _read_key(timeout_s=0.15)
            except KeyboardInterrupt:
                cfg.action = "quit"
                return cfg

            if not key:
                continue

            if status_notice:
                status_notice = ""
                dirty = True

            w = max(44, min(124, int(cols)))
            narrow = w < 78
            k_low = key.lower()
            if key == "UP" or k_low == "k":
                selected_idx = (selected_idx - 1) % len(scenario_names)
                cfg.scenario = scenario_names[selected_idx]
                user_picked_scenario = True
                if not user_picked_concurrency:
                    cfg.concurrency = None
                dirty = True
            elif key == "DOWN" or k_low == "j":
                selected_idx = (selected_idx + 1) % len(scenario_names)
                cfg.scenario = scenario_names[selected_idx]
                user_picked_scenario = True
                if not user_picked_concurrency:
                    cfg.concurrency = None
                dirty = True
            elif key == "RIGHT":
                if not narrow and len(scenario_names) > 10:
                    half = (len(scenario_names) + 1) // 2
                    if selected_idx + half < len(scenario_names):
                        selected_idx += half
                        cfg.scenario = scenario_names[selected_idx]
                        user_picked_scenario = True
                        if not user_picked_concurrency:
                            cfg.concurrency = None
                        dirty = True
            elif key == "LEFT":
                if not narrow and len(scenario_names) > 10:
                    half = (len(scenario_names) + 1) // 2
                    if selected_idx - half >= 0:
                        selected_idx -= half
                        cfg.scenario = scenario_names[selected_idx]
                        user_picked_scenario = True
                        if not user_picked_concurrency:
                            cfg.concurrency = None
                        dirty = True
            elif key.isdigit():
                n = int(key)
                idx = 9 if n == 0 else n - 1
                if 0 <= idx < len(scenario_names):
                    selected_idx = idx
                    cfg.scenario = scenario_names[selected_idx]
                    user_picked_scenario = True
                    if not user_picked_concurrency:
                        cfg.concurrency = None
                    dirty = True
            elif key == "ENTER":
                _save_last_url(cfg.base_url)
                cfg.action = "run"
                return cfg
            elif k_low == "q" or key == "ESC":
                cfg.action = "quit"
                return cfg
            elif k_low == "r":
                trigger_probe()
                dirty = True
            elif k_low == "u":
                val = _prompt_line("Server URL (e.g. 127.0.0.1:8000)", cfg.base_url)
                dirty = True
                if val:
                    cfg.base_url = _normalize_url_input(val)
                    _save_last_url(cfg.base_url)
                    trigger_probe()
            elif k_low == "c":
                if SCENARIOS[cfg.scenario]["mode"] in ("sweep", "suite", "find-max", "find-knee"):
                    continue
                cur_c = cfg.concurrency or SCENARIOS[cfg.scenario].get("concurrency", 32)
                val = _prompt_line("Concurrency (Enter to cycle 4/8/16/32/64, or type number)", str(cur_c))
                dirty = True
                if val is None:
                    continue
                if val == "":
                    nxt = c_cycle[(c_cycle.index(cur_c) + 1) % len(c_cycle)] if cur_c in c_cycle else 32
                    cfg.concurrency = nxt
                    user_picked_concurrency = True
                elif val.isdigit() and int(val) > 0:
                    cfg.concurrency = int(val)
                    user_picked_concurrency = True
            elif k_low == "d":
                cur_d = cfg.duration or format_duration_short(SCENARIOS[cfg.scenario].get("duration_seconds", 90))
                val = _prompt_line("Duration (Enter to cycle 30s/1m/90s/2m/3m/5m, or type e.g. 4m)", cur_d)
                dirty = True
                if val is None:
                    continue
                if val == "":
                    cfg.duration = dur_cycle[(dur_cycle.index(cur_d) + 1) % len(dur_cycle)] if cur_d in dur_cycle else "2m"
                else:
                    try:
                        parse_duration_seconds(val)
                        cfg.duration = val
                    except ValueError:
                        pass
            elif k_low == "p":
                cur_idx = cp_cycle.index(cfg.checkpoint) if cfg.checkpoint in cp_cycle else 0
                cfg.checkpoint = cp_cycle[(cur_idx + 1) % len(cp_cycle)]
                dirty = True
            elif k_low == "l":
                val = _prompt_line("Run Label (empty for auto)", cfg.label or "")
                dirty = True
                if val is not None:
                    cfg.label = val or None
            elif k_low == "a":
                val = _prompt_line("API Key (empty for none)", "set" if cfg.api_key else "")
                dirty = True
                if val is not None:
                    cfg.api_key = val or None
                    trigger_probe()
            elif k_low == "v":
                recent = list_recent_runs()
                if len(recent) >= 2:
                    cfg.action = "compare"
                    cfg.compare_files = [str(recent[1]), str(recent[0])]
                    return cfg
                status_notice = "Need 2+ saved runs to compare"
                dirty = True
            elif k_low == "g":
                recent = list_recent_runs()
                if not recent:
                    status_notice = "No saved runs in ./tokbench-runs/"
                    dirty = True
                elif len(recent) == 1:
                    cfg.action = "graphs"
                    cfg.compare_files = [str(recent[0])]
                    return cfg
                else:
                    picked, cancelled = _prompt_graphs_selection(recent)
                    dirty = True
                    if picked:
                        cfg.action = "graphs"
                        cfg.compare_files = picked
                        return cfg
                    if not cancelled:
                        status_notice = f"Pick 1-{len(recent)} (e.g. 1 or 1,2)"
    finally:
        sys.stderr.write(f"{_ESC}[?25h{_ESC}[?1049l")
        sys.stderr.flush()
