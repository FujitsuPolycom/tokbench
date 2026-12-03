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
from .scenarios import (
    SCENARIOS,
    format_context_label,
    get_scenario_tab_names,
    select_default_mixed_scenario,
)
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
    ansi_visible_len,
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
    "abort-storm": "C=24 disconnect resilience stress (20% intentional mid-prefill/decode TCP aborts) — catches KV page leaks, orphaned slots & collateral stalls.",
    "matrix-quick": "Fast pure prefill + decode matrix (C=1,4,8 × 0K,8K,32K) — isolates raw peak decode & cold prefill speed.",
    "matrix-standard": "Full pure prefill + decode matrix (C=1,4,8,16 × 0K-64K) — maps raw scaling with auto KV-cap cell skipping.",
    "random-mix": "Seeded fluctuating-concurrency chaos (C/2..C streams, e.g. 4-8 at C=8): every lane rolls a random Chat/Code/Docs/Long/JSON/Tool request — 100% repeatable with --seed.",
    "stress-chaos": "Auto-sized 4-stage chaos gauntlet (waves + legal sampling fuzz, ~115% KV thrash + 25% aborts, grammar/tool storm, recovery) with pre/post canary & Helios leak audit.",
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
    canary: bool = False
    transport: str = "auto"
    repeats: int = 1
    discard_first: bool = False
    auto_open: bool = False
    no_thinking: bool = False
    token_sizing: str = "strict"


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
        if ch == "\t":
            return "TAB"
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
        if ch == "\t":
            return "TAB"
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
                    return {"A": "UP", "B": "DOWN", "C": "RIGHT", "D": "LEFT", "Z": "SHIFT_TAB"}.get(b3, "ESC")
            return "ESC"
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _read_line_with_esc() -> str | None:
    """Read one line of text from the TTY, cancelling immediately on Esc or Ctrl+C.

    Returns the raw string on Enter, or None when cancelled via Esc / Ctrl+C / EOF.
    Falls back to standard input() when stdin is not an interactive TTY.
    """
    try:
        is_tty = sys.stdin.isatty()
    except Exception:
        is_tty = False

    if not is_tty:
        try:
            raw = input()
        except (EOFError, KeyboardInterrupt):
            return None
        return None if "\x1b" in raw else raw

    buf: list[str] = []
    if os.name == "nt":
        import msvcrt  # type: ignore[import-not-found]

        while msvcrt.kbhit():
            ch0 = msvcrt.getwch()
            if ch0 in ("\x00", "\xe0") and msvcrt.kbhit():
                msvcrt.getwch()
        while True:
            ch = msvcrt.getwch()
            if ch in ("\x1b", "\x03"):
                sys.stderr.write(f" {_DIM}(cancelled){_RESET}\n")
                sys.stderr.flush()
                return None
            if ch in ("\r", "\n"):
                sys.stderr.write("\n")
                sys.stderr.flush()
                return "".join(buf)
            if ch in ("\x08", "\x7f"):
                if buf:
                    buf.pop()
                    sys.stderr.write("\b \b")
                    sys.stderr.flush()
                continue
            if ch in ("\x00", "\xe0"):
                if msvcrt.kbhit():
                    msvcrt.getwch()
                continue
            if ch.isprintable():
                buf.append(ch)
                sys.stderr.write(ch)
                sys.stderr.flush()

    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while True:
            ch = sys.stdin.read(1)
            if not ch or ch in ("\x03", "\x04"):
                sys.stderr.write(f" {_DIM}(cancelled){_RESET}\n")
                sys.stderr.flush()
                return None
            if ch == "\x1b":
                # Distinguish standalone Esc from CSI escape sequences (e.g. arrow keys)
                if select.select([fd], [], [], 0.04)[0]:
                    nxt = sys.stdin.read(1)
                    if nxt == "[":
                        while select.select([fd], [], [], 0.02)[0]:
                            seq = sys.stdin.read(1)
                            if seq.isalpha() or seq == "~":
                                break
                    continue
                sys.stderr.write(f" {_DIM}(cancelled){_RESET}\n")
                sys.stderr.flush()
                return None
            if ch in ("\r", "\n"):
                sys.stderr.write("\n")
                sys.stderr.flush()
                return "".join(buf)
            if ch in ("\x7f", "\x08"):
                if buf:
                    buf.pop()
                    sys.stderr.write("\b \b")
                    sys.stderr.flush()
                continue
            if ch.isprintable():
                buf.append(ch)
                sys.stderr.write(ch)
                sys.stderr.flush()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _prompt_line(prompt_text: str, current: str = "") -> str | None:
    """Temporarily restore normal cursor to read one clean line of input (Esc cancels)."""
    sys.stderr.write(f"{_ESC}[?25h\n {_BOLD}{_BRIGHT_CYAN}{prompt_text}{_RESET}")
    if current:
        sys.stderr.write(f" {_DIM}[current: {current}]{_RESET}")
    sys.stderr.write(f" {_DIM}(Esc to cancel){_RESET}: ")
    sys.stderr.flush()
    try:
        val = _read_line_with_esc()
    finally:
        sys.stderr.write(f"{_ESC}[?25l")
        sys.stderr.flush()
    return None if val is None else val.strip()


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
        f" {_DIM}(Esc to cancel){_RESET}: "
    )
    sys.stderr.flush()
    try:
        val = _read_line_with_esc()
    finally:
        sys.stderr.write(f"{_ESC}[?25l")
        sys.stderr.flush()
    if val is None:
        return None, True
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


def _short_url_host(url: str) -> str:
    """Compact http(s)://host:port/v1 -> host:port for narrow terminal status bars."""
    s = str(url or "").strip()
    for pref in ("https://", "http://"):
        if s.lower().startswith(pref):
            s = s[len(pref):]
            break
    s = s.rstrip("/")
    if s.endswith("/v1"):
        s = s[:-3]
    return s or str(url or "")


def _pack_styled_rows(
    items: list[str],
    *,
    max_w: int,
    sep: str = "  ",
    indent: str = " ",
) -> list[str]:
    """Pack pre-styled ANSI chunks across lines without breaking inside a chunk."""
    clean = [it for it in items if it]
    if not clean:
        return []
    sep_w = ansi_visible_len(sep)
    ind_w = ansi_visible_len(indent)
    rows: list[str] = []
    cur = indent
    cur_w = ind_w
    has_item = False
    for it in clean:
        it_w = ansi_visible_len(it)
        if not has_item:
            cur = indent + it
            cur_w = ind_w + it_w
            has_item = True
        elif cur_w + sep_w + it_w <= max_w:
            cur += sep + it
            cur_w += sep_w + it_w
        else:
            rows.append(cur)
            cur = indent + it
            cur_w = ind_w + it_w
    if has_item:
        rows.append(cur)
    return rows


def _scenario_tag(spec: dict[str, Any], *, compact: bool = False) -> str:
    mode = spec["mode"]
    if mode == "suite":
        n_st = len(spec["suite_stages"])
        tag = f"{n_st}-stage" if compact else f"{n_st}-stage gauntlet"
    elif mode in ("find-max", "find-knee"):
        lo_r = f"{float(spec.get('knee_start_rps', spec.get('rps', 1.0))):g}"
        hi_r = f"{float(spec.get('knee_max_rps', 64.0)):g}"
        slo_t = f"{float(spec.get('knee_target_slo_pct', 90.0)):g}"
        tag = f"{lo_r}-{hi_r}rps ≥{slo_t}%"
    elif mode == "sweep":
        rps_stages = spec.get("rps_stages")
        if rps_stages:
            lo_r = f"{float(rps_stages[0]):g}"
            hi_r = f"{float(rps_stages[-1]):g}"
            if compact:
                tag = f"{lo_r}-{hi_r}rps sweep" if len(rps_stages) > 1 else f"{lo_r}rps sweep"
            else:
                tag = f"open sweep {lo_r}-{hi_r}rps" if len(rps_stages) > 1 else f"open sweep {lo_r}rps"
        else:
            st_list = [int(c) for c in (spec.get("stages") or [])]
            if len(st_list) > 2:
                tag = f"C={st_list[0]}..{st_list[-1]}" if compact else f"sweep C={st_list[0]}..{st_list[-1]}"
            else:
                joined = ",".join(str(c) for c in st_list)
                tag = f"C={joined}" if compact else f"sweep C={joined}"
    elif mode == "open-loop":
        tag = f"open {spec['rps']}rps"
    elif mode == "matrix":
        cs_list = [int(c) for c in (spec.get("matrix_concurrencies") or [])]
        cs = (
            f"{cs_list[0]}-{cs_list[-1]}"
            if (compact and len(cs_list) > 2)
            else ",".join(str(c) for c in cs_list)
        )
        ctxs = [int(x) for x in (spec.get("matrix_contexts") or [])]
        if len(ctxs) >= 2:
            ctx_span = f"{format_context_label(ctxs[0])}-{format_context_label(ctxs[-1])}"
        elif len(ctxs) == 1:
            ctx_span = format_context_label(ctxs[0])
        else:
            ctx_span = "0K"
        tag = f"C{cs} × {ctx_span}" if compact else f"matrix C={cs} × {ctx_span}"
    else:
        c_val = int(spec["concurrency"])
        min_r = spec.get("min_concurrency_ratio")
        if min_r is not None and float(min_r) < 1.0 and c_val > 1:
            min_c = max(1, int(c_val * float(min_r)))
            c_txt = f"C={min_c}-{c_val} rand" if spec.get("random_class_per_request") else f"C={min_c}-{c_val}"
        else:
            c_txt = f"C={c_val} rand" if spec.get("random_class_per_request") else f"C={c_val}"
        tag = f"{c_txt} · {format_duration_short(spec['duration_seconds'])}"
    cr = float(spec.get("cancel_rate") or 0.0)
    if cr > 0.0:
        tag = f"{tag} {cr * 100:.0f}%abrt" if compact else f"{tag} abort {cr * 100:.0f}%"
    return tag


_LAUNCHER_TABS: tuple[tuple[str, str], ...] = (
    ("core", "Core"),
    ("capabilities", "Capabilities"),
    ("all", "All"),
)


def _format_tab_bar(active_tab: str, *, narrow: bool) -> str:
    parts: list[str] = []
    for tab_id, label in _LAUNCHER_TABS:
        cnt = len(get_scenario_tab_names(tab_id))
        short_lbl = "Caps" if (narrow and tab_id == "capabilities") else label
        pill = f"{short_lbl}({cnt})" if narrow else f"{short_lbl} ({cnt})"
        if tab_id == active_tab:
            parts.append(f"{_BOLD}{_BRIGHT_CYAN}[{pill}]{_RESET}")
        else:
            parts.append(f"{_DIM}{pill}{_RESET}")
    return "  ".join(parts)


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
    active_tab: str = "core",
) -> str:
    """Render one responsive frame of the interactive TUI launcher menu."""
    w = max(44, min(104, int(width)))
    max_lines = max(16, int(height) - 1)
    narrow = w < 78
    clr = f"{_ESC}[K"
    lines: list[str] = []

    def push(text: str) -> None:
        lines.append(ansi_truncate(text, w) + clr)

    # 1. Title & Live Server Status
    push(f"{_BOLD}{_WHITE} TOKBENCH {_RESET}{_DIM}│{_RESET} {_CYAN}Interactive Workload Launcher{_RESET}")
    st = probe_state.get("status", "probing")
    short_host = _short_url_host(cfg.base_url)
    if st == "online":
        eng = probe_state.get("engine", "generic").upper()
        eng_col = _BRIGHT_CYAN if eng == "FLARE" else _GREEN
        mdl = probe_state.get("model") or "(set --model)"
        mc = probe_state.get("max_concurrency")
        mc_wide = f"  max_c={_WHITE}{mc}{_RESET}" if isinstance(mc, int) and mc > 0 else ""
        mc_compact = f" {_DIM}(C{mc}){_RESET}" if isinstance(mc, int) and mc > 0 else ""
        wide_status = (
            f"{_GREEN}● ONLINE{_RESET}  url={_WHITE}{cfg.base_url}{_RESET}  "
            f"engine={eng_col}{_BOLD}{eng}{_RESET}  model={_CYAN}{mdl}{_RESET}{mc_wide}"
        )
        compact_status = (
            f"{_GREEN}● ONLINE{_RESET}  {_WHITE}{short_host}{_RESET} {_DIM}·{_RESET} "
            f"{eng_col}{_BOLD}{eng}{_RESET} {_DIM}·{_RESET} {_CYAN}{mdl}{_RESET}{mc_compact}"
        )
        ultra_status = (
            f"{_GREEN}● ONLINE{_RESET}  {eng_col}{_BOLD}{eng}{_RESET} {_DIM}·{_RESET} "
            f"{_CYAN}{mdl}{_RESET}{mc_compact}"
        )
        if ansi_visible_len(" " + wide_status) <= w:
            status_line = wide_status
        elif ansi_visible_len(" " + compact_status) <= w:
            status_line = compact_status
        else:
            status_line = ultra_status
    elif st == "probing":
        wide_p = f"{_YELLOW}◌ PROBING{_RESET} url={_WHITE}{cfg.base_url}{_RESET} ..."
        status_line = wide_p if ansi_visible_len(" " + wide_p) <= w else f"{_YELLOW}◌ PROBING{_RESET} {_WHITE}{short_host}{_RESET} ..."
    else:
        wide_o = f"{_YELLOW}○ OFFLINE{_RESET} url={_WHITE}{cfg.base_url}{_RESET} {_DIM}(press U to set URL, R to retry){_RESET}"
        status_line = (
            wide_o
            if ansi_visible_len(" " + wide_o) <= w
            else f"{_YELLOW}○ OFFLINE{_RESET} {_WHITE}{short_host}{_RESET} {_DIM}([U] URL · [R] retry){_RESET}"
        )
    push(" " + status_line)
    push(f"{_GRAY}{'─' * w}{_RESET}")

    # 2. Scenario Picker List with 3 clean [Tab] views: Core · Capabilities · All
    tab_bar = _format_tab_bar(active_tab, narrow=narrow)
    two_col = not narrow and len(scenario_names) > 12
    if two_col:
        hint_full = f" {tab_bar}  {_DIM}Tab switch · ↑/↓/←/→ select · Enter run{_RESET}"
        hint_med = f" {tab_bar}  {_DIM}Tab · ↑/↓/←/→ · Enter{_RESET}"
        push(hint_full if ansi_visible_len(hint_full) <= w else hint_med)
        half = (len(scenario_names) + 1) // 2
        sep_col = f" {_GRAY}│{_RESET} "
        sep_w = 3
        left_w = (w - 1 - sep_w) // 2
        right_w = w - 1 - sep_w - left_w
        use_compact_tags = min(left_w, right_w) < 44
        left_names = scenario_names[:half]
        right_names = scenario_names[half:]
        left_nw = min(max(12, left_w - 16), max((len(n) for n in left_names), default=14))
        right_nw = min(max(12, right_w - 15), max((len(n) for n in right_names), default=14))

        def _fmt_grid_cell(idx: int, cell_w: int, name_w: int) -> str:
            name = scenario_names[idx]
            tag = _scenario_tag(SCENARIOS[name], compact=use_compact_tags)
            disp_name = name if len(name) <= name_w else (name[: max(1, name_w - 1)] + "…")
            tag_max = max(0, cell_w - 2 - name_w - 1)
            disp_tag = tag if len(tag) <= tag_max else (tag[: max(1, tag_max - 1)] + "…" if tag_max >= 2 else "")
            if idx == selected_idx:
                raw_cell = f"{_BRIGHT_CYAN}{_BOLD}▸ {disp_name:<{name_w}}{_RESET}" + (f" {_WHITE}{disp_tag}{_RESET}" if disp_tag else "")
            else:
                raw_cell = f"  {disp_name:<{name_w}}" + (f" {_DIM}{disp_tag}{_RESET}" if disp_tag else "")
            clipped = ansi_truncate(raw_cell, cell_w)
            pad_n = max(0, cell_w - ansi_visible_len(clipped))
            return clipped + (" " * pad_n)

        for r in range(half):
            left_cell = _fmt_grid_cell(r, left_w, left_nw)
            r_idx = r + half
            if r_idx < len(scenario_names):
                right_cell = _fmt_grid_cell(r_idx, right_w, right_nw)
                push(" " + left_cell + sep_col + right_cell)
            else:
                push(" " + left_cell + sep_col)
    else:
        max_visible = max(4, max_lines - 21)
        total_scen = len(scenario_names)
        if total_scen > max_visible:
            win_start = max(0, min(selected_idx - max_visible // 2, total_scen - max_visible))
            win_end = win_start + max_visible
            nav_hint = f"{win_start + 1}-{win_end}/{total_scen} · Tab/↑/↓"
        else:
            win_start, win_end = 0, total_scen
            nav_hint = "Tab switch · ↑/↓ select · Enter run" if not narrow else "Tab · ↑/↓"
        tab_line = f" {tab_bar}  {_DIM}{nav_hint}{_RESET}"
        if ansi_visible_len(tab_line) > w:
            tab_line = f" {tab_bar} {_DIM}Tab/↑/↓{_RESET}"
        push(tab_line)
        name_w_1c = min(19, max(12, w - 20))
        use_compact_1c = w < 64
        for idx in range(win_start, win_end):
            name = scenario_names[idx]
            tag = _scenario_tag(SCENARIOS[name], compact=use_compact_1c)
            disp_name = name if len(name) <= name_w_1c else (name[: max(1, name_w_1c - 1)] + "…")
            tag_max = max(0, w - 1 - 2 - name_w_1c - 1)
            disp_tag = tag if len(tag) <= tag_max else (tag[: max(1, tag_max - 1)] + "…" if tag_max >= 2 else "")
            if idx == selected_idx:
                pointer = f"{_BRIGHT_CYAN}{_BOLD}▸ {disp_name:<{name_w_1c}}{_RESET}"
                meta_txt = f"{_WHITE}{disp_tag}{_RESET}"
            else:
                pointer = f"  {disp_name:<{name_w_1c}}"
                meta_txt = f"{_DIM}{disp_tag}{_RESET}"
            push(f" {pointer} {meta_txt}" if disp_tag else f" {pointer}")

    push(f"{_GRAY}{'─' * w}{_RESET}")

    # 3. Clean, Concise Scenario Card ("What it simulates" + "How it runs")
    sel_name = scenario_names[selected_idx]
    spec = SCENARIOS[sel_name]
    is_multistage = spec["mode"] in ("sweep", "suite", "find-max", "find-knee", "matrix")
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
        n_suite = len(spec["suite_stages"])
        if spec.get("auto_size_stress"):
            how_str = (
                f"{n_suite} auto-sized chaos stages · ~{format_duration_short(eff_dur_s)}/stage "
                f"(override [C]/[D]) · pre/post canary & Helios leak audit"
            )
        else:
            how_str = (
                f"{n_suite} sequential diagnostic stages · ~{format_duration_short(eff_dur_s)}/stage "
                f"(override with [D]) · outputs Strengths/Weaknesses Scorecard"
            )
    else:
        classes = spec["classes"]
        total_w = sum(c["weight"] for c in classes)
        bar_total = min(36, max(16, w - 26))
        bar_segs: list[str] = []
        legend_full: list[str] = []
        legend_compact: list[str] = []
        used_chars = 0
        for ci, c in enumerate(classes):
            tag, _long_lbl, col = _CLASS_META.get(c["name"], (c["name"][:3].upper(), c["name"], _WHITE))
            frac = c["weight"] / max(1, total_w)
            seg_len = max(1, int(round(frac * bar_total))) if ci < len(classes) - 1 else max(1, bar_total - used_chars)
            used_chars += seg_len
            bar_segs.append(f"{col}{'█' * seg_len}{_RESET}")
            p_lo, p_hi = c["prompt_tokens"]
            o_lo, o_hi = c["output_tokens"]
            p_lo_s = f"{p_lo // 1000}K" if p_lo >= 1000 else str(p_lo)
            p_hi_s = f"{p_hi // 1000}K" if p_hi >= 1000 else str(p_hi)
            legend_compact.append(f"{col}{tag}{_RESET} {frac * 100:.0f}%")
            legend_full.append(
                f"{col}{tag}{_RESET} {frac * 100:.0f}% {_DIM}({p_lo_s}-{p_hi_s}→{o_lo}-{o_hi}){_RESET}"
            )
        push(f"  {_DIM}Mix:{_RESET} [{''.join(bar_segs)}]")
        full_rows = _pack_styled_rows(legend_full, max_w=w, sep="  ", indent="  ")
        compact_rows = _pack_styled_rows(legend_compact, max_w=w, sep="  ", indent="  ")
        # Show full token ranges if they fit in 1 line, or in 2 lines when terminal height has comfortable headroom
        if not narrow and (len(full_rows) == 1 or (len(full_rows) <= 2 and (len(lines) + len(full_rows) + 9 <= max_lines))):
            for lrow in full_rows:
                push(lrow)
        else:
            for lrow in compact_rows:
                push(lrow)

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
        elif spec["mode"] == "matrix":
            cs_lbl = ",".join(str(c) for c in (spec.get("matrix_concurrencies") or []))
            ctx_lbl = ",".join(format_context_label(int(x)) for x in (spec.get("matrix_contexts") or []))
            max_tok = int(spec.get("matrix_max_tokens", 512))
            how_str = (
                f"Pure prefill + decode matrix C=[{cs_lbl}] × [{ctx_lbl}] (max_tokens={max_tok}) · "
                f"each cell: {format_duration_short(warm_s)} warmup → {format_duration_short(eff_dur_s)} measure → "
                f"{format_duration_short(drain_s)} drain"
            )
        else:
            min_r = spec.get("min_concurrency_ratio")
            if min_r is not None and float(min_r) < 1.0 and int(eff_c) > 1:
                min_c = max(1, int(int(eff_c) * float(min_r)))
                rand_note = ", random workload/req" if spec.get("random_class_per_request") else ""
                how_str = (
                    f"Seeded variable C={min_c}-{eff_c} (fluctuates C/2..C{rand_note}) · "
                    f"{format_duration_short(warm_s)} warmup → {format_duration_short(eff_dur_s)} measure → "
                    f"{format_duration_short(drain_s)} drain · checkpoints {cp_lbl}"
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
    if spec["mode"] in ("find-max", "find-knee"):
        c_disp = "(auto-max)"
    elif spec["mode"] == "matrix":
        c_disp = "(matrix)"
    elif is_multistage:
        c_disp = "(stages)"
    else:
        c_disp = str(eff_c)
    can_txt = f"{_GREEN}ON{_RESET}" if cfg.canary else f"{_DIM}OFF{_RESET}"
    grp_txt = f"{_GREEN}ON{_RESET}" if cfg.auto_open else f"{_DIM}OFF{_RESET}"
    thk_txt = f"{_YELLOW}OFF{_RESET}" if cfg.no_thinking else f"{_GREEN}ON{_RESET}"
    sz_val = "approx" if cfg.token_sizing == "approx" else "strict"
    sz_txt = f"{_YELLOW}{sz_val}{_RESET}" if sz_val == "approx" else f"{_WHITE}{sz_val}{_RESET}"
    tr_val = cfg.transport if cfg.transport in ("auto", "async", "threads") else "auto"
    tr_txt = f"{_WHITE}{tr_val}{_RESET}" if tr_val == "auto" else f"{_BRIGHT_CYAN}{tr_val}{_RESET}"
    if cfg.repeats <= 1 and not cfg.discard_first:
        rep_txt = f"{_WHITE}1{_RESET}"
    elif cfg.discard_first:
        rep_txt = f"{_GREEN}{cfg.repeats}+disc{_RESET}"
    else:
        rep_txt = f"{_GREEN}{cfg.repeats}{_RESET}"

    if narrow:
        auth_flag = "*" if cfg.api_key else ""
        r1_narrow = [
            f"{_YELLOW}[U]{_RESET}URL",
            f"{_YELLOW}[C]{_RESET}C={c_disp}",
            f"{_YELLOW}[D]{_RESET}Dur={format_duration_short(eff_dur_s)}",
            f"{_YELLOW}[P]{_RESET}CP={cp_lbl.split()[0]}",
        ]
        r2_narrow = [
            f"{_YELLOW}[L]{_RESET}Lbl:{lbl_show[:8]}",
            f"{_YELLOW}[A]{_RESET}Auth{auth_flag}",
            f"{_YELLOW}[R]{_RESET}Prb",
            f"{_YELLOW}[V]{_RESET}Cmp({len(recent_runs)})",
            f"{_YELLOW}[G]{_RESET}Graphs",
        ]
        r3_narrow = [
            f"{_YELLOW}[K]{_RESET}Canary:{can_txt}",
            f"{_YELLOW}[O]{_RESET}Graphs:{grp_txt}",
            f"{_YELLOW}[X]{_RESET}Think:{thk_txt}",
            f"{_YELLOW}[S]{_RESET}Size:{sz_txt}",
            f"{_YELLOW}[T]{_RESET}Trans:{tr_txt}",
            f"{_YELLOW}[M]{_RESET}Rep:{rep_txt}",
        ]
        for cr in _pack_styled_rows(r1_narrow, max_w=w, sep="  ", indent=" "):
            push(cr)
        for cr in _pack_styled_rows(r2_narrow, max_w=w, sep=" ", indent=" "):
            push(cr)
        for cr in _pack_styled_rows(r3_narrow, max_w=w, sep="  ", indent=" "):
            push(cr)
    else:
        fixed_len = 63 + len(key_show) + len(str(len(recent_runs)))
        lbl_max = max(6, w - fixed_len)
        lbl_wide = lbl_show if len(lbl_show) <= lbl_max else lbl_show[: lbl_max - 1] + "…"
        row1_wide = (
            f" {_YELLOW}[U]{_RESET} URL  {_YELLOW}[C]{_RESET} Concurrency={_WHITE}{c_disp}{_RESET}  "
            f"{_YELLOW}[D]{_RESET} Duration={_WHITE}{format_duration_short(eff_dur_s)}{_RESET}  "
            f"{_YELLOW}[P]{_RESET} Checkpoints={_WHITE}{cp_lbl}{_RESET}"
        )
        row1_med = (
            f" {_YELLOW}[U]{_RESET} URL  {_YELLOW}[C]{_RESET} Conc={_WHITE}{c_disp}{_RESET}  "
            f"{_YELLOW}[D]{_RESET} Dur={_WHITE}{format_duration_short(eff_dur_s)}{_RESET}  "
            f"{_YELLOW}[P]{_RESET} CP={_WHITE}{cp_lbl}{_RESET}"
        )
        push(row1_wide if ansi_visible_len(row1_wide) <= w else row1_med)
        row2_wide = (
            f" {_YELLOW}[L]{_RESET} Label={_WHITE}{lbl_wide}{_RESET}  "
            f"{_YELLOW}[A]{_RESET} Auth={_WHITE}{key_show}{_RESET}  "
            f"{_YELLOW}[R]{_RESET} Re-probe  "
            f"{_YELLOW}[V]{_RESET} Compare({len(recent_runs)})  "
            f"{_YELLOW}[G]{_RESET} Graphs"
        )
        row2_med = (
            f" {_YELLOW}[L]{_RESET} Lbl={_WHITE}{lbl_wide}{_RESET}  "
            f"{_YELLOW}[A]{_RESET} Auth={_WHITE}{key_show}{_RESET}  "
            f"{_YELLOW}[R]{_RESET} Probe  "
            f"{_YELLOW}[V]{_RESET} Cmp({len(recent_runs)})  "
            f"{_YELLOW}[G]{_RESET} Graphs"
        )
        push(row2_wide if ansi_visible_len(row2_wide) <= w else row2_med)
        tog_full = [
            f"{_YELLOW}[K]{_RESET} Canary={can_txt}",
            f"{_YELLOW}[O]{_RESET} Graphs={grp_txt}",
            f"{_YELLOW}[X]{_RESET} Think={thk_txt}",
            f"{_YELLOW}[S]{_RESET} Size={sz_txt}",
            f"{_YELLOW}[T]{_RESET} Trans={tr_txt}",
            f"{_YELLOW}[M]{_RESET} Rep={rep_txt}",
        ]
        tog_rows = _pack_styled_rows(tog_full, max_w=w, sep="  ", indent=" ")
        if len(tog_rows) == 1 or (len(lines) + len(tog_rows) + 3 <= max_lines):
            for tr_ln in tog_rows:
                push(tr_ln)
        else:
            tog_med_1l = (
                f" {_YELLOW}[K]{_RESET}Can:{can_txt}  {_YELLOW}[O]{_RESET}Graph:{grp_txt}  "
                f"{_YELLOW}[X]{_RESET}Think:{thk_txt}  {_YELLOW}[S]{_RESET}Size:{sz_txt}  "
                f"{_YELLOW}[T]{_RESET}Tr:{tr_txt}  {_YELLOW}[M]{_RESET}Rep:{rep_txt}"
            )
            tog_tight_1l = (
                f" {_YELLOW}[K]{_RESET}Can:{can_txt} {_YELLOW}[O]{_RESET}Grph:{grp_txt} "
                f"{_YELLOW}[X]{_RESET}Thk:{thk_txt} {_YELLOW}[S]{_RESET}Sz:{sz_txt} "
                f"{_YELLOW}[T]{_RESET}Tr:{tr_txt} {_YELLOW}[M]{_RESET}Rep:{rep_txt}"
            )
            push(tog_med_1l if ansi_visible_len(tog_med_1l) <= w else tog_tight_1l)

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
    if cfg.canary:
        cli_parts += ["--canary"]
    if tr_val != "auto":
        cli_parts += ["--transport", tr_val]
    if cfg.repeats > 1:
        cli_parts += ["--repeats", str(cfg.repeats)]
    if cfg.discard_first:
        cli_parts += ["--discard-first"]
    if cfg.auto_open:
        cli_parts += ["--open"]
    if cfg.no_thinking:
        cli_parts += ["--no-thinking"]
    if sz_val != "strict":
        cli_parts += ["--token-sizing", sz_val]
    cli_str = " ".join(cli_parts)
    cli_single = f" {_DIM}CLI:{_RESET} {_CYAN}{cli_str}{_RESET}"
    notice_txt = f"  {_YELLOW}{status_notice}{_RESET}" if status_notice else ""
    footer_line = ansi_truncate(
        f" {_GREEN}{_BOLD}[Enter] Launch Benchmark{_RESET}    {_DIM}[Q] Quit{_RESET}{notice_txt}",
        w,
    ) + clr

    # Wrap CLI preview cleanly onto up to 2 lines when height permits, always preserving the Launch footer
    rem_for_cli = max_lines - len(lines) - 1
    if ansi_visible_len(cli_single) <= w or rem_for_cli <= 1:
        if rem_for_cli >= 1:
            push(cli_single)
    else:
        cli_wrapped = _wrap_plain(cli_str, max(24, w - 6))
        for ci_ln, c_chunk in enumerate(cli_wrapped[: min(2, rem_for_cli)]):
            if ci_ln == 0:
                push(f" {_DIM}CLI:{_RESET} {_CYAN}{c_chunk}{_RESET}")
            else:
                suffix = " …" if len(cli_wrapped) > 2 else ""
                push(f"      {_CYAN}{c_chunk}{suffix}{_RESET}")

    if len(lines) >= max_lines:
        lines = lines[: max_lines - 1]
    lines.append(footer_line)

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
    initial_canary: bool = False,
    initial_transport: str = "auto",
    initial_repeats: int = 1,
    initial_discard_first: bool = False,
    initial_auto_open: bool = False,
    initial_no_thinking: bool = False,
    initial_token_sizing: str = "strict",
) -> LaunchConfig:
    """Run the interactive TUI launcher menu and return the chosen LaunchConfig."""
    enable_windows_vt100()
    tab_order = [tab_id for tab_id, _ in _LAUNCHER_TABS]
    if initial_scenario in get_scenario_tab_names("core"):
        active_tab = "core"
    elif initial_scenario in get_scenario_tab_names("capabilities"):
        active_tab = "capabilities"
    else:
        active_tab = "all"
    scenario_names = get_scenario_tab_names(active_tab)
    selected_idx = scenario_names.index(initial_scenario) if initial_scenario in scenario_names else 0
    user_picked_scenario = bool(scenario_explicit)
    user_picked_concurrency = initial_concurrency is not None

    saved_prefs = load_saved_prefs()

    effective_url = initial_url
    raw_url = (initial_url or "").strip()
    if not url_explicit and (not raw_url or _normalize_url_input(raw_url) == "http://127.0.0.1:8000"):
        saved_url = saved_prefs.get("last_url")
        if isinstance(saved_url, str) and saved_url.strip():
            effective_url = saved_url

    eff_canary = bool(initial_canary)
    if not initial_canary and isinstance(saved_prefs.get("canary"), bool):
        eff_canary = saved_prefs["canary"]

    eff_transport = initial_transport if initial_transport in ("auto", "async", "threads") else "auto"
    if eff_transport == "auto" and saved_prefs.get("transport") in ("auto", "async", "threads"):
        eff_transport = str(saved_prefs["transport"])

    eff_auto_open = bool(initial_auto_open)
    if not initial_auto_open and isinstance(saved_prefs.get("auto_open"), bool):
        eff_auto_open = saved_prefs["auto_open"]

    eff_no_thinking = bool(initial_no_thinking)
    if not initial_no_thinking and isinstance(saved_prefs.get("no_thinking"), bool):
        eff_no_thinking = saved_prefs["no_thinking"]

    eff_token_sizing = initial_token_sizing if initial_token_sizing in ("strict", "approx") else "strict"
    if eff_token_sizing == "strict" and saved_prefs.get("token_sizing") in ("strict", "approx"):
        eff_token_sizing = str(saved_prefs["token_sizing"])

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
        canary=eff_canary,
        transport=eff_transport,
        repeats=max(1, int(initial_repeats)),
        discard_first=bool(initial_discard_first),
        auto_open=eff_auto_open,
        no_thinking=eff_no_thinking,
        token_sizing=eff_token_sizing,
    )

    def _save_prefs(**updates: Any) -> None:
        prefs = load_saved_prefs()
        prefs.update(updates)
        save_saved_prefs(prefs)

    def _save_last_url(url: str) -> None:
        _save_prefs(last_url=url)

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
                    elif active_tab == "core" and auto_scen in SCENARIOS:
                        # Stay on Core (10) tab while adapting concurrency to server max_c
                        fallback_scen = "mixed-c8" if mc < 16 else "mixed-c32"
                        if fallback_scen in scenario_names:
                            selected_idx = scenario_names.index(fallback_scen)
                            cfg.scenario = fallback_scen
                            if not user_picked_concurrency:
                                eff_auto_c = auto_c if auto_c is not None else int(SCENARIOS[auto_scen].get("concurrency", 32))
                                default_c = int(SCENARIOS[fallback_scen].get("concurrency", 32))
                                cfg.concurrency = None if eff_auto_c == default_c else eff_auto_c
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
                    active_tab=active_tab,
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

            w = max(44, min(104, int(cols)))
            narrow = w < 78
            k_low = key.lower()
            if key in ("TAB", "]") or key in ("SHIFT_TAB", "["):
                step = -1 if key in ("SHIFT_TAB", "[") else 1
                active_tab = tab_order[(tab_order.index(active_tab) + step) % len(tab_order)]
                scenario_names = get_scenario_tab_names(active_tab)
                if cfg.scenario in scenario_names:
                    selected_idx = scenario_names.index(cfg.scenario)
                else:
                    selected_idx = 0
                    cfg.scenario = scenario_names[0]
                    if not user_picked_concurrency:
                        cfg.concurrency = None
                user_picked_scenario = True
                dirty = True
            elif key == "UP":
                selected_idx = (selected_idx - 1) % len(scenario_names)
                cfg.scenario = scenario_names[selected_idx]
                user_picked_scenario = True
                if not user_picked_concurrency:
                    cfg.concurrency = None
                dirty = True
            elif key == "DOWN":
                selected_idx = (selected_idx + 1) % len(scenario_names)
                cfg.scenario = scenario_names[selected_idx]
                user_picked_scenario = True
                if not user_picked_concurrency:
                    cfg.concurrency = None
                dirty = True
            elif key == "RIGHT":
                if not narrow and len(scenario_names) > 12:
                    half = (len(scenario_names) + 1) // 2
                    if selected_idx + half < len(scenario_names):
                        selected_idx += half
                        cfg.scenario = scenario_names[selected_idx]
                        user_picked_scenario = True
                        if not user_picked_concurrency:
                            cfg.concurrency = None
                        dirty = True
            elif key == "LEFT":
                if not narrow and len(scenario_names) > 12:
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
                if SCENARIOS[cfg.scenario]["mode"] in ("sweep", "suite", "find-max", "find-knee", "matrix"):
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
            elif k_low == "k":
                cfg.canary = not cfg.canary
                _save_prefs(canary=cfg.canary)
                dirty = True
            elif k_low == "o":
                cfg.auto_open = not cfg.auto_open
                _save_prefs(auto_open=cfg.auto_open)
                dirty = True
            elif k_low == "x":
                cfg.no_thinking = not cfg.no_thinking
                _save_prefs(no_thinking=cfg.no_thinking)
                dirty = True
            elif k_low == "s":
                cfg.token_sizing = "approx" if cfg.token_sizing == "strict" else "strict"
                _save_prefs(token_sizing=cfg.token_sizing)
                dirty = True
            elif k_low == "t":
                trans_cycle = ("auto", "async", "threads")
                t_idx = trans_cycle.index(cfg.transport) if cfg.transport in trans_cycle else 0
                cfg.transport = trans_cycle[(t_idx + 1) % len(trans_cycle)]
                _save_prefs(transport=cfg.transport)
                dirty = True
            elif k_low == "m":
                rep_cycle = ((1, False), (2, True), (3, True))
                cur_rep = (cfg.repeats, cfg.discard_first)
                r_idx = rep_cycle.index(cur_rep) if cur_rep in rep_cycle else 0
                cfg.repeats, cfg.discard_first = rep_cycle[(r_idx + 1) % len(rep_cycle)]
                dirty = True
    finally:
        sys.stderr.write(f"{_ESC}[?25h{_ESC}[?1049l")
        sys.stderr.flush()
