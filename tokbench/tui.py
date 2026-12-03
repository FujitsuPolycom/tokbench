"""Zero-dependency responsive live ANSI TUI dashboard for tokbench.

Adapts cleanly from narrow terminals (40-75 cols) up to ultrawide displays
without line-wrap glitches, using ANSI-aware visual truncation and adaptive
multi-column lane grids. Works on Linux, macOS, and Windows (VT100 enabled).
"""

from __future__ import annotations

import collections
import dataclasses
import math
import os
import re
import shutil
import statistics
import sys
import textwrap
import threading
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit


def format_endpoint_host(raw: str | None) -> str:
    """Extract clean host:port from a base URL (e.g. 'http://192.168.0.158:8021/v1' -> '192.168.0.158:8021')."""
    text = str(raw or "").strip()
    if not text:
        return ""
    parsed = urlsplit(text if "://" in text else f"http://{text}")
    return parsed.netloc or text

from .telemetry import flare_kv_stats

# ANSI helpers
_ESC = "\x1b"
_RESET = f"{_ESC}[0m"
_BOLD = f"{_ESC}[1m"
_DIM = f"{_ESC}[2m"
_CYAN = f"{_ESC}[36m"
_BRIGHT_CYAN = f"{_ESC}[96m"
_GREEN = f"{_ESC}[92m"
_YELLOW = f"{_ESC}[93m"
_RED = f"{_ESC}[91m"
_MAGENTA = f"{_ESC}[95m"
_BLUE = f"{_ESC}[94m"
_GRAY = f"{_ESC}[90m"
_WHITE = f"{_ESC}[97m"

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_SPARK_CHARS = " ▁▂▃▄▅▆▇█"

_CLASS_TAG = {
    "interactive": ("Chat", _BRIGHT_CYAN),
    "chat_multiturn": ("Bot", _BRIGHT_CYAN),
    "agentic_multiturn": ("Code", _MAGENTA),
    "heavy_prefill": ("Docs", _YELLOW),
    "long_decode": ("Long", _BLUE),
    "structured_json": ("JSON", _GREEN),
    "tool_calling": ("Tool", _GREEN),
    "vision": ("Vis", _CYAN),
    "doc_small": ("DocS", _BRIGHT_CYAN),
    "doc_medium": ("DocM", _YELLOW),
    "doc_large": ("DocL", _MAGENTA),
    "replay": ("Trce", _WHITE),
}

_CLASS_SHORT_LEGEND = {
    "interactive": "Q&A",
    "chat_multiturn": "chat",
    "agentic_multiturn": "agent",
    "heavy_prefill": "prefill",
    "long_decode": "gen",
    "structured_json": "JSON",
    "tool_calling": "tool",
    "vision": "img",
    "doc_small": "sm-doc",
    "doc_medium": "med-doc",
    "doc_large": "lg-doc",
    "replay": "trace",
}

_CLASS_DETAIL_DESC = {
    "interactive": "short Q&A chat prompts",
    "chat_multiturn": "multi-turn human chat sessions with assistant echo",
    "agentic_multiturn": "multi-turn coding agents reusing prefixes",
    "heavy_prefill": "large cold prompts (heavy prefill load)",
    "long_decode": "sustained long-output decode streams",
    "structured_json": "strict JSON-Schema constrained outputs",
    "tool_calling": "required OpenAI function/tool calls",
    "vision": "multimodal PNG image + text prompts",
    "doc_small": "small cold docs/rules/configs (0% cache)",
    "doc_medium": "medium cold reports/logs (0% cache)",
    "doc_large": "large cold JSON/log bundles (0% cache)",
    "replay": "prompts replayed from trace file",
}


def _fmt_tok_k(n: int) -> str:
    if n >= 1000:
        if n % 1000 == 0:
            return f"{n // 1000}K"
        return f"{n / 1000.0:.1f}K"
    return str(n)


def _describe_phase(phase: str) -> str:
    p = phase.lower()
    if "warmup" in p:
        return f"{phase.upper()} — warming server & caches before timing starts"
    if "measure" in p:
        return f"{phase.upper()} — steady-state timing window (metrics count now)"
    if "drain" in p:
        return f"{phase.upper()} — finishing in-flight requests cleanly"
    if "prefill" in p:
        return f"{phase.upper()} — pure cold prompt prefill speed (max_tokens=1)"
    if "decode" in p:
        return f"{phase.upper()} — pure sustained decode throughput cell"
    return f"{phase.upper()} — preparing workload"


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def ansi_visible_len(text: str) -> int:
    return len(_ANSI_RE.sub("", text))


def ansi_truncate(text: str, max_cols: int) -> str:
    """Truncate a string containing ANSI escapes to at most `max_cols` visible chars."""
    if max_cols <= 0:
        return ""
    if ansi_visible_len(text) <= max_cols:
        return text
    out: list[str] = []
    vis = 0
    i = 0
    n = len(text)
    limit = max(1, max_cols - 1)
    saw_ansi = False
    while i < n and vis < limit:
        if text[i] == "\x1b":
            m = _ANSI_RE.match(text, i)
            if m:
                out.append(m.group(0))
                saw_ansi = True
                i = m.end()
                continue
        out.append(text[i])
        vis += 1
        i += 1
    out.append(f"{_RESET}…" if saw_ansi else "…")
    return "".join(out)


def enable_windows_vt100() -> bool:
    """Enable ANSI escape processing on Windows consoles if needed."""
    if os.name != "nt":
        return True
    ok = False
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        # Enable on both STD_OUTPUT_HANDLE (-11) and STD_ERROR_HANDLE (-12)
        for std_id in (-11, -12):
            handle = kernel32.GetStdHandle(std_id)
            mode = ctypes.c_uint32()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)
                ok = True
    except Exception:
        pass
    return ok


def should_use_tui(*, force_tui: bool, no_tui: bool, quiet: bool) -> bool:
    if quiet or no_tui:
        return False
    if force_tui:
        return True
    try:
        return sys.stderr.isatty()
    except Exception:
        return False


def _pct_ceil(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(p * len(ordered)) - 1))
    return ordered[idx]


@dataclass
class LaneLiveState:
    lane_id: int
    traffic_class: str = ""
    status: str = "idle"  # "idle" | "prefill" | "decode" | "error"
    turn: int = 0
    sent_perf: float = 0.0
    first_tok_perf: float | None = None
    last_tok_perf: float | None = None
    tokens_out: float = 0.0
    max_tokens: int = 1
    target_prompt_tokens: int = 0
    completed_count: int = 0
    error_count: int = 0
    is_reasoning: bool = False


class LiveMonitor:
    """Thread-safe state collector + responsive live ANSI renderer."""

    def __init__(
        self,
        *,
        title: str,
        scenario_name: str,
        model: str,
        concurrency: int,
        mode: str,
        endpoint: str = "",
        enable_render: bool = True,
        refresh_hz: float = 5.0,
        stop_event: threading.Event | None = None,
        scenario_description: str = "",
        class_specs: list[dict[str, Any]] | None = None,
    ) -> None:
        self.title = title
        self.scenario_name = scenario_name
        self.scenario_description = str(scenario_description or "").strip()
        self.model = model
        self.concurrency = max(1, concurrency)
        self.mode = mode
        self.endpoint = format_endpoint_host(endpoint)
        self.enable_render = enable_render
        self.refresh_interval = 1.0 / max(1.0, refresh_hz)
        self.stop_event = stop_event
        self._stopping_early = False
        self.show_details = False
        self._class_specs: dict[str, dict[str, Any]] = {}
        if isinstance(class_specs, list):
            for cspec in class_specs:
                if isinstance(cspec, dict) and cspec.get("name"):
                    self._class_specs[str(cspec["name"])] = dict(cspec)
        self._stdin_fd: int | None = None
        self._old_termios: Any = None

        self._lock = threading.Lock()
        self.phase: str = "init"
        self.phase_elapsed: float = 0.0
        self.phase_total: float = 1.0
        self.engine_detected: str = "probing..."
        self.stage_label: str = f"C={concurrency}"

        self.lanes: dict[int, LaneLiveState] = {
            i: LaneLiveState(lane_id=i) for i in range(self.concurrency)
        }
        self.inflight: int = 0
        self.completed_total: int = 0
        self.errors_total: int = 0
        self.aborted_total: int = 0
        self.stalls_250_total: int = 0
        self.stalls_1000_total: int = 0

        # Rolling per-second decode & prefill token buckets (float for coalesced scaling)
        self._sec_tokens: dict[int, float] = {}
        self._sec_prefill: dict[int, float] = {}
        self._sec_flare_prefill: dict[int, float] = {}
        self._flare_pf_active: bool = False
        self._flare_pf_last_toks: int | None = None
        self._flare_pf_last_t: float = 0.0
        self._flare_pf_measure_start_toks: int | None = None
        self._flare_pf_measure_start_t: float = 0.0
        self._flare_pf_measure_end_toks: int | None = None
        self._flare_pf_measure_end_t: float = 0.0
        self._prompt_scale: float = 1.0
        self._prompt_scale_samples: int = 0
        self._uncached_frac: float = 1.0
        self._uncached_frac_samples: int = 0
        self._peak_decode_tok_s: float = 0.0
        self._peak_prefill_tok_s: float = 0.0
        self._recent_ttft_ms: collections.deque[float] = collections.deque(maxlen=120)
        self._recent_itl_ms: collections.deque[float] = collections.deque(maxlen=400)

        # Window steady-state counters (reset when entering measure)
        self._measure_start_perf: float | None = None
        self._measure_end_perf: float | None = None
        self._measure_tokens: float = 0.0
        self._measure_prefill_tokens: float = 0.0

        # Latest Flare/server telemetry sample
        self.telemetry_prev: dict[str, Any] | None = None
        self.telemetry_curr: dict[str, Any] | None = None
        self.telemetry_prev_t: float = 0.0
        self.telemetry_curr_t: float = 0.0
        self.checkpoints: list[dict[str, Any]] = []

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._in_alt_screen = False

    def set_engine(self, engine: str) -> None:
        with self._lock:
            self.engine_detected = engine

    def set_stage(self, stage_label: str, concurrency: int) -> None:
        with self._lock:
            self.stage_label = stage_label
            self.concurrency = max(1, concurrency)
            self.lanes = {i: LaneLiveState(lane_id=i) for i in range(self.concurrency)}
            self.inflight = 0
            self.completed_total = 0
            self.errors_total = 0
            self.aborted_total = 0
            self.stalls_250_total = 0
            self.stalls_1000_total = 0
            self._recent_ttft_ms.clear()
            self._recent_itl_ms.clear()
            self._measure_start_perf = None
            self._measure_end_perf = None
            self._measure_tokens = 0.0
            self._measure_prefill_tokens = 0.0
            self._peak_decode_tok_s = 0.0
            self._peak_prefill_tok_s = 0.0
            self._sec_tokens.clear()
            self._sec_prefill.clear()
            self._sec_flare_prefill.clear()
            self._flare_pf_measure_start_toks = None
            self._flare_pf_measure_end_toks = None
            self.checkpoints.clear()

    def set_lane_classes(self, class_names: list[str]) -> None:
        with self._lock:
            for i, cname in enumerate(class_names):
                lane = self.lanes.setdefault(i, LaneLiveState(lane_id=i))
                lane.traffic_class = cname

    def set_class_specs(self, class_specs: list[dict[str, Any]] | None) -> None:
        if not isinstance(class_specs, list):
            return
        with self._lock:
            self._class_specs = {
                str(cspec["name"]): dict(cspec)
                for cspec in class_specs
                if isinstance(cspec, dict) and cspec.get("name")
            }

    def toggle_details(self) -> bool:
        with self._lock:
            self.show_details = not self.show_details
            return self.show_details

    def set_phase(self, phase: str, elapsed: float, total: float) -> None:
        now = time.perf_counter()
        with self._lock:
            was_measure = self.phase.endswith("measure")
            is_measure = phase.endswith("measure")
            if is_measure and not was_measure:
                self._measure_start_perf = now
                self._measure_end_perf = None
                self._measure_tokens = 0.0
                self._measure_prefill_tokens = 0.0
                self._flare_pf_measure_start_toks = self._flare_pf_last_toks
                self._flare_pf_measure_start_t = self._flare_pf_last_t if self._flare_pf_last_toks is not None else now
                self._flare_pf_measure_end_toks = None
                self._flare_pf_measure_end_t = 0.0
                self._peak_decode_tok_s = 0.0
                self._peak_prefill_tok_s = 0.0
                self._recent_ttft_ms.clear()
                self._recent_itl_ms.clear()
                self.stalls_250_total = 0
                self.stalls_1000_total = 0
            elif was_measure and not is_measure and self._measure_end_perf is None:
                self._measure_end_perf = now
                if self._flare_pf_last_toks is not None:
                    self._flare_pf_measure_end_toks = self._flare_pf_last_toks
                    self._flare_pf_measure_end_t = self._flare_pf_last_t
            self.phase = phase
            self.phase_elapsed = max(0.0, elapsed)
            self.phase_total = max(0.001, total)

    def on_request_start(
        self,
        lane_id: int,
        traffic_class: str,
        max_tokens: int,
        turn: int,
        target_prompt_tokens: int = 0,
    ) -> None:
        now = time.perf_counter()
        slot = lane_id % max(1, self.concurrency)
        with self._lock:
            lane = self.lanes.setdefault(slot, LaneLiveState(lane_id=slot))
            lane.traffic_class = traffic_class
            lane.status = "prefill"
            lane.turn = turn
            lane.sent_perf = now
            lane.first_tok_perf = None
            lane.last_tok_perf = None
            lane.tokens_out = 0.0
            lane.max_tokens = max(1, max_tokens)
            lane.target_prompt_tokens = max(0, int(target_prompt_tokens))
            lane.is_reasoning = False
            self.inflight += 1

    def observe_prompt_tokens(
        self,
        actual_prompt_tokens: int | None,
        target_prompt_tokens: int,
        cached_tokens: int | None = None,
    ) -> None:
        if not actual_prompt_tokens or target_prompt_tokens <= 0:
            return
        ratio = max(0.3, min(3.0, actual_prompt_tokens / float(target_prompt_tokens)))
        with self._lock:
            if self._prompt_scale_samples == 0:
                self._prompt_scale = ratio
            else:
                alpha = 0.25 if self._prompt_scale_samples < 12 else 0.12
                self._prompt_scale = (1.0 - alpha) * self._prompt_scale + alpha * ratio
            self._prompt_scale_samples += 1
            if cached_tokens is not None and actual_prompt_tokens > 0:
                uncached_f = max(0.0, min(1.0, (actual_prompt_tokens - max(0, cached_tokens)) / float(actual_prompt_tokens)))
                if self._uncached_frac_samples == 0:
                    self._uncached_frac = uncached_f
                else:
                    a_u = 0.25 if self._uncached_frac_samples < 12 else 0.15
                    self._uncached_frac = (1.0 - a_u) * self._uncached_frac + a_u * uncached_f
                self._uncached_frac_samples += 1

    def on_token(self, lane_id: int, count: float, is_reasoning: bool) -> None:
        now = time.perf_counter()
        sec = int(now)
        slot = lane_id % max(1, self.concurrency)
        with self._lock:
            lane = self.lanes.setdefault(slot, LaneLiveState(lane_id=slot))
            lane.status = "decode"
            lane.is_reasoning = is_reasoning
            if lane.first_tok_perf is None:
                lane.first_tok_perf = now
                if lane.sent_perf > 0:
                    self._recent_ttft_ms.append((now - lane.sent_perf) * 1000.0)
                if lane.target_prompt_tokens > 0:
                    est_pf = lane.target_prompt_tokens * self._prompt_scale * self._uncached_frac
                    t0 = lane.sent_perf if lane.sent_perf > 0 else now
                    t0 = max(t0, now - 90.0)
                    _add_prorated_to_buckets(self._sec_prefill, t0, now, est_pf)
                    if self._measure_start_perf is not None and self.phase.endswith("measure"):
                        span = now - t0
                        if span > 0.001:
                            in_win_ov = max(0.0, now - max(t0, self._measure_start_perf))
                            self._measure_prefill_tokens += est_pf * (in_win_ov / span)
                        else:
                            self._measure_prefill_tokens += est_pf
            elif lane.last_tok_perf is not None:
                gap_ms = (now - lane.last_tok_perf) * 1000.0
                if gap_ms >= 1.0:
                    self._recent_itl_ms.append(gap_ms)
                if gap_ms >= 250.0:
                    self.stalls_250_total += 1
                if gap_ms >= 1000.0:
                    self.stalls_1000_total += 1
            lane.last_tok_perf = now
            lane.tokens_out += count

            self._sec_tokens[sec] = self._sec_tokens.get(sec, 0.0) + count
            if self._measure_start_perf is not None and self.phase.endswith("measure"):
                self._measure_tokens += count
            cutoff = sec - 90
            if len(self._sec_tokens) > 100:
                for old_k in [k for k in self._sec_tokens if k < cutoff]:
                    del self._sec_tokens[old_k]
            if len(self._sec_prefill) > 100:
                for old_k in [k for k in self._sec_prefill if k < cutoff]:
                    del self._sec_prefill[old_k]

    def on_request_end(self, lane_id: int, status: str) -> None:
        slot = lane_id % max(1, self.concurrency)
        with self._lock:
            lane = self.lanes.setdefault(slot, LaneLiveState(lane_id=slot))
            self.inflight = max(0, self.inflight - 1)
            if status == "ok":
                lane.status = "idle"
                lane.completed_count += 1
                self.completed_total += 1
            elif status == "client_aborted":
                lane.status = "idle"
                self.aborted_total += 1
            elif status == "cancelled_shutdown":
                lane.status = "idle"
            else:
                lane.status = "error"
                lane.error_count += 1
                self.errors_total += 1

    def on_telemetry(self, engine: str, snap: dict[str, Any]) -> None:
        now = time.perf_counter()
        with self._lock:
            self.engine_detected = engine
            if self.telemetry_curr is not None:
                self.telemetry_prev = self.telemetry_curr
                self.telemetry_prev_t = self.telemetry_curr_t
            self.telemetry_curr = snap
            self.telemetry_curr_t = now
            if engine == "flare" and snap.get("prefill_tokens") is not None:
                cur_pf = int(snap.get("prefill_tokens") or 0)
                self._flare_pf_active = True
                if self._flare_pf_last_toks is not None and now > self._flare_pf_last_t:
                    d_pf = max(0, cur_pf - self._flare_pf_last_toks)
                    _add_prorated_to_buckets(self._sec_flare_prefill, self._flare_pf_last_t, now, float(d_pf))
                    cutoff = int(now) - 90
                    if len(self._sec_flare_prefill) > 100:
                        for old_k in [k for k in self._sec_flare_prefill if k < cutoff]:
                            del self._sec_flare_prefill[old_k]
                self._flare_pf_last_toks = cur_pf
                self._flare_pf_last_t = now
                if self._measure_start_perf is not None and self.phase.endswith("measure"):
                    if self._flare_pf_measure_start_toks is None:
                        self._flare_pf_measure_start_toks = cur_pf
                        self._flare_pf_measure_start_t = now

    def record_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        with self._lock:
            self.checkpoints.append(dict(checkpoint))

    def _enable_key_capture(self) -> None:
        if not sys.stdin.isatty():
            return
        if os.name == "nt":
            return
        try:
            import termios
            import tty

            fd = sys.stdin.fileno()
            self._old_termios = termios.tcgetattr(fd)
            self._stdin_fd = fd
            tty.setcbreak(fd)
        except Exception:
            self._stdin_fd = None
            self._old_termios = None

    def _restore_key_capture(self) -> None:
        if self._stdin_fd is not None and self._old_termios is not None:
            try:
                import termios

                termios.tcsetattr(self._stdin_fd, termios.TCSADRAIN, self._old_termios)
            except Exception:
                pass
        self._stdin_fd = None
        self._old_termios = None

    def _poll_keys(self) -> bool:
        """Poll non-blocking single-key shortcuts (`D`/`?` details, `Esc` hide, `Q` stop).

        Returns True if UI state changed and an immediate redraw is warranted.
        """
        if not sys.stdin.isatty():
            return False
        changed = False
        if os.name == "nt":
            try:
                import msvcrt

                while msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch in ("\x00", "\xe0"):
                        if msvcrt.kbhit():
                            msvcrt.getwch()
                        continue
                    low = ch.lower()
                    if low == "d" or ch == "?":
                        with self._lock:
                            self.show_details = not self.show_details
                        changed = True
                    elif ch == "\x1b":
                        with self._lock:
                            if self.show_details:
                                self.show_details = False
                                changed = True
                    elif low == "q" and self.stop_event is not None and not self.stop_event.is_set():
                        with self._lock:
                            self._stopping_early = True
                        self.stop_event.set()
                        return True
            except Exception:
                return changed
        elif self._stdin_fd is not None:
            try:
                import select

                while True:
                    rlist, _, _ = select.select([self._stdin_fd], [], [], 0.0)
                    if not rlist:
                        break
                    raw = os.read(self._stdin_fd, 1)
                    if not raw:
                        break
                    if raw == b"\x1b":
                        # Distinguish bare Esc from multi-byte escape sequences (e.g. arrows)
                        more, _, _ = select.select([self._stdin_fd], [], [], 0.01)
                        if more:
                            os.read(self._stdin_fd, 8)
                            continue
                        with self._lock:
                            if self.show_details:
                                self.show_details = False
                                changed = True
                        continue
                    low = raw.lower()
                    if low == b"d" or raw == b"?":
                        with self._lock:
                            self.show_details = not self.show_details
                        changed = True
                    elif low == b"q" and self.stop_event is not None and not self.stop_event.is_set():
                        with self._lock:
                            self._stopping_early = True
                        self.stop_event.set()
                        return True
            except Exception:
                return changed
        return changed

    def _poll_quit_key(self) -> None:
        self._poll_keys()

    def start(self) -> None:
        if not self.enable_render:
            return
        enable_windows_vt100()
        self._stop.clear()
        self._enable_key_capture()
        try:
            sys.stderr.write(f"{_ESC}[?1049h{_ESC}[?25l{_ESC}[2J{_ESC}[H")
            sys.stderr.flush()
            self._in_alt_screen = True
        except Exception:
            self._in_alt_screen = False
            self._restore_key_capture()
            return
        self._thread = threading.Thread(target=self._render_loop, name="tui-render", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._restore_key_capture()
        if self._in_alt_screen:
            try:
                sys.stderr.write(f"{_ESC}[?25h{_ESC}[?1049l")
                sys.stderr.flush()
            except Exception:
                pass
            self._in_alt_screen = False

    def _render_loop(self) -> None:
        next_draw = 0.0
        while not self._stop.is_set():
            key_changed = self._poll_keys()
            now = time.perf_counter()
            if key_changed or now >= next_draw:
                try:
                    cols, rows = shutil.get_terminal_size((108, 32))
                    frame = self.render_frame(width=cols, height=rows)
                    sys.stderr.write(f"{_ESC}[H" + frame + f"{_ESC}[J")
                    sys.stderr.flush()
                except Exception:
                    pass
                next_draw = now + self.refresh_interval
            self._stop.wait(min(0.05, self.refresh_interval))

    def render_frame(self, *, width: int = 108, height: int = 34) -> str:
        """Render one responsive ANSI TUI frame with strict width & height clamping."""
        now = time.perf_counter()
        cur_sec = int(now)
        w = max(40, min(104, int(width)))
        max_lines = max(12, int(height) - 1)
        is_narrow = w < 74
        is_medium = 74 <= w < 102

        with self._lock:
            phase = self.phase
            p_el = self.phase_elapsed
            p_tot = self.phase_total
            engine = self.engine_detected
            inflight = self.inflight
            comp_tot = self.completed_total
            err_tot = self.errors_total
            aborted_tot = self.aborted_total
            st250 = self.stalls_250_total
            st1000 = self.stalls_1000_total
            stage_lbl = self.stage_label

            tok_3s = sum(self._sec_tokens.get(cur_sec - k, 0.0) for k in (1, 2, 3)) / 3.0
            if tok_3s == 0.0:
                tok_3s = float(self._sec_tokens.get(cur_sec, 0.0))
            if tok_3s > self._peak_decode_tok_s:
                self._peak_decode_tok_s = tok_3s
            peak_dec = self._peak_decode_tok_s

            pf_buckets = self._sec_flare_prefill if self._flare_pf_active else self._sec_prefill
            pf_3s = sum(pf_buckets.get(cur_sec - k, 0.0) for k in (1, 2, 3)) / 3.0
            if pf_3s == 0.0:
                pf_3s = float(pf_buckets.get(cur_sec, 0.0))
            if pf_3s > self._peak_prefill_tok_s:
                self._peak_prefill_tok_s = pf_3s
            peak_pf = self._peak_prefill_tok_s

            win_tok_s: float | None = None
            win_pf_s: float | None = None
            if self._measure_start_perf is not None:
                end_t = self._measure_end_perf if self._measure_end_perf is not None else now
                dt = max(0.2, end_t - self._measure_start_perf)
                win_tok_s = self._measure_tokens / dt
                if self._flare_pf_active and self._flare_pf_measure_start_toks is not None:
                    pf_end_toks = (
                        self._flare_pf_measure_end_toks
                        if self._flare_pf_measure_end_toks is not None
                        else self._flare_pf_last_toks
                    )
                    pf_end_t = (
                        self._flare_pf_measure_end_t
                        if self._flare_pf_measure_end_toks is not None
                        else self._flare_pf_last_t
                    )
                    if pf_end_toks is not None and pf_end_t > self._flare_pf_measure_start_t:
                        pf_dt = max(0.2, pf_end_t - self._flare_pf_measure_start_t)
                        win_pf_s = max(0, pf_end_toks - self._flare_pf_measure_start_toks) / pf_dt
                    else:
                        win_pf_s = 0.0
                else:
                    win_pf_s = self._measure_prefill_tokens / dt

            spark_len = 12 if is_narrow else max(10, min(30, w - 58))
            spark_vals = [self._sec_tokens.get(cur_sec - k, 0.0) for k in range(spark_len, 0, -1)]
            pf_spark_vals = [pf_buckets.get(cur_sec - k, 0.0) for k in range(spark_len, 0, -1)]
            ttfts = list(self._recent_ttft_ms)
            itls = list(self._recent_itl_ms)
            lanes_copy = [dataclasses.replace(self.lanes[i]) for i in sorted(self.lanes)[: self.concurrency]]
            tel_curr = dict(self.telemetry_curr) if self.telemetry_curr else None
            tel_prev = dict(self.telemetry_prev) if self.telemetry_prev else None
            tel_dt = max(0.1, self.telemetry_curr_t - self.telemetry_prev_t) if (tel_curr and tel_prev) else 1.0
            cps = list(self.checkpoints[-(2 if is_narrow else 4):])
            show_details = bool(self.show_details)
            class_specs_copy = dict(self._class_specs)

        lines: list[str] = []
        clr = f"{_ESC}[K"

        def push(text: str) -> None:
            lines.append(ansi_truncate(text, w) + clr)

        # 1. Header bar
        eng_color = _BRIGHT_CYAN if engine == "flare" else _GREEN
        phase_color = _YELLOW if "warmup" in phase else (_GREEN if "measure" in phase else _MAGENTA)
        stopping_early = self._stopping_early or (self.stop_event is not None and self.stop_event.is_set())
        d_hint = f"{_YELLOW}[D]{_RESET}{_DIM}{'Hide' if show_details else 'Info'}{_RESET}"
        if is_narrow:
            push(
                f"{_BOLD}{_WHITE}TOKBENCH{_RESET} {_DIM}│{_RESET} "
                f"{_CYAN}{self.scenario_name}{_RESET} ({stage_lbl}) {eng_color}{engine.upper()}{_RESET}"
            )
            if stopping_early:
                push(f" {_BOLD}{_YELLOW}STOPPING — collecting partial summary...{_RESET}")
            else:
                keys_s = f"{d_hint} {_DIM}[Q]Stop{_RESET}"
                keys_w = ansi_visible_len(keys_s)
                ep_raw = self.endpoint or self.model
                ep_avail = max(8, w - keys_w - 3)
                ep_clip = ep_raw if len(ep_raw) <= ep_avail else (ep_raw[: ep_avail - 1] + "…")
                push(f" {_DIM}{ep_clip}{_RESET}  {keys_s}")
        else:
            push(
                f"{_BOLD}{_WHITE} TOKBENCH {_RESET}"
                f"{_DIM}│{_RESET} {_BOLD}{self.title}{_RESET} "
                f"{_DIM}│{_RESET} {_CYAN}{self.scenario_name}{_RESET} ({stage_lbl}) "
                f"{_DIM}│{_RESET} {eng_color}{engine.upper()}{_RESET}"
            )
            ep_disp = self.endpoint
            if w < 96 and ep_disp:
                for pref in ("https://", "http://"):
                    if ep_disp.lower().startswith(pref):
                        ep_disp = ep_disp[len(pref):]
                        break
                ep_disp = ep_disp.rstrip("/")
                if ep_disp.endswith("/v1"):
                    ep_disp = ep_disp[:-3]
            ep_part = f"{_DIM}host:{_RESET} {ep_disp}" if ep_disp else ""
            mdl_part = f"{_DIM}model:{_RESET} {self.model}" if (self.model and self.model != self.title) else ""
            meta_bits = [b for b in (mdl_part, ep_part, f"{_DIM}mode:{_RESET} {self.mode}") if b]
            meta_lead = "  ".join(meta_bits)
            if stopping_early:
                push(f" {meta_lead}  {_BOLD}{_YELLOW}STOPPING EARLY — collecting summary...{_RESET}")
            else:
                d_wide = f"{_YELLOW}[D]{_RESET} {_DIM}{'Hide details' if show_details else 'Details'}{_RESET}"
                keys_tail = f"{d_wide} {_DIM}· [Q] Stop{_RESET}"
                full_meta = f" {meta_lead}  {keys_tail}"
                if ansi_visible_len(full_meta) <= w:
                    push(full_meta)
                else:
                    # Always preserve [D]/[Q] hotkey hint on narrow-medium widths by clipping metadata
                    avail_meta = max(10, w - ansi_visible_len(keys_tail) - 3)
                    push(f" {ansi_truncate(meta_lead, avail_meta)}  {keys_tail}")

        # 2. Progress bar
        pct = min(1.0, p_el / max(0.001, p_tot))
        if is_narrow:
            bar_w = max(8, w - 30)
            filled = int(round(pct * bar_w))
            pbar = f"{phase_color}{'█' * filled}{_GRAY}{'░' * (bar_w - filled)}{_RESET}"
            push(f" {phase_color}{_BOLD}{phase.upper()[:7]:<7}{_RESET} [{pbar}] {p_el:4.0f}/{p_tot:4.0f}s")
        else:
            bar_w = max(14, min(44, w - 42))
            filled = int(round(pct * bar_w))
            pbar = f"{phase_color}{'█' * filled}{_GRAY}{'░' * (bar_w - filled)}{_RESET}"
            push(
                f" {phase_color}{_BOLD}{phase.upper():<11}{_RESET} [{pbar}] "
                f"{p_el:5.1f}s/{p_tot:5.1f}s ({pct * 100:5.1f}%)"
            )
        push(f"{_GRAY}{'─' * w}{_RESET}")

        # 3. Headline KPIs + sparkline
        ttft_p50_v = statistics.median(ttfts) if ttfts else None
        ttft_p99_v = _pct_ceil(ttfts, 0.99)
        itl_p50_v = statistics.median(itls) if itls else None
        itl_p99_v = _pct_ceil(itls, 0.99)
        ttft_p50 = f"{ttft_p50_v:.0f}ms" if ttft_p50_v is not None else "-"
        ttft_p99 = f"{ttft_p99_v:.0f}ms" if ttft_p99_v is not None else "-"
        itl_p50 = f"{itl_p50_v:.1f}ms" if itl_p50_v is not None else "-"
        itl_p99 = f"{itl_p99_v:.1f}ms" if itl_p99_v is not None else "-"
        win_str = f"{win_tok_s:,.1f}" if win_tok_s is not None else "-"
        pf_avg_str = f"{win_pf_s:,.0f}" if win_pf_s is not None else "-"
        spark = _make_sparkline(spark_vals)
        pf_spark = _make_sparkline(pf_spark_vals)
        stall_col = _RED if st250 > 0 else _GREEN
        err_col = _RED if err_tot > 0 else _GREEN
        abort_narrow = f" Aborts:{_YELLOW}{aborted_tot}{_RESET}" if aborted_tot > 0 else ""
        abort_wide = f"  Aborts:{_YELLOW}{aborted_tot}{_RESET}" if aborted_tot > 0 else ""

        if is_narrow:
            push(
                f" {_BOLD}Dec/s{_RESET} live:{_GREEN}{_BOLD}{tok_3s:>6.1f}{_RESET} "
                f"avg:{_BRIGHT_CYAN}{win_str:>6}{_RESET} max:{_YELLOW}{peak_dec:>6.0f}{_RESET}"
            )
            push(
                f" {_BOLD}Fill/s{_RESET} live:{_CYAN}{_BOLD}{pf_3s:>6.0f}{_RESET} "
                f"avg:{_CYAN}{pf_avg_str:>6}{_RESET} max:{_YELLOW}{peak_pf:>6.0f}{_RESET}"
            )
            push(
                f" {_BOLD}TTFT{_RESET}  p50:{_WHITE}{ttft_p50:<7}{_RESET} p99:{_YELLOW}{ttft_p99:<7}{_RESET} "
                f"{_BOLD}Gap{_RESET} p50:{_WHITE}{itl_p50}{_RESET}"
            )
            push(
                f" {_BOLD}Reqs{_RESET}  live:{_BRIGHT_CYAN}{inflight}/{self.concurrency}{_RESET} "
                f"ok:{_GREEN}{comp_tot}{_RESET} err:{err_col}{err_tot}{_RESET} "
                f"stall:{stall_col}{st250}{_RESET}{abort_narrow}"
            )
        elif is_medium:
            push(
                f" {_BOLD}Decode/s {_RESET} live:{_GREEN}{_BOLD}{tok_3s:>7,.1f}{_RESET} "
                f"avg:{_BRIGHT_CYAN}{win_str:>7}{_RESET} {_CYAN}{spark}{_RESET} "
                f"max:{_YELLOW}{peak_dec:>7,.1f}{_RESET}"
            )
            push(
                f" {_BOLD}Prefill/s{_RESET} live:{_CYAN}{_BOLD}{pf_3s:>7,.0f}{_RESET} "
                f"avg:{_CYAN}{pf_avg_str:>7}{_RESET} {_BLUE}{pf_spark}{_RESET} "
                f"max:{_YELLOW}{peak_pf:>7,.0f}{_RESET}"
            )
            push(
                f" {_BOLD}Latency  {_RESET} TTFT p50:{_WHITE}{ttft_p50:>7}{_RESET} p99:{_YELLOW}{ttft_p99:>7}{_RESET}  "
                f"Gap p50:{_WHITE}{itl_p50:>7}{_RESET} p99:{_YELLOW}{itl_p99:>7}{_RESET}"
            )
            req_med_full = (
                f" {_BOLD}Requests {_RESET} In-flight:{_BRIGHT_CYAN}{inflight:>2}/{self.concurrency:<2}{_RESET} "
                f"OK:{_GREEN}{comp_tot:<4}{_RESET} Err:{err_col}{err_tot:<3}{_RESET} "
                f"Stall>250ms:{stall_col}{st250}{_RESET} (>1s:{stall_col}{st1000}{_RESET}){abort_narrow}"
            )
            if ansi_visible_len(req_med_full) <= w:
                push(req_med_full)
            else:
                push(
                    f" {_BOLD}Requests {_RESET} Live:{_BRIGHT_CYAN}{inflight}/{self.concurrency}{_RESET} "
                    f"OK:{_GREEN}{comp_tot}{_RESET} Err:{err_col}{err_tot}{_RESET} "
                    f"Stall:{stall_col}{st250}{_RESET}(>1s:{stall_col}{st1000}{_RESET}){abort_narrow}"
                )
        else:
            push(
                f" {_BOLD}Decode/s {_RESET}  live:{_GREEN}{_BOLD}{tok_3s:>8,.1f}{_RESET}  "
                f"avg:{_BRIGHT_CYAN}{_BOLD}{win_str:>8}{_RESET}  "
                f"{_CYAN}{spark}{_RESET}  max:{_YELLOW}{_BOLD}{peak_dec:>8,.1f}{_RESET}"
            )
            push(
                f" {_BOLD}Prefill/s{_RESET}  live:{_CYAN}{_BOLD}{pf_3s:>8,.0f}{_RESET}  "
                f"avg:{_CYAN}{pf_avg_str:>8}{_RESET}  "
                f"{_BLUE}{pf_spark}{_RESET}  max:{_YELLOW}{_BOLD}{peak_pf:>8,.0f}{_RESET}"
            )
            push(
                f" {_BOLD}Latency  {_RESET}  TTFT p50:{_WHITE}{ttft_p50:>7}{_RESET} p99:{_YELLOW}{ttft_p99:>7}{_RESET}  "
                f"Gap p50:{_WHITE}{itl_p50:>7}{_RESET} p99:{_YELLOW}{itl_p99:>7}{_RESET}  "
                f"Stalls>250ms:{stall_col}{st250:<3}{_RESET} (>1s:{stall_col}{st1000}{_RESET})"
            )
            push(
                f" {_BOLD}Requests {_RESET}  In-flight:{_BRIGHT_CYAN}{inflight:>2}/{self.concurrency:<2}{_RESET}  "
                f"Completed:{_GREEN}{comp_tot:<4}{_RESET}  Errors:{err_col}{err_tot:<3}{_RESET}{abort_wide}"
            )

        # 4. Optional Server Telemetry strip (Flare Helios, vLLM, SGLang, llama.cpp, Prometheus)
        if engine == "flare" and tel_curr:
            act = tel_curr.get("active", 0)
            pend = tel_curr.get("pending", 0)
            kv_st = flare_kv_stats(tel_curr)
            alloc_kv_pct = kv_st["allocated_pct"] or 0.0
            cache_kv_pct = kv_st["cached_tail_pct"] or 0.0
            kv_col = _RED if (alloc_kv_pct >= 96 and pend > 0) else (_YELLOW if alloc_kv_pct >= 90 else _GREEN)

            gpu_str = "-"
            ple_str = "-"
            if tel_prev:
                d_gpu = max(0, tel_curr.get("replay_gpu_ns", 0) - tel_prev.get("replay_gpu_ns", 0))
                d_ple = max(0, tel_curr.get("replay_readiness_wait_ns", 0) - tel_prev.get("replay_readiness_wait_ns", 0))
                gpu_busy = min(100.0, d_gpu / (tel_dt * 1e9) * 100.0)
                ple_pct = (d_ple / d_gpu * 100.0) if d_gpu > 0 else 0.0
                gpu_str = f"{gpu_busy:3.0f}%"
                ple_str = f"{ple_pct:4.1f}%"

            pend_col = _RED if pend > 0 else _GREEN
            if is_narrow:
                push(
                    f" {_BOLD}{_BRIGHT_CYAN}Helios{_RESET} act:{_WHITE}{act}{_RESET} pnd:{pend_col}{pend}{_RESET} "
                    f"KV:{kv_col}{alloc_kv_pct:.0f}%{_RESET} GPU:{_WHITE}{gpu_str}{_RESET} PLE:{_YELLOW}{ple_str}{_RESET}"
                )
            elif w < 88:
                push(
                    f" {_BOLD}{_BRIGHT_CYAN}Helios   {_RESET} Act:{_WHITE}{act:>2}{_RESET} "
                    f"Pend:{pend_col}{pend:>2}{_RESET} "
                    f"KV:{kv_col}{alloc_kv_pct:4.1f}%{_RESET}{_DIM}({cache_kv_pct:2.0f}%){_RESET} "
                    f"GPU:{_WHITE}{gpu_str:>4}{_RESET} PLE:{_YELLOW}{ple_str:>5}{_RESET}"
                )
            else:
                push(
                    f" {_BOLD}{_BRIGHT_CYAN}Helios   {_RESET}  Active:{_WHITE}{act:>2}{_RESET}  "
                    f"Pending:{pend_col}{pend:>2}{_RESET}  "
                    f"KV alloc:{kv_col}{alloc_kv_pct:5.1f}%{_RESET} {_DIM}(cache:{cache_kv_pct:2.0f}%){_RESET}  "
                    f"GPU:{_WHITE}{gpu_str:>4}{_RESET}  PLE:{_YELLOW}{ple_str:>5}{_RESET}"
                )
        elif engine in ("vllm", "sglang", "llamacpp", "prometheus") and tel_curr and any(
            k in tel_curr
            for k in ("running", "waiting", "kv_cache_usage_ratio", "cache_hit_pct", "prefix_cache_hits")
        ):
            eng_label = {
                "vllm": "vLLM",
                "sglang": "SGLang",
                "llamacpp": "llama.cpp",
                "prometheus": "Server",
            }[engine]
            run_v = tel_curr.get("running")
            run_int = int(round(run_v)) if run_v is not None else None
            wait_v = tel_curr.get("waiting")
            wait_int = int(round(wait_v)) if wait_v is not None else None
            wait_col = _RED if (wait_int is not None and wait_int > 0) else _GREEN

            kv_ratio = tel_curr.get("kv_cache_usage_ratio")
            kv_pct = max(0.0, min(100.0, float(kv_ratio) * 100.0)) if kv_ratio is not None else None
            kv_col = (
                _RED if (kv_pct is not None and kv_pct >= 92.0)
                else (_YELLOW if (kv_pct is not None and kv_pct >= 80.0) else _GREEN)
            )

            cache_pct: float | None = None
            if tel_curr.get("cache_hit_pct") is not None:
                cache_pct = max(0.0, min(100.0, float(tel_curr["cache_hit_pct"])))
            elif "prefix_cache_hits" in tel_curr and "prefix_cache_queries" in tel_curr:
                c_hits = float(tel_curr["prefix_cache_hits"])
                c_queries = float(tel_curr["prefix_cache_queries"])
                if tel_prev and "prefix_cache_hits" in tel_prev and "prefix_cache_queries" in tel_prev:
                    d_hits = c_hits - float(tel_prev["prefix_cache_hits"])
                    d_queries = c_queries - float(tel_prev["prefix_cache_queries"])
                    if d_queries > 0 and d_hits >= 0:
                        cache_pct = max(0.0, min(100.0, (d_hits / d_queries) * 100.0))
                if cache_pct is None and c_queries > 0 and c_hits >= 0:
                    cache_pct = max(0.0, min(100.0, (c_hits / c_queries) * 100.0))

            parts: list[str] = []
            if is_narrow:
                if run_int is not None:
                    parts.append(f"Run:{_WHITE}{run_int}{_RESET}")
                if wait_int is not None:
                    parts.append(f"Wait:{wait_col}{wait_int}{_RESET}")
                if kv_pct is not None:
                    parts.append(f"KV:{kv_col}{kv_pct:.0f}%{_RESET}")
                if cache_pct is not None:
                    parts.append(f"Cache:{_BRIGHT_CYAN}{cache_pct:.0f}%{_RESET}")
                if parts:
                    push(f" {_BOLD}{_GREEN}{eng_label}{_RESET} " + " ".join(parts))
            else:
                if run_int is not None:
                    parts.append(f"Active:{_WHITE}{run_int:>2}{_RESET}")
                if wait_int is not None:
                    parts.append(f"Queue:{wait_col}{wait_int:>2}{_RESET}")
                if kv_pct is not None:
                    parts.append(f"KV:{kv_col}{kv_pct:4.1f}%{_RESET}")
                if cache_pct is not None:
                    parts.append(f"Cache:{_BRIGHT_CYAN}{cache_pct:4.1f}%{_RESET}")
                if parts:
                    lead = " " if is_medium else "  "
                    push(f" {_BOLD}{_GREEN}{eng_label:<9}{_RESET}{lead}" + "  ".join(parts))

        push(f"{_GRAY}{'─' * w}{_RESET}")

        # 4b. Rolling Checkpoints Strip
        if cps:
            if is_narrow:
                push(f" {_BOLD}Checkpoints{_RESET} {_DIM}Int / Cum tok/s | TTFT50 | Stall{_RESET}")
                for cp in cps:
                    t50 = f"{cp['interval_ttft_p50_ms']:.0f}ms" if cp.get("interval_ttft_p50_ms") is not None else "-"
                    sc = _RED if cp.get("interval_stalls_gt_250ms", 0) > 0 else _GREEN
                    push(
                        f" {_CYAN}{cp['label']:<7}{_RESET} "
                        f"{_GREEN}{cp['interval_output_tok_s']:>6.1f}{_RESET}/{_BRIGHT_CYAN}{cp['cumulative_output_tok_s']:<6.1f}{_RESET} "
                        f"{t50:>6} {sc}st:{cp.get('interval_stalls_gt_250ms', 0)}{_RESET}"
                    )
            else:
                push(
                    f" {_BOLD}{'Checkpoints':<11}{_RESET} "
                    f"{_DIM}{'Int/s':>7} {'Cum/s':>7} "
                    f"{'TTFT50':>8} {'TTFT99':>8} {'Gap50':>7} {'Stall':>6} {'KV%':>5}{_RESET}"
                )
                for cp in cps:
                    t50 = f"{cp['interval_ttft_p50_ms']:.0f}ms" if cp.get("interval_ttft_p50_ms") is not None else "-"
                    t99 = f"{cp['interval_ttft_p99_ms']:.0f}ms" if cp.get("interval_ttft_p99_ms") is not None else "-"
                    i50 = f"{cp['interval_itl_p50_ms']:.1f}ms" if cp.get("interval_itl_p50_ms") is not None else "-"
                    kv = f"{cp['kv_pct']:.0f}%" if cp.get("kv_pct") is not None else "-"
                    sc = _RED if cp.get("interval_stalls_gt_250ms", 0) > 0 else _GREEN
                    push(
                        f" {_CYAN}{cp['label']:<11}{_RESET} "
                        f"{_GREEN}{cp['interval_output_tok_s']:>7.1f}{_RESET} "
                        f"{_BRIGHT_CYAN}{cp['cumulative_output_tok_s']:>7.1f}{_RESET} "
                        f"{t50:>8} {t99:>8} {i50:>7} "
                        f"{sc}{cp.get('interval_stalls_gt_250ms', 0):>6}{_RESET} {kv:>5}"
                    )
            push(f"{_GRAY}{'─' * w}{_RESET}")

        # 5. Responsive Parallel Lanes Live Grid + Live Per-Type & Per-State Counts
        type_active: dict[str, int] = {}
        type_total: dict[str, int] = {}
        n_pref = n_dec = n_stal = n_idle = n_err = 0
        for ln in lanes_copy:
            tc = ln.traffic_class or "other"
            type_total[tc] = type_total.get(tc, 0) + 1
            if ln.status in ("prefill", "decode"):
                type_active[tc] = type_active.get(tc, 0) + 1
            if ln.status == "prefill":
                n_pref += 1
            elif ln.status == "decode":
                st_ms = (now - ln.last_tok_perf) * 1000.0 if ln.last_tok_perf else 0.0
                if st_ms >= 250.0:
                    n_stal += 1
                else:
                    n_dec += 1
            elif ln.status == "error":
                n_err += 1
            else:
                n_idle += 1

        cw = len(str(max(1, self.concurrency)))
        active_class_order: list[str] = []
        type_pills: list[str] = []
        for tc_key in (
            "interactive", "chat_multiturn", "agentic_multiturn", "heavy_prefill", "long_decode",
            "structured_json", "tool_calling", "vision", "doc_small", "doc_medium", "doc_large", "replay",
        ):
            tot_tc = type_total.get(tc_key, 0)
            if tot_tc > 0:
                active_class_order.append(tc_key)
                tag, col = _CLASS_TAG[tc_key]
                act_tc = type_active.get(tc_key, 0)
                dw = len(str(tot_tc))
                type_pills.append(f"{col}{tag}{_RESET}:{_WHITE}{act_tc:>{dw}}/{tot_tc}{_RESET}")
        for tc_key, tot_tc in sorted(type_total.items()):
            if tc_key not in _CLASS_TAG and tot_tc > 0 and tc_key != "other":
                active_class_order.append(tc_key)
                act_tc = type_active.get(tc_key, 0)
                dw = len(str(tot_tc))
                type_pills.append(f"{_GRAY}{tc_key[:4]}{_RESET}:{act_tc:>{dw}}/{tot_tc}")

        state_summary = (
            f"{_YELLOW}fill:{n_pref:>{cw}}{_RESET} {_GREEN}stream:{n_dec:>{cw}}{_RESET} "
            f"{(_RED if n_stal else _DIM)}stall:{n_stal:>{cw}}{_RESET} {_GRAY}idle:{n_idle:>{cw}}{_RESET}"
            + (f" {_RED}err:{n_err:>{cw}}{_RESET}" if n_err else "")
        )

        # Pre-build optional [D] Details pop-down panel so we reserve exact rows for it
        details_block: list[str] = []
        if show_details:
            details_block.append(f"{_GRAY}{'─' * w}{_RESET}")
            details_block.append(
                f" {_BOLD}{_BRIGHT_CYAN}Live Details{_RESET} {_DIM}(press D or Esc to hide){_RESET}"
            )
            for pl in textwrap.wrap(f"Phase: {_describe_phase(phase)}", width=max(30, w - 2))[:2]:
                details_block.append(f" {_WHITE}{pl}{_RESET}")
            if self.scenario_description:
                for dl in textwrap.wrap(f"Test:  {self.scenario_description}", width=max(30, w - 2))[:2]:
                    details_block.append(f" {_DIM}{dl}{_RESET}")
            max_cls_show = 4 if is_narrow else 6
            for tc_key in active_class_order[:max_cls_show]:
                tag, col = _CLASS_TAG.get(tc_key, (tc_key[:4], _WHITE))
                tot_tc = type_total.get(tc_key, 0)
                desc = _CLASS_SHORT_LEGEND.get(tc_key, tc_key[:8]) if is_narrow else _CLASS_DETAIL_DESC.get(tc_key, tc_key)
                cspec = class_specs_copy.get(tc_key)
                range_s = ""
                if isinstance(cspec, dict):
                    pt = cspec.get("prompt_tokens")
                    ot = cspec.get("output_tokens")
                    if isinstance(pt, (list, tuple)) and len(pt) == 2 and isinstance(ot, (list, tuple)) and len(ot) == 2:
                        p_lo, p_hi = int(pt[0]), int(pt[1])
                        o_lo, o_hi = int(ot[0]), int(ot[1])
                        p_rng = _fmt_tok_k(p_lo) if p_lo == p_hi else f"{_fmt_tok_k(p_lo)}-{_fmt_tok_k(p_hi)}"
                        o_rng = _fmt_tok_k(o_lo) if o_lo == o_hi else f"{_fmt_tok_k(o_lo)}-{_fmt_tok_k(o_hi)}"
                        range_s = f" · {p_rng}→{o_rng}" if is_narrow else f" · {p_rng} in → {o_rng} out"
                details_block.append(
                    f"  {col}{_BOLD}{tag:<4}{_RESET} {_DIM}({tot_tc}):{_RESET} {desc}{_CYAN}{range_s}{_RESET}"
                )
            lane_help = (
                "64/297 = streamed / max_tokens · █=ans █=think · FILL=TTFT · STAL=>250ms"
                if not is_narrow
                else "64/297=out/cap · █=ans █=thk · FILL=TTFT"
            )
            details_block.append(f" {_DIM}Lanes: {lane_help}{_RESET}")

        compact_cells = w < 86
        cell_stride = 20 if compact_cells else 27
        n_cols = max(1, min(4, (w - 1) // cell_stride))
        footer_reserve = len(details_block) if show_details else 1
        lanes_single_line = f" {_BOLD}Lanes{_RESET}  {'  '.join(type_pills)}  {_DIM}│{_RESET}  {state_summary}"
        split_lanes_hdr = is_narrow or ansi_visible_len(lanes_single_line) > w
        lane_hdr_lines: list[str] = []
        if split_lanes_hdr:
            cur_p = f" {_BOLD}Lanes{_RESET}"
            cur_w = ansi_visible_len(cur_p)
            has_p = False
            for pill in type_pills:
                pw = ansi_visible_len(pill)
                if not has_p:
                    cur_p = f"{cur_p} {pill}"
                    cur_w += 1 + pw
                    has_p = True
                elif cur_w + 1 + pw <= w:
                    cur_p = f"{cur_p} {pill}"
                    cur_w += 1 + pw
                else:
                    lane_hdr_lines.append(cur_p)
                    cur_p = f"  {pill}"
                    cur_w = 2 + pw
            lane_hdr_lines.append(cur_p)
            lane_hdr_lines.append(f"  {state_summary}")
        else:
            lane_hdr_lines.append(lanes_single_line)
        header_lanes_rows = len(lane_hdr_lines)
        avail_rows = max(1, max_lines - len(lines) - header_lanes_rows - footer_reserve - 1)
        max_visible_lanes = n_cols * avail_rows
        shown_lanes = lanes_copy[:max_visible_lanes]
        n_rows = (len(shown_lanes) + n_cols - 1) // n_cols if shown_lanes else 0

        for lh in lane_hdr_lines:
            push(lh)

        sep = " " if compact_cells else "  "
        for r in range(n_rows):
            row_cells: list[str] = []
            for c in range(n_cols):
                idx = r + c * n_rows
                if idx >= len(shown_lanes):
                    continue
                row_cells.append(_format_lane_cell(shown_lanes[idx], now, compact=compact_cells))
            push(" " + sep.join(row_cells))

        if len(lanes_copy) > max_visible_lanes and len(lines) + footer_reserve < max_lines:
            push(f" {_DIM}... +{len(lanes_copy) - max_visible_lanes} more lanes{_RESET}")

        if show_details:
            for dln in details_block:
                if len(lines) >= max_lines:
                    break
                push(dln)
        elif len(lines) < max_lines:
            # Build dynamic legend matching the ACTUAL active classes in this run
            leg_keys = active_class_order or ["interactive", "agentic_multiturn", "heavy_prefill", "long_decode"]
            leg_items: list[str] = []
            for tc_key in leg_keys[:4]:
                tag, col = _CLASS_TAG.get(tc_key, (tc_key[:4], _GRAY))
                short_d = _CLASS_SHORT_LEGEND.get(tc_key, tc_key[:6])
                leg_items.append(f"{col}{tag}{_GRAY}={short_d}")
            cls_leg = " · ".join(leg_items)
            if is_narrow:
                tail = f" {_GREEN}█{_GRAY}=ans {_MAGENTA}█{_GRAY}=thk {_YELLOW}[D]{_GRAY}Info{_RESET}"
            elif w < 100:
                tail = f" · {_GREEN}█{_GRAY}=ans {_MAGENTA}█{_GRAY}=think · {_YELLOW}[D]{_GRAY} Details{_RESET}"
            else:
                tail = f" · {_GREEN}█{_GRAY}=ans {_MAGENTA}█{_GRAY}=think · {_YELLOW}FILL{_GRAY}=prefill {_RED}STAL{_GRAY}=>250ms · {_YELLOW}[D]{_GRAY}Info{_RESET}"
            # Trim class tags gracefully so the [D] hotkey tail is never truncated off narrow widths
            kept_leg: list[str] = []
            tail_w = ansi_visible_len(tail)
            for item in leg_items:
                cand = " · ".join(kept_leg + [item])
                if ansi_visible_len(f" {_DIM}{cand}") + tail_w <= w:
                    kept_leg.append(item)
                else:
                    break
            if kept_leg:
                sep_t = " │" if is_narrow else ""
                push(f" {_DIM}{' · '.join(kept_leg)}{sep_t}{tail}")
            else:
                push(f" {_DIM}{tail.lstrip(' ·')}")

        return "\n".join(lines[:max_lines])


def _add_prorated_to_buckets(buckets: dict[int, float], t0: float, t1: float, tokens: float) -> None:
    """Spread `tokens` uniformly across every 1-second bucket overlapping [t0, t1]."""
    if tokens <= 0.0:
        return
    span = t1 - t0
    if span <= 1.0:
        sec = int(t1)
        buckets[sec] = buckets.get(sec, 0.0) + tokens
        return
    rate = tokens / span
    b0 = int(math.floor(t0))
    b1 = int(math.floor(t1))
    for b in range(b0, b1 + 1):
        ov = min(float(b + 1), t1) - max(float(b), t0)
        if ov > 0.0:
            buckets[b] = buckets.get(b, 0.0) + rate * ov


def _make_sparkline(values: list[float]) -> str:
    if not values:
        return ""
    peak = max(values)
    if peak <= 0:
        return "▁" * len(values)
    chars = []
    scale = len(_SPARK_CHARS) - 1
    for v in values:
        idx = int(round((v / peak) * scale))
        chars.append(_SPARK_CHARS[max(0, min(scale, idx))])
    return "".join(chars)


def _format_lane_cell(lane: LaneLiveState, now: float, *, compact: bool = False) -> str:
    tag, tag_col = _CLASS_TAG.get(lane.traffic_class, ("Lane", _GRAY))
    prefix = f"{_DIM}L{lane.lane_id:02d}{_RESET} {tag_col}{tag:<4}{_RESET}"
    tok_int = int(round(lane.tokens_out))

    if compact:
        # 18 visible chars total: "L00 INT [██░░] 120"
        if lane.status == "prefill":
            wait_s = min(99.9, max(0.0, now - lane.sent_perf))
            col = _RED if wait_s >= 3.0 else _YELLOW
            return f"{prefix} {col}{'FIL ' + f'{wait_s:4.1f}s':<10}{_RESET}"
        if lane.status == "decode":
            stalled_ms = (now - lane.last_tok_perf) * 1000.0 if lane.last_tok_perf else 0.0
            if stalled_ms >= 250.0:
                st_s = min(99.9, stalled_ms / 1000.0)
                return f"{prefix} {_RED}{'STL ' + f'{st_s:4.1f}s':<10}{_RESET}"
            frac = min(1.0, lane.tokens_out / max(1, lane.max_tokens))
            f = int(round(frac * 4))
            bar_col = _MAGENTA if lane.is_reasoning else _GREEN
            bar = f"{bar_col}{'█' * f}{_GRAY}{'░' * (4 - f)}{_RESET}"
            return f"{prefix} [{bar}]{tok_int:>4}"
        if lane.status == "error":
            return f"{prefix} {_RED}{f'ERR x{lane.error_count}':<10}{_RESET}"
        return f"{prefix} {_GRAY}{f'idle({lane.completed_count:>2})':<10}{_RESET}"

    # Full 24 visible chars total: "L00 INT [████░░] 140/280"
    if lane.status == "prefill":
        wait_s = min(99.9, max(0.0, now - lane.sent_perf))
        col = _RED if wait_s >= 3.0 else _YELLOW
        return f"{prefix} {col}{'FILL ' + f'{wait_s:4.1f}s':<16}{_RESET}"

    if lane.status == "decode":
        stalled_ms = (now - lane.last_tok_perf) * 1000.0 if lane.last_tok_perf else 0.0
        if stalled_ms >= 250.0:
            st_s = min(99.9, stalled_ms / 1000.0)
            return f"{prefix} {_RED}{'STAL ' + f'{st_s:4.1f}s':<16}{_RESET}"
        frac = min(1.0, lane.tokens_out / max(1, lane.max_tokens))
        bw = 6
        f = int(round(frac * bw))
        bar_col = _MAGENTA if lane.is_reasoning else _GREEN
        bar = f"{bar_col}{'█' * f}{_GRAY}{'░' * (bw - f)}{_RESET}"
        if tok_int >= 1000 or lane.max_tokens >= 1000:
            counts = f"{tok_int / 1000.0:.1f}k/{lane.max_tokens / 1000.0:.1f}k"[:7]
        else:
            counts = f"{tok_int:>3}/{lane.max_tokens:<3}"[:7]
        return f"{prefix} [{bar}] {counts:<7}"

    if lane.status == "error":
        return f"{prefix} {_RED}{f'ERR! (x{lane.error_count})':<16}{_RESET}"

    return f"{prefix} {_GRAY}{f'idle ({lane.completed_count:>2} ok)':<16}{_RESET}"
