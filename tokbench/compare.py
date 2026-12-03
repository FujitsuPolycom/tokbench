"""Comparability audit, colored responsive terminal summaries, and cross-engine comparison."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
import textwrap
from pathlib import Path
from typing import Any

from . import SUPPORTED_SCHEMAS
from .flare_diag import build_flare_suite_synthesis, explain_flare_comparison
from .scenarios import format_context_label
from .tui import ansi_truncate, ansi_visible_len, enable_windows_vt100, format_endpoint_host

# ANSI color palette
_RESET = "\x1b[0m"
_BOLD = "\x1b[1m"
_DIM = "\x1b[2m"
_CYAN = "\x1b[36m"
_BRIGHT_CYAN = "\x1b[96m"
_GREEN = "\x1b[92m"
_YELLOW = "\x1b[93m"
_RED = "\x1b[91m"
_MAGENTA = "\x1b[95m"
_BLUE = "\x1b[94m"
_GRAY = "\x1b[90m"
_WHITE = "\x1b[97m"

_CLASS_COLOR = {
    "interactive": _BRIGHT_CYAN,
    "chat_multiturn": _BRIGHT_CYAN,
    "agentic_multiturn": _MAGENTA,
    "heavy_prefill": _YELLOW,
    "long_decode": _BLUE,
    "structured_json": _GREEN,
    "tool_calling": _GREEN,
    "vision": _CYAN,
    "doc_small": _BRIGHT_CYAN,
    "doc_medium": _YELLOW,
    "doc_large": _MAGENTA,
}

_NON_FLARE_INTERNALS_TITLES = {
    "vllm": "vLLM Internals (Window)",
    "sglang": "SGLang Internals (Window)",
    "llamacpp": "llama.cpp Internals (Window)",
    "prometheus": "Server Internals (Window)",
}

_SLO_CLASS_LABELS = {
    "interactive": "Chat",
    "chat_multiturn": "Bot",
    "agentic_multiturn": "Code",
    "long_decode": "Long",
    "heavy_prefill": "Docs",
    "structured_json": "JSON",
    "tool_calling": "Tool",
    "vision": "Vis",
    "doc_small": "DocS",
    "doc_medium": "DocM",
    "doc_large": "DocL",
}

_SLO_DEFAULT_TTFT_MS_BY_CLASS: dict[str, float] = {
    "interactive": 2000.0,
    "chat_multiturn": 2000.0,
    "agentic_multiturn": 3000.0,
    "long_decode": 3000.0,
    "heavy_prefill": 10000.0,
    "structured_json": 3000.0,
    "tool_calling": 3000.0,
    "vision": 6000.0,
    "doc_small": 3000.0,
    "doc_medium": 8000.0,
    "doc_large": 20000.0,
}
_SLO_DEFAULT_TTFT_MS = 2500.0
_SLO_DEFAULT_MIN_USER_TOK_S = 15.0


def should_use_color(*, force_no_color: bool = False) -> bool:
    if force_no_color or os.environ.get("NO_COLOR") is not None:
        return False
    try:
        if sys.stdout.isatty():
            enable_windows_vt100()
            return True
    except Exception:
        pass
    return False


class _Style:
    """Thin color wrapper that becomes a zero-overhead no-op when color=False."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def wrap(self, text: str, *codes: str) -> str:
        if not self.enabled or not codes:
            return text
        return "".join(codes) + text + _RESET

    def bold(self, text: str) -> str:
        return self.wrap(text, _BOLD, _WHITE)

    def dim(self, text: str) -> str:
        return self.wrap(text, _DIM)

    def rule(self, width: int, ch: str = "─") -> str:
        return self.wrap(ch * width, _GRAY)

    def section(self, title: str) -> str:
        return self.wrap(f"▸ {title}", _BOLD, _BRIGHT_CYAN)

    def badge(self, level: str) -> str:
        up = level.upper()
        if up in ("PASS", "INFO", "HEALTHY", "SMOOTH"):
            return self.wrap(f"[{up:<6}]", _BOLD, _GREEN)
        if up in ("WARN", "MEDIUM"):
            return self.wrap(f"[{up:<6}]", _BOLD, _YELLOW)
        return self.wrap(f"[{up:<6}]", _BOLD, _RED)

    def cls_name(self, cname: str, width: int = 0) -> str:
        col = _CLASS_COLOR.get(cname, _WHITE)
        padded = f"{cname:<{width}}" if width > 0 else cname
        return self.wrap(padded, _BOLD, col)

    def grade_ms(self, val: float | None, *, warn: float, bad: float, suffix: str = "ms", width: int = 0) -> str:
        raw = _fmt_num(val, suffix=suffix)
        padded = f"{raw:>{width}}" if width > 0 else raw
        if val is None:
            return self.wrap(padded, _DIM)
        col = _RED if val >= bad else (_YELLOW if val >= warn else _GREEN)
        return self.wrap(padded, col)

    def grade_compact_ms(self, val: float | None, *, warn: float, bad: float, width: int = 0) -> str:
        raw = _fmt_compact_ms(val)
        padded = f"{raw:>{width}}" if width > 0 else raw
        if val is None:
            return self.wrap(padded, _DIM)
        col = _RED if val >= bad else (_YELLOW if val >= warn else _GREEN)
        return self.wrap(padded, col)

    def grade_pct_low_good(self, val: float | None, *, warn: float, bad: float, width: int = 0) -> str:
        raw = _fmt_num(val, suffix="%")
        padded = f"{raw:>{width}}" if width > 0 else raw
        if val is None:
            return self.wrap(padded, _DIM)
        col = _RED if val >= bad else (_YELLOW if val >= warn else _GREEN)
        return self.wrap(padded, col)

    def grade_pct_high_good(self, val: float | None, *, good: float, warn: float, width: int = 0) -> str:
        raw = _fmt_num(val, suffix="%")
        padded = f"{raw:>{width}}" if width > 0 else raw
        if val is None:
            return self.wrap(padded, _DIM)
        col = _GREEN if val >= good else (_YELLOW if val >= warn else _RED)
        return self.wrap(padded, col)


def load_artifact(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{p}: expected JSON object at top level")
    if data.get("schema") not in SUPPORTED_SCHEMAS:
        raise ValueError(f"{p}: unsupported schema {data.get('schema')!r} (expected one of {SUPPORTED_SCHEMAS})")
    if not isinstance(data.get("primary"), dict) or not isinstance(data.get("meta"), dict):
        raise ValueError(f"{p}: artifact missing required 'meta' or 'primary' section")
    return data


def parse_regression_threshold(raw: str) -> float:
    """Parse a positive regression threshold percentage like '5', '5%', or '10.5%'."""
    text = str(raw).strip()
    if text.endswith("%"):
        text = text[:-1].strip()
    if not text:
        raise ValueError(f"Invalid regression threshold {raw!r}: expected a positive percentage (e.g. '5%').")
    try:
        val = float(text)
    except ValueError as exc:
        raise ValueError(f"Invalid regression threshold {raw!r}: expected a positive percentage (e.g. '5%').") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"Invalid regression threshold {raw!r}: must be > 0.")
    return val


def _fmt_num(val: float | int | None, *, digits: int = 1, suffix: str = "") -> str:
    if val is None:
        return "-"
    if isinstance(val, int) and digits == 0:
        return f"{val:,}{suffix}"
    return f"{val:,.{digits}f}{suffix}"


def _fmt_compact_ms(val: float | None) -> str:
    """Format latency crisply in <=6 chars (e.g. 42.5ms, 597ms, 3.09s, 20.6s)."""
    if val is None:
        return "-"
    v = float(val)
    if v < 100.0:
        return f"{v:.1f}ms"
    if v < 1000.0:
        return f"{v:.0f}ms"
    sec = v / 1000.0
    if sec < 10.0:
        return f"{sec:.2f}s"
    if sec < 100.0:
        return f"{sec:.1f}s"
    return f"{sec:.0f}s"


def _fmt_delta(
    base: float | None,
    cand: float | None,
    *,
    lower_is_better: bool = False,
    neutral: bool = False,
) -> tuple[str, str]:
    """Return (formatted_delta_text, sentiment: 'good'|'bad'|'neutral')."""
    if base is None or cand is None or base == 0:
        return "-", "neutral"
    pct = (cand - base) / abs(base) * 100.0
    sign = "+" if pct >= 0 else ""
    if neutral or abs(pct) < 1.0:
        return f"{sign}{pct:.1f}%", "neutral"
    good = (pct < 0) if lower_is_better else (pct > 0)
    tag = "better" if lower_is_better and good else (
        "worse" if lower_is_better and not good else ("faster" if good else "slower")
    )
    arrow = "▲" if (not lower_is_better and good) or (lower_is_better and not good) else "▼"
    return f"{sign}{pct:.1f}% ({arrow} {tag})", ("good" if good else "bad")


def audit_comparability(artifacts: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Audit whether 2+ runs are truly apples-to-apples comparable."""
    checks: list[dict[str, str]] = []
    if len(artifacts) < 2:
        return checks

    base = artifacts[0]
    b_meta = base["meta"]
    b_cfg = base["config"]
    b_cmp = base["primary"]["comparability"]
    b_lbl = b_meta["label"]

    for cand in artifacts[1:]:
        c_meta = cand["meta"]
        c_cfg = cand["config"]
        c_cmp = cand["primary"]["comparability"]
        c_lbl = c_meta["label"]

        if b_meta.get("model") != c_meta.get("model"):
            checks.append({
                "level": "WARN",
                "check": "model_mismatch",
                "detail": f"Different model IDs: '{b_lbl}' ({b_meta.get('model')}) vs '{c_lbl}' ({c_meta.get('model')}).",
            })

        if b_cfg.get("workload_fingerprint") != c_cfg.get("workload_fingerprint"):
            checks.append({
                "level": "WARN",
                "check": "workload_fingerprint",
                "detail": (
                    f"Workload shape/options differ between '{b_lbl}' ({b_cfg.get('scenario_name')}, "
                    f"fp={b_cfg.get('workload_fingerprint')}) and '{c_lbl}' ({c_cfg.get('scenario_name')}, "
                    f"fp={c_cfg.get('workload_fingerprint')})."
                ),
            })

        if (b_cfg.get("extra_body") or {}) != (c_cfg.get("extra_body") or {}):
            checks.append({
                "level": "WARN",
                "check": "extra_body_mismatch",
                "detail": (
                    f"Different --extra-body payloads: '{b_lbl}'={b_cfg.get('extra_body') or {}} "
                    f"vs '{c_lbl}'={c_cfg.get('extra_body') or {}}."
                ),
            })

        if b_cfg.get("run_nonce_mode") != c_cfg.get("run_nonce_mode"):
            checks.append({
                "level": "WARN",
                "check": "cache_hygiene_mismatch",
                "detail": (
                    f"Different run_nonce_mode: '{b_lbl}' ({b_cfg.get('run_nonce_mode')}) vs "
                    f"'{c_lbl}' ({c_cfg.get('run_nonce_mode')})."
                ),
            })

        b_rs_d = b_meta.get("run_state") if isinstance(b_meta.get("run_state"), dict) else None
        c_rs_d = c_meta.get("run_state") if isinstance(c_meta.get("run_state"), dict) else None
        b_rs = str(b_rs_d.get("state") or "").strip().lower() if b_rs_d else ""
        c_rs = str(c_rs_d.get("state") or "").strip().lower() if c_rs_d else ""
        if b_rs in ("cold", "warm") and c_rs in ("cold", "warm") and b_rs != c_rs:
            checks.append({
                "level": "WARN",
                "check": "run_state_mismatch",
                "detail": (
                    f"Server state differs: '{b_lbl}' ran {b_rs.upper()} vs '{c_lbl}' ran {c_rs.upper()}. "
                    "Compare cold-vs-cold or warm-vs-warm (e.g. with --discard-first) for apples-to-apples results."
                ),
            })

        bp, cp = b_cmp.get("avg_prompt_tokens"), c_cmp.get("avg_prompt_tokens")
        if bp and cp:
            diff_pct = abs(cp - bp) / max(1.0, bp) * 100.0
            if diff_pct > 5.0:
                checks.append({
                    "level": "WARN",
                    "check": "prompt_token_drift",
                    "detail": (
                        f"Avg prompt tokens differ by {diff_pct:.1f}% ({b_lbl}: {bp:.0f} vs {c_lbl}: {cp:.0f}). "
                        "Check chat template, thinking-mode defaults, or tokenizer mismatch."
                    ),
                })

        bo, co = b_cmp.get("avg_completion_tokens"), c_cmp.get("avg_completion_tokens")
        if bo and co:
            diff_pct = abs(co - bo) / max(1.0, bo) * 100.0
            if diff_pct > 10.0:
                checks.append({
                    "level": "WARN",
                    "check": "output_token_drift",
                    "detail": (
                        f"Avg completion tokens differ by {diff_pct:.1f}% ({b_lbl}: {bo:.0f} vs {c_lbl}: {co:.0f}; "
                        f"early EOS {b_cmp.get('early_eos_pct', 0):.1f}% vs {c_cmp.get('early_eos_pct', 0):.1f}%). "
                        "Shorter outputs shift prefill/decode ratio."
                    ),
                })

        b_cache = b_cmp.get("reported_cache_hit_pct")
        c_cache = c_cmp.get("reported_cache_hit_pct")
        if b_cache is not None and c_cache is not None and abs(c_cache - b_cache) > 15.0:
            checks.append({
                "level": "WARN",
                "check": "cache_hit_divergence",
                "detail": (
                    f"Reported prefix cache hit % diverged by {abs(c_cache - b_cache):.1f}pp "
                    f"('{b_lbl}': {b_cache:.1f}% vs '{c_lbl}': {c_cache:.1f}%). Prefill work is not equal."
                ),
            })
        elif (b_cache is None) != (c_cache is None):
            known = b_cache if b_cache is not None else c_cache
            if known is not None and known > 20.0:
                checks.append({
                    "level": "WARN",
                    "check": "cache_reporting_asymmetry",
                    "detail": f"Only one engine reported cached_tokens ({known:.1f}%); verify prefix cache parity.",
                })

    for art in artifacts:
        lbl = art["meta"]["label"]
        cmp_d = art["primary"]["comparability"]
        if cmp_d.get("error_rate_pct", 0.0) > 1.0:
            checks.append({
                "level": "FAIL",
                "check": "error_rate",
                "detail": f"'{lbl}' had {cmp_d['errors']} errors ({cmp_d['error_rate_pct']:.1f}% error rate).",
            })
        if art.get("stopped_early") or art["primary"].get("stopped_early"):
            meas_s = art["primary"].get("measure_seconds")
            plan_s = art["primary"].get("planned_measure_seconds") or art["config"].get("duration_seconds")
            checks.append({
                "level": "WARN",
                "check": "stopped_early",
                "detail": (
                    f"'{lbl}' was stopped early (partial window {meas_s}s / {plan_s}s planned); "
                    "treat comparison with full runs as directional only."
                ),
            })
        dispatched = max(1, cmp_d.get("dispatched_in_window", 0))
        cancel_pct = cmp_d.get("cancelled_at_shutdown", 0) / dispatched * 100.0
        if cancel_pct > 2.0 and not (art.get("stopped_early") or art["primary"].get("stopped_early")):
            checks.append({
                "level": "WARN",
                "check": "drain_right_censoring",
                "detail": (
                    f"'{lbl}' had {cmp_d['cancelled_at_shutdown']} requests ({cancel_pct:.1f}%) cancelled at drain. "
                    "Increase --drain for apples-to-apples tail comparison."
                ),
            })
        if "estimated_chunks" in (cmp_d.get("token_count_sources") or {}):
            checks.append({
                "level": "WARN",
                "check": "estimated_tokens",
                "detail": f"'{lbl}' did not return streaming usage counts; output tok/s used SSE chunk estimates.",
            })
        if "estimated_target" in (cmp_d.get("prompt_token_sources") or {}):
            checks.append({
                "level": "WARN",
                "check": "estimated_prompt_tokens",
                "detail": f"'{lbl}' omitted usage.prompt_tokens; prefill tok/s used estimated targets.",
            })

    if not checks:
        checks.append({
            "level": "PASS",
            "check": "apples_to_apples",
            "detail": "Matching model, workload fingerprint, prompt/output/cache geometry, <2% drain cancels, and <1% errors.",
        })
    return checks


def _detect_width(width: int | None) -> int:
    if width is not None:
        return max(44, int(width))
    return max(44, min(120, shutil.get_terminal_size((100, 30)).columns))


def _box_lines(title: str, body_lines: list[str], *, width: int, st_c: _Style) -> list[str]:
    """Render a crisp rounded Unicode header box clamped to `width`."""
    inner = max(24, width - 4)
    top_label = f" {title} "
    dashes = max(2, width - 3 - len(top_label))
    top = st_c.wrap("╭─", _GRAY) + st_c.wrap(top_label, _BOLD, _WHITE) + st_c.wrap("─" * dashes + "╮", _GRAY)
    out = [top]
    for bl in body_lines:
        clipped = ansi_truncate(bl, inner)
        pad = max(0, inner - ansi_visible_len(clipped))
        out.append(st_c.wrap("│ ", _GRAY) + clipped + (" " * pad) + st_c.wrap(" │", _GRAY))
    out.append(st_c.wrap("╰" + "─" * (width - 2) + "╯", _GRAY))
    return out


def _wrap_finding(badge: str, area: str, message: str, *, width: int, st_c: _Style) -> list[str]:
    """Word-wrap diagnostic lines with a clean hanging indent (no mid-word breaks)."""
    badge_w = max(8, ansi_visible_len(badge))
    lead_len = 2 + badge_w + 2 + len(area) + 2  # "  " + badge + " (" + area + ") "
    indent_w = 4 if width < 56 else 12
    avail_cont = max(20, width - indent_w)
    if width - lead_len < 16:
        out = [ansi_truncate(f"  {badge} {st_c.dim('(' + area + ')')}", width)]
        for chunk in textwrap.wrap(message, width=avail_cont):
            out.append(" " * indent_w + chunk)
        return out
    avail_first = width - lead_len
    wrapped = textwrap.wrap(message, width=avail_first, subsequent_indent="")
    if not wrapped:
        return [f"  {badge} {st_c.dim('(' + area + ')')}"]
    out = [f"  {badge} {st_c.dim('(' + area + ')')} {wrapped[0]}"]
    rest = " ".join(wrapped[1:])
    if rest:
        for chunk in textwrap.wrap(rest, width=avail_cont):
            out.append(" " * indent_w + chunk)
    return out


def _wrap_parts(
    prefix: str,
    parts: list[str],
    *,
    width: int,
    sep: str,
    cont_indent: str,
) -> list[str]:
    """Pack pre-styled atomic chunks within `width`, breaking cleanly between chunks."""
    items = [p for p in parts if p]
    if not items:
        return [prefix.rstrip()] if prefix.strip() else []
    sep_len = ansi_visible_len(sep)
    pref_len = ansi_visible_len(prefix)
    cont_len = ansi_visible_len(cont_indent)
    out: list[str] = []
    cur = prefix
    cur_len = pref_len
    has_on_line = False
    for item in items:
        item_len = ansi_visible_len(item)
        if not has_on_line:
            if pref_len > cont_len and pref_len + item_len > width and prefix.strip():
                out.append(prefix.rstrip())
                cur = cont_indent + item
                cur_len = cont_len + item_len
            else:
                cur = cur + item
                cur_len += item_len
            has_on_line = True
        elif cur_len + sep_len + item_len <= width:
            cur = cur + sep + item
            cur_len += sep_len + item_len
        else:
            out.append(cur)
            cur = cont_indent + item
            cur_len = cont_len + item_len
    if has_on_line:
        out.append(cur)
    return out


def _fmt_compact_tokens(n: int | None) -> str:
    if n is None:
        return "-"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 10_000:
        return f"{n / 1_000:.1f}K"
    return f"{n:,}"


def _fmt_short_tok(val: float | int | None) -> str:
    if val is None:
        return "-"
    v = float(val)
    if v >= 1_000_000:
        return f"{v / 1_000_000:.2f}m"
    if v >= 1_000:
        return f"{v / 1_000:.1f}k"
    return f"{v:.0f}"


def _fmt_slo_ms(ms: float) -> str:
    val = float(ms)
    if val >= 1000.0:
        sec = val / 1000.0
        if sec.is_integer():
            return f"{int(sec)}s"
        return f"{sec:g}s"
    if val.is_integer():
        return f"{int(val)}ms"
    return f"{val:g}ms"


def format_slo_rule(artifact: dict[str, Any]) -> str:
    """Return a concise human-readable SLO rule string, with fallback for legacy artifacts."""
    primary = artifact.get("primary") if isinstance(artifact, dict) else None
    cfg = artifact.get("config") if isinstance(artifact, dict) else None

    policy: dict[str, Any] | None = None
    if isinstance(primary, dict) and isinstance(primary.get("slo_policy"), dict):
        policy = primary["slo_policy"]
    elif isinstance(cfg, dict) and isinstance(cfg.get("slo_policy"), dict):
        policy = cfg["slo_policy"]

    if isinstance(policy, dict):
        summary = policy.get("summary")
        if isinstance(summary, str) and summary.strip():
            return summary.strip()

    min_usr = float(policy.get("min_user_tok_s", _SLO_DEFAULT_MIN_USER_TOK_S)) if isinstance(policy, dict) else _SLO_DEFAULT_MIN_USER_TOK_S
    default_ms = float(policy.get("default_ttft_ms", _SLO_DEFAULT_TTFT_MS)) if isinstance(policy, dict) else _SLO_DEFAULT_TTFT_MS

    ttft_map = dict(_SLO_DEFAULT_TTFT_MS_BY_CLASS)
    if isinstance(policy, dict) and isinstance(policy.get("ttft_ms_by_class"), dict):
        for k, v in policy["ttft_ms_by_class"].items():
            if v is not None:
                ttft_map[str(k)] = float(v)

    active_items: list[tuple[str, float]] = []
    seen: set[str] = set()
    if isinstance(policy, dict) and isinstance(policy.get("active_classes_ttft_ms"), dict) and policy["active_classes_ttft_ms"]:
        for cname, ms_val in policy["active_classes_ttft_ms"].items():
            ck = str(cname)
            if ck not in seen and ms_val is not None:
                seen.add(ck)
                active_items.append((ck, float(ms_val)))
    elif isinstance(primary, dict) and isinstance(primary.get("by_class"), dict) and primary["by_class"]:
        for cname in primary["by_class"].keys():
            ck = str(cname)
            if ck not in seen:
                seen.add(ck)
                active_items.append((ck, float(ttft_map.get(ck, default_ms))))
    elif isinstance(cfg, dict) and isinstance(cfg.get("classes"), list):
        for cspec in cfg["classes"]:
            if isinstance(cspec, dict) and cspec.get("name"):
                ck = str(cspec["name"])
                if ck not in seen:
                    seen.add(ck)
                    active_items.append((ck, float(ttft_map.get(ck, default_ms))))

    usr_s = f"{int(min_usr)}" if min_usr.is_integer() else f"{min_usr:g}"
    if active_items:
        cls_parts = [f"{_fmt_slo_ms(ms)}({_SLO_CLASS_LABELS.get(cname, cname)})" for cname, ms in active_items]
        return f"usr>={usr_s}/s, TTFT<={'/'.join(cls_parts)}"
    return f"usr>={usr_s}/s, TTFT<={_fmt_slo_ms(default_ms)}"


def _fmt_med_range(stat: dict[str, Any] | None, *, digits: int = 1, suffix: str = "") -> str | None:
    if not isinstance(stat, dict) or stat.get("median") is None:
        return None
    med = _fmt_num(stat.get("median"), digits=digits, suffix=suffix)
    lo = _fmt_num(stat.get("min"), digits=digits)
    hi = _fmt_num(stat.get("max"), digits=digits)
    return f"{med} [{lo}..{hi}]"


def _path_basename(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    norm = text.replace("\\", "/")
    return Path(norm).name or text


def _sanity_json_valid_pct(sanity: dict[str, Any] | None) -> float | None:
    if not isinstance(sanity, dict):
        return None
    j_chk = int(sanity.get("json_checked") or 0)
    if j_chk <= 0:
        return None
    if sanity.get("json_valid_pct") is not None:
        return float(sanity["json_valid_pct"])
    return int(sanity.get("json_valid_count") or 0) / j_chk * 100.0


def _sanity_tool_valid_pct(sanity: dict[str, Any] | None) -> float | None:
    if not isinstance(sanity, dict):
        return None
    t_chk = int(sanity.get("tool_checked") or 0)
    if t_chk <= 0:
        return None
    if sanity.get("tool_valid_pct") is not None:
        return float(sanity["tool_valid_pct"])
    return int(sanity.get("tool_valid_count") or 0) / t_chk * 100.0


def _matrix_ctx_pairs(mat: dict[str, Any]) -> list[tuple[int, str]]:
    """Return ordered (context_tokens, context_label) pairs for a matrix artifact section."""
    ctxs = mat.get("contexts")
    lbls = mat.get("context_labels")
    pairs: list[tuple[int, str]] = []
    if isinstance(ctxs, list) and ctxs:
        for i, raw_tok in enumerate(ctxs):
            try:
                tok = int(raw_tok)
            except (TypeError, ValueError):
                continue
            lbl = (
                str(lbls[i]).strip()
                if isinstance(lbls, list) and i < len(lbls) and str(lbls[i]).strip()
                else format_context_label(tok)
            )
            pairs.append((tok, lbl))
        if pairs:
            return pairs
    seen: set[tuple[int, str]] = set()
    for src_key in ("decode_cells", "prefill_rows"):
        for item in mat.get(src_key) or []:
            if not isinstance(item, dict):
                continue
            try:
                tok = int(item.get("context_tokens", 0))
            except (TypeError, ValueError):
                tok = 0
            lbl = str(item.get("context_label") or format_context_label(tok)).strip()
            pair = (tok, lbl)
            if pair not in seen:
                seen.add(pair)
                pairs.append(pair)
    return pairs


def _matrix_decode_lookups(
    mat: dict[str, Any],
) -> tuple[dict[tuple[int, int], dict[str, Any]], dict[tuple[str, int], dict[str, Any]]]:
    by_tok: dict[tuple[int, int], dict[str, Any]] = {}
    by_lbl: dict[tuple[str, int], dict[str, Any]] = {}
    for cell in mat.get("decode_cells") or []:
        if not isinstance(cell, dict):
            continue
        try:
            conc = int(cell.get("concurrency", 0))
        except (TypeError, ValueError):
            continue
        if cell.get("context_tokens") is not None:
            try:
                by_tok[(int(cell["context_tokens"]), conc)] = cell
            except (TypeError, ValueError):
                pass
        lbl = str(cell.get("context_label") or "").strip()
        if lbl:
            by_lbl[(lbl, conc)] = cell
    return by_tok, by_lbl


def _extract_run_state(meta: dict[str, Any] | None) -> tuple[str, str, str] | None:
    """Return (STATE_UPPER, detail, source) when meta['run_state'] is 'cold' or 'warm'."""
    if not isinstance(meta, dict):
        return None
    rs = meta.get("run_state")
    if not isinstance(rs, dict):
        return None
    st = str(rs.get("state") or "").strip().lower()
    if st not in ("cold", "warm"):
        return None
    detail = str(rs.get("detail") or "").strip()
    source = str(rs.get("source") or "").strip()
    return st.upper(), detail, source


def _format_canary_label(canary: dict[str, Any]) -> tuple[str, bool]:
    passed = bool(canary.get("passed"))
    total = int(canary.get("total_probes") or 0)
    post_ok = int(canary.get("post_passed") or 0)
    if passed:
        lbl = f"PASS {post_ok}/{total}" if total > 0 else "PASS"
        return lbl, True
    lbl = f"FAIL {post_ok}/{total}" if total > 0 else "FAIL"
    drift = int(canary.get("drift_count") or 0)
    if drift > 0:
        lbl = f"{lbl} ({drift} drift)"
    return lbl, False


def format_single_summary(
    artifact: dict[str, Any],
    *,
    color: bool | None = None,
    width: int | None = None,
) -> str:
    """Render a colored, responsive, terminal- and phone-friendly summary for a single run."""
    use_color = should_use_color() if color is None else color
    st_c = _Style(use_color)
    w = _detect_width(width)
    # Keep single-run summaries in a crisp <=76-col column (matching the Share Card)
    # and adapt seamlessly down to 44-col phone terminals with clean chunk wrapping.
    bar_w = min(w, 76)
    phone = bar_w < 64
    narrow = bar_w < 84
    dot_sep = f" {st_c.dim('·')} "
    pipe_sep = f" {st_c.dim('│')} "
    lbl_w = 10 if not phone else 8
    cont_pad = " " * (4 if phone else (lbl_w + 3))

    def _kv_row(label: str, parts: list[str], *, sep: str | None = None) -> list[str]:
        pref = f"  {st_c.dim(f'{label:<{lbl_w}}')} "
        return _wrap_parts(
            pref,
            parts,
            width=bar_w,
            sep=dot_sep if sep is None else sep,
            cont_indent=cont_pad,
        )

    meta = artifact["meta"]
    cfg = artifact["config"]
    st = artifact["primary"]
    tp = st["throughput"]
    lat = st["latency"]
    cmp_d = st["comparability"]
    usr = tp.get("user_decode_tok_s") or {}
    slo_pct = tp.get("slo_goodput_pct")
    avg_tpot = lat.get("avg_tpot_ms")
    if avg_tpot is None and (usr.get("p50") or 0) > 0:
        avg_tpot = round(1000.0 / usr["p50"], 2)

    # Prefer burst_gap_ms (filters <1ms same-packet speculative bursts) when present & non-empty
    burst_d = lat.get("burst_gap_ms") or {}
    use_burst = bool(burst_d.get("count"))
    step_lat = burst_d if use_burst else lat["itl_ms"]
    step_label = "Burst Gap" if use_burst else "ITL (raw)"

    eng = meta["engine_detected"]
    eng_col = _BRIGHT_CYAN if eng == "flare" else _GREEN
    model_s = str(meta.get("model") or "")
    label_s = str(meta.get("label") or "")
    auto_lbl = f"{eng.lower()}:{model_s}"
    if label_s and label_s.lower() != auto_lbl.lower() and label_s != model_s:
        id_hdr = f"{st_c.wrap(label_s, _BOLD, _BRIGHT_CYAN)} {st_c.dim('(' + model_s + ')')}"
    else:
        id_hdr = st_c.wrap(model_s or label_s, _BOLD, _BRIGHT_CYAN)

    meta_extras: list[str] = []
    hw_str = str(meta.get("hardware") or "").strip()
    notes_str = str(meta.get("notes") or "").strip()
    if hw_str:
        meta_extras.append(st_c.wrap(hw_str, _WHITE))
    if notes_str:
        meta_extras.append(st_c.dim(notes_str))
    extra_sep = f"  {st_c.dim('·')}  "
    hw_note = (extra_sep + extra_sep.join(meta_extras)) if meta_extras else ""
    stopped_early = bool(artifact.get("stopped_early") or st.get("stopped_early"))
    planned_s = st.get("planned_measure_seconds") or cfg.get("duration_seconds")
    win_lbl = (
        f"{st['measure_seconds']}s/{float(planned_s):.0f}s"
        if stopped_early and planned_s
        else f"{st['measure_seconds']}s"
    )
    partial_hdr_badge = f"  {st_c.wrap('[PARTIAL]', _BOLD, _YELLOW)}" if stopped_early else ""
    ep_host = format_endpoint_host(meta.get("base_url"))
    meta_line_parts: list[str] = []
    if ep_host:
        meta_line_parts.append(ep_host)
    meta_line_parts.extend([
        f"Win {win_lbl} (wall {float(artifact['wall_elapsed_seconds']):.1f}s)",
        f"Seed {cfg['seed']}",
        f"fp {cfg['workload_fingerprint']}",
    ])
    if cfg.get("transport") == "async":
        meta_line_parts.append("transport async")
    if cfg.get("token_sizing") == "strict" and cfg.get("calibrated_chars_per_token"):
        meta_line_parts.append(f"strict {float(cfg['calibrated_chars_per_token']):.2f}ch/tok")
    elif cfg.get("token_sizing") == "approx":
        meta_line_parts.append("approx sizing")
    if cfg.get("no_thinking"):
        meta_line_parts.append("no-think")
    elif cfg.get("reasoning_effort"):
        meta_line_parts.append(f"effort {cfg['reasoning_effort']}")
    prompts_base = _path_basename(cfg.get("prompts_file"))
    if prompts_base:
        meta_line_parts.append(f"trace {prompts_base}")
    corpus_base = _path_basename(cfg.get("corpus_dir"))
    if corpus_base:
        meta_line_parts.append(f"corpus {corpus_base}")
    hdr_parts = [
        st_c.wrap("TOKBENCH", _BOLD, _WHITE),
        id_hdr,
        f"{st_c.wrap(cfg['scenario_name'], _CYAN)} ({st['stage_name']} · {cfg['mode']})",
        f"{st_c.wrap(eng.upper(), _BOLD, eng_col)}{partial_hdr_badge}",
    ]
    lines: list[str] = _wrap_parts("", hdr_parts, width=bar_w, sep=pipe_sep, cont_indent="  ")
    rs_info = _extract_run_state(meta)
    rs_meta_items: list[str] = []
    if rs_info is not None:
        rs_tag, rs_detail, _rs_src = rs_info
        rs_col = _BRIGHT_CYAN if rs_tag == "COLD" else _YELLOW
        rs_styled = st_c.wrap(rs_tag, _BOLD, rs_col)
        if rs_detail:
            rs_styled = f"{rs_styled} {st_c.dim('(' + rs_detail + ')')}"
        rs_meta_items.append(ansi_truncate(rs_styled, bar_w))
    meta_styled = rs_meta_items + [st_c.dim(p) for p in meta_line_parts] + meta_extras
    lines.extend(_wrap_parts("", meta_styled, width=bar_w, sep=dot_sep, cont_indent="  "))

    # Full-Diagnostic Suite Scorecard (when mode == "suite")
    scorecard = artifact.get("suite_scorecard") or []
    if scorecard:
        lines.append("")
        lines.append(st_c.section("Full-Diagnostic Engine Scorecard"))
        for sc in scorecard:
            g = sc["grade"]
            g_col = _GREEN if g == "STRONG" else (_YELLOW if g == "OK" else _RED)
            g_badge = st_c.wrap(f"[{g:<6}]", _BOLD, g_col)
            axis_s = st_c.bold(sc["axis"])
            lines.extend(_wrap_finding(g_badge, sc["axis"], str(sc["note"]), width=bar_w, st_c=st_c))

    # Cross-Stage Hyperflare Maintainer Synthesis (for multi-stage Flare suites/sweeps)
    flare_synth = artifact.get("flare_synthesis") if isinstance(artifact.get("flare_synthesis"), dict) else None
    if flare_synth is None and eng == "flare" and len(artifact.get("stages") or []) > 1:
        flare_synth = build_flare_suite_synthesis(artifact["stages"])
    if flare_synth and flare_synth.get("stage_count", 0) > 1:
        rf = flare_synth.get("roofline") or {}
        sc_syn = flare_synth.get("scaling")
        interf = flare_synth.get("interference")
        syn_rows: list[tuple[str, list[str]]] = []
        if rf.get("effective_weight_bw_gbs") is not None:
            bw_txt = f"{float(rf['effective_weight_bw_gbs']):,.0f} GB/s"
            syn_rows.append((
                "Roofline",
                [
                    f"{st_c.wrap(bw_txt, _BOLD, _BRIGHT_CYAN)} weight BW",
                    f"{rf.get('base_stage')} (C={rf.get('base_concurrency')})",
                    f"user {_fmt_num(rf.get('base_user_p50_tok_s'), suffix='/s')}",
                ],
            ))
        if isinstance(sc_syn, dict) and sc_syn.get("throughput_gain_x") is not None:
            eff_v = sc_syn.get("scaling_efficiency_pct")
            gx_txt = f"{float(sc_syn['throughput_gain_x']):.2f}x"
            syn_rows.append((
                "Scaling",
                [
                    f"{sc_syn.get('from_stage')}→{sc_syn.get('to_stage')}",
                    f"{st_c.wrap(gx_txt, _BOLD, _GREEN)} (ideal {float(sc_syn['ideal_gain_x']):.1f}x)",
                    f"eff {st_c.grade_pct_high_good(eff_v, good=65, warn=40)}",
                ],
            ))
        if isinstance(interf, dict) and interf.get("gap_p99_multiplier") is not None:
            mult_v = float(interf["gap_p99_multiplier"])
            m_col = _RED if mult_v >= 3.0 else (_YELLOW if mult_v >= 1.8 else _GREEN)
            st_d = float(interf.get("stall_pct_delta") or 0.0)
            st_sign = "+" if st_d >= 0 else ""
            syn_rows.append((
                "Prefill Jtr",
                [
                    f"gap p99 {st_c.wrap(f'{mult_v:.2f}x', _BOLD, m_col)} ({_fmt_num(interf.get('clean_gap_p99_ms'), suffix='ms')}→{_fmt_num(interf.get('storm_gap_p99_ms'), suffix='ms')})",
                    f"stalls {st_sign}{st_d:.1f}pp",
                ],
            ))
        if syn_rows:
            lines.append("")
            lines.append(st_c.section("Hyperflare Cross-Stage Synthesis"))
            for r_lbl, r_parts in syn_rows:
                lines.extend(_kv_row(r_lbl, r_parts))

    # Goodput Knee Summary (when mode == "find-max" / "find-knee")
    knee = artifact.get("knee_summary") if isinstance(artifact.get("knee_summary"), dict) and artifact.get("knee_summary") else None
    if knee:
        lines.append("")
        lines.append(st_c.section("Goodput Knee Summary"))
        k_rps = knee.get("max_goodput_rps")
        k_tok = knee.get("max_goodput_tok_s")
        k_usr = knee.get("user_p50_tok_s")
        k_t99 = knee.get("ttft_p99_ms")
        k_slo = knee.get("slo_goodput_pct")
        k_tgt = float(knee.get("target_slo_pct") if knee.get("target_slo_pct") is not None else 90.0)
        k_fail = knee.get("failed_at_rps")
        k_ceil = bool(knee.get("ceiling_hit"))
        k_n = int(knee.get("stages_tested") or len(artifact.get("stages") or []))
        if k_rps is not None:
            rps_s = st_c.wrap(f"{float(k_rps):.2f} req/s", _BOLD, _GREEN)
            tok_s = f"{float(k_tok):,.1f} tok/s" if k_tok is not None else "-"
            usr_s = f"{float(k_usr):.1f} tok/s" if k_usr is not None else "-"
            t99_s = f"{float(k_t99):,.0f}ms" if k_t99 is not None else "-"
            slo_s = st_c.grade_pct_high_good(k_slo, good=k_tgt, warn=max(0.0, k_tgt - 15.0))
            lines.extend(_wrap_parts(
                f"  {st_c.dim('Max Sustainable Goodput:')} ",
                [
                    rps_s,
                    st_c.bold(tok_s),
                    f"User p50 {st_c.wrap(usr_s, _BRIGHT_CYAN)}",
                    f"TTFT p99 {t99_s}",
                    f"SLO {slo_s} (>={k_tgt:.0f}%)",
                ],
                width=bar_w,
                sep=dot_sep,
                cont_indent="    ",
            ))
        else:
            slo_s = st_c.grade_pct_high_good(k_slo, good=k_tgt, warn=max(0.0, k_tgt - 15.0))
            lines.extend(_wrap_parts(
                f"  {st_c.dim('Max Sustainable Goodput:')} ",
                [
                    st_c.wrap("None", _BOLD, _RED),
                    f"missed SLO >={k_tgt:.0f}% (got {slo_s})",
                ],
                width=bar_w,
                sep=dot_sep,
                cont_indent="    ",
            ))
        if k_fail is not None:
            lines.extend(_kv_row("Boundary", [
                f"Breached at {st_c.wrap(f'{float(k_fail):.2f} req/s', _YELLOW)}",
                f"{k_n} stages tested",
            ]))
        elif k_ceil and k_rps is not None:
            lines.extend(_kv_row("Boundary", [
                f"Ceiling hit at {st_c.wrap(f'{float(k_rps):.2f} req/s', _GREEN)}",
                f"{k_n} stages (no breach)",
            ]))
        else:
            lines.extend(_kv_row("Boundary", [f"{k_n} stages tested"]))

    # Pure Prefill & Decode Matrix Tables (when mode == "matrix")
    mat = artifact.get("matrix") if isinstance(artifact.get("matrix"), dict) and artifact.get("matrix") else None
    if mat:
        pf_rows = mat.get("prefill_rows") or []
        if pf_rows:
            lines.append("")
            lines.append(st_c.section("Pure Cold Prefill Speed (C=1)"))
            if narrow:
                for row in pf_rows:
                    if not isinstance(row, dict):
                        continue
                    ctx_lbl = str(row.get("context_label") or format_context_label(int(row.get("context_tokens") or 0)))
                    r_st = str(row.get("status") or "ok").lower()
                    if r_st == "skipped":
                        reason = str(row.get("skip_reason") or "").strip()
                        sk_s = f"SKIP ({reason})" if reason else "SKIP"
                        lines.append(f"  {st_c.bold(f'{ctx_lbl:<8}')} {st_c.wrap(sk_s, _BOLD, _YELLOW)}")
                    elif r_st == "error":
                        err_msg = str(row.get("error") or "").strip()
                        err_part = f" ({err_msg[:40]})" if err_msg else ""
                        lines.append(f"  {st_c.bold(f'{ctx_lbl:<8}')} {st_c.wrap('ERROR', _BOLD, _RED)}{st_c.dim(err_part)}")
                    else:
                        pt_s = _fmt_num(row.get("actual_prompt_tokens"), digits=0)
                        tt_s = st_c.grade_ms(row.get("ttft_ms"), warn=1500, bad=5000)
                        pf_s = st_c.wrap(f"{_fmt_num(row.get('prefill_tok_s'))} tok/s", _BOLD, _CYAN)
                        lines.append(f"  {st_c.bold(f'{ctx_lbl:<8}')} {pt_s} tok  TTFT {tt_s}  {pf_s}")
            else:
                lines.append(
                    st_c.dim(
                        f"  {'Context':<10} {'Prompt Tok':>12} {'TTFT':>10} {'Prefill tok/s':>15} {'Server tok/s':>14}"
                    )
                )
                for row in pf_rows:
                    if not isinstance(row, dict):
                        continue
                    ctx_lbl = str(row.get("context_label") or format_context_label(int(row.get("context_tokens") or 0)))
                    r_st = str(row.get("status") or "ok").lower()
                    if r_st == "skipped":
                        reason = str(row.get("skip_reason") or "").strip()
                        sk_s = f"SKIP ({reason})" if reason else "SKIP"
                        lines.append(f"  {st_c.bold(f'{ctx_lbl:<10}')} {st_c.wrap(sk_s, _BOLD, _YELLOW)}")
                    elif r_st == "error":
                        err_msg = str(row.get("error") or "").strip()
                        err_part = f"  {err_msg[:44]}" if err_msg else ""
                        lines.append(f"  {st_c.bold(f'{ctx_lbl:<10}')} {st_c.wrap('ERROR', _BOLD, _RED)}{st_c.dim(err_part)}")
                    else:
                        pt_s = f"{_fmt_num(row.get('actual_prompt_tokens'), digits=0):>12}"
                        tt_s = st_c.grade_ms(row.get("ttft_ms"), warn=1500, bad=5000, width=10)
                        pf_raw = f"{_fmt_num(row.get('prefill_tok_s')):>15}"
                        srv_v = row.get("server_prefill_tok_s")
                        srv_raw = f"{_fmt_num(srv_v):>14}" if srv_v is not None else f"{'-':>14}"
                        srv_s = st_c.wrap(srv_raw, _CYAN) if srv_v is not None else st_c.dim(srv_raw)
                        lines.append(
                            f"  {st_c.bold(f'{ctx_lbl:<10}')} {pt_s} {tt_s} "
                            f"{st_c.wrap(pf_raw, _BOLD, _GREEN)} {srv_s}"
                        )

        dec_cells = mat.get("decode_cells") or []
        if dec_cells:
            lines.append("")
            lines.append(st_c.section("Pure Sustained Decode Matrix (Total tok/s · Per-User)"))
            m_concs = [int(c) for c in (mat.get("concurrencies") or []) if isinstance(c, (int, float)) and int(c) > 0]
            m_ctxs = _matrix_ctx_pairs(mat)
            by_tok, by_lbl = _matrix_decode_lookups(mat)

            def _fmt_decode_cell(cell: dict[str, Any] | None) -> str:
                if not isinstance(cell, dict):
                    return st_c.dim("-")
                cst = str(cell.get("status") or "ok").lower()
                if cst == "skipped":
                    reason = str(cell.get("skip_reason") or "").strip()
                    sk_txt = f"SKIP ({reason})" if reason else "SKIP"
                    return st_c.wrap(sk_txt, _YELLOW)
                if cst == "error":
                    return st_c.wrap("ERR", _BOLD, _RED)
                out_txt = _fmt_num(cell.get("output_tok_s"))
                usr_txt = _fmt_num(cell.get("user_p50_tok_s"))
                loop_n = int(cell.get("loop_count") or 0)
                loop_tag = f" {st_c.wrap('!LOOP', _BOLD, _RED)}" if loop_n > 0 else ""
                return (
                    f"{st_c.wrap(out_txt, _BOLD, _GREEN)} "
                    f"{st_c.wrap(f'({usr_txt}/u)', _CYAN)}{loop_tag}"
                )

            mat_w = min(w, 88)
            c_col_w = max(16, min(20, (mat_w - 10) // max(1, len(m_concs))))
            use_grid = (w >= 80) and bool(m_concs) and (10 + len(m_concs) * c_col_w <= mat_w + 4)
            if use_grid:
                hdr_c = f"  {'Context':<8}" + "".join(f"{f'C={c}':>{c_col_w}}" for c in m_concs)
                lines.append(st_c.dim(hdr_c))
                for ctx_tok, ctx_lbl in m_ctxs:
                    row_parts = [f"  {st_c.bold(f'{ctx_lbl:<8}')}"]
                    for conc in m_concs:
                        cell = by_tok.get((ctx_tok, conc)) or by_lbl.get((ctx_lbl, conc))
                        c_str = _fmt_decode_cell(cell)
                        pad = max(1, c_col_w - ansi_visible_len(c_str))
                        row_parts.append((" " * pad) + c_str)
                    lines.append("".join(row_parts))
            else:
                for ctx_tok, ctx_lbl in m_ctxs:
                    lines.append(f"  {st_c.bold(ctx_lbl)}")
                    entries: list[str] = []
                    for conc in m_concs:
                        cell = by_tok.get((ctx_tok, conc)) or by_lbl.get((ctx_lbl, conc))
                        entries.append(f"{st_c.dim(f'C={conc}:')} {_fmt_decode_cell(cell)}")
                    lines.extend(_wrap_parts("    ", entries, width=bar_w, sep=dot_sep, cont_indent="    "))

    # Sweep / Suite / Knee Stages Table
    if len(artifact["stages"]) > 1 and not mat:
        lines.append("")
        st_title = "Diagnostic Stages" if scorecard else ("Goodput Knee Search Stages" if knee else "Sweep Stages")
        lines.append(st_c.section(st_title))
        for stage in artifact["stages"]:
            stp, slat, scmp = stage["throughput"], stage["latency"], stage["comparability"]
            s_usr = (stp.get("user_decode_tok_s") or {}).get("p50")
            s_parts = [
                f"Out {st_c.wrap(_fmt_num(stp['in_window_output_tok_s']), _BOLD, _GREEN)}/s",
                f"Usr50 {st_c.wrap(_fmt_num(s_usr), _BRIGHT_CYAN)}",
                f"TTFT {st_c.grade_compact_ms(slat['ttft_ms']['p50'], warn=1000, bad=3000)}/{st_c.grade_compact_ms(slat['ttft_ms']['p99'], warn=2500, bad=6000)}",
                f"SLO {st_c.grade_pct_high_good(stp.get('slo_goodput_pct'), good=85, warn=65)}",
            ]
            if scmp["error_rate_pct"] > 0:
                s_parts.append(f"Err {st_c.grade_pct_low_good(scmp['error_rate_pct'], warn=0.5, bad=2.0)}")
            lines.append(f"  {st_c.bold(stage['stage_name'])}")
            lines.extend(_wrap_parts("    ", s_parts, width=bar_w, sep=dot_sep, cont_indent="    "))

    # Unified Performance & Latency (crisp <=76-col column, wraps cleanly on phones)
    lines.append("")
    lines.append(st_c.section("Performance & Latency"))
    out_val = f"{tp['in_window_output_tok_s']:,.1f} tok/s"
    pf_val = f"{tp['in_window_prefill_tok_s']:,.0f} tok/s"
    unc_pf = tp.get("in_window_uncached_prefill_tok_s")
    unc_val = f"({unc_pf:,.0f} uncached)" if unc_pf is not None else "(cache n/a)"
    rpm_val = f"{tp['completed_requests_per_min']:,.1f} req/min"
    ok_s = st_c.wrap(str(cmp_d["completed_ok"]), _GREEN)
    err_s = st_c.wrap(str(cmp_d["errors"]), _RED if cmp_d["errors"] else _GREEN)
    st_pct = lat["stalls"]["pct_decode_time_stalled_gt_250ms"]
    st_col = _RED if st_pct >= 10 else (_YELLOW if st_pct >= 3 else _GREEN)
    st250_txt = f"{lat['stalls']['gt_250ms']:,}"
    st1s_txt = f"{lat['stalls']['gt_1000ms']:,}"

    pf_part = f"{st_c.dim('Prefill')} {st_c.wrap(pf_val, _CYAN)} {st_c.dim(unc_val)}"
    lines.extend(_wrap_parts(
        f"  {st_c.dim('Output Speed  ')} ",
        [st_c.wrap(out_val, _BOLD, _GREEN), pf_part],
        width=bar_w,
        sep=pipe_sep,
        cont_indent=cont_pad,
    ))
    if usr.get("p50") is not None:
        u50 = st_c.wrap(f"{usr['p50']:.1f} tok/s", _BOLD, _BRIGHT_CYAN)
        u10 = st_c.wrap(f"{usr['p10']:.1f}", _YELLOW if (usr.get("p10") or 0) < 15 else _GREEN)
        lines.extend(_wrap_parts(
            f"  {st_c.dim('Per-User Speed')} ",
            [
                f"{u50} {st_c.dim('(p10:')}{u10}{st_c.dim(')')}",
                f"{st_c.dim('TPOT')} {st_c.bold(_fmt_num(avg_tpot, suffix='ms'))}",
                f"{st_c.dim('SLO')} {st_c.grade_pct_high_good(slo_pct, good=90.0, warn=70.0)}",
            ],
            width=bar_w,
            sep=dot_sep,
            cont_indent=cont_pad,
        ))
    else:
        lines.extend(_wrap_parts(
            f"  {st_c.dim('Per-User Speed')} ",
            [
                f"{st_c.dim('TPOT')} {st_c.bold(_fmt_num(avg_tpot, suffix='ms'))}",
                f"{st_c.dim('SLO')} {st_c.grade_pct_high_good(slo_pct, good=90.0, warn=70.0)}",
            ],
            width=bar_w,
            sep=dot_sep,
            cont_indent=cont_pad,
        ))
    lines.extend(_kv_row("Requests", [
        st_c.bold(rpm_val),
        f"{ok_s} ok · {err_s} err · {cmp_d['cancelled_at_shutdown']} cancel",
    ]))

    lines.extend(_kv_row("TTFT", [
        f"{st_c.dim('p50')} {st_c.grade_ms(lat['ttft_ms']['p50'], warn=1000, bad=3000)}",
        f"{st_c.dim('p90')} {st_c.grade_ms(lat['ttft_ms']['p90'], warn=2000, bad=5000)}",
        f"{st_c.dim('p99')} {st_c.grade_ms(lat['ttft_ms']['p99'], warn=2500, bad=6000)}",
        f"{st_c.dim('max')} {_fmt_num(lat['ttft_ms']['max'], suffix='ms')}",
    ]))
    reas = st.get("reasoning") if isinstance(st.get("reasoning"), dict) else None
    if reas and int(reas.get("reasoning_request_count") or 0) > 0:
        r_ttfa = reas.get("ttfa_ms") or {}
        r_think = reas.get("think_pct") or {}
        r_cnt = int(reas.get("reasoning_request_count") or 0)
        r_tot = int(cmp_d.get("completed_ok") or r_cnt)
        ans_cnt = int(r_ttfa.get("count") or 0)
        t_p50_s = _fmt_num(r_think.get("p50"), suffix="%")
        if ans_cnt <= 0:
            ttfa_parts = [
                st_c.wrap(f"n/a (0/{r_cnt} answered; hit max_tokens)", _YELLOW),
                f"Think {st_c.wrap(t_p50_s, _BOLD, _MAGENTA)} {st_c.dim(f'(p50, {r_cnt}/{r_tot} reqs)')}",
            ]
        else:
            ttfa_parts = [
                f"{st_c.dim('p50')} {st_c.grade_ms(r_ttfa.get('p50'), warn=2500, bad=8000)}",
                f"{st_c.dim('p99')} {st_c.grade_ms(r_ttfa.get('p99'), warn=5000, bad=15000)}",
            ]
            if ans_cnt < r_cnt:
                ttfa_parts.append(st_c.dim(f"({ans_cnt}/{r_cnt} answered)"))
            ttfa_parts.append(f"Think {st_c.wrap(t_p50_s, _BOLD, _MAGENTA)} {st_c.dim(f'(p50, {r_cnt}/{r_tot} reqs)')}")
        lines.extend(_kv_row("TTFA", ttfa_parts))
    lines.extend(_kv_row(step_label, [
        f"{st_c.dim('p50')} {st_c.grade_ms(step_lat['p50'], warn=45, bad=90)}",
        f"{st_c.dim('p90')} {st_c.grade_ms(step_lat['p90'], warn=90, bad=200)}",
        f"{st_c.dim('p99')} {st_c.grade_ms(step_lat['p99'], warn=200, bad=500)}",
        f"{st_c.dim('max')} {_fmt_num(step_lat['max'], suffix='ms')}",
    ]))
    lines.extend(_kv_row("Stalls", [
        f">100ms {lat['stalls']['gt_100ms']:,}",
        f">250ms {st_c.wrap(st250_txt, _BOLD, st_col)}",
        f">500ms {lat['stalls']['gt_500ms']:,}",
        f">1s {st_c.wrap(st1s_txt, _RED if lat['stalls']['gt_1000ms'] else _GREEN)} ({st_c.wrap(f'{st_pct:.1f}%', _BOLD, st_col)} stalled)",
    ]))
    lines.extend(_kv_row("Workload", [
        f"in {_fmt_num(cmp_d['avg_prompt_tokens'], digits=0)}",
        f"out {_fmt_num(cmp_d['avg_completion_tokens'], digits=0)}",
        f"cache {st_c.wrap(_fmt_num(cmp_d['reported_cache_hit_pct'], suffix='%'), _CYAN)}",
        f"early EOS {cmp_d['early_eos_pct']:.1f}%",
    ]))
    ol = st.get("open_loop")
    if isinstance(ol, dict) and ol:
        ol_ach = ol.get("achieved_rps")
        ol_tgt = ol.get("target_rps")
        ol_qw = ol.get("queue_wait_ms") or {}
        ol_cap = int(ol.get("cap_blocked_count") or 0)
        ach_txt = f"{float(ol_ach):.2f}" if ol_ach is not None else "-"
        tgt_txt = f"{float(ol_tgt):.2f}" if ol_tgt is not None else "-"
        ach_col = _YELLOW if (ol_ach is not None and ol_tgt and float(ol_ach) < float(ol_tgt) * 0.9) else _GREEN
        cap_s = st_c.wrap(str(ol_cap), _BOLD, _RED) if ol_cap else st_c.wrap("0", _GREEN)
        q50 = st_c.grade_ms(ol_qw.get("p50"), warn=50, bad=250)
        q99 = st_c.grade_ms(ol_qw.get("p99"), warn=250, bad=1000)
        lines.extend(_kv_row("Open-Loop", [
            f"achieved {st_c.wrap(ach_txt, _BOLD, ach_col)}/{tgt_txt} rps",
            f"queue p50 {q50} p99 {q99}",
            f"cap-blocked {cap_s}",
        ]))

    sanity = st.get("sanity") if isinstance(st.get("sanity"), dict) else None
    canary = artifact.get("canary") if isinstance(artifact.get("canary"), dict) and artifact.get("canary") else None
    if sanity and int(sanity.get("checked_count") or 0) > 0:
        clean_pct = float(sanity.get("clean_pct", 100.0))
        clean_col = _GREEN if clean_pct >= 99.0 else (_YELLOW if clean_pct >= 95.0 else _RED)
        loops_n = int(sanity.get("loop_count") or 0)
        garb_n = int(sanity.get("garbled_count") or 0)
        empty_n = int(sanity.get("empty_count") or 0)
        loops_s = st_c.wrap(f"{loops_n} loops", _BOLD, _RED) if loops_n else "0 loops"
        garb_s = st_c.wrap(f"{garb_n} garbled", _BOLD, _RED) if garb_n else "0 garbled"
        empty_s = st_c.wrap(f"{empty_n} empty", _BOLD, _RED) if empty_n else "0 empty"
        san_parts = [
            f"{st_c.wrap(f'{clean_pct:.1f}%', _BOLD, clean_col)} clean ({loops_s}, {garb_s}, {empty_s})"
            if not phone
            else f"{st_c.wrap(f'{clean_pct:.1f}%', _BOLD, clean_col)} clean",
        ]
        if phone:
            san_parts.append(f"{loops_s} · {garb_s} · {empty_s}")
        json_pct = _sanity_json_valid_pct(sanity)
        json_trunc = int(sanity.get("json_truncated_count") or 0)
        if json_pct is not None:
            json_s = st_c.grade_pct_high_good(json_pct, good=99.0, warn=95.0)
            trunc_s = st_c.dim(f" ({json_trunc} trunc)") if json_trunc else ""
            san_parts.append(f"JSON {json_s}{trunc_s}")
        elif json_trunc > 0:
            san_parts.append(f"JSON {st_c.wrap(f'n/a ({json_trunc} trunc)', _YELLOW)}")
        tool_pct = _sanity_tool_valid_pct(sanity)
        tool_trunc = int(sanity.get("tool_truncated_count") or 0)
        tool_leak = int(sanity.get("tool_leak_count") or 0)
        if tool_pct is not None:
            tool_s = st_c.grade_pct_high_good(tool_pct, good=99.0, warn=95.0)
            t_trunc_s = st_c.dim(f" ({tool_trunc} trunc)") if tool_trunc else ""
            san_parts.append(f"Tools {tool_s}{t_trunc_s}")
        elif tool_trunc > 0:
            san_parts.append(f"Tools {st_c.wrap(f'n/a ({tool_trunc} trunc)', _YELLOW)}")
        if tool_leak > 0:
            leak_word = "tag leak" if tool_leak == 1 else "tag leaks"
            san_parts.append(st_c.wrap(f"{tool_leak} {leak_word}", _BOLD, _RED))
        if canary is not None:
            can_lbl, can_ok = _format_canary_label(canary)
            can_s = st_c.wrap(can_lbl, _BOLD, _GREEN if can_ok else _RED)
            san_parts.append(f"Canary {can_s}")
        lines.extend(_kv_row("Sanity", san_parts))
    elif canary is not None:
        can_lbl, can_ok = _format_canary_label(canary)
        can_s = st_c.wrap(can_lbl, _BOLD, _GREEN if can_ok else _RED)
        lines.extend(_kv_row("Canary", [can_s]))

    ar = st.get("abort_resilience") if isinstance(st.get("abort_resilience"), dict) else None
    if ar and int(ar.get("aborted_count") or 0) > 0:
        ab_cnt = int(ar.get("aborted_count") or 0)
        ab_pre = int(ar.get("prefill_aborts") or 0)
        ab_dec = int(ar.get("decode_aborts") or 0)
        surv_err_pct = float(ar.get("surviving_error_rate_pct") or 0.0)
        post_slots = ar.get("post_drain_active_slots")
        leak = bool(ar.get("leak_suspected"))
        err_s_ab = st_c.grade_pct_low_good(surv_err_pct, warn=0.5, bad=2.0)
        ab_parts = [
            f"{st_c.bold(str(ab_cnt))} intentional ({ab_pre} prefill, {ab_dec} decode)",
            f"surviving err {err_s_ab}",
        ]
        if post_slots is not None:
            badge_txt = st_c.wrap("[LEAK SUSPECTED]", _BOLD, _RED) if leak else st_c.wrap("[NO LEAK]", _BOLD, _GREEN)
            ab_parts.append(f"post-drain active {st_c.bold(str(post_slots))} {badge_txt}")
        lines.extend(_kv_row("Aborts", ab_parts))

    # Multi-Repeat Summary (when --repeats > 1 or --discard-first)
    rep = artifact.get("repeats")
    if isinstance(rep, dict) and (int(rep.get("count") or 0) > 1 or bool(rep.get("discarded_first"))):
        rep_n = int(rep.get("count") or len(rep.get("trials") or []) or 1)
        rep_idx = rep.get("representative_index")
        rep_agg = rep.get("aggregate") if isinstance(rep.get("aggregate"), dict) else {}
        lines.append("")
        if rep_n > 1:
            idx_note = f", rep #{rep_idx}" if rep_idx is not None else ""
            lines.append(st_c.section(f"Multi-Repeat Summary (n={rep_n}, median [min..max]{idx_note})"))
            out_rng = _fmt_med_range(rep_agg.get("output_tok_s"), suffix=" tok/s")
            usr_rng = _fmt_med_range(rep_agg.get("user_p50_tok_s"), suffix=" tok/s")
            t50_rng = _fmt_med_range(rep_agg.get("ttft_p50_ms"), suffix="ms")
            t99_rng = _fmt_med_range(rep_agg.get("ttft_p99_ms"), suffix="ms")
            stl_rng = _fmt_med_range(rep_agg.get("stalled_pct"), suffix="%")
            slo_rng = _fmt_med_range(rep_agg.get("slo_goodput_pct"), suffix="%")
            ple_rng = _fmt_med_range(rep_agg.get("ple_wait_pct"), suffix="%")

            row1_parts: list[str] = []
            if out_rng:
                row1_parts.append(f"{st_c.dim('Output')} {st_c.wrap(out_rng, _BOLD, _GREEN)}")
            if usr_rng:
                row1_parts.append(f"{st_c.dim('Per-User p50')} {st_c.wrap(usr_rng, _BOLD, _BRIGHT_CYAN)}")
            if row1_parts:
                lines.extend(_wrap_parts("  ", row1_parts, width=bar_w, sep=dot_sep, cont_indent="  "))

            row2_parts: list[str] = []
            if t50_rng:
                row2_parts.append(f"{st_c.dim('TTFT p50')} {st_c.bold(t50_rng)}")
            if t99_rng:
                row2_parts.append(f"{st_c.dim('TTFT p99')} {st_c.bold(t99_rng)}")
            if row2_parts:
                lines.extend(_wrap_parts("  ", row2_parts, width=bar_w, sep=dot_sep, cont_indent="  "))

            row3_parts: list[str] = []
            if stl_rng:
                row3_parts.append(f"{st_c.dim('Stalls')} {st_c.bold(stl_rng)}")
            if slo_rng:
                row3_parts.append(f"{st_c.dim('SLO')} {st_c.bold(slo_rng)}")
            if ple_rng:
                row3_parts.append(f"{st_c.dim('PLE wait')} {st_c.bold(ple_rng)}")
            if row3_parts:
                lines.extend(_wrap_parts("  ", row3_parts, width=bar_w, sep=dot_sep, cont_indent="  "))
        else:
            lines.append(st_c.section("Multi-Repeat Summary (n=1, Run 1 discarded)"))

        if rep.get("discarded_first"):
            ds = rep.get("discarded_summary") if isinstance(rep.get("discarded_summary"), dict) else {}
            if ds:
                d_parts: list[str] = []
                if ds.get("output_tok_s") is not None:
                    d_parts.append(f"{_fmt_num(ds.get('output_tok_s'))} tok/s")
                if ds.get("stalled_pct") is not None:
                    d_parts.append(f"{_fmt_num(ds.get('stalled_pct'))}% stalled")
                if ds.get("ple_wait_pct") is not None:
                    d_parts.append(f"PLE {_fmt_num(ds.get('ple_wait_pct'))}%")
                if d_parts:
                    lines.extend(_wrap_parts(f"  {st_c.dim('Discarded Run 1:')} ", [st_c.dim(p) for p in d_parts], width=bar_w, sep=st_c.dim(", "), cont_indent="    "))
                else:
                    lines.append(f"  {st_c.dim('Discarded Run 1: cold-cache warmup pass excluded')}")
            else:
                lines.append(f"  {st_c.dim('Discarded Run 1: cold-cache warmup pass excluded')}")

    # Per-Traffic-Class Breakdown (Terminal & Phone Friendly!)
    if st.get("by_class"):
        lines.append("")
        lines.append(st_c.section("Per-Traffic-Class"))
        for cname, cdata in st["by_class"].items():
            c_usr = (cdata.get("user_tok_s") or {}).get("p50")
            c_step = cdata.get("burst_gap_ms") if (cdata.get("burst_gap_ms") or {}).get("count") else cdata["itl_ms"]
            hdr_c_parts = [
                st_c.cls_name(cname),
                f"ok={cdata['completed']}",
                f"in={_fmt_num(cdata['avg_prompt_tokens'], digits=0)}",
                f"out={_fmt_num(cdata['avg_completion_tokens'], digits=0)}",
                f"cache={st_c.wrap(_fmt_num(cdata['cache_hit_pct'], suffix='%'), _CYAN)}",
                f"usr={st_c.wrap(_fmt_num(c_usr, suffix='/s'), _BRIGHT_CYAN)}",
            ]
            lines.extend(_wrap_parts("  ", hdr_c_parts, width=bar_w, sep=dot_sep, cont_indent="    "))
            lat_c_parts = [
                f"TTFT p50 {st_c.grade_ms(cdata['ttft_ms']['p50'], warn=1000, bad=3000)} p99 {st_c.grade_ms(cdata['ttft_ms']['p99'], warn=2500, bad=6000)}",
                f"Gap p50 {st_c.grade_ms(c_step['p50'], warn=45, bad=90)} p99 {st_c.grade_ms(c_step['p99'], warn=200, bad=500)}",
            ]
            lines.extend(_wrap_parts("    ", lat_c_parts, width=bar_w, sep=pipe_sep, cont_indent="    "))

    # Rolling Checkpoints
    checkpoints = st.get("checkpoints") or []
    if checkpoints:
        lines.append("")
        lines.append(st_c.section("Rolling Checkpoints (Interval vs Cumulative)"))
        for cp in checkpoints:
            kv = (cp.get("flare") or {}).get("avg_kv_pct")
            cp_int = f"{cp['interval_output_tok_s']:.1f}"
            cp_cum = f"{cp['cumulative_output_tok_s']:.1f}"
            cp_parts = [
                f"int={st_c.wrap(cp_int, _GREEN)} cum={st_c.wrap(cp_cum, _BRIGHT_CYAN)}/s",
                f"TTFT50={_fmt_num(cp['interval_ttft_p50_ms'], suffix='ms')}",
                f"st={cp['interval_stalls_gt_250ms']}",
            ]
            if kv is not None:
                cp_parts.append(f"KV={kv:.0f}%")
            cp_lbl = f"{cp['label']:<9}"
            lines.extend(_wrap_parts(f"  {st_c.wrap(cp_lbl, _CYAN)} ", cp_parts, width=bar_w, sep=dot_sep, cont_indent="    "))
        stab = st.get("stability")
        if isinstance(stab, dict) and stab.get("checkpoint_count"):
            g = str(stab.get("grade") or "-")
            g_col = _GREEN if g == "STEADY" else (_YELLOW if g == "DRIFT" else _RED)
            fl = float(stab.get("first_to_last_pct") or 0.0)
            fl_sign = "+" if fl >= 0 else ""
            lines.extend(_kv_row("Stability", [
                f"{st_c.wrap(f'[{g}]', _BOLD, g_col)} {_fmt_num(stab.get('min_tok_s'))}–{_fmt_num(stab.get('max_tok_s'))} tok/s ({stab['checkpoint_count']}x)",
                f"1st→last {fl_sign}{fl:.1f}%",
                f"CV {stab.get('cv_pct', 0.0):.1f}%",
            ]))

    # Flare Helios Internal Telemetry (compact & strictly width-wrapped)
    tel = st.get("telemetry") or {}
    if tel.get("engine_detected") == "flare" and tel.get("summary"):
        fs = tel["summary"]
        lines.append("")
        lines.append(st_c.section("Flare Helios Internals (Window Delta)"))
        act_s = f"{fs['avg_active_slots']:.1f}"
        pend_s = f"{fs['avg_pending_queue']:.1f}"
        gen_s = f"{fs['server_generated_tok_s']:,.1f} tok/s"
        reuse_s = f"{fs['prefix_reuse_pct']:.1f}%"
        acc_pct = fs["draft_acceptance_rate"] * 100.0 if fs["draft_acceptance_rate"] is not None else None
        alloc_kv = fs.get("avg_kv_allocated_pct", fs.get("avg_kv_occupancy_pct"))
        peak_alloc_kv = fs.get("peak_kv_allocated_pct", fs.get("peak_kv_occupancy_pct"))
        cached_tail = fs.get("avg_kv_cached_tail_pct", fs.get("avg_cached_kv_pct"))
        cap_s = _fmt_compact_tokens(fs.get("total_kv_token_capacity"))
        wall_ple_note = f"({fs['ple_readiness_wait_pct_of_wall']:.2f}% wall)"

        lines.extend(_kv_row("Slots", [
            f"active {st_c.bold(act_s)} (max {fs['max_active_slots']})",
            f"pending {st_c.wrap(pend_s, _RED if fs['avg_pending_queue'] >= 1 else _GREEN)} (max {fs['max_pending_queue']})",
        ]))
        lines.extend(_kv_row("GPU / PLE", [
            f"GPU {st_c.grade_pct_high_good(fs['gpu_busy_pct'], good=80, warn=65)}",
            f"PLE wait {st_c.grade_pct_low_good(fs['ple_readiness_wait_pct_of_gpu'], warn=5, bad=12)} {st_c.dim(wall_ple_note)}",
        ]))
        lines.extend(_kv_row("Decode/MTP", [
            f"srv {st_c.wrap(gen_s, _GREEN)}",
            f"batch {_fmt_num(fs['avg_batch_per_verify_step'])}",
            f"accept {st_c.wrap(_fmt_num(acc_pct, suffix='%'), _BRIGHT_CYAN)}",
            f"{_fmt_num(fs['tokens_per_verify_round'])} tok/rd",
        ]))
        kv_f_parts = [
            f"alloc {st_c.grade_pct_low_good(alloc_kv, warn=92, bad=98)} (peak {st_c.grade_pct_low_good(peak_alloc_kv, warn=95, bad=99)})",
        ]
        if cached_tail is not None:
            kv_f_parts.append(f"cache tails {st_c.wrap(f'{cached_tail:.1f}%', _CYAN)}")
        kv_f_parts.extend([
            f"cap {cap_s} tok",
            f"reuse {st_c.wrap(reuse_s, _CYAN)}",
            f"host hits {fs['host_hits']}",
        ])
        lines.extend(_kv_row("KV Pool", kv_f_parts))

        # Deep Helios Prometheus diff profile: Wall-Time Budget, Speculative Matrix, KV/Selene Forensics
        prom_prof = tel.get("prom_profile") if isinstance(tel.get("prom_profile"), dict) else {}
        wb = prom_prof.get("wall_budget") if isinstance(prom_prof.get("wall_budget"), dict) else None
        if wb:
            wb_parts: list[str] = []
            dec_pct_s = f"{float(wb.get('decode_spec_gpu_pct') or 0.0):.1f}%"
            pf_pct_s = f"{float(wb.get('prefill_other_gpu_pct') or 0.0):.1f}%"
            if wb.get("has_spec_gpu_split"):
                wb_parts.append(f"Decode {st_c.wrap(dec_pct_s, _GREEN)}")
                wb_parts.append(f"Prefill/Oth {st_c.wrap(pf_pct_s, _CYAN)}")
            else:
                wb_parts.append(f"GPU {st_c.wrap(pf_pct_s, _GREEN)}")
            if float(wb.get("ple_readiness_wait_pct") or 0.0) > 0.0:
                wb_parts.append(f"PLE {st_c.grade_pct_low_good(wb.get('ple_readiness_wait_pct'), warn=5, bad=12)}")
            wb_parts.append(f"Host {st_c.grade_pct_low_good(wb.get('host_bubble_pct'), warn=20, bad=35)}")
            sp_pct = wb.get("scheduler_probe_pct_of_sched")
            if sp_pct is not None and float(sp_pct) >= 1.0:
                wb_parts.append(f"Probe {st_c.grade_pct_low_good(sp_pct, warn=5, bad=10)}")
            lines.extend(_kv_row("Budget", wb_parts))

        eng_d = prom_prof.get("engram") if isinstance(prom_prof.get("engram"), dict) else None
        if eng_d and int(eng_d.get("disk_reads") or 0) > 0:
            ws_txt = f" ({eng_d['wait_share_pct']:.0f}%)" if eng_d.get("wait_share_pct") is not None else ""
            lines.extend(_kv_row("Engram", [
                f"{eng_d['disk_reads']:,} reads ({eng_d['disk_mb']:.1f}MB)",
                f"plan {eng_d['plan_ms']:.0f}ms",
                f"wait {eng_d['wait_ms']:.0f}ms{ws_txt}",
                f"copy {eng_d['complete_ms']:.0f}ms",
            ]))

        kv_p = prom_prof.get("kv_cache") if isinstance(prom_prof.get("kv_cache"), dict) else None
        if kv_p:
            kv_deep: list[str] = []
            pre_n = int(kv_p.get("preemptions") or 0)
            if pre_n > 0:
                kv_deep.append(f"preempts {st_c.wrap(str(pre_n), _BOLD, _RED)}")
            if kv_p.get("snapshot_backing_pct") is not None and float(kv_p["snapshot_backing_pct"]) >= 1.0:
                kv_deep.append(f"snap-back {st_c.grade_pct_low_good(kv_p['snapshot_backing_pct'], warn=35, bad=55)}")
            if kv_p.get("gpu_hit_rate_pct") is not None and int(kv_p.get("cache_lookups") or 0) > 0:
                kv_deep.append(f"GPU hits {kv_p['cache_hits']:,}/{kv_p['cache_lookups']:,} ({kv_p['gpu_hit_rate_pct']:.0f}%)")
            if kv_p.get("checkpoint_skips"):
                sk_str = ",".join(f"{k}={v}" for k, v in sorted(kv_p["checkpoint_skips"].items()))
                kv_deep.append(f"skips {st_c.wrap(sk_str, _YELLOW)}")
            if kv_p.get("eviction_churn_ratio") is not None and int(kv_p.get("snapshot_evictions") or 0) > 0:
                kv_deep.append(f"evict/pub {kv_p['eviction_churn_ratio']:.2f}x")
            if kv_deep:
                lines.extend(_kv_row("KV Deep", kv_deep))

        hc_p = prom_prof.get("host_cache") if isinstance(prom_prof.get("host_cache"), dict) else None
        if hc_p:
            hc_parts: list[str] = []
            r_tiers = hc_p.get("restores_by_tier") or {}
            if r_tiers:
                hc_parts.append("restores " + "/".join(f"{k}:{v}" for k, v in sorted(r_tiers.items())))
            lo_p = hc_p.get("lookup_outcomes") or {}
            if lo_p.get("cost_rejected"):
                hc_parts.append(f"cost-rej {st_c.wrap(str(lo_p['cost_rejected']), _YELLOW)}")
            if hc_p.get("outbound_gbs") or hc_p.get("inbound_gbs"):
                ob = f"{hc_p['outbound_gbs']:.1f}" if hc_p.get("outbound_gbs") else "-"
                ib = f"{hc_p['inbound_gbs']:.1f}" if hc_p.get("inbound_gbs") else "-"
                hc_parts.append(f"DMA out {ob} / in {ib} GB/s")
            cd_p = hc_p.get("codec") if isinstance(hc_p.get("codec"), dict) else None
            if cd_p and cd_p.get("compression_ratio"):
                hc_parts.append(f"codec {cd_p['compression_ratio']:.2f}x ({cd_p.get('placement')})")
            if hc_parts:
                lines.extend(_kv_row("Selene", hc_parts))

        spec_cells = (
            flare_synth.get("merged_spec_cells")
            if (flare_synth and flare_synth.get("merged_spec_cells"))
            else ((prom_prof.get("speculative") or {}).get("cells") or [])
        )
        spec_depths = (
            flare_synth.get("merged_spec_depths")
            if (flare_synth and flare_synth.get("merged_spec_depths"))
            else ((prom_prof.get("speculative") or {}).get("by_depth") or [])
        )
        if spec_cells or spec_depths:
            lines.append("")
            lines.append(st_c.section("Speculative Decode (Batch × Width & Depth)"))
            for cell in spec_cells[:8]:
                b_tag = f"B={cell['batch']:<2} w={cell['width']:<2}"
                c_parts = [
                    f"{_fmt_num(cell.get('ms_per_step'), digits=1, suffix='ms')}/st",
                    f"{_fmt_num(cell.get('tok_per_step'), digits=1)} tok/st",
                    f"{st_c.wrap(_fmt_num(cell.get('tok_per_s'), digits=0, suffix='/s'), _GREEN)}",
                ]
                if cell.get("accept_pct") is not None:
                    acc_c_s = f"{float(cell['accept_pct']):.0f}%"
                    c_parts.append(f"acc {st_c.wrap(acc_c_s, _BRIGHT_CYAN)}")
                c_parts.append(st_c.dim(f"({cell['rounds']:,}x)"))
                lines.extend(_wrap_parts(f"  {st_c.bold(b_tag)} ", c_parts, width=bar_w, sep=dot_sep, cont_indent="    "))
            if spec_depths:
                d_parts: list[str] = []
                for dp in spec_depths[:8]:
                    tot_a = dp.get("total_accept_pct")
                    if tot_a is None:
                        continue
                    sub_b: list[str] = []
                    if dp.get("mtp_accept_pct") is not None and dp.get("copy_accept_pct") is not None:
                        sub_b.append(f"m{dp['mtp_accept_pct']:.0f}/c{dp['copy_accept_pct']:.0f}")
                    sub_s = f"({sub_b[0]})" if sub_b else ""
                    d_parts.append(f"d{dp['depth']}={st_c.wrap(f'{tot_a:.0f}%', _CYAN)}{st_c.dim(sub_s)}")
                if d_parts:
                    lines.extend(_kv_row("Depths", d_parts))
    elif (
        tel.get("engine_detected") in _NON_FLARE_INTERNALS_TITLES
        and isinstance(tel.get("summary"), dict)
        and tel["summary"]
    ):
        gs = tel["summary"]
        slot_parts: list[str] = []
        if gs.get("avg_running") is not None:
            run_txt = f"running {st_c.bold(_fmt_num(gs['avg_running']))}"
            if gs.get("max_running") is not None:
                max_r = gs["max_running"]
                max_r_s = str(int(round(max_r))) if float(max_r).is_integer() else _fmt_num(max_r)
                run_txt += f" (max {max_r_s})"
            slot_parts.append(run_txt)
        elif gs.get("max_running") is not None:
            max_r = gs["max_running"]
            max_r_s = str(int(round(max_r))) if float(max_r).is_integer() else _fmt_num(max_r)
            slot_parts.append(f"running max {st_c.bold(max_r_s)}")

        if gs.get("avg_waiting") is not None:
            w_val = float(gs["avg_waiting"])
            wait_txt = f"waiting {st_c.wrap(_fmt_num(w_val), _RED if w_val >= 1.0 else _GREEN)}"
            if gs.get("max_waiting") is not None:
                max_w = gs["max_waiting"]
                max_w_s = str(int(round(max_w))) if float(max_w).is_integer() else _fmt_num(max_w)
                wait_txt += f" (max {max_w_s})"
            slot_parts.append(wait_txt)
        elif gs.get("max_waiting") is not None:
            max_w = gs["max_waiting"]
            max_w_s = str(int(round(max_w))) if float(max_w).is_integer() else _fmt_num(max_w)
            slot_parts.append(f"waiting max {max_w_s}")

        kv_parts: list[str] = []
        if gs.get("avg_kv_usage_pct") is not None:
            kv_txt = f"KV {st_c.grade_pct_low_good(gs['avg_kv_usage_pct'], warn=85, bad=95)}"
            if gs.get("peak_kv_usage_pct") is not None:
                kv_txt += f" (peak {st_c.grade_pct_low_good(gs['peak_kv_usage_pct'], warn=90, bad=98)})"
            kv_parts.append(kv_txt)
        elif gs.get("peak_kv_usage_pct") is not None:
            kv_parts.append(f"KV peak {st_c.grade_pct_low_good(gs['peak_kv_usage_pct'], warn=90, bad=98)}")

        if gs.get("prefix_cache_hit_pct") is not None:
            hit_txt = st_c.wrap(_fmt_num(gs["prefix_cache_hit_pct"], suffix="%"), _CYAN)
            kv_parts.append(f"prefix hit {hit_txt}")

        if slot_parts or kv_parts:
            lines.append("")
            lines.append(st_c.section(_NON_FLARE_INTERNALS_TITLES[tel["engine_detected"]]))
            if slot_parts:
                lines.extend(_kv_row("Slots", slot_parts))
            if kv_parts:
                lines.extend(_kv_row("KV Cache", kv_parts))

    # Combined Diagnostics & Bottleneck Findings (one compact block)
    all_diags: list[dict[str, Any]] = list(st.get("client_diagnostics") or [])
    if tel.get("diagnostics"):
        all_diags.extend(tel["diagnostics"])
    sanity_issues = list((sanity.get("sample_issues") or [])[:3]) if sanity else []
    if all_diags or sanity_issues:
        lines.append("")
        lines.append(st_c.section("Workload Diagnostics"))
        for d in all_diags:
            prio_d = str(d.get("priority") or "").upper()
            if prio_d in ("P0", "P1", "P2", "OK"):
                p_col = _RED if prio_d == "P0" else (_YELLOW if prio_d == "P1" else (_CYAN if prio_d == "P2" else _GREEN))
                b_tok = st_c.wrap(f"[{prio_d:<2}]", _BOLD, p_col)
            else:
                b_tok = st_c.badge(d["severity"])
            msg_txt = str(d["message"])
            if d.get("hint"):
                msg_txt = f"{msg_txt} Next: {d['hint']}"
            lines.extend(_wrap_finding(b_tok, d["area"], msg_txt, width=bar_w, st_c=st_c))
        for iss in sanity_issues:
            if not isinstance(iss, dict):
                continue
            req_id = str(iss.get("request_id") or "?")
            cls_s = str(iss.get("class") or "")
            tags = ", ".join(str(x) for x in (iss.get("issues") or [])) or "issue"
            raw_exc = str(iss.get("excerpt") or "").replace("\r", " ").replace("\n", " ").strip()
            if len(raw_exc) > 64:
                raw_exc = raw_exc[:61] + "..."
            cls_part = f"/{cls_s}" if cls_s else ""
            exc_part = f': "{raw_exc}"' if raw_exc else ""
            lines.extend(_wrap_finding(st_c.wrap("!", _BOLD, _YELLOW), "sanity", f"[{req_id}{cls_part}] {tags}{exc_part}", width=bar_w, st_c=st_c))

    if cmp_d.get("sample_errors"):
        lines.append("")
        lines.append(st_c.section("Sample Errors"))
        for err in cmp_d["sample_errors"]:
            for idx_e, chunk in enumerate(textwrap.wrap(str(err), width=max(24, bar_w - 4))):
                lead_e = f"  {st_c.wrap('✗', _RED)} " if idx_e == 0 else "    "
                lines.append(f"{lead_e}{chunk}")

    sv_sec = artifact.get("stress_verdict") if isinstance(artifact.get("stress_verdict"), dict) else None
    if sv_sec is not None:
        lines.append("")
        lines.append(st_c.section("Chaos Stress Survival & Leak Audit"))
        sv_v = str(sv_sec.get("verdict") or "SURVIVED")
        sv_lbl = sv_v.replace("_", " ")
        sv_col = _GREEN if sv_v == "SURVIVED" else (_YELLOW if sv_v == "WARN" else _RED)
        sv_cnt = sv_sec.get("summary_counts") or {}
        sv_head_detail = (
            f"{int(sv_cnt.get('passed') or 0)}/{int(sv_cnt.get('total_checks') or 0)} checks passed · "
            f"{int(sv_cnt.get('total_requests_ok') or 0):,} ok · "
            f"{int(sv_cnt.get('total_client_aborts') or 0):,} aborts · "
            f"{int(sv_cnt.get('total_unexpected_errors') or 0):,} err"
        )
        sv_badge = st_c.wrap(f"[{sv_lbl}]", _BOLD, sv_col)
        lines.extend(_wrap_finding(sv_badge, "verdict", sv_head_detail, width=bar_w, st_c=st_c))
        sv_prof = str(sv_sec.get("profile_summary") or "").strip()
        if sv_prof:
            for pi, pchunk in enumerate(textwrap.wrap(f"Auto-sized: {sv_prof}", width=max(20, bar_w - 2))):
                lines.append("  " + st_c.dim(pchunk))
        for chk in sv_sec.get("checks") or []:
            if not isinstance(chk, dict):
                continue
            cst = str(chk.get("status") or "PASS").upper()
            ccol = _GREEN if cst == "PASS" else (_YELLOW if cst == "WARN" else _RED)
            cbadge = st_c.wrap(f"[{cst:<4}]", _BOLD, ccol)
            lines.extend(
                _wrap_finding(
                    cbadge,
                    str(chk.get("name") or "check"),
                    str(chk.get("detail") or ""),
                    width=bar_w,
                    st_c=st_c,
                )
            )

    # Compact, screenshot-ready Summary Card at the bottom of the final page
    lines.append("")
    lines.extend(_format_share_card(artifact, st_c=st_c, width=bar_w))

    return "\n".join(lines)


def _format_share_card(
    artifact: dict[str, Any],
    *,
    st_c: _Style,
    width: int,
) -> list[str]:
    """Render a compact, easy-to-crop summary box at the bottom of a single-run report."""
    meta = artifact["meta"]
    cfg = artifact["config"]
    st = artifact["primary"]
    tp = st["throughput"]
    lat = st["latency"]
    cmp_d = st["comparability"]
    usr = tp.get("user_decode_tok_s") or {}

    card_w = min(76, max(44, width))
    inner = card_w - 4  # "│ " + content + " │"

    def _box_row(content: str) -> str:
        clipped = ansi_truncate(content, inner)
        pad = max(0, inner - ansi_visible_len(clipped))
        return f"{st_c.dim('│')} {clipped}{' ' * pad} {st_c.dim('│')}"

    def _box_sep() -> str:
        return st_c.dim("├" + "─" * (card_w - 2) + "┤")

    model_s = str(meta.get("model") or "")
    label_s = str(meta.get("label") or "")
    eng_s = str(meta.get("engine_detected") or "unknown").upper()
    scen_s = str(cfg.get("scenario_name") or "")
    mode_s = str(cfg.get("mode") or "")
    stages = artifact.get("stages") or []
    rep = artifact.get("repeats") if isinstance(artifact.get("repeats"), dict) else {}
    rep_n = int(rep.get("count") or 0)
    rep_tag_plain = f" (n={rep_n} med)" if rep_n > 1 else ""
    rep_tag_styled = f" {st_c.dim(f'(n={rep_n} med)')}" if rep_n > 1 else ""

    # Avoid duplicating "engine:model" when label is just the auto-generated default
    auto_lbl = f"{str(meta.get('engine_detected') or '').lower()}:{model_s}"
    if label_s and label_s.lower() != auto_lbl.lower() and label_s != model_s:
        id_plain = f"{label_s} ({model_s})" if model_s else label_s
        id_part = f"{st_c.bold(label_s)} {st_c.dim('(' + model_s + ')')}" if model_s else st_c.bold(label_s)
    else:
        id_plain = model_s or label_s
        id_part = st_c.bold(id_plain)

    eng_col = _BRIGHT_CYAN if eng_s == "FLARE" else _GREEN
    is_partial = bool(artifact.get("stopped_early") or st.get("stopped_early"))
    partial_tag_plain = " PARTIAL" if is_partial else ""
    partial_tag_styled = f" {st_c.wrap('PARTIAL', _BOLD, _YELLOW)}" if is_partial else ""
    mat_card = artifact.get("matrix") if isinstance(artifact.get("matrix"), dict) and artifact.get("matrix") else None
    if len(stages) > 1 or mat_card is not None:
        inline_title_plain = f"tokbench · {id_plain} · {scen_s} · {eng_s}{rep_tag_plain}{partial_tag_plain}"
        inline_title = (
            f"{st_c.wrap('tokbench', _BOLD, _WHITE)} {st_c.dim('·')} {id_part} "
            f"{st_c.dim('·')} {st_c.wrap(scen_s, _CYAN)} {st_c.dim('·')} {st_c.wrap(eng_s, _BOLD, eng_col)}{rep_tag_styled}{partial_tag_styled}"
        )
        hdr = f"{id_part}  {st_c.dim('·')}  {st_c.wrap(scen_s, _CYAN)}  {st_c.dim('·')}  {st_c.wrap(eng_s, _BOLD, eng_col)}{partial_tag_styled}"
    else:
        ol_hdr = st.get("open_loop") if isinstance(st.get("open_loop"), dict) else None
        if ol_hdr and ol_hdr.get("achieved_rps") is not None and (ol_hdr.get("target_rps") or cfg.get("rps") or st.get("target_rps")):
            ol_t = float(ol_hdr.get("target_rps") or cfg.get("rps") or st.get("target_rps"))
            conc_tag = f"{float(ol_hdr['achieved_rps']):.1f}/{ol_t:g} rps"
        elif mode_s == "open-loop":
            conc_tag = f"{cfg.get('rps') or st.get('target_rps')} rps"
        else:
            min_c_cfg = cfg.get("min_concurrency")
            if isinstance(min_c_cfg, int) and 0 < min_c_cfg < int(st["concurrency"]):
                conc_tag = f"C={min_c_cfg}-{st['concurrency']}"
            else:
                conc_tag = f"C={st['concurrency']}"
        planned_s = st.get("planned_measure_seconds") or cfg.get("duration_seconds")
        win_s = (
            f"{float(st.get('measure_seconds') or 0):.0f}s/{float(planned_s):.0f}s"
            if is_partial and planned_s
            else f"{float(st.get('measure_seconds') or 0):.0f}s"
        )
        inline_title_plain = f"tokbench · {id_plain} · {scen_s} ({conc_tag}) · {eng_s} ({win_s}){rep_tag_plain}{partial_tag_plain}"
        inline_title = (
            f"{st_c.wrap('tokbench', _BOLD, _WHITE)} {st_c.dim('·')} {id_part} "
            f"{st_c.dim('·')} {st_c.wrap(scen_s, _CYAN)} ({conc_tag}) "
            f"{st_c.dim('·')} {st_c.wrap(eng_s, _BOLD, eng_col)} {st_c.dim('(' + win_s + ')')}{rep_tag_styled}{partial_tag_styled}"
        )
        hdr = (
            f"{id_part}  {st_c.dim('·')}  {st_c.wrap(scen_s, _CYAN)} ({conc_tag})  "
            f"{st_c.dim('·')}  {st_c.wrap(eng_s, _BOLD, eng_col)}  "
            f"{st_c.dim('·')}  {st_c.dim(win_s)}{partial_tag_styled}"
        )

    out: list[str] = []
    if len(inline_title_plain) <= card_w - 6:
        top_fill = max(1, card_w - len(inline_title_plain) - 5)
        out.append(st_c.dim("╭─ ") + inline_title + st_c.dim(" " + "─" * top_fill + "╮"))
    else:
        title_txt = f"tokbench{rep_tag_plain}"
        top_fill = max(2, card_w - len(title_txt) - 5)
        out.append(st_c.dim("╭─ ") + st_c.wrap("tokbench", _BOLD, _WHITE) + rep_tag_styled + st_c.dim(" " + "─" * top_fill + "╮"))
        if ansi_visible_len(hdr) <= inner:
            out.append(_box_row(hdr))
        else:
            if len(stages) > 1 or mat_card is not None:
                out.append(_box_row(f"{id_part} {st_c.dim('·')} {st_c.wrap(eng_s, _BOLD, eng_col)}{partial_tag_styled}"))
                out.append(_box_row(st_c.wrap(scen_s, _CYAN)))
            else:
                out.append(_box_row(f"{id_part} {st_c.dim('·')} {st_c.wrap(eng_s, _BOLD, eng_col)} {st_c.dim('(' + win_s + ')')}{partial_tag_styled}"))
                out.append(_box_row(f"{st_c.wrap(scen_s, _CYAN)} ({conc_tag})"))

    meta_parts: list[str] = []
    hw_tag = str(meta.get("hardware") or "").strip()
    notes_tag = str(meta.get("notes") or "").strip()
    if hw_tag:
        meta_parts.append(hw_tag)
    if notes_tag:
        meta_parts.append(notes_tag)
    if meta_parts:
        out.append(_box_row(st_c.dim(" · ".join(meta_parts))))

    if mat_card is not None:
        peaks = mat_card.get("peaks") or {}
        su_v = peaks.get("single_user_decode_tok_s")
        su_c = str(peaks.get("single_user_context") or "").strip()
        ag_v = peaks.get("aggregate_decode_tok_s")
        ag_c = str(peaks.get("aggregate_cell") or "").strip()
        pf_v = peaks.get("cold_prefill_tok_s")
        pf_c = str(peaks.get("cold_prefill_context") or "").strip()

        m_ctxs_c = _matrix_ctx_pairs(mat_card)
        m_concs_c = [int(c) for c in (mat_card.get("concurrencies") or []) if isinstance(c, (int, float)) and int(c) > 0]
        su_txt = f"{_fmt_num(su_v)} tok/s" + (f" ({su_c})" if su_c else "") if su_v is not None else "-"
        ag_txt = f"{_fmt_num(ag_v)} tok/s" + (f" ({ag_c})" if ag_c else "") if ag_v is not None else "-"
        pf_txt = f"{_fmt_num(pf_v, digits=0)} tok/s" + (f" ({pf_c})" if pf_c else "") if pf_v is not None else "-"
        grid_txt = f"{len(m_ctxs_c)} contexts × {len(m_concs_c)} concurrencies"

        if card_w >= 68:
            left_mw = 36 if card_w >= 78 else 32

            def _mpair(lbl_l: str, val_l: str, lbl_r: str, val_r: str) -> str:
                l_txt = f"{st_c.dim(f'{lbl_l:<10}')} {val_l}"
                l_pad = max(1, left_mw - ansi_visible_len(l_txt))
                r_txt = f"{st_c.dim(f'{lbl_r:<9}')} {val_r}"
                return f"{l_txt}{' ' * l_pad}{st_c.dim('│')}  {r_txt}"

            out.append(
                _box_row(
                    _mpair(
                        "Peak C=1",
                        st_c.wrap(su_txt, _BOLD, _BRIGHT_CYAN),
                        "Peak Agg",
                        st_c.wrap(ag_txt, _BOLD, _GREEN),
                    )
                )
            )
            out.append(
                _box_row(
                    _mpair(
                        "Prefill",
                        st_c.wrap(pf_txt, _BOLD, _CYAN),
                        "Grid",
                        st_c.bold(grid_txt),
                    )
                )
            )
        else:
            out.append(_box_row(f"{st_c.dim('Peak C=1 ')} {st_c.wrap(su_txt, _BOLD, _BRIGHT_CYAN)}"))
            out.append(_box_row(f"{st_c.dim('Peak Agg ')} {st_c.wrap(ag_txt, _BOLD, _GREEN)}"))
            out.append(_box_row(f"{st_c.dim('Prefill  ')} {st_c.wrap(pf_txt, _BOLD, _CYAN)}"))
            out.append(_box_row(f"{st_c.dim('Grid     ')} {st_c.bold(grid_txt)}"))

        m_dec_cells = mat_card.get("decode_cells") or []
        if m_dec_cells and m_ctxs_c and m_concs_c:
            c_by_tok, c_by_lbl = _matrix_decode_lookups(mat_card)
            for ctx_tok, ctx_lbl in m_ctxs_c[:6]:
                cell_snips: list[str] = []
                for conc in m_concs_c:
                    cell = c_by_tok.get((ctx_tok, conc)) or c_by_lbl.get((ctx_lbl, conc))
                    if not isinstance(cell, dict):
                        continue
                    cst = str(cell.get("status") or "ok").lower()
                    if cst == "ok" and cell.get("output_tok_s") is not None:
                        cell_snips.append(
                            f"{st_c.dim(f'C={conc}')} {st_c.wrap(_fmt_num(cell.get('output_tok_s')), _GREEN)}"
                        )
                    elif cst == "skipped":
                        cell_snips.append(f"{st_c.dim(f'C={conc}')} {st_c.wrap('SKIP', _YELLOW)}")
                    elif cst == "error":
                        cell_snips.append(f"{st_c.dim(f'C={conc}')} {st_c.wrap('ERR', _RED)}")
                if cell_snips:
                    sep_c = f" {st_c.dim('·')} "
                    out.append(_box_row(f"{st_c.bold(f'{ctx_lbl:<6}')} {sep_c.join(cell_snips)}"))
        else:
            m_pf_rows = mat_card.get("prefill_rows") or []
            pf_snips: list[str] = []
            for prow in m_pf_rows[:6]:
                if not isinstance(prow, dict):
                    continue
                plbl = str(prow.get("context_label") or format_context_label(int(prow.get("context_tokens") or 0)))
                pst = str(prow.get("status") or "ok").lower()
                if pst == "ok" and prow.get("prefill_tok_s") is not None:
                    pf_snips.append(f"{st_c.bold(plbl)} {st_c.wrap(_fmt_num(prow.get('prefill_tok_s'), digits=0), _CYAN)}/s")
                elif pst == "skipped":
                    pf_snips.append(f"{st_c.bold(plbl)} {st_c.wrap('SKIP', _YELLOW)}")
            if pf_snips:
                sep_p = f" {st_c.dim('·')} "
                out.append(_box_row(f"{st_c.dim('Contexts ')} {sep_p.join(pf_snips)}"))
    elif len(stages) > 1:
        scorecard = artifact.get("suite_scorecard") or []
        grade_by_stage = {sc["stage"]: sc.get("grade", "-") for sc in scorecard}
        has_grades = bool(grade_by_stage)

        if card_w >= 68:
            if has_grades:
                col_hdrs = ["Stage", "Out/s", "Usr50", "TTFT50", "Stall%", "SLO%", "Grade"]
            else:
                col_hdrs = ["Stage", "Out/s", "Usr50", "TTFT50", "TTFT99", "Stall%", "SLO%"]

            raw_rows: list[list[str]] = []
            for sg in stages:
                stp, slat = sg["throughput"], sg["latency"]
                r_stage = str(sg.get("stage_name") or "")
                r_out = _fmt_num(stp["in_window_output_tok_s"])
                r_usr = _fmt_num((stp.get("user_decode_tok_s") or {}).get("p50"))
                r_t50 = _fmt_compact_ms(slat["ttft_ms"]["p50"])
                r_stl = _fmt_num(slat["stalls"].get("pct_decode_time_stalled_gt_250ms"), suffix="%")
                r_slo = _fmt_num(stp.get("slo_goodput_pct"), suffix="%")
                if has_grades:
                    r_last = str(grade_by_stage.get(sg["stage_name"], "-"))
                    raw_rows.append([r_stage, r_out, r_usr, r_t50, r_stl, r_slo, r_last])
                else:
                    r_t99 = _fmt_compact_ms(slat["ttft_ms"]["p99"])
                    raw_rows.append([r_stage, r_out, r_usr, r_t50, r_t99, r_stl, r_slo])

            # Compute exact per-column widths from actual content so numbers NEVER drift columns
            col_ws = [
                max(len(col_hdrs[ci]), *(len(r[ci]) for r in raw_rows))
                for ci in range(len(col_hdrs))
            ]
            # Keep Stage readable (min 6) and clamp only if total exceeds inner
            col_ws[0] = max(6, min(15, col_ws[0]))
            n_gaps = len(col_hdrs) - 1
            gap_w = 2 if (sum(col_ws) + 2 * n_gaps <= inner) else 1
            if sum(col_ws) + gap_w * n_gaps > inner:
                overflow = (sum(col_ws) + gap_w * n_gaps) - inner
                col_ws[0] = max(5, col_ws[0] - overflow)
            # Distribute remaining interior space cleanly across numeric columns so the table fills the box edge-to-edge
            extra = inner - (sum(col_ws) + gap_w * n_gaps)
            if extra > 0:
                n_num = len(col_ws) - 1
                base_add = min(4, extra // n_num)
                rem = min(n_num, extra - base_add * n_num) if base_add < 4 else 0
                for ci in range(1, len(col_ws)):
                    col_ws[ci] += base_add + (1 if (ci - 1) < rem else 0)
            sep_s = " " * gap_w

            hdr_cells = [f"{col_hdrs[0]:<{col_ws[0]}}"] + [
                f"{col_hdrs[ci]:>{col_ws[ci]}}" for ci in range(1, len(col_hdrs))
            ]
            out.append(_box_row(st_c.dim(sep_s.join(hdr_cells))))

            for sg, raw_r in zip(stages, raw_rows):
                stp, slat = sg["throughput"], sg["latency"]
                sname_raw = raw_r[0]
                if len(sname_raw) > col_ws[0]:
                    sname_raw = sname_raw[: max(1, col_ws[0] - 1)] + "…"
                sname = f"{sname_raw:<{col_ws[0]}}"
                sout = f"{raw_r[1]:>{col_ws[1]}}"
                susr = f"{raw_r[2]:>{col_ws[2]}}"
                st50 = st_c.grade_compact_ms(slat["ttft_ms"]["p50"], warn=1000, bad=3000, width=col_ws[3])
                if has_grades:
                    sstl = st_c.grade_pct_low_good(slat["stalls"].get("pct_decode_time_stalled_gt_250ms"), warn=5, bad=15, width=col_ws[4])
                    sslo = st_c.grade_pct_high_good(stp.get("slo_goodput_pct"), good=85, warn=65, width=col_ws[5])
                    g = raw_r[6]
                    g_col = _GREEN if g == "STRONG" else (_YELLOW if g == "OK" else (_RED if g == "WEAK" else _GRAY))
                    g_txt = st_c.wrap(f"{g:>{col_ws[6]}}", _BOLD, g_col)
                    row_cells = [
                        st_c.bold(sname),
                        st_c.wrap(sout, _BOLD, _GREEN),
                        st_c.wrap(susr, _BRIGHT_CYAN),
                        st50,
                        sstl,
                        sslo,
                        g_txt,
                    ]
                else:
                    st99 = st_c.grade_compact_ms(slat["ttft_ms"]["p99"], warn=2500, bad=6000, width=col_ws[4])
                    sstl = st_c.grade_pct_low_good(slat["stalls"].get("pct_decode_time_stalled_gt_250ms"), warn=5, bad=15, width=col_ws[5])
                    sslo = st_c.grade_pct_high_good(stp.get("slo_goodput_pct"), good=85, warn=65, width=col_ws[6])
                    row_cells = [
                        st_c.bold(sname),
                        st_c.wrap(sout, _BOLD, _GREEN),
                        st_c.wrap(susr, _BRIGHT_CYAN),
                        st50,
                        st99,
                        sstl,
                        sslo,
                    ]
                out.append(_box_row(sep_s.join(row_cells)))
        else:
            col_hdrs = ["Stage", "Out/s", "TTFT50", "SLO%"]
            raw_rows = []
            for sg in stages:
                stp, slat = sg["throughput"], sg["latency"]
                raw_rows.append([
                    str(sg.get("stage_name") or ""),
                    _fmt_num(stp["in_window_output_tok_s"]),
                    _fmt_compact_ms(slat["ttft_ms"]["p50"]),
                    _fmt_num(stp.get("slo_goodput_pct"), suffix="%"),
                ])
            col_ws = [
                max(len(col_hdrs[ci]), *(len(r[ci]) for r in raw_rows))
                for ci in range(len(col_hdrs))
            ]
            gap_w = 2 if (sum(col_ws) + 6 <= inner) else 1
            max_st_w = max(5, inner - sum(col_ws[1:]) - gap_w * 3)
            col_ws[0] = min(max_st_w, max(5, col_ws[0]))
            sep_s = " " * gap_w
            hdr_cells = [f"{col_hdrs[0]:<{col_ws[0]}}"] + [
                f"{col_hdrs[ci]:>{col_ws[ci]}}" for ci in range(1, len(col_hdrs))
            ]
            out.append(_box_row(st_c.dim(sep_s.join(hdr_cells))))
            for sg, raw_r in zip(stages, raw_rows):
                stp, slat = sg["throughput"], sg["latency"]
                sname_raw = raw_r[0]
                if len(sname_raw) > col_ws[0]:
                    sname_raw = sname_raw[: max(1, col_ws[0] - 1)] + "…"
                sname = f"{sname_raw:<{col_ws[0]}}"
                sout = f"{raw_r[1]:>{col_ws[1]}}"
                st50 = st_c.grade_compact_ms(slat["ttft_ms"]["p50"], warn=1000, bad=3000, width=col_ws[2])
                sslo = st_c.grade_pct_high_good(stp.get("slo_goodput_pct"), good=85, warn=65, width=col_ws[3])
                out.append(_box_row(sep_s.join([st_c.bold(sname), st_c.wrap(sout, _BOLD, _GREEN), st50, sslo])))
        out.append(_box_sep())
    else:
        dec_s = f"{tp['in_window_output_tok_s']:,.1f} tok/s"
        pf_s = f"{tp['in_window_prefill_tok_s']:,.0f} tok/s"
        avg_tpot = lat.get("avg_tpot_ms")
        if avg_tpot is None and (usr.get("p50") or 0) > 0:
            avg_tpot = round(1000.0 / usr["p50"], 2)
        bg = lat.get("burst_gap_ms") or {}
        gap_p50 = bg.get("p50") if bg.get("count") else None
        if gap_p50 is not None and avg_tpot is not None:
            tpot_val = f"{avg_tpot:.1f}ms (gap {gap_p50:.1f}ms)"
        elif avg_tpot is not None:
            tpot_val = f"{avg_tpot:.1f} ms/tok"
        else:
            tpot_val = "-"

        ok_n = cmp_d["completed_ok"]
        err_n = cmp_d["errors"]
        req_val = f"{st_c.wrap(str(ok_n), _GREEN)} ok · {st_c.wrap(str(err_n), _RED if err_n else _GREEN)} err"

        if usr.get("p50") is not None:
            u50_txt = f"{usr['p50']:.1f} tok/s"
            u10_txt = f"{usr['p10']:.1f}" if usr.get("p10") is not None else "-"
            usr_val = f"{st_c.wrap(u50_txt, _BOLD, _BRIGHT_CYAN)} {st_c.dim(f'(p10 {u10_txt})')}"
        else:
            usr_val = "-"

        def _compact_ms(v: float | None, *, warn: float, bad: float) -> str:
            if v is None:
                return "-"
            txt = f"{v:,.0f}ms" if v >= 100.0 else f"{v:.1f}ms"
            col = _RED if v >= bad else (_YELLOW if v >= warn else _GREEN)
            return st_c.wrap(txt, col)

        ttft50 = _compact_ms(lat["ttft_ms"]["p50"], warn=1000, bad=3000)
        ttft99 = _compact_ms(lat["ttft_ms"]["p99"], warn=2500, bad=6000)
        ttft_val = f"{ttft50} {st_c.dim('p50')} · {ttft99} {st_c.dim('p99')}"

        st_pct = lat["stalls"]["pct_decode_time_stalled_gt_250ms"]
        st_col = _RED if st_pct >= 10 else (_YELLOW if st_pct >= 3 else _GREEN)
        st250 = lat["stalls"]["gt_250ms"]
        stall_val = f"{st_c.wrap(f'{st_pct:.1f}%', _BOLD, st_col)} {st_c.dim(f'(>250ms: {st250:,})')}"

        slo_s = st_c.grade_pct_high_good(tp.get("slo_goodput_pct"), good=90.0, warn=70.0)
        cache_pct = cmp_d.get("reported_cache_hit_pct")
        if cache_pct is not None:
            slo_val = f"{slo_s} {st_c.dim('· Cache')} {st_c.wrap(f'{cache_pct:.1f}%', _CYAN)}"
        else:
            slo_val = slo_s

        if card_w >= 68:
            left_w = 32 if card_w >= 76 else 30

            def _pair(lbl_l: str, val_l: str, lbl_r: str, val_r: str) -> str:
                l_txt = f"{st_c.dim(f'{lbl_l:<8}')} {val_l}"
                l_pad = max(1, left_w - ansi_visible_len(l_txt))
                r_txt = f"{st_c.dim(f'{lbl_r:<8}')} {val_r}"
                return f"{l_txt}{' ' * l_pad}{st_c.dim('│')}  {r_txt}"

            out.append(_box_row(_pair("Decode", st_c.wrap(dec_s, _BOLD, _GREEN), "Per-User", usr_val)))
            out.append(_box_row(_pair("Prefill", st_c.wrap(pf_s, _BOLD, _CYAN), "TTFT", ttft_val)))
            out.append(_box_row(_pair("TPOT", st_c.bold(tpot_val), "Stalls", stall_val)))
            out.append(_box_row(_pair("Requests", req_val, "SLO", slo_val)))
        else:
            out.append(_box_row(f"{st_c.dim('Decode  ')} {st_c.wrap(dec_s, _BOLD, _GREEN)}"))
            out.append(_box_row(f"{st_c.dim('Prefill ')} {st_c.wrap(pf_s, _CYAN)}"))
            out.append(_box_row(f"{st_c.dim('Per-User')} {usr_val}"))
            out.append(_box_row(f"{st_c.dim('TTFT    ')} {ttft_val}"))
            out.append(_box_row(f"{st_c.dim('TPOT    ')} {st_c.bold(tpot_val)}"))
            out.append(_box_row(f"{st_c.dim('Stalls  ')} {stall_val}"))
            if card_w >= 62:
                out.append(_box_row(f"{st_c.dim('Requests')} {req_val}  {st_c.dim('SLO')} {slo_val}"))
            else:
                out.append(_box_row(f"{st_c.dim('Requests')} {req_val}"))
                out.append(_box_row(f"{st_c.dim('SLO     ')} {slo_val}"))

        ol_card = st.get("open_loop")
        if isinstance(ol_card, dict) and ol_card:
            ol_qw = ol_card.get("queue_wait_ms") or {}
            ol_cap = int(ol_card.get("cap_blocked_count") or 0)
            q50 = _compact_ms(ol_qw.get("p50"), warn=50, bad=250)
            q99 = _compact_ms(ol_qw.get("p99"), warn=250, bad=1000)
            cap_s = st_c.wrap(str(ol_cap), _BOLD, _RED) if ol_cap else st_c.wrap("0", _GREEN)
            out.append(
                _box_row(
                    f"{st_c.dim('Queue   ')} {q50} {st_c.dim('p50')} · {q99} {st_c.dim('p99')} "
                    f"{st_c.dim('· cap-blocked')} {cap_s}"
                )
            )

    if rep_n > 1 and isinstance(rep.get("aggregate"), dict):
        r_agg = rep["aggregate"]
        r_parts: list[str] = []
        out_agg = r_agg.get("output_tok_s")
        if isinstance(out_agg, dict) and out_agg.get("min") is not None and out_agg.get("max") is not None:
            r_parts.append(f"Out [{_fmt_num(out_agg['min'])}..{_fmt_num(out_agg['max'])}]")
        t50_agg = r_agg.get("ttft_p50_ms")
        if isinstance(t50_agg, dict) and t50_agg.get("min") is not None and t50_agg.get("max") is not None:
            r_parts.append(f"TTFT50 [{_fmt_num(t50_agg['min'], digits=0)}..{_fmt_num(t50_agg['max'], digits=0)}]ms")
        if rep.get("discarded_first"):
            r_parts.append("Run 1 discarded")
        if r_parts:
            out.append(_box_row(st_c.dim("Repeats  " + " · ".join(r_parts))))

    stab_card = st.get("stability")
    if isinstance(stab_card, dict) and stab_card.get("checkpoint_count"):
        g = str(stab_card.get("grade") or "-")
        g_col = _GREEN if g == "STEADY" else (_YELLOW if g == "DRIFT" else _RED)
        fl = float(stab_card.get("first_to_last_pct") or 0.0)
        fl_sign = "+" if fl >= 0 else ""
        cv_v = float(stab_card.get("cv_pct") or 0.0)
        stab_detail = f"(1st→last {fl_sign}{fl:.1f}%, CV {cv_v:.1f}%)"
        out.append(
            _box_row(
                f"{st_c.dim('Stability')} {st_c.wrap(g, _BOLD, g_col)} · "
                f"{_fmt_num(stab_card.get('min_tok_s'))}–{_fmt_num(stab_card.get('max_tok_s'))} tok/s "
                f"{st_c.dim(stab_detail)}"
            )
        )

    knee_card = artifact.get("knee_summary") if isinstance(artifact.get("knee_summary"), dict) and artifact.get("knee_summary") else None
    if knee_card is not None:
        kr = knee_card.get("max_goodput_rps")
        kt = knee_card.get("max_goodput_tok_s")
        ks = knee_card.get("slo_goodput_pct")
        k_tgt = float(knee_card.get("target_slo_pct") if knee_card.get("target_slo_pct") is not None else 90.0)
        if kr is not None:
            kr_s = st_c.wrap(f"{float(kr):.2f} req/s", _BOLD, _GREEN)
            kt_s = f" ({float(kt):,.1f} tok/s)" if kt is not None else ""
            ks_s = st_c.grade_pct_high_good(ks, good=k_tgt, warn=max(0.0, k_tgt - 15.0))
            out.append(_box_row(f"{st_c.dim('Knee    ')} {kr_s}{kt_s} {st_c.dim('· SLO')} {ks_s}"))
        else:
            kf = knee_card.get("failed_at_rps")
            kf_s = f"breached at {float(kf):.2f} req/s" if kf is not None else "no passing stage"
            out.append(_box_row(f"{st_c.dim('Knee    ')} {st_c.wrap('None', _BOLD, _RED)} {st_c.dim('(' + kf_s + ')')}"))

    sanity_card = st.get("sanity") if isinstance(st.get("sanity"), dict) else None
    canary_card = artifact.get("canary") if isinstance(artifact.get("canary"), dict) and artifact.get("canary") else None
    has_san_card = bool(sanity_card and int(sanity_card.get("checked_count") or 0) > 0)
    clean_card_pct = float(sanity_card.get("clean_pct", 100.0)) if has_san_card else 100.0
    json_card_pct = _sanity_json_valid_pct(sanity_card) if has_san_card else None
    json_card_trunc = int(sanity_card.get("json_truncated_count") or 0) if has_san_card else 0
    tool_card_pct = _sanity_tool_valid_pct(sanity_card) if has_san_card else None
    tool_card_trunc = int(sanity_card.get("tool_truncated_count") or 0) if has_san_card else 0
    tool_card_leak = int(sanity_card.get("tool_leak_count") or 0) if has_san_card else 0
    if (
        (
            has_san_card
            and (
                clean_card_pct < 100.0
                or json_card_pct is not None
                or json_card_trunc > 0
                or tool_card_pct is not None
                or tool_card_trunc > 0
                or tool_card_leak > 0
            )
        )
        or (canary_card is not None)
    ):
        int_parts: list[str] = []
        if has_san_card:
            c_col = _GREEN if clean_card_pct >= 99.0 else (_YELLOW if clean_card_pct >= 95.0 else _RED)
            int_parts.append(f"{st_c.wrap(f'{clean_card_pct:.1f}%', _BOLD, c_col)} clean")
            if json_card_pct is not None:
                j_s = st_c.grade_pct_high_good(json_card_pct, good=99.0, warn=95.0)
                t_s = st_c.dim(f" ({json_card_trunc} trunc)") if json_card_trunc else ""
                int_parts.append(f"{st_c.dim('JSON')} {j_s}{t_s}")
            elif json_card_trunc > 0:
                int_parts.append(f"{st_c.dim('JSON')} {st_c.wrap(f'n/a ({json_card_trunc} trunc)', _YELLOW)}")
            if tool_card_pct is not None:
                tl_s = st_c.grade_pct_high_good(tool_card_pct, good=99.0, warn=95.0)
                tt_s = st_c.dim(f" ({tool_card_trunc} trunc)") if tool_card_trunc else ""
                int_parts.append(f"{st_c.dim('Tools')} {tl_s}{tt_s}")
            elif tool_card_trunc > 0:
                int_parts.append(f"{st_c.dim('Tools')} {st_c.wrap(f'n/a ({tool_card_trunc} trunc)', _YELLOW)}")
            if tool_card_leak > 0:
                leak_w = "tag leak" if tool_card_leak == 1 else "tag leaks"
                int_parts.append(st_c.wrap(f"{tool_card_leak} {leak_w}", _BOLD, _RED))
        if canary_card is not None:
            can_lbl, can_ok = _format_canary_label(canary_card)
            can_styled = st_c.wrap(can_lbl, _BOLD, _GREEN if can_ok else _RED)
            if has_san_card:
                int_parts.append(f"{st_c.dim('Canary')} {can_styled}")
            else:
                int_parts.append(can_styled)
        row_lbl = "Sanity  " if has_san_card else "Canary  "
        sep_dot = f" {st_c.dim('·')} "
        out.append(_box_row(f"{st_c.dim(row_lbl)} {sep_dot.join(int_parts)}"))

    ar_card = st.get("abort_resilience") if isinstance(st.get("abort_resilience"), dict) else None
    if ar_card and int(ar_card.get("aborted_count") or 0) > 0:
        ab_cnt = int(ar_card.get("aborted_count") or 0)
        ab_pre = int(ar_card.get("prefill_aborts") or 0)
        ab_dec = int(ar_card.get("decode_aborts") or 0)
        post_slots = ar_card.get("post_drain_active_slots")
        leak = bool(ar_card.get("leak_suspected"))
        ab_card_txt = f"{st_c.bold(str(ab_cnt))} ({ab_pre} fill · {ab_dec} dec)"
        if post_slots is not None:
            badge_txt = st_c.wrap("[LEAK SUSPECTED]", _BOLD, _RED) if leak else st_c.wrap("[NO LEAK]", _BOLD, _GREEN)
            ab_card_txt += f" {st_c.dim('·')} active {st_c.bold(str(post_slots))} {badge_txt}"
        out.append(_box_row(f"{st_c.dim('Aborts  ')} {ab_card_txt}"))

    sv_card = artifact.get("stress_verdict") if isinstance(artifact.get("stress_verdict"), dict) else None
    if sv_card is not None:
        sv_v = str(sv_card.get("verdict") or "SURVIVED")
        sv_cnt = sv_card.get("summary_counts") or {}
        sv_col = _GREEN if sv_v == "SURVIVED" else (_YELLOW if sv_v == "WARN" else _RED)
        sv_lbl = sv_v.replace("_", " ")
        sv_det = (
            f"{int(sv_cnt.get('passed') or 0)}/{int(sv_cnt.get('total_checks') or 0)} checks · "
            f"{int(sv_cnt.get('total_client_aborts') or 0)} aborts · "
            f"{int(sv_cnt.get('total_unexpected_errors') or 0)} err"
        )
        out.append(
            _box_row(
                f"{st_c.dim('Survival')} {st_c.wrap(sv_lbl, _BOLD, sv_col)} "
                f"{st_c.dim('(' + sv_det + ')')}"
            )
        )

    rs_card = _extract_run_state(meta)
    if rs_card is not None:
        rs_tag, rs_detail, _rs_src = rs_card
        rs_col = _BRIGHT_CYAN if rs_tag == "COLD" else _YELLOW
        rs_txt = st_c.wrap(rs_tag, _BOLD, rs_col)
        if rs_detail:
            rs_txt = f"{rs_txt} {st_c.dim('(' + rs_detail + ')')}"
        out.append(_box_row(f"{st_c.dim('State   ')} {rs_txt}"))

    avg_in_s = _fmt_short_tok(cmp_d.get("avg_prompt_tokens"))
    avg_out_s = _fmt_short_tok(cmp_d.get("avg_completion_tokens"))
    eos_v = cmp_d.get("early_eos_pct")
    eos_s = f"{float(eos_v):.1f}%" if eos_v is not None else "-"
    slo_rule = format_slo_rule(artifact)
    footer_txt = f"Avg {avg_in_s} in / {avg_out_s} out · EOS {eos_s} · SLO: {slo_rule}"
    if len(footer_txt) > inner:
        footer_txt = f"In {avg_in_s}/Out {avg_out_s} · EOS {eos_s} · SLO: {slo_rule}"
    if len(footer_txt) > inner:
        compact_slo = re.sub(r"\([^)]*\)", "", slo_rule)
        footer_txt = f"In {avg_in_s}/Out {avg_out_s} · EOS {eos_s} · SLO: {compact_slo}"
    if len(footer_txt) > inner:
        out.append(_box_row(st_c.dim(f"Avg {avg_in_s} in / {avg_out_s} out · EOS {eos_s}")))
        for fl in textwrap.wrap(f"SLO: {slo_rule}", width=max(20, inner)):
            out.append(_box_row(st_c.dim(fl)))
    else:
        out.append(_box_row(st_c.dim(footer_txt)))

    out.append(st_c.dim("╰" + "─" * (card_w - 2) + "╯"))
    return out


def format_comparison(
    artifacts: list[dict[str, Any]],
    *,
    markdown: bool = False,
    color: bool | None = None,
    width: int | None = None,
) -> str:
    """Format a colored, responsive side-by-side comparison across 2+ run artifacts."""
    if len(artifacts) < 2:
        raise ValueError("compare requires at least 2 run JSON files")

    use_color = False if markdown else (should_use_color() if color is None else color)
    st_c = _Style(use_color)
    w = _detect_width(width)
    narrow = (not markdown) and w < 84

    audit = audit_comparability(artifacts)
    labels = [a["meta"]["label"] for a in artifacts]
    primaries = [a["primary"] for a in artifacts]

    rows: list[tuple[str, list[str], str, str]] = []

    def add_metric(
        name: str,
        extractor: Any,
        *,
        digits: int = 1,
        suffix: str = "",
        lower_is_better: bool = False,
        neutral: bool = False,
    ) -> None:
        vals = [extractor(p) for p in primaries]
        formatted = [_fmt_num(v, digits=digits, suffix=suffix) for v in vals]
        if len(vals) == 2:
            delta_str, sent = _fmt_delta(vals[0], vals[1], lower_is_better=lower_is_better, neutral=neutral)
        else:
            delta_str, sent = "-", "neutral"
        rows.append((name, formatted, delta_str, sent))

    def _step_lat(p: dict[str, Any], pct_k: str) -> Any:
        bg = p["latency"].get("burst_gap_ms") or {}
        if bg.get("count"):
            return bg.get(pct_k)
        return p["latency"]["itl_ms"].get(pct_k)

    def _med_tpot(p: dict[str, Any]) -> Any:
        v = p["latency"].get("median_tpot_ms")
        if v is not None:
            return v
        u50 = (p["throughput"].get("user_decode_tok_s") or {}).get("p50")
        return round(1000.0 / u50, 2) if u50 and u50 > 0 else None

    add_metric("Output tok/s (in-window)", lambda p: p["throughput"]["in_window_output_tok_s"])
    all_matrix = all(isinstance(a.get("matrix"), dict) and bool(a["matrix"]) for a in artifacts)
    if all_matrix:
        for m_name, pk_key, m_digs in (
            ("Peak C=1 Decode (tok/s)", "single_user_decode_tok_s", 1),
            ("Peak Aggregate Decode (tok/s)", "aggregate_decode_tok_s", 1),
            ("Peak Cold Prefill (tok/s)", "cold_prefill_tok_s", 0),
        ):
            m_vals = [(a["matrix"].get("peaks") or {}).get(pk_key) for a in artifacts]
            m_fmt = [_fmt_num(v, digits=m_digs) for v in m_vals]
            if len(m_vals) == 2:
                d_str, d_sent = _fmt_delta(m_vals[0], m_vals[1], lower_is_better=False)
            else:
                d_str, d_sent = "-", "neutral"
            rows.append((m_name, m_fmt, d_str, d_sent))
    add_metric("Per-user speed p50 (tok/s)", lambda p: (p["throughput"].get("user_decode_tok_s") or {}).get("p50"))
    add_metric("Per-user speed p10 (tok/s)", lambda p: (p["throughput"].get("user_decode_tok_s") or {}).get("p10"))
    add_metric("Median TPOT (ms/tok)", _med_tpot, lower_is_better=True)
    add_metric("SLO goodput %", lambda p: p["throughput"].get("slo_goodput_pct"), suffix="%")
    add_metric("Prefill tok/s (total)", lambda p: p["throughput"]["in_window_prefill_tok_s"], digits=0)
    add_metric("Requests / min", lambda p: p["throughput"]["completed_requests_per_min"])
    add_metric("TTFT p50 (ms)", lambda p: p["latency"]["ttft_ms"]["p50"], lower_is_better=True)
    add_metric("TTFT p90 (ms)", lambda p: p["latency"]["ttft_ms"]["p90"], lower_is_better=True)
    add_metric("TTFT p99 (ms)", lambda p: p["latency"]["ttft_ms"]["p99"], lower_is_better=True)
    has_reasoning = any(
        isinstance(p.get("reasoning"), dict) and int(p["reasoning"].get("reasoning_request_count") or 0) > 0
        for p in primaries
    )
    if has_reasoning:
        add_metric(
            "TTFA p50 (ms)",
            lambda p: (
                (p["reasoning"].get("ttfa_ms") or {}).get("p50")
                if isinstance(p.get("reasoning"), dict) and int(p["reasoning"].get("reasoning_request_count") or 0) > 0
                else None
            ),
            lower_is_better=True,
        )
        add_metric(
            "Think% (p50)",
            lambda p: (
                (p["reasoning"].get("think_pct") or {}).get("p50")
                if isinstance(p.get("reasoning"), dict) and int(p["reasoning"].get("reasoning_request_count") or 0) > 0
                else None
            ),
            suffix="%",
            neutral=True,
        )
    add_metric("Step/Burst cadence p50 (ms)", lambda p: _step_lat(p, "p50"), lower_is_better=True, neutral=True)
    add_metric("Step/Burst cadence p99 (ms)", lambda p: _step_lat(p, "p99"), lower_is_better=True)
    add_metric("Stalls > 250ms (count)", lambda p: p["latency"]["stalls"]["gt_250ms"], digits=0, lower_is_better=True)
    add_metric("Decode time stalled >250ms", lambda p: p["latency"]["stalls"]["pct_decode_time_stalled_gt_250ms"], suffix="%", lower_is_better=True)
    add_metric("Avg prompt tokens", lambda p: p["comparability"]["avg_prompt_tokens"], digits=0, neutral=True)
    add_metric("Avg output tokens", lambda p: p["comparability"]["avg_completion_tokens"], digits=0, neutral=True)
    add_metric("Cache hit % (reported)", lambda p: p["comparability"]["reported_cache_hit_pct"], suffix="%", neutral=True)
    add_metric("Early EOS %", lambda p: p["comparability"]["early_eos_pct"], suffix="%", neutral=True)
    add_metric("Error rate %", lambda p: p["comparability"]["error_rate_pct"], suffix="%", lower_is_better=True)

    has_sanity = any(
        isinstance(p.get("sanity"), dict) and int(p["sanity"].get("checked_count") or 0) > 0
        for p in primaries
    )
    if has_sanity:
        add_metric(
            "Sanity clean %",
            lambda p: (
                p["sanity"].get("clean_pct")
                if isinstance(p.get("sanity"), dict) and int(p["sanity"].get("checked_count") or 0) > 0
                else None
            ),
            suffix="%",
            lower_is_better=False,
        )

    has_json_sanity = any(
        isinstance(p.get("sanity"), dict) and int(p["sanity"].get("json_checked") or 0) > 0
        for p in primaries
    )
    if has_json_sanity:
        add_metric(
            "JSON valid %",
            lambda p: _sanity_json_valid_pct(p.get("sanity")),
            suffix="%",
            lower_is_better=False,
        )

    has_tool_sanity = any(
        isinstance(p.get("sanity"), dict) and int(p["sanity"].get("tool_checked") or 0) > 0
        for p in primaries
    )
    if has_tool_sanity:
        add_metric(
            "Tool Valid %",
            lambda p: _sanity_tool_valid_pct(p.get("sanity")),
            suffix="%",
            lower_is_better=False,
        )

    has_canary = any(isinstance(a.get("canary"), dict) and bool(a["canary"]) for a in artifacts)
    if has_canary:
        canary_cells: list[str] = []
        canary_bools: list[bool | None] = []
        for a in artifacts:
            c = a.get("canary")
            if isinstance(c, dict) and c:
                can_lbl, can_ok = _format_canary_label(c)
                canary_cells.append(can_lbl)
                canary_bools.append(can_ok)
            else:
                canary_cells.append("-")
                canary_bools.append(None)
        can_delta, can_sent = "-", "neutral"
        if len(canary_bools) == 2 and canary_bools[0] is not None and canary_bools[1] is not None:
            if canary_bools[0] and not canary_bools[1]:
                can_delta, can_sent = "REGRESSED", "bad"
            elif not canary_bools[0] and canary_bools[1]:
                can_delta, can_sent = "FIXED", "good"
        rows.append(("Canary", canary_cells, can_delta, can_sent))

    has_repeats = any(
        isinstance(a.get("repeats"), dict)
        and (int(a["repeats"].get("count") or 0) > 1 or bool(a["repeats"].get("discarded_first")))
        for a in artifacts
    )
    if has_repeats:
        rep_cells: list[str] = []
        for a in artifacts:
            r = a.get("repeats") if isinstance(a.get("repeats"), dict) else {}
            rn = int(r.get("count") or 1)
            disc = bool(r.get("discarded_first"))
            if rn > 1:
                rep_cells.append(f"n={rn} med (-R1)" if disc else f"n={rn} med")
            elif disc:
                rep_cells.append("n=1 (-R1)")
            else:
                rep_cells.append("n=1")
        rows.append(("Repeats (n)", rep_cells, "-", "neutral"))

    if any(isinstance(p.get("stability"), dict) for p in primaries):
        stab_cells: list[str] = []
        for p in primaries:
            sb = p.get("stability")
            if isinstance(sb, dict) and sb.get("grade"):
                fl = float(sb.get("first_to_last_pct") or 0.0)
                fl_s = f"+{fl:.1f}%" if fl >= 0 else f"{fl:.1f}%"
                stab_cells.append(f"{sb['grade']} ({fl_s}, CV {sb.get('cv_pct', 0.0):.1f}%)")
            else:
                stab_cells.append("-")
        rows.append(("Stability (1st→last, CV)", stab_cells, "-", "neutral"))

    run_states = [_extract_run_state(a.get("meta")) for a in artifacts]
    if any(rs is not None for rs in run_states):
        rs_cells: list[str] = []
        for rs in run_states:
            if rs is None:
                rs_cells.append("-")
            else:
                rs_tag, _rs_det, rs_src = rs
                rs_cells.append("WARM (-R1)" if rs_src == "discard_first" else rs_tag)
        rs_delta, rs_sent = "-", "neutral"
        if len(run_states) == 2 and run_states[0] is not None and run_states[1] is not None:
            if run_states[0][0] != run_states[1][0]:
                rs_delta, rs_sent = "MISMATCH", "bad"
        rows.append(("Server state", rs_cells, rs_delta, rs_sent))

    ep_hosts = [format_endpoint_host((a.get("meta") or {}).get("base_url")) for a in artifacts]
    if any(ep_hosts):
        rows.append(("Endpoint", [h or "-" for h in ep_hosts], "-", "neutral"))

    all_classes = sorted({c for p in primaries for c in p.get("by_class", {})})
    class_rows: list[tuple[str, list[str], str, str]] = []
    for cname in all_classes:
        for metric_label, getter, lib in (
            (f"[{cname}] TTFT p50 (ms)", lambda p, _c=cname: p["by_class"].get(_c, {}).get("ttft_ms", {}).get("p50"), True),
            (f"[{cname}] TTFT p99 (ms)", lambda p, _c=cname: p["by_class"].get(_c, {}).get("ttft_ms", {}).get("p99"), True),
            (f"[{cname}] User tok/s p50", lambda p, _c=cname: (p["by_class"].get(_c, {}).get("user_tok_s") or {}).get("p50"), False),
            (f"[{cname}] Gap p99 (ms)", lambda p, _c=cname: (p["by_class"].get(_c, {}).get("burst_gap_ms") or p["by_class"].get(_c, {}).get("itl_ms", {})).get("p99"), True),
        ):
            vals = [getter(p) for p in primaries]
            formatted = [_fmt_num(v, digits=1) for v in vals]
            if len(vals) == 2:
                delta_str, sent = _fmt_delta(vals[0], vals[1], lower_is_better=lib)
            else:
                delta_str, sent = "-", "neutral"
            class_rows.append((metric_label, formatted, delta_str, sent))

    # Multi-stage or Matrix cell-by-cell comparison
    stage_rows: list[tuple[str, list[str], str, str]] = []
    stage_section_title = "Stage-by-Stage Comparison"
    if all_matrix:
        stage_section_title = "Matrix Cell-by-Cell Comparison"
        union_concs = sorted({
            int(c)
            for a in artifacts
            for c in (a["matrix"].get("concurrencies") or [])
            if isinstance(c, (int, float)) and int(c) > 0
        })
        union_ctxs: list[tuple[int, str]] = []
        seen_u_ctxs: set[int] = set()
        for a in artifacts:
            for c_tok, c_lbl in _matrix_ctx_pairs(a["matrix"]):
                if c_tok not in seen_u_ctxs:
                    seen_u_ctxs.add(c_tok)
                    union_ctxs.append((c_tok, c_lbl))
        mat_lookups = [_matrix_decode_lookups(a["matrix"]) for a in artifacts]
        for c_tok, c_lbl in union_ctxs:
            for conc in union_concs:
                matched_cells = [
                    by_t.get((c_tok, conc)) or by_l.get((c_lbl, conc))
                    for by_t, by_l in mat_lookups
                ]
                if not any(isinstance(mc, dict) for mc in matched_cells):
                    continue
                num_vals: list[float | None] = []
                fmt_vals: list[str] = []
                for mc in matched_cells:
                    if not isinstance(mc, dict):
                        num_vals.append(None)
                        fmt_vals.append("-")
                    else:
                        cst = str(mc.get("status") or "ok").lower()
                        if cst == "ok" and mc.get("output_tok_s") is not None:
                            v = float(mc["output_tok_s"])
                            num_vals.append(v)
                            fmt_vals.append(_fmt_num(v, digits=1))
                        elif cst == "skipped":
                            num_vals.append(None)
                            fmt_vals.append("SKIP")
                        elif cst == "error":
                            num_vals.append(None)
                            fmt_vals.append("ERR")
                        else:
                            num_vals.append(None)
                            fmt_vals.append("-")
                if len(num_vals) == 2 and num_vals[0] is not None and num_vals[1] is not None:
                    d_str, d_sent = _fmt_delta(num_vals[0], num_vals[1], lower_is_better=False)
                else:
                    d_str, d_sent = "-", "neutral"
                stage_rows.append((f"[Matrix {c_lbl}@C={conc}] Out tok/s", fmt_vals, d_str, d_sent))
    elif all(len(a.get("stages") or []) > 1 for a in artifacts):
        stage_names = [s["stage_name"] for s in artifacts[0]["stages"]]
        for sname in stage_names:
            matched = [next((s for s in a["stages"] if s["stage_name"] == sname), None) for a in artifacts]
            if not all(matched):
                continue
            for m_lbl, fn, lib in (
                (f"Stage {sname} Out tok/s", lambda s: s["throughput"]["in_window_output_tok_s"], False),
                (f"Stage {sname} TTFT p50", lambda s: s["latency"]["ttft_ms"]["p50"], True),
                (f"Stage {sname} Stalled %", lambda s: s["latency"]["stalls"]["pct_decode_time_stalled_gt_250ms"], True),
                (f"Stage {sname} SLO %", lambda s: s["throughput"].get("slo_goodput_pct"), False),
            ):
                vals = [fn(s) for s in matched]
                formatted = [_fmt_num(v, digits=1) for v in vals]
                delta_str, sent = _fmt_delta(vals[0], vals[1], lower_is_better=lib) if len(vals) == 2 else ("-", "neutral")
                stage_rows.append((m_lbl, formatted, delta_str, sent))

    flare_rca = explain_flare_comparison(artifacts[0], artifacts[1]) if len(artifacts) == 2 else None

    out: list[str] = []
    if markdown:
        out.append("## tokbench Comparison\n")
        out.append("### Comparability Audit")
        for c in audit:
            out.append(f"- **{c['level']}** (`{c['check']}`): {c['detail']}")
        if flare_rca and flare_rca.get("drivers"):
            out.append("")
            out.append("### Hyperflare Root-Cause Attribution (B vs A)")
            for drv in flare_rca["drivers"]:
                tag_d = "REGR" if drv["direction"] == "regression" else ("GAIN" if drv["direction"] == "improvement" else "NOTE")
                out.append(f"- **{tag_d}** (`{drv['area']}`): {drv['summary']}")
        out.append("")
        hdr = ["Metric", *labels] + (["Delta (B vs A)"] if len(artifacts) == 2 else [])
        out.append("| " + " | ".join(hdr) + " |")
        out.append("| " + " | ".join(["---"] * len(hdr)) + " |")
        for m, vals, delta, _sent in rows + stage_rows + class_rows:
            cols = [m, *vals] + ([delta] if len(artifacts) == 2 else [])
            out.append("| " + " | ".join(cols) + " |")
    else:
        bar_w = min(w, 84)
        out.append(st_c.rule(bar_w, "═"))
        out.append(st_c.wrap("TOKBENCH SIDE-BY-SIDE COMPARISON", _BOLD, _WHITE))
        out.append(st_c.rule(bar_w, "═"))
        out.append(st_c.section("Comparability Audit"))
        for c in audit:
            out.extend(_wrap_finding(st_c.badge(c["level"]), c["check"], c["detail"], width=bar_w, st_c=st_c))
        if flare_rca and flare_rca.get("drivers"):
            out.append("")
            out.append(st_c.section("Hyperflare Root-Cause Attribution (B vs A)"))
            for drv in flare_rca["drivers"]:
                d_dir = drv["direction"]
                d_lbl = "REGR" if d_dir == "regression" else ("GAIN" if d_dir == "improvement" else "NOTE")
                d_col = _RED if d_dir == "regression" else (_GREEN if d_dir == "improvement" else _YELLOW)
                out.extend(_wrap_finding(st_c.wrap(f"[{d_lbl:<4}]", _BOLD, d_col), drv["area"], drv["summary"], width=bar_w, st_c=st_c))
        out.append("")

        def color_delta(text: str, sent: str, col_w: int = 0) -> str:
            padded = f"{text:>{col_w}}" if col_w > 0 else text
            if sent == "good":
                return st_c.wrap(padded, _BOLD, _GREEN)
            if sent == "bad":
                return st_c.wrap(padded, _BOLD, _RED)
            return st_c.wrap(padded, _DIM)

        if narrow:
            for idx, lbl in enumerate(labels):
                tag = chr(ord("A") + idx)
                col = _BRIGHT_CYAN if idx == 0 else _MAGENTA
                out.append(f"  {st_c.wrap(f'[{tag}] {lbl}', _BOLD, col)}")
            out.append("")

            def _narrow_cmp_block(items: list[tuple[str, list[str], str, str]]) -> None:
                for m, vals, delta, sent in items:
                    pair_parts = [f"{chr(ord('A') + i)}={st_c.bold(v)}" for i, v in enumerate(vals)]
                    if len(artifacts) == 2 and delta != "-":
                        pair_parts.append(color_delta(delta, sent))
                    out.append(f"  {st_c.wrap(m, _WHITE)}")
                    out.extend(_wrap_parts("    ", pair_parts, width=bar_w, sep="  ", cont_indent="    "))

            _narrow_cmp_block(rows)
            if stage_rows:
                out.append("")
                out.append(st_c.section(stage_section_title))
                _narrow_cmp_block(stage_rows)
            if class_rows:
                out.append("")
                out.append(st_c.section("Per-Traffic-Class Breakdown"))
                _narrow_cmp_block(class_rows)
        else:
            m_w = 30
            d_w = 20 if len(artifacts) == 2 else 0
            avail_val_w = max(14 * len(labels), bar_w - m_w - d_w)
            col_w = max(13, min(18, avail_val_w // max(1, len(labels))))
            hdr_parts = [st_c.dim(f"{'Metric':<{m_w}}")]
            for i, lbl in enumerate(labels):
                col = _BRIGHT_CYAN if i == 0 else (_MAGENTA if i == 1 else _YELLOW)
                hdr_parts.append(st_c.wrap(f"{lbl[:col_w - 1]:>{col_w}}", _BOLD, col))
            if len(artifacts) == 2:
                hdr_parts.append(st_c.dim(f"{'Delta (B vs A)':>{d_w}}"))
            rule_w = min(bar_w, m_w + col_w * len(labels) + d_w)
            out.append("".join(hdr_parts))
            out.append(st_c.rule(rule_w))

            for m, vals, delta, sent in rows:
                line = f"{m:<{m_w}}" + "".join(f"{v:>{col_w}}" for v in vals)
                if len(artifacts) == 2:
                    line += color_delta(delta, sent, d_w)
                out.append(line)

            if stage_rows:
                out.append("")
                out.append(st_c.section(stage_section_title))
                out.append(st_c.rule(rule_w))
                for m, vals, delta, sent in stage_rows:
                    line = f"{m:<{m_w}}" + "".join(f"{v:>{col_w}}" for v in vals)
                    if len(artifacts) == 2:
                        line += color_delta(delta, sent, d_w)
                    out.append(line)

            if class_rows:
                out.append("")
                out.append(st_c.section("Per-Traffic-Class Breakdown"))
                out.append(st_c.rule(rule_w))
                for m, vals, delta, sent in class_rows:
                    line = f"{m:<{m_w}}" + "".join(f"{v:>{col_w}}" for v in vals)
                    if len(artifacts) == 2:
                        line += color_delta(delta, sent, d_w)
                    out.append(line)

    # Concise 1-line comparability & SLO footnote below the table
    slo_rule_0 = format_slo_rule(artifacts[0])
    run_notes: list[str] = []
    for a in artifacts:
        ameta = a["meta"]
        acmp = a["primary"]["comparability"]
        in_s = _fmt_short_tok(acmp.get("avg_prompt_tokens"))
        out_s = _fmt_short_tok(acmp.get("avg_completion_tokens"))
        c_hit = acmp.get("reported_cache_hit_pct")
        c_hit_s = f"{float(c_hit):.1f}%" if c_hit is not None else "n/a"
        eos_v = acmp.get("early_eos_pct")
        eos_s = f"{float(eos_v):.1f}%" if eos_v is not None else "0.0%"
        r_parts = [f"in {in_s}/out {out_s}", f"cache {c_hit_s}", f"early EOS {eos_s}"]
        ahw = str(ameta.get("hardware") or "").strip()
        anotes = str(ameta.get("notes") or "").strip()
        if ahw:
            r_parts.append(ahw)
        if anotes:
            r_parts.append(anotes)
        arep = a.get("repeats") if isinstance(a.get("repeats"), dict) else None
        if arep and (int(arep.get("count") or 0) > 1 or bool(arep.get("discarded_first"))):
            arn = int(arep.get("count") or 1)
            a_out_agg = (arep.get("aggregate") or {}).get("output_tok_s") if isinstance(arep.get("aggregate"), dict) else None
            if arn > 1 and isinstance(a_out_agg, dict) and a_out_agg.get("median") is not None:
                rep_desc = (
                    f"n={arn} median {_fmt_num(a_out_agg.get('median'))} "
                    f"[{_fmt_num(a_out_agg.get('min'))}..{_fmt_num(a_out_agg.get('max'))}] tok/s"
                )
            else:
                rep_desc = f"n={arn}"
            if arep.get("discarded_first"):
                rep_desc += ", Run 1 discarded"
            r_parts.append(rep_desc)
        run_notes.append(f"{ameta['label']}: " + ", ".join(r_parts))

    footnote_plain = f"SLO: {slo_rule_0} · " + "; ".join(run_notes)
    out.append("")
    if markdown:
        out.append(f"_{footnote_plain}_")
    else:
        for fn_ln in textwrap.wrap(footnote_plain, width=max(32, min(w, 84))):
            out.append(st_c.dim(fn_ln))

    # Append Flare diagnostic findings for any Flare runs
    flare_blocks: list[str] = []
    cmp_w = min(w, 84)
    for a in artifacts:
        tel = a["primary"].get("telemetry") or {}
        if tel.get("engine_detected") == "flare" and tel.get("diagnostics"):
            fs = tel.get("summary") or {}
            hdr_txt = (
                f"Flare Diagnostics — {a['meta']['label']} "
                f"(active={fs.get('avg_active_slots', 0):.1f}/{a['primary']['concurrency']}, "
                f"gpu_busy={fs.get('gpu_busy_pct', 0):.1f}%, "
                f"ple_wait={fs.get('ple_readiness_wait_pct_of_gpu', 0):.1f}% of GPU, "
                f"kv_peak={_fmt_num(fs.get('peak_kv_occupancy_pct'), suffix='%')}):"
            )
            flare_blocks.append("")
            if markdown:
                flare_blocks.append(hdr_txt)
            else:
                for hi, hln in enumerate(textwrap.wrap(hdr_txt, width=max(32, cmp_w - 2))):
                    flare_blocks.append(st_c.section(hln) if hi == 0 else f"  {st_c.dim(hln)}")
            for f in tel["diagnostics"]:
                if markdown:
                    flare_blocks.append(f"- **[{f['severity'].upper()}]** (`{f['area']}`) {f['message']}")
                else:
                    flare_blocks.extend(_wrap_finding(st_c.badge(f["severity"]), f["area"], f["message"], width=cmp_w, st_c=st_c))
    if flare_blocks:
        out.extend(flare_blocks)

    return "\n".join(out)


def evaluate_regression(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_regression_pct: float = 5.0,
) -> dict[str, Any]:
    """Evaluate whether candidate regressed vs baseline beyond `max_regression_pct`."""
    threshold = float(max_regression_pct)
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError(f"max_regression_pct must be a finite positive number, got {max_regression_pct!r}")

    b_pri = baseline["primary"]
    c_pri = candidate["primary"]

    checks: list[dict[str, Any]] = []
    failures: list[str] = []
    stage_regressions: list[dict[str, Any]] = []

    def _eval_metric(
        metric: str,
        base_val: float | None,
        cand_val: float | None,
        *,
        lower_is_better: bool = False,
        is_pp: bool = False,
        unit: str = "",
        record_stage: bool = False,
    ) -> None:
        delta_pct: float | None = None
        regressed = False
        if base_val is not None and cand_val is not None:
            if is_pp:
                raw_delta = float(cand_val) - float(base_val)
                delta_pct = round(raw_delta, 2)
                regressed = (raw_delta > threshold) if lower_is_better else (raw_delta < -threshold)
            elif base_val > 0:
                raw_delta = (float(cand_val) - float(base_val)) / float(base_val) * 100.0
                delta_pct = round(raw_delta, 2)
                regressed = (raw_delta > threshold) if lower_is_better else (raw_delta < -threshold)

        entry: dict[str, Any] = {
            "metric": metric,
            "baseline": float(base_val) if base_val is not None else None,
            "candidate": float(cand_val) if cand_val is not None else None,
            "delta_pct": delta_pct,
            "regressed": regressed,
            "unit": unit,
        }
        checks.append(entry)
        if regressed and delta_pct is not None:
            sign = "+" if delta_pct >= 0 else ""
            lim_sign = "+" if lower_is_better else "-"
            if is_pp:
                reason = (
                    f"{metric} regressed {sign}{delta_pct:.1f}pp "
                    f"({_fmt_num(base_val, suffix=unit)} -> {_fmt_num(cand_val, suffix=unit)}; "
                    f"limit {lim_sign}{threshold:.1f}pp)"
                )
            else:
                u_sfx = f" {unit}" if unit else ""
                reason = (
                    f"{metric} regressed {sign}{delta_pct:.1f}% "
                    f"({_fmt_num(base_val)} -> {_fmt_num(cand_val)}{u_sfx}; "
                    f"limit {lim_sign}{threshold:.1f}%)"
                )
            failures.append(reason)
            if record_stage:
                stage_regressions.append({**entry, "reason": reason})

    _eval_metric(
        "Output tok/s",
        b_pri["throughput"].get("in_window_output_tok_s"),
        c_pri["throughput"].get("in_window_output_tok_s"),
        lower_is_better=False,
        unit="tok/s",
    )
    _eval_metric(
        "Per-User p50",
        (b_pri["throughput"].get("user_decode_tok_s") or {}).get("p50"),
        (c_pri["throughput"].get("user_decode_tok_s") or {}).get("p50"),
        lower_is_better=False,
        unit="tok/s",
    )
    _eval_metric(
        "TTFT p99",
        (b_pri["latency"].get("ttft_ms") or {}).get("p99"),
        (c_pri["latency"].get("ttft_ms") or {}).get("p99"),
        lower_is_better=True,
        unit="ms",
    )
    _eval_metric(
        "SLO Goodput",
        b_pri["throughput"].get("slo_goodput_pct"),
        c_pri["throughput"].get("slo_goodput_pct"),
        lower_is_better=False,
        is_pp=True,
        unit="%",
    )

    b_san = b_pri.get("sanity") if isinstance(b_pri.get("sanity"), dict) else None
    c_san = c_pri.get("sanity") if isinstance(c_pri.get("sanity"), dict) else None
    b_clean = (
        float(b_san["clean_pct"])
        if (b_san and int(b_san.get("checked_count") or 0) > 0 and b_san.get("clean_pct") is not None)
        else None
    )
    c_clean = (
        float(c_san["clean_pct"])
        if (c_san and int(c_san.get("checked_count") or 0) > 0 and c_san.get("clean_pct") is not None)
        else None
    )
    if b_clean is not None and c_clean is not None:
        san_diff = round(c_clean - b_clean, 2)
        san_reg = ((b_clean - c_clean) > 2.0) or (b_clean >= 98.0 and c_clean < 95.0)
        checks.append({
            "metric": "Sanity clean %",
            "baseline": b_clean,
            "candidate": c_clean,
            "delta_pct": san_diff,
            "regressed": san_reg,
            "unit": "%",
        })
        if san_reg:
            s_sign = "+" if san_diff >= 0 else ""
            failures.append(
                f"Sanity clean % regressed {s_sign}{san_diff:.1f}pp "
                f"({b_clean:.1f}% -> {c_clean:.1f}%; limit -2.0pp, floor 95.0%)"
            )

    b_tool_leaks = int(b_san.get("tool_leak_count") or 0) if b_san else 0
    c_tool_leaks = int(c_san.get("tool_leak_count") or 0) if c_san else 0
    if c_tool_leaks > b_tool_leaks:
        checks.append({
            "metric": "Tool tag leaks",
            "baseline": float(b_tool_leaks),
            "candidate": float(c_tool_leaks),
            "delta_pct": float(c_tool_leaks - b_tool_leaks),
            "regressed": True,
            "unit": "",
        })
        failures.append(
            f"Tool tag leaks increased ({b_tool_leaks} -> {c_tool_leaks} raw tool-tag leak(s))"
        )

    b_tool_pct = _sanity_tool_valid_pct(b_san)
    c_tool_pct = _sanity_tool_valid_pct(c_san)
    if b_tool_pct is not None and c_tool_pct is not None:
        t_diff = round(c_tool_pct - b_tool_pct, 2)
        t_reg = ((b_tool_pct - c_tool_pct) > 2.0) or (b_tool_pct >= 98.0 and c_tool_pct < 95.0)
        checks.append({
            "metric": "Tool Valid %",
            "baseline": b_tool_pct,
            "candidate": c_tool_pct,
            "delta_pct": t_diff,
            "regressed": t_reg,
            "unit": "%",
        })
        if t_reg:
            t_sign = "+" if t_diff >= 0 else ""
            failures.append(
                f"Tool Valid % regressed {t_sign}{t_diff:.1f}pp "
                f"({b_tool_pct:.1f}% -> {c_tool_pct:.1f}%; limit -2.0pp, floor 95.0%)"
            )

    b_can = baseline.get("canary") if isinstance(baseline.get("canary"), dict) and baseline.get("canary") else None
    c_can = candidate.get("canary") if isinstance(candidate.get("canary"), dict) and candidate.get("canary") else None
    if c_can is not None:
        can_failed = c_can.get("passed") is False
        b_can_val = (1.0 if b_can.get("passed") else 0.0) if (b_can is not None and "passed" in b_can) else None
        c_can_val = 0.0 if can_failed else 1.0
        checks.append({
            "metric": "Canary",
            "baseline": b_can_val,
            "candidate": c_can_val,
            "delta_pct": None,
            "regressed": can_failed,
            "unit": "",
        })
        if can_failed:
            tot_p = int(c_can.get("total_probes") or 0)
            post_p = int(c_can.get("post_passed") or 0)
            drift_n = int(c_can.get("drift_count") or 0)
            det_parts: list[str] = []
            if tot_p > 0:
                det_parts.append(f"{post_p}/{tot_p} post-load passed")
            if drift_n > 0:
                det_parts.append(f"{drift_n} drifted")
            det_txt = f" ({', '.join(det_parts)})" if det_parts else ""
            failures.append(f"Canary integrity check FAILED{det_txt}")

    b_ar = b_pri.get("abort_resilience") if isinstance(b_pri.get("abort_resilience"), dict) else None
    c_ar = c_pri.get("abort_resilience") if isinstance(c_pri.get("abort_resilience"), dict) else None
    b_leak = bool(b_ar.get("leak_suspected")) if b_ar else False
    c_leak = bool(c_ar.get("leak_suspected")) if c_ar else False
    if c_leak and not b_leak:
        c_slots = c_ar.get("post_drain_active_slots") if c_ar else None
        c_ab = int(c_ar.get("aborted_count") or 0) if c_ar else 0
        checks.append({
            "metric": "Post-drain KV/slot leak",
            "baseline": 0.0,
            "candidate": float(c_slots) if c_slots is not None else 1.0,
            "delta_pct": None,
            "regressed": True,
            "unit": "",
        })
        failures.append(
            f"Post-drain KV/slot leak detected (active slots={c_slots} after {c_ab} client aborts)"
        )

    # Check matching stages when both artifacts are multi-stage (e.g., full-diagnostic / sweep)
    b_stages = baseline.get("stages") or []
    c_stages = candidate.get("stages") or []
    if len(b_stages) > 1 and len(c_stages) > 1:
        c_by_name = {s.get("stage_name"): s for s in c_stages if isinstance(s, dict) and s.get("stage_name")}
        for b_st in b_stages:
            sname = b_st.get("stage_name") if isinstance(b_st, dict) else None
            c_st = c_by_name.get(sname) if sname else None
            if c_st is None:
                continue
            _eval_metric(
                f"Stage {sname} Output tok/s",
                b_st["throughput"].get("in_window_output_tok_s"),
                c_st["throughput"].get("in_window_output_tok_s"),
                lower_is_better=False,
                unit="tok/s",
                record_stage=True,
            )
            _eval_metric(
                f"Stage {sname} TTFT p99",
                (b_st["latency"].get("ttft_ms") or {}).get("p99"),
                (c_st["latency"].get("ttft_ms") or {}).get("p99"),
                lower_is_better=True,
                unit="ms",
                record_stage=True,
            )

    return {
        "passed": len(failures) == 0,
        "threshold_pct": threshold,
        "checks": checks,
        "failures": failures,
        "stage_regressions": stage_regressions,
        "audit": audit_comparability([baseline, candidate]),
    }


def format_regression_verdict(
    result: dict[str, Any],
    *,
    baseline_label: str = "",
    candidate_label: str = "",
    markdown: bool = False,
    color: bool | None = None,
    width: int | None = None,
) -> str:
    """Render a compact [PASS]/[FAIL] regression gate verdict line/block."""
    use_color = False if markdown else (should_use_color() if color is None else color)
    st_c = _Style(use_color)
    thr = float(result["threshold_pct"])
    passed = bool(result["passed"])
    failures: list[str] = list(result.get("failures") or [])
    pair_txt = f"{candidate_label} vs {baseline_label}" if (baseline_label and candidate_label) else ""
    scope = f" ({pair_txt})" if pair_txt else ""

    if markdown:
        lines = ["### Regression Gate"]
        if passed:
            lines.append(f"- **[PASS]** (`<={thr:.1f}%`){scope}: all checked metrics within threshold.")
        else:
            lines.append(f"- **[FAIL]** (`>{thr:.1f}%`){scope}: {len(failures)} regression(s) detected:")
            for reason in failures:
                lines.append(f"  - {reason}")
        return "\n".join(lines)

    w = _detect_width(width)
    bar_w = min(w, 76)
    if passed:
        badge = st_c.wrap("[PASS]", _BOLD, _GREEN)
        lim_txt = st_c.dim(f"(<={thr:.1f}%){scope}:")
        return "\n".join(_wrap_parts(f"  {badge} {st_c.bold('Regression Gate')} ", [lim_txt, "all checked metrics within threshold"], width=bar_w, sep=" ", cont_indent="    "))

    badge = st_c.wrap("[FAIL]", _BOLD, _RED)
    lim_txt = st_c.dim(f"(>{thr:.1f}%){scope}:")
    if len(failures) == 1:
        out = _wrap_parts(f"  {badge} {st_c.bold('Regression Gate')} ", [lim_txt], width=bar_w, sep=" ", cont_indent="    ")
        for chunk in textwrap.wrap(failures[0], width=max(24, bar_w - 4)):
            out.append(f"    {chunk}")
        return "\n".join(out)
    out = _wrap_parts(f"  {badge} {st_c.bold('Regression Gate')} ", [f"{lim_txt} {len(failures)} regressions"], width=bar_w, sep=" ", cont_indent="    ")
    bullet = st_c.wrap("·", _RED)
    for reason in failures:
        for idx, chunk in enumerate(textwrap.wrap(reason, width=max(24, bar_w - 6))):
            prefix = f"    {bullet} " if idx == 0 else "      "
            out.append(f"{prefix}{chunk}")
    return "\n".join(out)


def format_baseline_delta(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_regression_pct: float | None = None,
    color: bool | None = None,
    width: int | None = None,
) -> tuple[str, bool]:
    """Render a compact Δ vs Baseline block (terminal & phone friendly) and optional regression gate verdict."""
    use_color = should_use_color() if color is None else color
    st_c = _Style(use_color)
    w = _detect_width(width)
    bar_w = min(w, 76)
    phone = bar_w < 64

    b_meta = baseline["meta"]
    b_lbl = str(b_meta.get("label") or b_meta.get("model") or "baseline")
    b_pri = baseline["primary"]
    c_pri = candidate["primary"]
    b_tp, c_tp = b_pri["throughput"], c_pri["throughput"]
    b_lat, c_lat = b_pri["latency"], c_pri["latency"]

    def _delta_tag(
        base: float | None,
        cand: float | None,
        *,
        lower_is_better: bool = False,
        is_pp: bool = False,
    ) -> str:
        if base is None or cand is None:
            return st_c.dim("(-)")
        if is_pp:
            diff = float(cand) - float(base)
            sign = "+" if diff >= 0 else ""
            raw = f"({sign}{diff:.1f}pp)"
            if abs(diff) < 0.5:
                return st_c.dim(raw)
            good = (diff < 0) if lower_is_better else (diff > 0)
            return st_c.wrap(raw, _BOLD, _GREEN if good else _RED)
        if base == 0:
            return st_c.dim("(-)")
        pct = (float(cand) - float(base)) / abs(float(base)) * 100.0
        sign = "+" if pct >= 0 else ""
        raw = f"({sign}{pct:.1f}%)"
        if abs(pct) < 1.0:
            return st_c.dim(raw)
        good = (pct < 0) if lower_is_better else (pct > 0)
        return st_c.wrap(raw, _BOLD, _GREEN if good else _RED)

    b_out, c_out = b_tp.get("in_window_output_tok_s"), c_tp.get("in_window_output_tok_s")
    b_usr = (b_tp.get("user_decode_tok_s") or {}).get("p50")
    c_usr = (c_tp.get("user_decode_tok_s") or {}).get("p50")
    b_pf, c_pf = b_tp.get("in_window_prefill_tok_s"), c_tp.get("in_window_prefill_tok_s")
    b_t50, c_t50 = (b_lat.get("ttft_ms") or {}).get("p50"), (c_lat.get("ttft_ms") or {}).get("p50")
    b_t99, c_t99 = (b_lat.get("ttft_ms") or {}).get("p99"), (c_lat.get("ttft_ms") or {}).get("p99")
    b_stl = (b_lat.get("stalls") or {}).get("pct_decode_time_stalled_gt_250ms")
    c_stl = (c_lat.get("stalls") or {}).get("pct_decode_time_stalled_gt_250ms")
    b_slo, c_slo = b_tp.get("slo_goodput_pct"), c_tp.get("slo_goodput_pct")

    out_s = f"{st_c.bold(_fmt_num(c_out, suffix=' tok/s'))} {_delta_tag(b_out, c_out)}"
    usr_s = f"{st_c.bold(_fmt_num(c_usr, suffix=' tok/s'))} {_delta_tag(b_usr, c_usr)}"
    pf_s = f"{st_c.bold(_fmt_num(c_pf, digits=0, suffix=' tok/s'))} {_delta_tag(b_pf, c_pf)}"
    t50_s = f"{st_c.bold(_fmt_num(c_t50, suffix='ms'))} {_delta_tag(b_t50, c_t50, lower_is_better=True)}"
    t99_s = f"{st_c.bold(_fmt_num(c_t99, suffix='ms'))} {_delta_tag(b_t99, c_t99, lower_is_better=True)}"
    stl_s = f"{st_c.bold(_fmt_num(c_stl, suffix='%'))} {_delta_tag(b_stl, c_stl, lower_is_better=True, is_pp=True)}"
    slo_s = f"{st_c.bold(_fmt_num(c_slo, suffix='%'))} {_delta_tag(b_slo, c_slo, lower_is_better=False, is_pp=True)}"

    pipe_sep = f" {st_c.dim('│')} "
    dot_sep = f" {st_c.dim('·')} "
    cont_d = "    " if phone else "            "
    lines: list[str] = [st_c.section(f"Δ vs Baseline ({b_lbl})")]
    lines.extend(_wrap_parts(f"  {st_c.dim('Output   ')} ", [out_s, f"{st_c.dim('Usr50')} {usr_s}"], width=bar_w, sep=pipe_sep, cont_indent=cont_d))
    lines.extend(_wrap_parts(f"  {st_c.dim('Prefill  ')} ", [pf_s, f"{st_c.dim('SLO')} {slo_s}"], width=bar_w, sep=pipe_sep, cont_indent=cont_d))
    lines.extend(_wrap_parts(f"  {st_c.dim('TTFT     ')} ", [f"{st_c.dim('p50')} {t50_s}", f"{st_c.dim('p99')} {t99_s}"], width=bar_w, sep=dot_sep, cont_indent=cont_d))
    lines.append(f"  {st_c.dim('Stalls   ')} {stl_s}")

    if max_regression_pct is not None:
        reg = evaluate_regression(baseline, candidate, max_regression_pct=max_regression_pct)
        audit = reg["audit"]
        passed = bool(reg["passed"])
    else:
        reg = None
        audit = audit_comparability([baseline, candidate])
        passed = True

    warn_items = [c for c in audit if c.get("level") in ("WARN", "FAIL")]
    if warn_items:
        check_names = ", ".join(c["check"] for c in warn_items[:4])
        if len(warn_items) > 4:
            check_names += f" (+{len(warn_items) - 4} more)"
        warn_badge = st_c.wrap("[WARN]", _BOLD, _YELLOW)
        lines.extend(_wrap_finding(warn_badge, "drift", f"{check_names} (run `tokbench compare` for full audit)", width=bar_w, st_c=st_c))

    if reg is not None:
        lines.append(format_regression_verdict(reg, markdown=False, color=use_color, width=bar_w))

    return "\n".join(lines), passed
