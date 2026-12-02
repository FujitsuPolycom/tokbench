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
    lead_plain = f"  [MEDIUM] ({area}) "
    indent_w = 12
    avail_first = max(24, width - len(lead_plain))
    avail_cont = max(24, width - indent_w)
    wrapped = textwrap.wrap(message, width=avail_first, subsequent_indent="")
    if not wrapped:
        return [f"  {badge} {st_c.dim('(' + area + ')')}"]
    out = [f"  {badge} {st_c.dim('(' + area + ')')} {wrapped[0]}"]
    rest = " ".join(wrapped[1:])
    if rest:
        for chunk in textwrap.wrap(rest, width=avail_cont):
            out.append(" " * indent_w + chunk)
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
    """Render a colored, responsive, publication-grade summary for a single run."""
    use_color = should_use_color() if color is None else color
    st_c = _Style(use_color)
    w = _detect_width(width)
    bar_w = min(w, 98)
    narrow = bar_w < 90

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
        f"Window {win_lbl} (wall {artifact['wall_elapsed_seconds']}s)",
        f"Seed {cfg['seed']}",
        f"fp {cfg['workload_fingerprint']}",
    ])
    if cfg.get("transport") == "async":
        meta_line_parts.append("transport async")
    prompts_base = _path_basename(cfg.get("prompts_file"))
    if prompts_base:
        meta_line_parts.append(f"trace {prompts_base}")
    corpus_base = _path_basename(cfg.get("corpus_dir"))
    if corpus_base:
        meta_line_parts.append(f"corpus {corpus_base}")
    lines: list[str] = [
        f"{st_c.wrap('TOKBENCH', _BOLD, _WHITE)}  {st_c.dim('│')}  {id_hdr}  {st_c.dim('│')}  "
        f"{st_c.wrap(cfg['scenario_name'], _CYAN)} ({st['stage_name']} · {cfg['mode']})  {st_c.dim('│')}  "
        f"{st_c.wrap(eng.upper(), _BOLD, eng_col)}{partial_hdr_badge}",
        st_c.dim(" · ".join(meta_line_parts)) + hw_note,
    ]

    # Full-Diagnostic Suite Scorecard (when mode == "suite")
    scorecard = artifact.get("suite_scorecard") or []
    if scorecard:
        lines.append("")
        lines.append(st_c.section("Full-Diagnostic Engine Scorecard (Strengths & Weaknesses)"))
        for sc in scorecard:
            g = sc["grade"]
            g_col = _GREEN if g == "STRONG" else (_YELLOW if g == "OK" else _RED)
            g_badge = st_c.wrap(f"[{g:<6}]", _BOLD, g_col)
            axis_s = st_c.bold(f"{sc['axis']:<24}")
            lines.append(f"  {g_badge} {axis_s} {sc['note']}")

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
            lines.append(
                f"  {st_c.dim('Max Sustainable Goodput:')} {rps_s} "
                f"({st_c.bold(tok_s)} · User p50 {st_c.wrap(usr_s, _BRIGHT_CYAN)} · "
                f"TTFT p99 {t99_s} · SLO {slo_s} >= {k_tgt:.0f}%)"
            )
        else:
            slo_s = st_c.grade_pct_high_good(k_slo, good=k_tgt, warn=max(0.0, k_tgt - 15.0))
            lines.append(
                f"  {st_c.dim('Max Sustainable Goodput:')} {st_c.wrap('None', _BOLD, _RED)} "
                f"(starting RPS missed target SLO >= {k_tgt:.0f}%; observed SLO {slo_s})"
            )
        if k_fail is not None:
            lines.append(
                f"  {st_c.dim('Boundary:')} Breached at {st_c.wrap(f'{float(k_fail):.2f} req/s', _YELLOW)} "
                f"({k_n} stages tested)"
            )
        elif k_ceil and k_rps is not None:
            lines.append(
                f"  {st_c.dim('Boundary:')} Ceiling hit at {st_c.wrap(f'{float(k_rps):.2f} req/s', _GREEN)} "
                f"({k_n} stages tested without SLO breach)"
            )
        else:
            lines.append(f"  {st_c.dim('Boundary:')} {k_n} stages tested")

    # Sweep / Suite / Knee Stages Table
    if len(artifact["stages"]) > 1:
        lines.append("")
        st_title = "Diagnostic Stages" if scorecard else ("Goodput Knee Search Stages" if knee else "Sweep Stages")
        lines.append(st_c.section(st_title))
        if narrow:
            for stage in artifact["stages"]:
                stp, slat, scmp = stage["throughput"], stage["latency"], stage["comparability"]
                sname = f"{stage['stage_name']:<14}"
                lines.append(
                    f"  {st_c.bold(sname)} "
                    f"Out {st_c.wrap(_fmt_num(stp['in_window_output_tok_s']), _BOLD, _GREEN)}/s  "
                    f"TTFT50 {st_c.grade_ms(slat['ttft_ms']['p50'], warn=1000, bad=3000)}  "
                    f"p99 {st_c.grade_ms(slat['ttft_ms']['p99'], warn=2500, bad=6000)}  "
                    f"Err {scmp['error_rate_pct']:.1f}%"
                )
        else:
            lines.append(
                st_c.dim(
                    f"  {'Stage':<15} {'Out/s':>8} {'Usr50':>6} {'TTFT50':>9} {'TTFT99':>9} "
                    f"{'Gap50':>8} {'Stall%':>7} {'Cache%':>7} {'SLO%':>6} {'Err%':>6}"
                )
            )
            for stage in artifact["stages"]:
                stp, slat, scmp = stage["throughput"], stage["latency"], stage["comparability"]
                s_name = f"{stage['stage_name']:<15}"
                s_out = f"{_fmt_num(stp['in_window_output_tok_s']):>8}"
                s_usr = f"{_fmt_num((stp.get('user_decode_tok_s') or {}).get('p50')):>6}"
                s_step = slat.get("burst_gap_ms") if (slat.get("burst_gap_ms") or {}).get("count") else slat["itl_ms"]
                s_cache = scmp.get("reported_cache_hit_pct")
                s_cache_txt = f"{_fmt_num(s_cache):>6}%" if s_cache is not None else "      -"
                lines.append(
                    f"  {st_c.bold(s_name)} "
                    f"{st_c.wrap(s_out, _BOLD, _GREEN)} "
                    f"{st_c.wrap(s_usr, _BRIGHT_CYAN)} "
                    f"{st_c.grade_ms(slat['ttft_ms']['p50'], warn=1000, bad=3000, width=9)} "
                    f"{st_c.grade_ms(slat['ttft_ms']['p99'], warn=2500, bad=6000, width=9)} "
                    f"{st_c.grade_ms(s_step['p50'], warn=45, bad=90, width=8)} "
                    f"{st_c.grade_pct_low_good(slat['stalls'].get('pct_decode_time_stalled_gt_250ms'), warn=5, bad=15, width=7)} "
                    f"{st_c.wrap(s_cache_txt, _CYAN)} "
                    f"{st_c.grade_pct_high_good(stp.get('slo_goodput_pct'), good=85, warn=65, width=6)} "
                    f"{st_c.grade_pct_low_good(scmp['error_rate_pct'], warn=0.5, bad=2.0, width=6)}"
                )

    # Unified Performance & Latency (compact, high-density, zero lost metrics)
    lines.append("")
    lines.append(st_c.section("Performance & Latency"))
    out_val = f"{tp['in_window_output_tok_s']:,.1f} tok/s"
    pf_val = f"{tp['in_window_prefill_tok_s']:,.0f} tok/s"
    unc_pf = tp.get("in_window_uncached_prefill_tok_s")
    unc_val = f"({unc_pf:,.0f} uncached)" if unc_pf is not None else "(cache unreported)"
    rpm_val = f"{tp['completed_requests_per_min']:,.1f} req/min"
    ok_s = st_c.wrap(str(cmp_d["completed_ok"]), _GREEN)
    err_s = st_c.wrap(str(cmp_d["errors"]), _RED if cmp_d["errors"] else _GREEN)
    st_pct = lat["stalls"]["pct_decode_time_stalled_gt_250ms"]
    st_col = _RED if st_pct >= 10 else (_YELLOW if st_pct >= 3 else _GREEN)
    st250_txt = f"{lat['stalls']['gt_250ms']:,}"
    st1s_txt = f"{lat['stalls']['gt_1000ms']:,}"

    if narrow:
        lines.append(f"  {st_c.dim('Output Speed   ')} {st_c.wrap(out_val, _BOLD, _GREEN)}  {st_c.dim('│')}  {st_c.wrap(pf_val, _CYAN)} fill")
        if usr.get("p50") is not None:
            u50 = st_c.wrap(f"{usr['p50']:.1f} tok/s", _BOLD, _BRIGHT_CYAN)
            u10 = st_c.wrap(f"{usr['p10']:.1f}", _YELLOW if (usr.get("p10") or 0) < 15 else _GREEN)
            lines.append(
                f"  {st_c.dim('Per-User Speed ')} {u50} {st_c.dim('(p10:')}{u10}{st_c.dim(')')}  "
                f"{st_c.dim('TPOT')} {st_c.bold(_fmt_num(avg_tpot, suffix='ms'))}  "
                f"{st_c.dim('SLO')} {st_c.grade_pct_high_good(slo_pct, good=90.0, warn=70.0)}"
            )
        lines.append(f"  {st_c.dim('Requests       ')} {st_c.bold(rpm_val)} ({ok_s} ok · {err_s} err · {cmp_d['cancelled_at_shutdown']} cancel)")
    else:
        c1_w = 36

        def _row2(left: str, right: str) -> str:
            pad = max(2, c1_w - ansi_visible_len(left))
            return f"  {left}{' ' * pad}{st_c.dim('│')}  {right}"

        col1_a = f"{st_c.dim('Output    ')} {st_c.wrap(out_val, _BOLD, _GREEN)}"
        col2_a = f"{st_c.dim('Prefill ')} {st_c.wrap(pf_val, _BOLD, _CYAN)} {st_c.dim(unc_val)}"
        lines.append(_row2(col1_a, col2_a))
        if usr.get("p50") is not None:
            u50_s = f"{usr['p50']:.1f} tok/s"
            u10_col = _YELLOW if (usr.get("p10") or 0) < 15 else _GREEN
            u10_s = st_c.wrap(f"{usr['p10']:.1f}", u10_col)
            col1_b = f"{st_c.dim('Per-User  ')} {st_c.wrap(u50_s, _BOLD, _BRIGHT_CYAN)} {st_c.dim('(p10:')}{u10_s}{st_c.dim(')')}"
        else:
            col1_b = f"{st_c.dim('Rate      ')} {st_c.bold(rpm_val)}"
        tpot_s = st_c.bold(_fmt_num(avg_tpot, suffix=" ms/tok"))
        slo_s = st_c.grade_pct_high_good(slo_pct, good=90.0, warn=70.0)
        col2_b = f"{st_c.dim('TPOT    ')} {tpot_s} {st_c.dim('· SLO')} {slo_s} {st_c.dim('·')} {st_c.bold(rpm_val)}"
        lines.append(_row2(col1_b, col2_b))

    lines.append(
        f"  {st_c.dim('TTFT      ')} "
        f"{st_c.dim('p50')} {st_c.grade_ms(lat['ttft_ms']['p50'], warn=1000, bad=3000, width=9)}  "
        f"{st_c.dim('p90')} {st_c.grade_ms(lat['ttft_ms']['p90'], warn=2000, bad=5000, width=9)}  "
        f"{st_c.dim('p99')} {st_c.grade_ms(lat['ttft_ms']['p99'], warn=2500, bad=6000, width=9)}  "
        f"{st_c.dim('max')} {_fmt_num(lat['ttft_ms']['max'], suffix='ms'):>9}"
    )
    reas = st.get("reasoning") if isinstance(st.get("reasoning"), dict) else None
    if reas and int(reas.get("reasoning_request_count") or 0) > 0:
        r_ttfa = reas.get("ttfa_ms") or {}
        r_think = reas.get("think_pct") or {}
        r_cnt = int(reas.get("reasoning_request_count") or 0)
        r_tot = int(cmp_d.get("completed_ok") or r_cnt)
        ans_cnt = int(r_ttfa.get("count") or 0)
        t_p50_s = _fmt_num(r_think.get("p50"), suffix="%")
        if ans_cnt <= 0:
            lines.append(
                f"  {st_c.dim('TTFA      ')} "
                f"{st_c.wrap(f'n/a (0/{r_cnt} answered; hit max_tokens thinking)', _YELLOW)}  "
                f"{st_c.dim('·')}  Think {st_c.wrap(t_p50_s, _BOLD, _MAGENTA)} "
                f"{st_c.dim(f'(p50) across {r_cnt}/{r_tot} reqs')}"
            )
        else:
            ans_note = f"  {st_c.dim(f'({ans_cnt}/{r_cnt} answered)')}" if ans_cnt < r_cnt else ""
            lines.append(
                f"  {st_c.dim('TTFA      ')} "
                f"{st_c.dim('p50')} {st_c.grade_ms(r_ttfa.get('p50'), warn=2500, bad=8000, width=9)}  "
                f"{st_c.dim('p99')} {st_c.grade_ms(r_ttfa.get('p99'), warn=5000, bad=15000, width=9)}{ans_note}  "
                f"{st_c.dim('·')}  Think {st_c.wrap(t_p50_s, _BOLD, _MAGENTA)} "
                f"{st_c.dim(f'(p50) across {r_cnt}/{r_tot} reqs')}"
            )
    lines.append(
        f"  {st_c.dim(f'{step_label:<10}')} "
        f"{st_c.dim('p50')} {st_c.grade_ms(step_lat['p50'], warn=45, bad=90, width=9)}  "
        f"{st_c.dim('p90')} {st_c.grade_ms(step_lat['p90'], warn=90, bad=200, width=9)}  "
        f"{st_c.dim('p99')} {st_c.grade_ms(step_lat['p99'], warn=200, bad=500, width=9)}  "
        f"{st_c.dim('max')} {_fmt_num(step_lat['max'], suffix='ms'):>9}"
    )
    lines.append(
        f"  {st_c.dim('Stalls    ')} "
        f">100ms {lat['stalls']['gt_100ms']:,} · "
        f">250ms {st_c.wrap(st250_txt, _BOLD, st_col)} · "
        f">500ms {lat['stalls']['gt_500ms']:,} · "
        f">1s {st_c.wrap(st1s_txt, _RED if lat['stalls']['gt_1000ms'] else _GREEN)} "
        f"({st_c.wrap(f'{st_pct:.1f}%', _BOLD, st_col)} stalled)"
    )
    lines.append(
        f"  {st_c.dim('Workload  ')} "
        f"{ok_s} ok · {err_s} err · {cmp_d['cancelled_at_shutdown']} cancel {st_c.dim('│')} "
        f"in {_fmt_num(cmp_d['avg_prompt_tokens'], digits=0)} · "
        f"out {_fmt_num(cmp_d['avg_completion_tokens'], digits=0)} · "
        f"cache {st_c.wrap(_fmt_num(cmp_d['reported_cache_hit_pct'], suffix='%'), _CYAN)} · "
        f"early EOS {cmp_d['early_eos_pct']:.1f}%"
    )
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
        lines.append(
            f"  {st_c.dim('Open-Loop ')} "
            f"achieved {st_c.wrap(ach_txt, _BOLD, ach_col)} / target {tgt_txt} rps · "
            f"queue wait p50 {q50} p99 {q99} · "
            f"cap-blocked {cap_s}"
        )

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
        san_line = (
            f"  {st_c.dim('Sanity    ')} "
            f"{st_c.wrap(f'{clean_pct:.1f}%', _BOLD, clean_col)} clean "
            f"({loops_s} · {garb_s} · {empty_s})"
        )
        json_pct = _sanity_json_valid_pct(sanity)
        json_trunc = int(sanity.get("json_truncated_count") or 0)
        if json_pct is not None:
            json_s = st_c.grade_pct_high_good(json_pct, good=99.0, warn=95.0)
            trunc_s = st_c.dim(f" ({json_trunc} trunc)") if json_trunc else ""
            san_line += f" · JSON {json_s}{trunc_s}"
        elif json_trunc > 0:
            san_line += f" · JSON {st_c.wrap(f'n/a ({json_trunc} trunc)', _YELLOW)}"
        tool_pct = _sanity_tool_valid_pct(sanity)
        tool_trunc = int(sanity.get("tool_truncated_count") or 0)
        tool_leak = int(sanity.get("tool_leak_count") or 0)
        if tool_pct is not None:
            tool_s = st_c.grade_pct_high_good(tool_pct, good=99.0, warn=95.0)
            t_trunc_s = st_c.dim(f" ({tool_trunc} trunc)") if tool_trunc else ""
            san_line += f" · Tools {tool_s}{t_trunc_s}"
        elif tool_trunc > 0:
            san_line += f" · Tools {st_c.wrap(f'n/a ({tool_trunc} trunc)', _YELLOW)}"
        if tool_leak > 0:
            leak_word = "tag leak" if tool_leak == 1 else "tag leaks"
            san_line += f" · {st_c.wrap(f'{tool_leak} {leak_word}', _BOLD, _RED)}"
        if canary is not None:
            can_lbl, can_ok = _format_canary_label(canary)
            can_s = st_c.wrap(can_lbl, _BOLD, _GREEN if can_ok else _RED)
            san_line += f" · Canary {can_s}"
        lines.append(san_line)
    elif canary is not None:
        can_lbl, can_ok = _format_canary_label(canary)
        can_s = st_c.wrap(can_lbl, _BOLD, _GREEN if can_ok else _RED)
        lines.append(f"  {st_c.dim('Canary    ')} {can_s}")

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
                if narrow:
                    for part in row1_parts:
                        lines.append(f"  {part}")
                else:
                    lines.append("  " + f"  {st_c.dim('·')}  ".join(row1_parts))

            row2_parts: list[str] = []
            if t50_rng:
                row2_parts.append(f"{st_c.dim('TTFT p50')} {st_c.bold(t50_rng)}")
            if t99_rng:
                row2_parts.append(f"{st_c.dim('TTFT p99')} {st_c.bold(t99_rng)}")
            if row2_parts:
                if narrow:
                    for part in row2_parts:
                        lines.append(f"  {part}")
                else:
                    lines.append("  " + f"  {st_c.dim('·')}  ".join(row2_parts))

            row3_parts: list[str] = []
            if stl_rng:
                row3_parts.append(f"{st_c.dim('Stalls')} {st_c.bold(stl_rng)}")
            if slo_rng:
                row3_parts.append(f"{st_c.dim('SLO')} {st_c.bold(slo_rng)}")
            if ple_rng:
                row3_parts.append(f"{st_c.dim('PLE wait')} {st_c.bold(ple_rng)}")
            if row3_parts:
                lines.append("  " + f"  {st_c.dim('·')}  ".join(row3_parts))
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
                    lines.append(f"  {st_c.dim('Discarded Run 1: ' + ', '.join(d_parts))}")
                else:
                    lines.append(f"  {st_c.dim('Discarded Run 1: cold-cache warmup pass excluded')}")
            else:
                lines.append(f"  {st_c.dim('Discarded Run 1: cold-cache warmup pass excluded')}")

    # Per-Traffic-Class Breakdown (Responsive!)
    lines.append("")
    lines.append(st_c.section("Per-Traffic-Class"))
    if narrow:
        for cname, cdata in st["by_class"].items():
            c_usr = (cdata.get("user_tok_s") or {}).get("p50")
            c_step = cdata.get("burst_gap_ms") if (cdata.get("burst_gap_ms") or {}).get("count") else cdata["itl_ms"]
            lines.append(
                f"  {st_c.cls_name(cname)}  "
                f"ok={cdata['completed']}  in={_fmt_num(cdata['avg_prompt_tokens'], digits=0)}  "
                f"out={_fmt_num(cdata['avg_completion_tokens'], digits=0)}  "
                f"cache={_fmt_num(cdata['cache_hit_pct'], suffix='%')}"
            )
            lines.append(
                f"    TTFT p50 {st_c.grade_ms(cdata['ttft_ms']['p50'], warn=1000, bad=3000)} "
                f"p99 {st_c.grade_ms(cdata['ttft_ms']['p99'], warn=2500, bad=6000)} │ "
                f"Gap p50 {st_c.grade_ms(c_step['p50'], warn=45, bad=90)} "
                f"p99 {st_c.grade_ms(c_step['p99'], warn=200, bad=500)} │ "
                f"usr {st_c.wrap(_fmt_num(c_usr, suffix='/s'), _BRIGHT_CYAN)}"
            )
    else:
        gap_hdr = "Gap p50" if use_burst else "ITL p50"
        gap_hdr99 = "Gap p99" if use_burst else "ITL p99"
        lines.append(
            st_c.dim(
                f"  {'Class':<19} {'OK':>4} {'Prompt':>7} {'Out':>5} {'Cache%':>7} "
                f"{'Usr/s':>6} {'TTFT p50':>10} {'TTFT p99':>10} {gap_hdr:>9} {gap_hdr99:>9}"
            )
        )
        for cname, cdata in st["by_class"].items():
            c_usr = (cdata.get("user_tok_s") or {}).get("p50")
            c_step = cdata.get("burst_gap_ms") if (cdata.get("burst_gap_ms") or {}).get("count") else cdata["itl_ms"]
            c_cache_s = f"{_fmt_num(cdata['cache_hit_pct'], suffix='%'):>7}"
            c_usr_s = f"{_fmt_num(c_usr):>6}"
            lines.append(
                f"  {st_c.cls_name(cname, 19)} {cdata['completed']:>4} "
                f"{_fmt_num(cdata['avg_prompt_tokens'], digits=0):>7} "
                f"{_fmt_num(cdata['avg_completion_tokens'], digits=0):>5} "
                f"{st_c.wrap(c_cache_s, _CYAN)} "
                f"{st_c.wrap(c_usr_s, _BRIGHT_CYAN)} "
                f"{st_c.grade_ms(cdata['ttft_ms']['p50'], warn=1000, bad=3000, width=10)} "
                f"{st_c.grade_ms(cdata['ttft_ms']['p99'], warn=2500, bad=6000, width=10)} "
                f"{st_c.grade_ms(c_step['p50'], warn=45, bad=90, width=9)} "
                f"{st_c.grade_ms(c_step['p99'], warn=200, bad=500, width=9)}"
            )

    # Rolling Checkpoints
    checkpoints = st.get("checkpoints") or []
    if checkpoints:
        lines.append("")
        lines.append(st_c.section("Rolling Checkpoints (Interval vs Cumulative)"))
        if narrow:
            for cp in checkpoints:
                kv = (cp.get("flare") or {}).get("avg_kv_pct")
                kv_s = f" KV={kv:.0f}%" if kv is not None else ""
                cp_lbl = f"{cp['label']:<9}"
                cp_int = f"{cp['interval_output_tok_s']:.1f}"
                cp_cum = f"{cp['cumulative_output_tok_s']:.1f}"
                lines.append(
                    f"  {st_c.wrap(cp_lbl, _CYAN)} "
                    f"int={st_c.wrap(cp_int, _GREEN)} "
                    f"cum={st_c.wrap(cp_cum, _BRIGHT_CYAN)} tok/s │ "
                    f"TTFT50={_fmt_num(cp['interval_ttft_p50_ms'], suffix='ms')} "
                    f"st={cp['interval_stalls_gt_250ms']}{kv_s}"
                )
        else:
            lines.append(
                st_c.dim(
                    f"  {'Interval':<12} {'Int tok/s':>10} {'Cum tok/s':>10} {'Prefill/s':>10} "
                    f"{'TTFT p50':>10} {'TTFT p99':>10} {'ITL p50':>9} {'Stall>250':>10} {'KV%':>6}"
                )
            )
            for cp in checkpoints:
                kv = (cp.get("flare") or {}).get("avg_kv_pct")
                cp_lbl = f"{cp['label']:<12}"
                cp_int = f"{_fmt_num(cp['interval_output_tok_s']):>10}"
                cp_cum = f"{_fmt_num(cp['cumulative_output_tok_s']):>10}"
                lines.append(
                    f"  {st_c.wrap(cp_lbl, _CYAN)} "
                    f"{st_c.wrap(cp_int, _GREEN)} "
                    f"{st_c.wrap(cp_cum, _BRIGHT_CYAN)} "
                    f"{_fmt_num(cp['interval_prefill_tok_s'], digits=0):>10} "
                    f"{st_c.grade_ms(cp['interval_ttft_p50_ms'], warn=1000, bad=3000, width=10)} "
                    f"{st_c.grade_ms(cp['interval_ttft_p99_ms'], warn=2500, bad=6000, width=10)} "
                    f"{st_c.grade_ms(cp['interval_itl_p50_ms'], warn=45, bad=90, width=9)} "
                    f"{_fmt_num(cp['interval_stalls_gt_250ms'], digits=0):>10} "
                    f"{st_c.grade_pct_low_good(kv, warn=80, bad=92, width=6)}"
                )
        stab = st.get("stability")
        if isinstance(stab, dict) and stab.get("checkpoint_count"):
            g = str(stab.get("grade") or "-")
            g_col = _GREEN if g == "STEADY" else (_YELLOW if g == "DRIFT" else _RED)
            fl = float(stab.get("first_to_last_pct") or 0.0)
            fl_sign = "+" if fl >= 0 else ""
            lines.append(
                f"  {st_c.dim('Stability  ')} {st_c.wrap(f'[{g}]', _BOLD, g_col)} "
                f"{_fmt_num(stab.get('min_tok_s'))}–{_fmt_num(stab.get('max_tok_s'))} tok/s "
                f"({stab['checkpoint_count']} intervals) · 1st→last {fl_sign}{fl:.1f}% · CV {stab.get('cv_pct', 0.0):.1f}%"
            )

    # Flare Helios Internal Telemetry (compact 3 rows on wide)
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
        kv_cache_note = f" · cache tails {st_c.wrap(f'{cached_tail:.1f}%', _CYAN)}" if cached_tail is not None else ""
        cap_s = _fmt_compact_tokens(fs.get("total_kv_token_capacity"))
        wall_ple_note = f"({fs['ple_readiness_wait_pct_of_wall']:.2f}% wall)"

        if narrow:
            lines.append(
                f"  {st_c.dim('Slots / Queue')} active {st_c.bold(act_s)} (max {fs['max_active_slots']}) · "
                f"pending {st_c.wrap(pend_s, _RED if fs['avg_pending_queue'] >= 1 else _GREEN)} (max {fs['max_pending_queue']})"
            )
            lines.append(
                f"  {st_c.dim('GPU / PLE    ')} GPU {st_c.grade_pct_high_good(fs['gpu_busy_pct'], good=80, warn=65)} · "
                f"PLE wait {st_c.grade_pct_low_good(fs['ple_readiness_wait_pct_of_gpu'], warn=5, bad=12)} {st_c.dim(wall_ple_note)}"
            )
        else:
            lines.append(
                f"  {st_c.dim('Slots / GPU ')} "
                f"active {st_c.bold(act_s)} (max {fs['max_active_slots']}) · "
                f"pending {st_c.wrap(pend_s, _RED if fs['avg_pending_queue'] >= 1 else _GREEN)} (max {fs['max_pending_queue']}) "
                f"{st_c.dim('│')} GPU {st_c.grade_pct_high_good(fs['gpu_busy_pct'], good=80, warn=65)} · "
                f"PLE wait {st_c.grade_pct_low_good(fs['ple_readiness_wait_pct_of_gpu'], warn=5, bad=12)} {st_c.dim(wall_ple_note)}"
            )
        lines.append(
            f"  {st_c.dim('Decode / MTP')} "
            f"server {st_c.wrap(gen_s, _GREEN)} · "
            f"batch/step {_fmt_num(fs['avg_batch_per_verify_step'])} · "
            f"accept {st_c.wrap(_fmt_num(acc_pct, suffix='%'), _BRIGHT_CYAN)} · "
            f"{_fmt_num(fs['tokens_per_verify_round'])} tok/round"
        )
        lines.append(
            f"  {st_c.dim('KV Pool     ')} "
            f"alloc {st_c.grade_pct_low_good(alloc_kv, warn=92, bad=98)} "
            f"(peak {st_c.grade_pct_low_good(peak_alloc_kv, warn=95, bad=99)}){kv_cache_note} · "
            f"cap {cap_s} tok · reuse {st_c.wrap(reuse_s, _CYAN)} · host hits {fs['host_hits']}"
        )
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
            slot_joined = " · ".join(slot_parts)
            kv_joined = " · ".join(kv_parts)
            if slot_parts and kv_parts:
                if narrow:
                    lines.append(f"  {st_c.dim('Slots       ')} {slot_joined}")
                    lines.append(f"  {st_c.dim('KV Cache    ')} {kv_joined}")
                else:
                    lines.append(f"  {st_c.dim('Slots / KV  ')} {slot_joined} {st_c.dim('│')} {kv_joined}")
            elif slot_parts:
                lines.append(f"  {st_c.dim('Slots       ')} {slot_joined}")
            else:
                lines.append(f"  {st_c.dim('KV Cache    ')} {kv_joined}")

    # Combined Diagnostics & Bottleneck Findings (one compact block)
    all_diags: list[dict[str, Any]] = list(st.get("client_diagnostics") or [])
    if tel.get("diagnostics"):
        all_diags.extend(tel["diagnostics"])
    sanity_issues = list((sanity.get("sample_issues") or [])[:3]) if sanity else []
    if all_diags or sanity_issues:
        lines.append("")
        lines.append(st_c.section("Workload Diagnostics"))
        for d in all_diags:
            lines.extend(_wrap_finding(st_c.badge(d["severity"]), d["area"], d["message"], width=bar_w, st_c=st_c))
        for iss in sanity_issues:
            if not isinstance(iss, dict):
                continue
            req_id = str(iss.get("request_id") or "?")
            cls_s = str(iss.get("class") or "")
            tags = ", ".join(str(x) for x in (iss.get("issues") or [])) or "issue"
            raw_exc = str(iss.get("excerpt") or "").replace("\r", " ").replace("\n", " ").strip()
            if len(raw_exc) > 72:
                raw_exc = raw_exc[:69] + "..."
            cls_part = f"/{cls_s}" if cls_s else ""
            exc_part = f': "{raw_exc}"' if raw_exc else ""
            lines.append(
                f"  {st_c.wrap('!', _BOLD, _YELLOW)} {st_c.dim('sanity')} "
                f"[{req_id}{cls_part}] {st_c.wrap(tags, _RED)}{exc_part}"
            )

    if cmp_d.get("sample_errors"):
        lines.append("")
        lines.append(st_c.section("Sample Errors"))
        for err in cmp_d["sample_errors"]:
            lines.append(f"  {st_c.wrap('✗', _RED)} {err}")

    # Compact, screenshot-ready Summary Card at the bottom of the final page
    lines.append("")
    lines.extend(_format_share_card(artifact, st_c=st_c, width=w))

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

    card_w = min(88, max(46, width))
    inner = card_w - 4  # "│ " + content + " │"

    def _box_row(content: str) -> str:
        clipped = ansi_truncate(content, inner)
        pad = max(0, inner - ansi_visible_len(clipped))
        return f"{st_c.dim('│')} {clipped}{' ' * pad} {st_c.dim('│')}"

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
    if len(stages) > 1:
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
        out.append(_box_row(hdr))

    meta_parts: list[str] = []
    hw_tag = str(meta.get("hardware") or "").strip()
    notes_tag = str(meta.get("notes") or "").strip()
    if hw_tag:
        meta_parts.append(hw_tag)
    if notes_tag:
        meta_parts.append(notes_tag)
    if meta_parts:
        out.append(_box_row(st_c.dim(" · ".join(meta_parts))))

    if len(stages) > 1:
        scorecard = artifact.get("suite_scorecard") or []
        grade_by_stage = {sc["stage"]: sc.get("grade", "-") for sc in scorecard}
        has_grades = bool(grade_by_stage)

        if card_w >= 68:
            if has_grades:
                out.append(
                    _box_row(
                        st_c.dim(f"{'Stage':<15} {'Out/s':>7} {'Usr50':>6} {'TTFT50':>8} {'Stall%':>7} {'SLO%':>6} {'Grade':>7}")
                    )
                )
            else:
                out.append(
                    _box_row(
                        st_c.dim(f"{'Stage':<15} {'Out/s':>7} {'Usr50':>6} {'TTFT50':>8} {'TTFT99':>8} {'Stall%':>7} {'SLO%':>6}")
                    )
                )
            for sg in stages:
                stp, slat = sg["throughput"], sg["latency"]
                sname = f"{sg['stage_name']:<15}"[:15]
                sout = f"{_fmt_num(stp['in_window_output_tok_s']):>7}"
                susr = f"{_fmt_num((stp.get('user_decode_tok_s') or {}).get('p50')):>6}"
                st50 = st_c.grade_ms(slat["ttft_ms"]["p50"], warn=1000, bad=3000, width=8)
                sstl = st_c.grade_pct_low_good(slat["stalls"].get("pct_decode_time_stalled_gt_250ms"), warn=5, bad=15, width=7)
                sslo = st_c.grade_pct_high_good(stp.get("slo_goodput_pct"), good=85, warn=65, width=6)
                if has_grades:
                    g = grade_by_stage.get(sg["stage_name"], "-")
                    g_col = _GREEN if g == "STRONG" else (_YELLOW if g == "OK" else (_RED if g == "WEAK" else _GRAY))
                    g_txt = st_c.wrap(f"{g:>7}", _BOLD, g_col)
                    out.append(_box_row(f"{st_c.bold(sname)} {st_c.wrap(sout, _BOLD, _GREEN)} {st_c.wrap(susr, _BRIGHT_CYAN)} {st50} {sstl} {sslo} {g_txt}"))
                else:
                    st99 = st_c.grade_ms(slat["ttft_ms"]["p99"], warn=2500, bad=6000, width=8)
                    out.append(_box_row(f"{st_c.bold(sname)} {st_c.wrap(sout, _BOLD, _GREEN)} {st_c.wrap(susr, _BRIGHT_CYAN)} {st50} {st99} {sstl} {sslo}"))
        else:
            out.append(_box_row(st_c.dim(f"{'Stage':<14} {'Out/s':>7} {'TTFT50':>8} {'SLO%':>6}")))
            for sg in stages:
                stp, slat = sg["throughput"], sg["latency"]
                sname = f"{sg['stage_name']:<14}"[:14]
                sout = f"{_fmt_num(stp['in_window_output_tok_s']):>7}"
                st50 = st_c.grade_ms(slat["ttft_ms"]["p50"], warn=1000, bad=3000, width=8)
                sslo = st_c.grade_pct_high_good(stp.get("slo_goodput_pct"), good=85, warn=65, width=6)
                out.append(_box_row(f"{st_c.bold(sname)} {st_c.wrap(sout, _BOLD, _GREEN)} {st50} {sslo}"))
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
            out.append(_box_row(f"{st_c.dim('Requests')} {req_val}  {st_c.dim('SLO')} {slo_val}"))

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
    narrow = (not markdown) and w < 88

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

    # Multi-stage comparison (for full-diagnostic or sweep-quick comparisons!)
    stage_rows: list[tuple[str, list[str], str, str]] = []
    if all(len(a.get("stages") or []) > 1 for a in artifacts):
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

    out: list[str] = []
    if markdown:
        out.append("## tokbench Comparison\n")
        out.append("### Comparability Audit")
        for c in audit:
            out.append(f"- **{c['level']}** (`{c['check']}`): {c['detail']}")
        out.append("")
        hdr = ["Metric", *labels] + (["Delta (B vs A)"] if len(artifacts) == 2 else [])
        out.append("| " + " | ".join(hdr) + " |")
        out.append("| " + " | ".join(["---"] * len(hdr)) + " |")
        for m, vals, delta, _sent in rows + stage_rows + class_rows:
            cols = [m, *vals] + ([delta] if len(artifacts) == 2 else [])
            out.append("| " + " | ".join(cols) + " |")
    else:
        bar_w = min(w, 98)
        out.append(st_c.rule(bar_w, "═"))
        out.append(st_c.wrap("TOKBENCH SIDE-BY-SIDE COMPARISON", _BOLD, _WHITE))
        out.append(st_c.rule(bar_w, "═"))
        out.append(st_c.section("Comparability Audit"))
        for c in audit:
            out.extend(_wrap_finding(st_c.badge(c["level"]), c["check"], c["detail"], width=bar_w, st_c=st_c))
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
            for m, vals, delta, sent in rows:
                pairs = "  ".join(f"{chr(ord('A') + i)}={st_c.bold(v)}" for i, v in enumerate(vals))
                d_part = f"  {color_delta(delta, sent)}" if len(artifacts) == 2 and delta != "-" else ""
                out.append(f"  {st_c.wrap(m, _WHITE)}")
                out.append(f"    {pairs}{d_part}")
            if stage_rows:
                out.append("")
                out.append(st_c.section("Stage-by-Stage Comparison"))
                for m, vals, delta, sent in stage_rows:
                    pairs = "  ".join(f"{chr(ord('A') + i)}={v}" for i, v in enumerate(vals))
                    d_part = f"  {color_delta(delta, sent)}" if len(artifacts) == 2 and delta != "-" else ""
                    out.append(f"  {m}: {pairs}{d_part}")
            out.append("")
            out.append(st_c.section("Per-Traffic-Class Breakdown"))
            for m, vals, delta, sent in class_rows:
                pairs = "  ".join(f"{chr(ord('A') + i)}={v}" for i, v in enumerate(vals))
                d_part = f"  {color_delta(delta, sent)}" if len(artifacts) == 2 and delta != "-" else ""
                out.append(f"  {m}: {pairs}{d_part}")
        else:
            col_w = max(16, min(24, max(len(l) for l in labels) + 2))
            hdr_parts = [st_c.dim(f"{'Metric':<30}")]
            for i, lbl in enumerate(labels):
                col = _BRIGHT_CYAN if i == 0 else (_MAGENTA if i == 1 else _YELLOW)
                hdr_parts.append(st_c.wrap(f"{lbl[:col_w - 1]:>{col_w}}", _BOLD, col))
            if len(artifacts) == 2:
                hdr_parts.append(st_c.dim(f"{'Delta (B vs A)':>22}"))
            rule_w = min(bar_w, 30 + col_w * len(labels) + (22 if len(artifacts) == 2 else 0))
            out.append("".join(hdr_parts))
            out.append(st_c.rule(rule_w))

            for m, vals, delta, sent in rows:
                line = f"{m:<30}" + "".join(f"{v:>{col_w}}" for v in vals)
                if len(artifacts) == 2:
                    line += color_delta(delta, sent, 22)
                out.append(line)

            if stage_rows:
                out.append("")
                out.append(st_c.section("Stage-by-Stage Comparison"))
                out.append(st_c.rule(rule_w))
                for m, vals, delta, sent in stage_rows:
                    line = f"{m:<30}" + "".join(f"{v:>{col_w}}" for v in vals)
                    if len(artifacts) == 2:
                        line += color_delta(delta, sent, 22)
                    out.append(line)

            out.append("")
            out.append(st_c.section("Per-Traffic-Class Breakdown"))
            out.append(st_c.rule(rule_w))
            for m, vals, delta, sent in class_rows:
                line = f"{m:<30}" + "".join(f"{v:>{col_w}}" for v in vals)
                if len(artifacts) == 2:
                    line += color_delta(delta, sent, 22)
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
        out.append(st_c.dim(footnote_plain))

    # Append Flare diagnostic findings for any Flare runs
    flare_blocks: list[str] = []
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
            flare_blocks.append(hdr_txt if markdown else st_c.section(hdr_txt))
            for f in tel["diagnostics"]:
                if markdown:
                    flare_blocks.append(f"- **[{f['severity'].upper()}]** (`{f['area']}`) {f['message']}")
                else:
                    flare_blocks.append(f"  {st_c.badge(f['severity'])} {st_c.dim('(' + f['area'] + ')')} {f['message']}")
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

    if passed:
        badge = st_c.wrap("[PASS]", _BOLD, _GREEN)
        lim_txt = st_c.dim(f"(<={thr:.1f}%){scope}:")
        return f"  {badge} {st_c.bold('Regression Gate')} {lim_txt} all checked metrics within threshold"

    badge = st_c.wrap("[FAIL]", _BOLD, _RED)
    lim_txt = st_c.dim(f"(>{thr:.1f}%){scope}:")
    if len(failures) == 1:
        return f"  {badge} {st_c.bold('Regression Gate')} {lim_txt} {failures[0]}"
    w = _detect_width(width)
    bar_w = min(w, 98)
    out = [f"  {badge} {st_c.bold('Regression Gate')} {lim_txt} {len(failures)} regressions"]
    bullet = st_c.wrap("·", _RED)
    for reason in failures:
        for idx, chunk in enumerate(textwrap.wrap(reason, width=max(28, bar_w - 6))):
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
    """Render a compact Δ vs Baseline block (4-7 lines) and optional regression gate verdict."""
    use_color = should_use_color() if color is None else color
    st_c = _Style(use_color)
    w = _detect_width(width)
    narrow = min(w, 98) < 88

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

    sep = st_c.dim("│")
    lines: list[str] = [st_c.section(f"Δ vs Baseline ({b_lbl})")]
    if narrow:
        lines.append(f"  {st_c.dim('Output   ')} {out_s} {sep} {st_c.dim('Usr50')} {usr_s}")
        lines.append(f"  {st_c.dim('Prefill  ')} {pf_s} {sep} {st_c.dim('SLO')} {slo_s}")
        lines.append(f"  {st_c.dim('TTFT     ')} {st_c.dim('p50')} {t50_s} · {st_c.dim('p99')} {t99_s}")
        lines.append(f"  {st_c.dim('Stalls   ')} {stl_s}")
    else:
        lines.append(
            f"  {st_c.dim('Throughput ')} Output {out_s} {sep} Per-User p50 {usr_s} {sep} Prefill {pf_s}"
        )
        lines.append(
            f"  {st_c.dim('Latency    ')} TTFT p50 {t50_s} · p99 {t99_s} {sep} Stalls {stl_s} {sep} SLO {slo_s}"
        )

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
        hint = st_c.dim("(run `tokbench compare` for full audit)")
        lines.append(f"  {warn_badge} Comparability drift: {check_names} {hint}")

    if reg is not None:
        lines.append(format_regression_verdict(reg, markdown=False, color=use_color, width=w))

    return "\n".join(lines), passed
