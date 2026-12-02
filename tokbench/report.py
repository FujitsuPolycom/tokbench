"""Self-contained, zero-CDN HTML visual report generator for single & side-by-side runs."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .compare import audit_comparability
from .telemetry import flare_kv_stats
from .tui import format_endpoint_host

_PALETTE = ("#38bdf8", "#f97316", "#a78bfa", "#34d399", "#fb7185", "#facc15")

_DEFAULT_SLO_TTFT_MS: dict[str, float] = {
    "interactive": 2000.0,
    "agentic_multiturn": 3000.0,
    "long_decode": 3000.0,
    "heavy_prefill": 10000.0,
}
_SLO_CLASS_LABELS: dict[str, str] = {
    "interactive": "Chat",
    "agentic_multiturn": "Code",
    "long_decode": "Long",
    "heavy_prefill": "Docs",
}
_DEFAULT_SLO_TTFT_FALLBACK_MS = 2500.0
_DEFAULT_SLO_MIN_USER_TOK_S = 15.0

_NON_FLARE_TITLES: dict[str, str] = {
    "vllm": "vLLM Server Internals",
    "sglang": "SGLang Server Internals",
    "llamacpp": "llama.cpp Server Internals",
    "prometheus": "Server Telemetry Internals",
}


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _tip_attr(parts: list[str]) -> str:
    """Join tooltip lines with ' | ' and HTML-attribute escape safely."""
    return _esc(" | ".join(p for p in parts if p))


def _hover_band_spans(xs: list[float], x_min: float, x_max: float) -> list[tuple[float, float]]:
    """Compute contiguous non-overlapping (x, width) hit spans covering [x_min, x_max]."""
    if not xs:
        return []
    if len(xs) == 1:
        return [(x_min, max(2.0, x_max - x_min))]
    spans: list[tuple[float, float]] = []
    for i, cx in enumerate(xs):
        left = x_min if i == 0 else (xs[i - 1] + cx) * 0.5
        right = x_max if i == len(xs) - 1 else (cx + xs[i + 1]) * 0.5
        left = max(x_min, min(x_max, left))
        right = max(left + 1.0, min(x_max, right))
        spans.append((left, right - left))
    return spans


def _fmt(val: float | int | None, digits: int = 1, suffix: str = "") -> str:
    if val is None:
        return "-"
    if isinstance(val, int) and digits == 0:
        return f"{val:,}{suffix}"
    return f"{val:,.{digits}f}{suffix}"


def _fmt_count(val: float | int | None) -> str:
    if val is None:
        return "-"
    if isinstance(val, int) or float(val).is_integer():
        return f"{int(round(float(val))):,}"
    return f"{float(val):,.1f}"


def _fmt_budget_s(ms: float) -> str:
    sec = float(ms) / 1000.0
    return f"{sec:g}s"


def _slo_policy_summary(artifact: dict[str, Any]) -> str:
    """Resolve active SLO policy summary or synthesize a clean fallback for legacy artifacts."""
    primary = artifact.get("primary") or {}
    cfg = artifact.get("config") or {}
    pol = primary.get("slo_policy") or cfg.get("slo_policy")
    if isinstance(pol, dict) and pol.get("summary"):
        return str(pol["summary"])

    min_usr = (
        float(pol["min_user_tok_s"])
        if isinstance(pol, dict) and pol.get("min_user_tok_s") is not None
        else _DEFAULT_SLO_MIN_USER_TOK_S
    )
    default_ms = (
        float(pol["default_ttft_ms"])
        if isinstance(pol, dict) and pol.get("default_ttft_ms") is not None
        else _DEFAULT_SLO_TTFT_FALLBACK_MS
    )
    active_map: dict[str, float] = {}
    if isinstance(pol, dict) and isinstance(pol.get("active_classes_ttft_ms"), dict) and pol["active_classes_ttft_ms"]:
        active_map = {str(k): float(v) for k, v in pol["active_classes_ttft_ms"].items() if v is not None}
    else:
        by_cls_budgets = (
            pol.get("ttft_ms_by_class")
            if isinstance(pol, dict) and isinstance(pol.get("ttft_ms_by_class"), dict)
            else _DEFAULT_SLO_TTFT_MS
        )
        by_class = primary.get("by_class") or {}
        if by_class:
            for cname in by_class:
                active_map[str(cname)] = float(by_cls_budgets.get(cname, default_ms))
        elif isinstance(cfg.get("classes"), list) and cfg["classes"]:
            for cspec in cfg["classes"]:
                if isinstance(cspec, dict) and cspec.get("name"):
                    cname = str(cspec["name"])
                    active_map[cname] = float(by_cls_budgets.get(cname, default_ms))

    if active_map:
        parts = [
            f"{_fmt_budget_s(ms)}({_SLO_CLASS_LABELS.get(cname, cname)})"
            for cname, ms in active_map.items()
        ]
        ttft_part = "/".join(parts)
    else:
        ttft_part = _fmt_budget_s(default_ms)
    return f"usr>={min_usr:g}/s, TTFT<={ttft_part}"


def _fmt_agg_cell(agg: dict[str, Any], key: str, *, digits: int = 1, suffix: str = "") -> str:
    entry = agg.get(key)
    if not isinstance(entry, dict) or entry.get("median") is None:
        return "-"
    med = _fmt(entry.get("median"), digits, suffix)
    lo = entry.get("min")
    hi = entry.get("max")
    if lo is not None and hi is not None:
        return (
            f"<strong>{med}</strong>"
            f'<div class="muted" style="font-size:11px">[{_fmt(lo, digits)}..{_fmt(hi, digits)}{suffix}]</div>'
        )
    return f"<strong>{med}</strong>"


def _render_repeats_section(artifact: dict[str, Any]) -> str:
    """Render Multi-Repeat Summary section when artifact['repeats'] is present."""
    rep = artifact.get("repeats")
    if not isinstance(rep, dict):
        return ""
    trials = rep.get("trials") or []
    agg = rep.get("aggregate") or {}
    disc = rep.get("discarded_summary")
    if not trials and not agg and not disc:
        return ""

    count = int(rep.get("count") or len(trials) or 0)
    rep_idx = rep.get("representative_index")
    has_ple = (
        any(isinstance(t, dict) and t.get("ple_wait_pct") is not None for t in trials)
        or (isinstance(agg.get("ple_wait_pct"), dict) and agg["ple_wait_pct"].get("median") is not None)
        or (isinstance(disc, dict) and disc.get("ple_wait_pct") is not None)
    )

    disc_html = ""
    if rep.get("discarded_first"):
        if isinstance(disc, dict):
            disc_parts: list[str] = []
            if disc.get("output_tok_s") is not None:
                disc_parts.append(f"Out {_fmt(disc['output_tok_s'], 1, ' tok/s')}")
            if disc.get("user_p50_tok_s") is not None:
                disc_parts.append(f"Usr p50 {_fmt(disc['user_p50_tok_s'], 1, ' tok/s')}")
            if disc.get("ttft_p50_ms") is not None:
                disc_parts.append(f"TTFT p50 {_fmt(disc['ttft_p50_ms'], 1, 'ms')}")
            if disc.get("ttft_p99_ms") is not None:
                disc_parts.append(f"p99 {_fmt(disc['ttft_p99_ms'], 1, 'ms')}")
            if disc.get("stalled_pct") is not None:
                disc_parts.append(f"Stalled {_fmt(disc['stalled_pct'], 1, '%')}")
            if disc.get("slo_goodput_pct") is not None:
                disc_parts.append(f"SLO {_fmt(disc['slo_goodput_pct'], 1, '%')}")
            if has_ple and disc.get("ple_wait_pct") is not None:
                disc_parts.append(f"PLE wait {_fmt(disc['ple_wait_pct'], 2, '%')}")
            if disc.get("errors"):
                disc_parts.append(f"Err {_fmt(disc['errors'], 0)}")
            disc_text = " · ".join(disc_parts) if disc_parts else "excluded from steady-state aggregate"
            disc_html = (
                '<div class="audit-row audit-warn" style="margin-bottom:10px">'
                '<span class="audit-tag">COLD RUN 1</span>'
                f"<strong>Discarded cold Run 1:</strong> {_esc(disc_text)}</div>"
            )
        else:
            disc_html = (
                '<div class="audit-row audit-warn" style="margin-bottom:10px">'
                '<span class="audit-tag">COLD RUN 1</span>'
                "<strong>Discarded cold Run 1:</strong> excluded from steady-state aggregate</div>"
            )

    rows: list[str] = []
    if isinstance(agg, dict) and agg:
        n_tag = f" (n={count})" if count > 0 else ""
        ple_agg_td = f"<td>{_fmt_agg_cell(agg, 'ple_wait_pct', digits=2, suffix='%')}</td>" if has_ple else ""
        if isinstance(agg.get("errors"), dict) and agg["errors"].get("median") is not None:
            err_agg_td = f"<td>{_fmt_agg_cell(agg, 'errors', digits=0)}</td>"
        elif trials:
            total_err = sum(int(t.get("errors") or 0) for t in trials if isinstance(t, dict))
            err_agg_td = f"<td><strong>{_fmt(total_err, 0)}</strong><div class=\"muted\" style=\"font-size:11px\">total</div></td>"
        else:
            err_agg_td = "<td>-</td>"
        rows.append(
            f'<tr class="agg-row"><td><strong>Median [min..max]</strong>'
            f'<span class="muted">{_esc(n_tag)}</span></td>'
            f"<td>{_fmt_agg_cell(agg, 'output_tok_s', digits=1)}</td>"
            f"<td>{_fmt_agg_cell(agg, 'user_p50_tok_s', digits=1)}</td>"
            f"<td>{_fmt_agg_cell(agg, 'ttft_p50_ms', digits=1, suffix='ms')}</td>"
            f"<td>{_fmt_agg_cell(agg, 'ttft_p99_ms', digits=1, suffix='ms')}</td>"
            f"<td>{_fmt_agg_cell(agg, 'stalled_pct', digits=1, suffix='%')}</td>"
            f"<td>{_fmt_agg_cell(agg, 'slo_goodput_pct', digits=1, suffix='%')}</td>"
            f"{ple_agg_td}{err_agg_td}</tr>"
        )

    for idx_t, tr in enumerate(trials, start=1):
        if not isinstance(tr, dict):
            continue
        t_num = tr.get("trial", idx_t)
        is_rep = rep_idx is not None and t_num == rep_idx
        rep_badge = ' <span class="rep-badge">median</span>' if is_rep else ""
        row_cls = ' class="rep-row"' if is_rep else ""
        ple_td = f"<td>{_fmt(tr.get('ple_wait_pct'), 2, '%')}</td>" if has_ple else ""
        rows.append(
            f"<tr{row_cls}><td>Trial {_esc(t_num)}{rep_badge}</td>"
            f"<td>{_fmt(tr.get('output_tok_s'), 1)}</td>"
            f"<td>{_fmt(tr.get('user_p50_tok_s'), 1)}</td>"
            f"<td>{_fmt(tr.get('ttft_p50_ms'), 1, 'ms')}</td>"
            f"<td>{_fmt(tr.get('ttft_p99_ms'), 1, 'ms')}</td>"
            f"<td>{_fmt(tr.get('stalled_pct'), 1, '%')}</td>"
            f"<td>{_fmt(tr.get('slo_goodput_pct'), 1, '%')}</td>"
            f"{ple_td}<td>{_fmt(tr.get('errors'), 0)}</td></tr>"
        )

    ple_th = "<th>PLE wait %</th>" if has_ple else ""
    table_html = ""
    if rows:
        table_html = (
            "<table><thead><tr><th>Trial</th><th>Out tok/s</th><th>Per-User p50</th>"
            f"<th>TTFT p50</th><th>TTFT p99</th><th>Stalled %</th><th>SLO %</th>{ple_th}<th>Err</th></tr></thead>"
            f'<tbody>{"".join(rows)}</tbody></table>'
        )
    return (
        f'<section class="card">'
        f'<h2>Multi-Repeat Summary — {_esc(artifact["meta"]["label"])}</h2>'
        f"{disc_html}{table_html}</section>"
    )


def _path_basename(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    return Path(text.replace("\\", "/")).name or text


def _sanity_clean_pct(primary: dict[str, Any]) -> float | None:
    san = primary.get("sanity")
    if not isinstance(san, dict) or int(san.get("checked_count") or 0) <= 0:
        return None
    if san.get("clean_pct") is not None:
        return float(san["clean_pct"])
    return int(san.get("clean_count") or 0) / int(san["checked_count"]) * 100.0


def _sanity_json_pct(primary: dict[str, Any]) -> float | None:
    san = primary.get("sanity")
    if not isinstance(san, dict) or int(san.get("json_checked") or 0) <= 0:
        return None
    if san.get("json_valid_pct") is not None:
        return float(san["json_valid_pct"])
    return int(san.get("json_valid_count") or 0) / int(san["json_checked"]) * 100.0


def _sanity_tool_pct(primary: dict[str, Any]) -> float | None:
    san = primary.get("sanity")
    if not isinstance(san, dict) or int(san.get("tool_checked") or 0) <= 0:
        return None
    if san.get("tool_valid_pct") is not None:
        return float(san["tool_valid_pct"])
    return int(san.get("tool_valid_count") or 0) / int(san["tool_checked"]) * 100.0


def _has_reasoning(primary: dict[str, Any]) -> bool:
    r = primary.get("reasoning")
    return isinstance(r, dict) and int(r.get("reasoning_request_count") or 0) > 0


def _reasoning_ttfa(primary: dict[str, Any], key: str) -> float | None:
    if not _has_reasoning(primary):
        return None
    ttfa = (primary.get("reasoning") or {}).get("ttfa_ms")
    return ttfa.get(key) if isinstance(ttfa, dict) else None


def _reasoning_think_pct(primary: dict[str, Any], key: str = "p50") -> float | None:
    if not _has_reasoning(primary):
        return None
    tp = (primary.get("reasoning") or {}).get("think_pct")
    return tp.get(key) if isinstance(tp, dict) else None


def _render_knee_summary_section(artifact: dict[str, Any]) -> str:
    """Render highlighted Goodput Knee Summary card when artifact['knee_summary'] is present."""
    ks = artifact.get("knee_summary")
    if not isinstance(ks, dict) or not ks:
        return ""

    max_rps = ks.get("max_goodput_rps")
    max_tok_s = ks.get("max_goodput_tok_s")
    user_p50 = ks.get("user_p50_tok_s")
    ttft_p50 = ks.get("ttft_p50_ms")
    ttft_p99 = ks.get("ttft_p99_ms")
    slo_pct = ks.get("slo_goodput_pct")
    target_slo = float(ks.get("target_slo_pct") if ks.get("target_slo_pct") is not None else 90.0)
    failed_rps = ks.get("failed_at_rps")
    ceiling_hit = bool(ks.get("ceiling_hit"))
    stages_tested = int(ks.get("stages_tested") or 0)

    if slo_pct is not None and float(slo_pct) >= target_slo:
        slo_cls = "badge-good"
        slo_tag = "PASS"
    elif slo_pct is not None:
        slo_cls = "badge-bad"
        slo_tag = "BELOW"
    else:
        slo_cls = "badge-neutral"
        slo_tag = "N/A"

    p50_sub = (
        f'<div class="muted" style="font-size:11px;margin-top:4px">p50 {_fmt(ttft_p50, 1, " ms")}</div>'
        if ttft_p50 is not None
        else ""
    )
    rps_val = _fmt(max_rps, 2, " RPS") if max_rps is not None else "None"
    tok_sub = (
        f'<div class="muted" style="font-size:11px;margin-top:4px">{_fmt(max_tok_s, 1, " tok/s")} output</div>'
        if max_tok_s is not None
        else ""
    )

    tiles = [
        (
            f'<div class="kpi"><div class="kpi-label">Max Sustainable Goodput</div>'
            f'<div class="kpi-val">{_esc(rps_val)}</div>{tok_sub}</div>'
        ),
        (
            f'<div class="kpi"><div class="kpi-label">Peak Goodput Output</div>'
            f'<div class="kpi-val">{_fmt(max_tok_s, 1, " tok/s")}</div></div>'
        ),
        (
            f'<div class="kpi"><div class="kpi-label">Per-User Speed p50</div>'
            f'<div class="kpi-val">{_fmt(user_p50, 1, " tok/s")}</div></div>'
        ),
        (
            f'<div class="kpi"><div class="kpi-label">TTFT p99</div>'
            f'<div class="kpi-val">{_fmt(ttft_p99, 1, " ms")}</div>{p50_sub}</div>'
        ),
        (
            f'<div class="kpi"><div class="kpi-label">SLO Goodput '
            f'<span class="delta-badge {slo_cls}">{slo_tag}</span></div>'
            f'<div class="kpi-val">{_fmt(slo_pct, 1, "%")}</div>'
            f'<div class="muted" style="font-size:11px;margin-top:4px">target &ge; {_fmt(target_slo, 0, "%")}</div></div>'
        ),
    ]

    if failed_rps is not None:
        boundary_html = (
            f'<div class="audit-row audit-warn" style="margin-top:10px;margin-bottom:0">'
            f'<span class="audit-tag">BOUNDARY</span>'
            f'<strong>SLO knee breached at {_fmt(failed_rps, 2, " RPS")}</strong> '
            f'({stages_tested} stages tested · target SLO &ge; {_fmt(target_slo, 0, "%")})</div>'
        )
    elif ceiling_hit:
        boundary_html = (
            f'<div class="audit-row audit-pass" style="margin-top:10px;margin-bottom:0">'
            f'<span class="audit-tag">CEILING</span>'
            f'<strong>Ceiling reached without SLO breach</strong> '
            f'({stages_tested} stages tested · target SLO &ge; {_fmt(target_slo, 0, "%")})</div>'
        )
    else:
        boundary_html = (
            f'<div class="audit-row audit-info" style="margin-top:10px;margin-bottom:0">'
            f'<span class="audit-tag">KNEE</span>'
            f'<strong>{stages_tested} stages tested</strong> · target SLO &ge; {_fmt(target_slo, 0, "%")}</div>'
        )

    return (
        f'<section class="card knee-card">'
        f'<h2>Goodput Knee Summary — {_esc(artifact["meta"]["label"])}</h2>'
        f'<div class="kpi-grid kpi-grid-sm" style="margin-bottom:0">{"".join(tiles)}</div>'
        f'{boundary_html}</section>'
    )


def _render_sanity_canary_section(artifact: dict[str, Any]) -> str:
    """Render compact Output Sanity & Canary Integrity card when noteworthy."""
    primary = artifact.get("primary") or {}
    sanity = primary.get("sanity")
    if not isinstance(sanity, dict) or int(sanity.get("checked_count") or 0) <= 0:
        sanity = None
    canary = artifact.get("canary")
    if not isinstance(canary, dict) or not canary:
        canary = None

    clean_pct = _sanity_clean_pct(primary) if sanity is not None else None
    json_pct = _sanity_json_pct(primary) if sanity is not None else None
    json_checked = int(sanity.get("json_checked") or 0) if sanity is not None else 0
    json_trunc = int(sanity.get("json_truncated_count") or 0) if sanity is not None else 0
    tool_pct = _sanity_tool_pct(primary) if sanity is not None else None
    tool_checked = int(sanity.get("tool_checked") or 0) if sanity is not None else 0
    tool_trunc = int(sanity.get("tool_truncated_count") or 0) if sanity is not None else 0
    tool_leak = int(sanity.get("tool_leak_count") or 0) if sanity is not None else 0

    show = canary is not None or (
        sanity is not None
        and (
            (clean_pct is not None and clean_pct < 100.0)
            or json_checked > 0
            or json_trunc > 0
            or tool_checked > 0
            or tool_trunc > 0
            or tool_leak > 0
        )
    )
    if not show:
        return ""

    tiles: list[str] = []
    if sanity is not None:
        chk = int(sanity.get("checked_count") or 0)
        cln = int(sanity.get("clean_count") or 0)
        loops = int(sanity.get("loop_count") or 0)
        garb = int(sanity.get("garbled_count") or 0)
        empty = int(sanity.get("empty_count") or 0)
        clean_cls = (
            "badge-good"
            if (clean_pct is not None and clean_pct >= 99.0)
            else ("badge-neutral" if (clean_pct is not None and clean_pct >= 95.0) else "badge-bad")
        )
        tiles.append(
            f'<div class="kpi"><div class="kpi-label">Sanity Clean % '
            f'<span class="delta-badge {clean_cls}">{_esc(cln)}/{_esc(chk)}</span></div>'
            f'<div class="kpi-val">{_fmt(clean_pct, 1, "%")}</div></div>'
        )
        tiles.append(
            f'<div class="kpi"><div class="kpi-label">Loops / Garbled / Empty</div>'
            f'<div class="kpi-val">{_fmt(loops, 0)} / {_fmt(garb, 0)} / {_fmt(empty, 0)}</div></div>'
        )
        if json_checked > 0:
            j_ok = int(sanity.get("json_valid_count") or 0)
            trunc_sub = f'<div class="muted" style="font-size:11px;margin-top:4px">{_esc(json_trunc)} truncated at max_tokens</div>' if json_trunc else ""
            tiles.append(
                f'<div class="kpi"><div class="kpi-label">JSON Valid % '
                f'<span class="delta-badge badge-neutral">{_esc(j_ok)}/{_esc(json_checked)}</span></div>'
                f'<div class="kpi-val">{_fmt(json_pct, 1, "%")}</div>{trunc_sub}</div>'
            )
        elif json_trunc > 0:
            tiles.append(
                f'<div class="kpi"><div class="kpi-label">JSON Valid % '
                f'<span class="delta-badge badge-neutral">{_esc(json_trunc)} trunc</span></div>'
                f'<div class="kpi-val">n/a</div>'
                f'<div class="muted" style="font-size:11px;margin-top:4px">hit max_tokens before finishing</div></div>'
            )

        if tool_checked > 0 or tool_trunc > 0 or tool_leak > 0:
            sub_parts: list[str] = []
            if tool_trunc > 0:
                sub_parts.append(f'<span class="muted">{_esc(tool_trunc)} truncated at max_tokens</span>')
            if tool_leak > 0:
                leak_word = "leak" if tool_leak == 1 else "leaks"
                sub_parts.append(
                    f'<span style="color:#fca5a5;font-weight:600">{_esc(tool_leak)} raw tag {leak_word}</span>'
                )
            tool_sub = (
                f'<div style="font-size:11px;margin-top:4px">{" · ".join(sub_parts)}</div>'
                if sub_parts
                else ""
            )
            if tool_checked > 0:
                t_ok = int(sanity.get("tool_valid_count") or 0)
                if tool_leak > 0 or (tool_pct is not None and tool_pct < 95.0):
                    tool_cls = "badge-bad"
                elif tool_pct is not None and tool_pct >= 99.0:
                    tool_cls = "badge-good"
                else:
                    tool_cls = "badge-neutral"
                tiles.append(
                    f'<div class="kpi"><div class="kpi-label">Tool Calls Valid % '
                    f'<span class="delta-badge {tool_cls}">{_esc(t_ok)}/{_esc(tool_checked)}</span></div>'
                    f'<div class="kpi-val">{_fmt(tool_pct, 1, "%")}</div>{tool_sub}</div>'
                )
            elif tool_leak > 0:
                tiles.append(
                    f'<div class="kpi"><div class="kpi-label">Tool Calls Valid % '
                    f'<span class="delta-badge badge-bad">LEAK</span></div>'
                    f'<div class="kpi-val">n/a</div>{tool_sub}</div>'
                )
            else:
                tiles.append(
                    f'<div class="kpi"><div class="kpi-label">Tool Calls Valid % '
                    f'<span class="delta-badge badge-neutral">{_esc(tool_trunc)} trunc</span></div>'
                    f'<div class="kpi-val">n/a</div>'
                    f'<div class="muted" style="font-size:11px;margin-top:4px">hit max_tokens before finishing</div></div>'
                )

    if canary is not None:
        c_pass = bool(canary.get("passed"))
        c_tot = int(canary.get("total_probes") or 0)
        c_pre = int(canary.get("pre_passed") or 0)
        c_post = int(canary.get("post_passed") or 0)
        c_match = int(canary.get("hash_matches") or 0)
        c_drift = int(canary.get("drift_count") or 0)
        c_badge = '<span class="delta-badge badge-good">PASS</span>' if c_pass else '<span class="delta-badge badge-bad">FAIL</span>'
        c_val = f"{c_post}/{c_tot}" if c_tot > 0 else ("PASS" if c_pass else "FAIL")
        c_sub = f"pre {c_pre}/{c_tot} · {c_match} match · {c_drift} drift" if c_tot > 0 else ""
        c_sub_html = f'<div class="muted" style="font-size:11px;margin-top:4px">{_esc(c_sub)}</div>' if c_sub else ""
        tiles.append(
            f'<div class="kpi"><div class="kpi-label">Canary Integrity {c_badge}</div>'
            f'<div class="kpi-val">{_esc(c_val)}</div>{c_sub_html}</div>'
        )

    issues_html = ""
    if sanity is not None and sanity.get("sample_issues"):
        iss_rows: list[str] = []
        for iss in (sanity.get("sample_issues") or [])[:5]:
            if not isinstance(iss, dict):
                continue
            req_id = _esc(iss.get("request_id") or "?")
            cls_s = str(iss.get("class") or "").strip()
            cls_part = f" ({_esc(cls_s)})" if cls_s else ""
            tags = _esc(", ".join(str(x) for x in (iss.get("issues") or [])) or "issue")
            exc_raw = str(iss.get("excerpt") or "").replace("\r", " ").replace("\n", " ").strip()
            exc_html = f' <span class="muted">— <code>{_esc(exc_raw)}</code></span>' if exc_raw else ""
            iss_rows.append(
                f'<div class="audit-row audit-warn">'
                f'<span class="audit-tag">{tags}</span>'
                f'<strong>{req_id}</strong>{cls_part}{exc_html}</div>'
            )
        if iss_rows:
            issues_html = f'<div style="margin-top:10px">{"".join(iss_rows)}</div>'

    canary_table_html = ""
    if canary is not None and canary.get("probes"):
        p_rows: list[str] = []
        for pr in canary.get("probes") or []:
            if not isinstance(pr, dict):
                continue
            pid = _esc(pr.get("id") or "-")
            pre_ok = bool(pr.get("pre_ok"))
            post_ok = bool(pr.get("post_ok"))
            drifted = bool(pr.get("drifted"))
            pre_b = '<span class="delta-badge badge-good">PASS</span>' if pre_ok else '<span class="delta-badge badge-bad">FAIL</span>'
            post_b = '<span class="delta-badge badge-good">PASS</span>' if post_ok else '<span class="delta-badge badge-bad">FAIL</span>'
            drift_b = '<span class="delta-badge badge-bad">DRIFT</span>' if drifted else '<span class="delta-badge badge-good">MATCH</span>'
            pre_h = _esc(str(pr.get("pre_hash") or "-")[:12])
            post_h = _esc(str(pr.get("post_hash") or "-")[:12])
            p_rows.append(
                f"<tr><td>{pid}</td><td>{pre_b}</td><td>{post_b}</td>"
                f"<td>{drift_b}</td><td><code>{pre_h}</code></td><td><code>{post_h}</code></td></tr>"
            )
        if p_rows:
            canary_table_html = (
                '<div style="margin-top:10px">'
                "<table><thead><tr><th>Probe</th><th>Pre-Load</th><th>Post-Load</th>"
                "<th>Hash</th><th>Pre Hash</th><th>Post Hash</th></tr></thead>"
                f'<tbody>{"".join(p_rows)}</tbody></table></div>'
            )

    return (
        f'<section class="card">'
        f'<h2>Output Sanity &amp; Canary Integrity — {_esc(artifact["meta"]["label"])}</h2>'
        f'<div class="kpi-grid kpi-grid-sm">{"".join(tiles)}</div>'
        f"{issues_html}{canary_table_html}</section>"
    )


def _delta_badge(base: float | None, cand: float | None, *, lower_is_better: bool = False) -> str:
    if base is None or cand is None or base == 0:
        return ""
    pct = (cand - base) / abs(base) * 100.0
    sign = "+" if pct >= 0 else ""
    if abs(pct) < 1.0:
        cls = "badge-neutral"
    else:
        good = (pct < 0) if lower_is_better else (pct > 0)
        cls = "badge-good" if good else "badge-bad"
    return f'<span class="delta-badge {cls}">{sign}{pct:.1f}%</span>'


def _svg_timeline_chart(artifacts: list[dict[str, Any]]) -> str:
    """Line chart of 1-second output tok/s across runs, plus active concurrency."""
    w, h = 920, 290
    pad_l, pad_r, pad_t, pad_b = 62, 54, 24, 38
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    max_t = 1
    max_y = 10.0
    max_c = 1
    for a in artifacts:
        tl = a["primary"].get("timeline") or []
        if tl:
            max_t = max(max_t, tl[-1]["t_s"])
            max_y = max(max_y, max(pt["output_tok_s"] for pt in tl))
            max_c = max(max_c, max(pt["active_requests"] for pt in tl))
    max_y *= 1.12
    max_c = max(1, int(max_c * 1.15))

    def sx(t: float) -> float:
        return pad_l + (t / max(1, max_t)) * pw

    def sy(y: float) -> float:
        return pad_t + ph - (y / max(1e-6, max_y)) * ph

    def sy_c(c: float) -> float:
        return pad_t + ph - (c / max(1.0, float(max_c))) * ph

    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Throughput timeline">']
    # Horizontal grid
    for i in range(5):
        frac = i / 4.0
        yv = max_y * frac
        yy = sy(yv)
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" stroke="#263144" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yv:,.0f}</text>')
        cv = max_c * frac
        parts.append(f'<text x="{w - pad_r + 8}" y="{yy + 4:.1f}" text-anchor="start" fill="#64748b" font-size="10">C={cv:.0f}</text>')

    # X axis ticks
    tick_step = max(1, max_t // 8)
    for t in range(0, max_t + 1, tick_step):
        xx = sx(t)
        parts.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + ph}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{h - 12}" text-anchor="middle" fill="#94a3b8" font-size="11">{t}s</text>')

    # Plot each run
    tl_maps: list[dict[Any, dict[str, Any]]] = []
    all_ts_set: set[Any] = set()
    for idx, a in enumerate(artifacts):
        color = _PALETTE[idx % len(_PALETTE)]
        tl = a["primary"].get("timeline") or []
        tmap = {pt["t_s"]: pt for pt in tl if "t_s" in pt}
        tl_maps.append(tmap)
        all_ts_set.update(tmap.keys())
        if not tl:
            continue
        if len(tl) == 1:
            t0 = tl[0]["t_s"]
            y0 = tl[0]["output_tok_s"]
            parts.append(f'<circle cx="{sx(t0):.1f}" cy="{sy(y0):.1f}" r="4" fill="{color}"/>')
        else:
            pts_tok = " ".join(f"{sx(pt['t_s']):.1f},{sy(pt['output_tok_s']):.1f}" for pt in tl)
            pts_act = " ".join(f"{sx(pt['t_s']):.1f},{sy_c(pt['active_requests']):.1f}" for pt in tl)
            if len(artifacts) == 1:
                area = f"{sx(tl[0]['t_s']):.1f},{pad_t + ph:.1f} {pts_tok} {sx(tl[-1]['t_s']):.1f},{pad_t + ph:.1f}"
                parts.append(f'<polygon points="{area}" fill="{color}" fill-opacity="0.12"/>')
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.3" stroke-dasharray="4 3" stroke-opacity="0.55" points="{pts_act}"/>')
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="{pts_tok}"/>')

    # Interactive per-second hover hit-strips
    all_ts = sorted(all_ts_set)
    spans = _hover_band_spans([sx(t) for t in all_ts], float(pad_l), float(w - pad_r))
    for t, (bx, bw) in zip(all_ts, spans):
        tip_lines = [f"t={t}s"]
        if len(artifacts) == 1:
            pt = tl_maps[0].get(t)
            if pt:
                tip_lines.append(f"Decode: {_fmt(pt.get('output_tok_s'), 1, ' tok/s')}")
                if pt.get("prefill_tok_s") is not None:
                    tip_lines.append(f"Prefill: {_fmt(pt.get('prefill_tok_s'), 0, ' tok/s')}")
                tip_lines.append(f"Active: {_fmt(pt.get('active_requests'), 1)}")
                if pt.get("stalls_gt_250ms") is not None:
                    tip_lines.append(f"Stalls >250ms: {_fmt_count(pt.get('stalls_gt_250ms'))}")
                if pt.get("ttft_p50_ms") is not None:
                    tip_lines.append(f"TTFT p50: {_fmt(pt.get('ttft_p50_ms'), 1, 'ms')}")
        else:
            for a, tmap in zip(artifacts, tl_maps):
                pt = tmap.get(t)
                if not pt:
                    continue
                lbl = str((a.get("meta") or {}).get("label") or "Run")
                sub = [f"Decode {_fmt(pt.get('output_tok_s'), 1)}/s"]
                if pt.get("prefill_tok_s") is not None:
                    sub.append(f"Prefill {_fmt(pt.get('prefill_tok_s'), 0)}/s")
                sub.append(f"Active {_fmt(pt.get('active_requests'), 1)}")
                if pt.get("stalls_gt_250ms") is not None:
                    sub.append(f"Stalls {_fmt_count(pt.get('stalls_gt_250ms'))}")
                if pt.get("ttft_p50_ms") is not None:
                    sub.append(f"TTFT {_fmt(pt.get('ttft_p50_ms'), 0, 'ms')}")
                tip_lines.append(f"{lbl}: " + " · ".join(sub))
        tip = _tip_attr(tip_lines)
        parts.append(
            f'<rect class="hover-band" x="{bx:.1f}" y="{pad_t}" width="{bw:.1f}" height="{ph}" '
            f'fill="#38bdf8" fill-opacity="0" data-tip="{tip}"/>'
        )

    parts.append(f'<text x="{pad_l}" y="14" fill="#cbd5e1" font-size="11" font-weight="600">Output tok/s (solid) &amp; Active In-Flight Concurrency (dashed)</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_prefill_stalls_chart(artifacts: list[dict[str, Any]]) -> str:
    """Dual-axis chart of 1-second prefill waves vs decode stalls (>250ms/s) & TTFT p50 dots."""
    has_signal = False
    max_t = 1
    max_pf_raw = 0.0
    max_st_raw = 0.0
    max_ttft_raw = 0.0
    for a in artifacts:
        tl = a["primary"].get("timeline") or []
        for pt in tl:
            t_val = pt.get("t_s")
            if t_val is not None:
                max_t = max(max_t, int(t_val))
            pf = float(pt.get("prefill_tok_s") or 0.0)
            st = float(pt.get("stalls_gt_250ms") or 0.0)
            tf_raw = pt.get("ttft_p50_ms")
            tf = float(tf_raw) if tf_raw is not None else 0.0
            if pf > 0.0 or st > 0.0 or tf > 0.0:
                has_signal = True
            max_pf_raw = max(max_pf_raw, pf)
            max_st_raw = max(max_st_raw, st)
            max_ttft_raw = max(max_ttft_raw, tf)

    if not has_signal:
        return ""

    w, h = 920, 290
    pad_l, pad_r, pad_t, pad_b = 64, 56, 28, 38
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    max_pf = max(10.0, max_pf_raw * 1.15)
    max_st = max(4.0, max_st_raw * 1.2) if max_st_raw > 0.0 else 4.0
    max_ttft = max(100.0, max_ttft_raw * 1.15)

    def sx(t: float) -> float:
        return pad_l + (t / max(1, max_t)) * pw

    def sy_pf(v: float) -> float:
        return pad_t + ph - (v / max(1e-6, max_pf)) * ph

    def sy_st(v: float) -> float:
        return pad_t + ph - (v / max(1e-6, max_st)) * ph

    def sy_tf(v: float) -> float:
        return pad_t + ph - (v / max(1e-6, max_ttft)) * ph

    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Prefill waves vs decode stalls timeline">']

    # Horizontal gridlines + dual Y-axis ticks
    for i in range(5):
        frac = i / 4.0
        yv = max_pf * frac
        yy = sy_pf(yv)
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" stroke="#263144" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yv:,.0f}</text>')
        sv = max_st * frac
        sv_lbl = f"{sv:.0f}" if max_st >= 4.0 else f"{sv:.1f}"
        parts.append(f'<text x="{w - pad_r + 8}" y="{yy + 4:.1f}" text-anchor="start" fill="#fb7185" font-size="10">{sv_lbl}/s</text>')

    # X axis ticks
    tick_step = max(1, max_t // 8)
    for t in range(0, max_t + 1, tick_step):
        xx = sx(t)
        parts.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + ph}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{h - 12}" text-anchor="middle" fill="#94a3b8" font-size="11">{t}s</text>')

    # Coral stall bars (>250ms / sec)
    slot_w = min(20.0, max(4.0, (pw / max(1, max_t + 1)) * 0.72))
    n_art = max(1, len(artifacts))
    bar_w = max(2.5, slot_w / n_art - (1.0 if n_art > 1 else 0.0))
    tl_maps: list[dict[Any, dict[str, Any]]] = []
    all_ts_set: set[Any] = set()

    for idx, a in enumerate(artifacts):
        color = _PALETTE[idx % len(_PALETTE)]
        tl = a["primary"].get("timeline") or []
        tmap = {pt["t_s"]: pt for pt in tl if "t_s" in pt}
        tl_maps.append(tmap)
        all_ts_set.update(tmap.keys())
        for pt in tl:
            st = float(pt.get("stalls_gt_250ms") or 0.0)
            if st <= 0.0:
                continue
            cx = sx(pt["t_s"])
            bx = cx - (bar_w * n_art) / 2.0 + idx * bar_w
            bx = max(float(pad_l), min(float(w - pad_r) - bar_w, bx))
            yy = sy_st(st)
            bh = max(1.5, (pad_t + ph) - yy)
            stroke_c = "#fb7185" if n_art == 1 else color
            fill_op = "0.45" if n_art == 1 else "0.36"
            parts.append(
                f'<rect x="{bx:.1f}" y="{yy:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="1.5" '
                f'fill="#fb7185" fill-opacity="{fill_op}" stroke="{stroke_c}" stroke-opacity="0.82" stroke-width="0.9"/>'
            )

    # Prefill tok/s polylines (+ area fill for single-run) + TTFT p50 amber dots
    for idx, a in enumerate(artifacts):
        color = "#38bdf8" if len(artifacts) == 1 else _PALETTE[idx % len(_PALETTE)]
        tl = a["primary"].get("timeline") or []
        if not tl:
            continue
        if len(tl) == 1:
            t0 = tl[0]["t_s"]
            pf0 = float(tl[0].get("prefill_tok_s") or 0.0)
            parts.append(f'<circle cx="{sx(t0):.1f}" cy="{sy_pf(pf0):.1f}" r="4" fill="{color}"/>')
        else:
            pts_pf = " ".join(
                f"{sx(pt['t_s']):.1f},{sy_pf(float(pt.get('prefill_tok_s') or 0.0)):.1f}"
                for pt in tl
            )
            if len(artifacts) == 1:
                area = f"{sx(tl[0]['t_s']):.1f},{pad_t + ph:.1f} {pts_pf} {sx(tl[-1]['t_s']):.1f},{pad_t + ph:.1f}"
                parts.append(f'<polygon points="{area}" fill="{color}" fill-opacity="0.13"/>')
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{pts_pf}"/>')
        for pt in tl:
            tf = pt.get("ttft_p50_ms")
            if tf is not None and float(tf) > 0.0:
                parts.append(
                    f'<circle cx="{sx(pt["t_s"]):.1f}" cy="{sy_tf(float(tf)):.1f}" r="3.4" '
                    f'fill="#facc15" stroke="#0b1120" stroke-width="1"/>'
                )

    # Per-second hover hit-strips
    all_ts = sorted(all_ts_set)
    spans = _hover_band_spans([sx(t) for t in all_ts], float(pad_l), float(w - pad_r))
    for t, (bx, bw) in zip(all_ts, spans):
        tip_lines = [f"t={t}s"]
        if len(artifacts) == 1:
            pt = tl_maps[0].get(t)
            if pt:
                ttft_s = _fmt(pt.get("ttft_p50_ms"), 0, "ms") if pt.get("ttft_p50_ms") is not None else "-"
                tip_lines.extend([
                    f"Prefill: {_fmt(pt.get('prefill_tok_s'), 0, ' tok/s')}",
                    f"Decode: {_fmt(pt.get('output_tok_s'), 1, ' tok/s')}",
                    f"Stalls >250ms: {_fmt_count(pt.get('stalls_gt_250ms'))}",
                    f"TTFT p50: {ttft_s}",
                    f"Active: {_fmt(pt.get('active_requests'), 1)}",
                ])
        else:
            for a, tmap in zip(artifacts, tl_maps):
                pt = tmap.get(t)
                if not pt:
                    continue
                lbl = str((a.get("meta") or {}).get("label") or "Run")
                ttft_s = _fmt(pt.get("ttft_p50_ms"), 0, "ms") if pt.get("ttft_p50_ms") is not None else "-"
                tip_lines.append(
                    f"{lbl}: Prefill {_fmt(pt.get('prefill_tok_s'), 0)}/s · "
                    f"Decode {_fmt(pt.get('output_tok_s'), 1)}/s · "
                    f"Stalls {_fmt_count(pt.get('stalls_gt_250ms'))} · "
                    f"TTFT {ttft_s} · Active {_fmt(pt.get('active_requests'), 1)}"
                )
        tip = _tip_attr(tip_lines)
        parts.append(
            f'<rect class="hover-band" x="{bx:.1f}" y="{pad_t}" width="{bw:.1f}" height="{ph}" '
            f'fill="#38bdf8" fill-opacity="0" data-tip="{tip}"/>'
        )

    parts.append(
        f'<text x="{pad_l}" y="16" fill="#cbd5e1" font-size="11" font-weight="600">'
        f'Prefill Waves (tok/s, left) · Stalls &gt;250ms/s (coral bars, right) · TTFT p50 (amber dots)</text>'
    )
    if max_ttft_raw > 0.0:
        parts.append(
            f'<text x="{w - pad_r}" y="16" text-anchor="end" fill="#facc15" font-size="10">'
            f'TTFT p50 peak: {_fmt(max_ttft_raw, 0, "ms")}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_percentile_range_chart(artifacts: list[dict[str, Any]]) -> str:
    """Horizontal percentile range/whisker bars (p10 -> p50 -> p90 -> p99) for key metrics."""
    include_ttfa = any(
        _has_reasoning(a["primary"]) and _reasoning_ttfa(a["primary"], "p50") is not None
        for a in artifacts
    )
    using_burst = any(
        bool(((a["primary"].get("latency") or {}).get("burst_gap_ms") or {}).get("count"))
        for a in artifacts
    )
    step_label = "Step / Burst Gap (ms)" if using_burst else "ITL (ms)"

    def _get_step_dist(p: dict[str, Any]) -> dict[str, Any]:
        lat = p.get("latency") or {}
        bg = lat.get("burst_gap_ms") or {}
        return bg if bg.get("count") else (lat.get("itl_ms") or {})

    metric_specs: list[tuple[str, str, str, Any]] = [
        ("TTFT (ms)", "ms", "#38bdf8", lambda p: (p.get("latency") or {}).get("ttft_ms") or {}),
    ]
    if include_ttfa:
        metric_specs.append(
            (
                "TTFA (ms)",
                "ms",
                "#a78bfa",
                lambda p: ((p.get("reasoning") or {}).get("ttfa_ms") or {}) if _has_reasoning(p) else {},
            )
        )
    metric_specs.extend([
        (step_label, "ms", "#fb7185", _get_step_dist),
        ("Per-User Speed (tok/s)", "tok/s", "#34d399", lambda p: (p.get("throughput") or {}).get("user_decode_tok_s") or {}),
    ])

    groups: list[tuple[str, str, str, list[dict[str, Any]]]] = []
    for m_name, unit, accent, fn in metric_specs:
        dists = [fn(a["primary"]) if isinstance(fn(a["primary"]), dict) else {} for a in artifacts]
        has_any = any(
            any(d.get(k) is not None for k in ("p10", "p50", "p90", "p99"))
            for d in dists
        )
        if has_any:
            groups.append((m_name, unit, accent, dists))

    if not groups:
        return ""

    w = 920
    pad_l = 186
    bar_x0 = 192.0
    bar_x1 = 710.0
    bar_w = bar_x1 - bar_x0
    pad_t = 34
    pad_b = 14
    n_art = len(artifacts)
    sub_h = 38 if n_art == 1 else 24
    group_hdr_h = 0 if n_art == 1 else 16
    group_gap = 10 if n_art == 1 else 14
    group_h = group_hdr_h + sub_h * n_art
    h = pad_t + len(groups) * group_h + max(0, len(groups) - 1) * group_gap + pad_b

    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Percentile range distribution">']
    parts.append(
        f'<text x="14" y="18" fill="#cbd5e1" font-size="11" font-weight="600">'
        f'Percentile Spread: whisker p10&#8594;p99 · capsule p10&#8594;p90 · diamond p50 (each metric scaled to its own max)</text>'
    )

    for gi, (m_name, unit, accent, dists) in enumerate(groups):
        gy = pad_t + gi * (group_h + group_gap)
        if gi > 0:
            div_y = gy - group_gap / 2.0
            parts.append(f'<line x1="14" y1="{div_y:.1f}" x2="{w - 14}" y2="{div_y:.1f}" stroke="#1e293b" stroke-width="1"/>')

        scale_vals: list[float] = []
        for d in dists:
            for k in ("p10", "p50", "p90", "p99"):
                val = d.get(k)
                if val is not None:
                    scale_vals.append(float(val))
        scale_max = max(1.0, max(scale_vals) * 1.12) if scale_vals else 1.0

        def sx_m(v: float, sm: float = scale_max) -> float:
            frac = max(0.0, min(1.0, v / sm))
            return bar_x0 + frac * bar_w

        if n_art > 1:
            parts.append(
                f'<text x="14" y="{gy + 12:.1f}" fill="#e2e8f0" font-size="11" font-weight="600">{_esc(m_name)}</text>'
            )

        for ai, (a, d) in enumerate(zip(artifacts, dists)):
            ry = gy + group_hdr_h + ai * sub_h
            cy = ry + sub_h / 2.0
            color = accent if n_art == 1 else _PALETTE[ai % len(_PALETTE)]
            art_lbl = str((a.get("meta") or {}).get("label") or f"Run {ai + 1}")

            if n_art == 1:
                parts.append(
                    f'<text x="{pad_l - 8}" y="{cy + 4:.1f}" text-anchor="end" fill="#e2e8f0" font-size="12" font-weight="600">{_esc(m_name)}</text>'
                )
            else:
                short_lbl = art_lbl if len(art_lbl) <= 22 else (art_lbl[:20] + "..")
                parts.append(f'<circle cx="22" cy="{cy:.1f}" r="3.5" fill="{color}"/>')
                parts.append(
                    f'<text x="32" y="{cy + 3.5:.1f}" fill="#cbd5e1" font-size="11">{_esc(short_lbl)}</text>'
                )

            # Background rail + subtle quarter ticks
            parts.append(f'<rect x="{bar_x0:.1f}" y="{cy - 4:.1f}" width="{bar_w:.1f}" height="8" rx="4" fill="#1e293b"/>')
            for q in (0.25, 0.5, 0.75):
                qx = bar_x0 + q * bar_w
                parts.append(f'<line x1="{qx:.1f}" y1="{cy - 5:.1f}" x2="{qx:.1f}" y2="{cy + 5:.1f}" stroke="#263144" stroke-width="1"/>')

            p10 = d.get("p10")
            p50 = d.get("p50")
            p90 = d.get("p90")
            p95 = d.get("p95")
            p99 = d.get("p99")
            vmin = d.get("min")
            vmax = d.get("max")

            anchor = p50 if p50 is not None else (p90 if p90 is not None else (p10 if p10 is not None else p99))
            if anchor is not None:
                lo_wh = float(p10 if p10 is not None else (vmin if vmin is not None else anchor))
                hi_wh = float(p99 if p99 is not None else (p90 if p90 is not None else (vmax if vmax is not None else anchor)))
                hi_cap = float(p90 if p90 is not None else (p95 if p95 is not None else anchor))
                lo_wh = min(lo_wh, float(anchor), hi_cap, hi_wh)
                hi_wh = max(hi_wh, float(anchor), hi_cap, lo_wh)
                hi_cap = max(lo_wh, min(hi_wh, hi_cap))

                x_lo = sx_m(lo_wh)
                x_hi = sx_m(hi_wh)
                x_cap_hi = sx_m(hi_cap)
                # Whisker p10 -> p99
                parts.append(
                    f'<line x1="{x_lo:.1f}" y1="{cy:.1f}" x2="{x_hi:.1f}" y2="{cy:.1f}" '
                    f'stroke="{color}" stroke-width="2.4" stroke-opacity="0.58" stroke-linecap="round"/>'
                )
                parts.append(f'<line x1="{x_lo:.1f}" y1="{cy - 4:.1f}" x2="{x_lo:.1f}" y2="{cy + 4:.1f}" stroke="{color}" stroke-opacity="0.75" stroke-width="1.4"/>')
                parts.append(f'<line x1="{x_hi:.1f}" y1="{cy - 4:.1f}" x2="{x_hi:.1f}" y2="{cy + 4:.1f}" stroke="{color}" stroke-opacity="0.75" stroke-width="1.4"/>')
                # Capsule p10 -> p90
                cap_w = max(3.0, x_cap_hi - x_lo)
                parts.append(
                    f'<rect x="{x_lo:.1f}" y="{cy - 5:.1f}" width="{cap_w:.1f}" height="10" rx="5" '
                    f'fill="{color}" fill-opacity="0.44" stroke="{color}" stroke-width="1"/>'
                )
                # Bright diamond marker at p50
                if p50 is not None:
                    x50 = sx_m(float(p50))
                    d_pts = f"{x50:.1f},{cy - 6:.1f} {x50 + 6:.1f},{cy:.1f} {x50:.1f},{cy + 6:.1f} {x50 - 6:.1f},{cy:.1f}"
                    parts.append(f'<polygon points="{d_pts}" fill="{color}" stroke="#f8fafc" stroke-width="1.4"/>')

                # Right-aligned summary value label
                if p99 is not None:
                    val_lbl = f"p50 {_fmt(p50, 1)} · p99 {_fmt(p99, 1)} {unit}"
                elif p90 is not None:
                    val_lbl = f"p50 {_fmt(p50, 1)} · p90 {_fmt(p90, 1)} {unit}"
                else:
                    val_lbl = f"p50 {_fmt(p50, 1)} {unit}"
                parts.append(
                    f'<text x="{w - 14}" y="{cy + 4:.1f}" text-anchor="end" fill="#cbd5e1" font-size="11">{_esc(val_lbl)}</text>'
                )
            else:
                parts.append(f'<text x="{w - 14}" y="{cy + 4:.1f}" text-anchor="end" fill="#64748b" font-size="11">-</text>')

            # Hover band with full min / p10 / p50 / p90 / p95 / p99 / max readout
            u_suf = " " + unit
            tip_hdr = m_name if n_art == 1 else f"{m_name} — {art_lbl}"
            tip = _tip_attr([
                tip_hdr,
                f"min: {_fmt(vmin, 1, u_suf)} · p10: {_fmt(p10, 1, u_suf)}",
                f"p50: {_fmt(p50, 1, u_suf)} · p90: {_fmt(p90, 1, u_suf)}",
                f"p95: {_fmt(p95, 1, u_suf)} · p99: {_fmt(p99, 1, u_suf)} · max: {_fmt(vmax, 1, u_suf)}",
            ])
            parts.append(
                f'<rect class="hover-band" x="6" y="{ry:.1f}" width="{w - 12}" height="{sub_h:.1f}" '
                f'rx="5" fill="{color}" fill-opacity="0" data-tip="{tip}"/>'
            )

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_class_ttft_chart(artifacts: list[dict[str, Any]]) -> str:
    """Grouped bar chart of per-traffic-class TTFT p50 and p99."""
    classes = sorted({c for a in artifacts for c in a["primary"].get("by_class", {})})
    if not classes:
        return "<p class='muted'>No per-class TTFT data.</p>"

    w, h = 920, 270
    pad_l, pad_r, pad_t, pad_b = 62, 24, 28, 48
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    max_ms = 50.0
    for a in artifacts:
        for c in classes:
            cd = a["primary"]["by_class"].get(c) or {}
            v99 = (cd.get("ttft_ms") or {}).get("p99") or 0.0
            v50 = (cd.get("ttft_ms") or {}).get("p50") or 0.0
            max_ms = max(max_ms, v99, v50)
    max_ms *= 1.15

    def sy(v: float) -> float:
        return pad_t + ph - (v / max(1e-6, max_ms)) * ph

    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Per-class TTFT">']
    for i in range(5):
        yv = max_ms * (i / 4.0)
        yy = sy(yv)
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" stroke="#263144" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yv:,.0f}ms</text>')

    group_w = pw / len(classes)
    bar_slot = min(44.0, (group_w * 0.78) / max(1, len(artifacts)))

    for ci, cname in enumerate(classes):
        gx = pad_l + ci * group_w
        cx = gx + group_w / 2.0
        parts.append(f'<text x="{cx:.1f}" y="{h - 14}" text-anchor="middle" fill="#e2e8f0" font-size="12" font-weight="600">{_esc(cname)}</text>')
        total_bars_w = bar_slot * len(artifacts)
        start_x = cx - total_bars_w / 2.0
        for ai, a in enumerate(artifacts):
            color = _PALETTE[ai % len(_PALETTE)]
            cd = a["primary"]["by_class"].get(cname) or {}
            ttft = cd.get("ttft_ms") or {}
            p50 = ttft.get("p50")
            p90 = ttft.get("p90")
            p99 = ttft.get("p99")
            usr50 = (cd.get("user_tok_s") or {}).get("p50")
            ok_cnt = cd.get("completed") if cd.get("completed") is not None else cd.get("completed_ok")
            art_lbl = str((a.get("meta") or {}).get("label") or f"Run {ai + 1}")
            hdr = cname if len(artifacts) == 1 else f"{cname} — {art_lbl}"
            tip = _tip_attr([
                hdr,
                f"TTFT p50: {_fmt(p50, 1, 'ms')} · p90: {_fmt(p90, 1, 'ms')} · p99: {_fmt(p99, 1, 'ms')}",
                f"User tok/s p50: {_fmt(usr50, 1, ' tok/s')}",
                f"OK count: {_fmt_count(ok_cnt)}",
            ])
            bx = start_x + ai * bar_slot + 2
            bw = max(6.0, bar_slot - 6)
            if p99 is not None:
                y99 = sy(p99)
                h99 = max(1.0, (pad_t + ph) - y99)
                parts.append(f'<rect x="{bx:.1f}" y="{y99:.1f}" width="{bw:.1f}" height="{h99:.1f}" rx="3" fill="{color}" fill-opacity="0.32" stroke="{color}" stroke-width="1" data-tip="{tip}"/>')
                parts.append(f'<text x="{bx + bw / 2:.1f}" y="{max(pad_t + 10, y99 - 4):.1f}" text-anchor="middle" fill="#cbd5e1" font-size="9">{p99:.0f}</text>')
            if p50 is not None:
                y50 = sy(p50)
                h50 = max(1.0, (pad_t + ph) - y50)
                parts.append(f'<rect x="{bx:.1f}" y="{y50:.1f}" width="{bw:.1f}" height="{h50:.1f}" rx="3" fill="{color}" fill-opacity="0.92" data-tip="{tip}"/>')
            parts.append(
                f'<rect class="hover-band" x="{bx:.1f}" y="{pad_t}" width="{bw:.1f}" height="{ph}" rx="3" '
                f'fill="{color}" fill-opacity="0" data-tip="{tip}"/>'
            )

    parts.append(f'<text x="{pad_l}" y="15" fill="#cbd5e1" font-size="11" font-weight="600">TTFT by Traffic Class — Solid bar = p50, Translucent outline = p99 (ms)</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_itl_histogram(artifacts: list[dict[str, Any]]) -> str:
    """Normalized ITL & Decode Stall bucket distribution (% of inter-token gaps)."""
    buckets = (
        ("lt_20ms", "<20ms"),
        ("20_50ms", "20-50ms"),
        ("50_100ms", "50-100ms"),
        ("100_250ms", "100-250ms"),
        ("250_500ms", "250-500ms"),
        ("500_1000ms", "0.5-1.0s"),
        ("gt_1000ms", ">1.0s"),
    )
    w, h = 920, 250
    pad_l, pad_r, pad_t, pad_b = 56, 20, 28, 42
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    pct_series: list[list[float]] = []
    raw_series: list[list[int]] = []
    totals: list[int] = []
    max_pct = 10.0
    using_burst = False
    for a in artifacts:
        b_hist = a["primary"]["latency"].get("burst_gap_histogram")
        if b_hist and sum(b_hist.values()) > 0:
            hist = b_hist
            using_burst = True
        else:
            hist = a["primary"]["latency"].get("itl_histogram") or {}
        raw_total = sum(int(hist.get(k, 0) or 0) for k, _ in buckets)
        denom = max(1, raw_total)
        raws = [int(hist.get(k, 0) or 0) for k, _ in buckets]
        vals = [r / denom * 100.0 for r in raws]
        max_pct = max(max_pct, max(vals))
        pct_series.append(vals)
        raw_series.append(raws)
        totals.append(raw_total)
    max_pct = min(100.0, max_pct * 1.15)

    def sy(v: float) -> float:
        return pad_t + ph - (v / max(1e-6, max_pct)) * ph

    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="ITL and Stall Histogram">']
    for i in range(5):
        yv = max_pct * (i / 4.0)
        yy = sy(yv)
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" stroke="#263144" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yv:.0f}%</text>')

    # Shade stall zone (>= 250ms)
    group_w = pw / len(buckets)
    stall_x = pad_l + 4 * group_w
    parts.append(f'<rect x="{stall_x:.1f}" y="{pad_t}" width="{3 * group_w:.1f}" height="{ph}" fill="#ef4444" fill-opacity="0.07"/>')
    parts.append(f'<text x="{stall_x + 6:.1f}" y="{pad_t + 13}" fill="#fca5a5" font-size="10" font-weight="600">STALL ZONE (&gt;250ms)</text>')

    bar_slot = min(36.0, (group_w * 0.76) / max(1, len(artifacts)))
    for bi, (_, blabel) in enumerate(buckets):
        gx = pad_l + bi * group_w
        cx = gx + group_w / 2.0
        parts.append(f'<text x="{cx:.1f}" y="{h - 14}" text-anchor="middle" fill="#cbd5e1" font-size="11">{_esc(blabel)}</text>')
        start_x = cx - (bar_slot * len(artifacts)) / 2.0
        for ai, vals in enumerate(pct_series):
            color = _PALETTE[ai % len(_PALETTE)]
            v = vals[bi]
            raw_cnt = raw_series[ai][bi]
            tot_cnt = totals[ai]
            art_lbl = str((artifacts[ai].get("meta") or {}).get("label") or f"Run {ai + 1}")
            hdr = f"Bucket: {blabel}" if len(artifacts) == 1 else f"{blabel} — {art_lbl}"
            tip = _tip_attr([
                hdr,
                f"Share: {v:.2f}%",
                f"Count: {raw_cnt:,} / {tot_cnt:,}",
            ])
            bx = start_x + ai * bar_slot + 1.5
            bw = max(5.0, bar_slot - 3)
            yy = sy(v)
            bh = max(0.0, (pad_t + ph) - yy)
            if bh > 0.5:
                parts.append(f'<rect x="{bx:.1f}" y="{yy:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{color}" fill-opacity="0.88" data-tip="{tip}"/>')
            parts.append(
                f'<rect class="hover-band" x="{bx:.1f}" y="{pad_t}" width="{bw:.1f}" height="{ph}" rx="2" '
                f'fill="{color}" fill-opacity="0" data-tip="{tip}"/>'
            )

    hist_title = (
        "Step / Burst Cadence &amp; Decode Stall Histogram (% of inter-step gaps &ge;1ms)"
        if using_burst
        else "Inter-Token Latency (ITL) &amp; Decode Stall Histogram (% of inter-chunk gaps)"
    )
    parts.append(f'<text x="{pad_l}" y="15" fill="#cbd5e1" font-size="11" font-weight="600">{hist_title}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_flare_telemetry_chart(artifact: dict[str, Any], color: str) -> str:
    """Plot Flare active slots, pending queue, and KV occupancy over time."""
    tel = artifact["primary"].get("telemetry") or {}
    samples = [s for s in (tel.get("samples") or []) if 0.0 <= s.get("t_s", -1) <= artifact["primary"]["measure_seconds"]]
    if not samples:
        return ""
    w, h = 920, 220
    pad_l, pad_r, pad_t, pad_b = 56, 56, 26, 36
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    max_t = max(1.0, samples[-1]["t_s"])
    max_slots = max(1.0, max(max(s["data"].get("active", 0), s["data"].get("pending", 0)) for s in samples) * 1.15)

    def sx(t: float) -> float:
        return pad_l + (t / max_t) * pw

    def sy_s(v: float) -> float:
        return pad_t + ph - (v / max_slots) * ph

    def sy_pct(v: float) -> float:
        return pad_t + ph - (min(100.0, max(0.0, v)) / 100.0) * ph

    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Flare Helios telemetry">']
    for i in range(5):
        frac = i / 4.0
        yy = pad_t + ph * (1.0 - frac)
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" stroke="#263144" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{max_slots * frac:.0f}</text>')
        parts.append(f'<text x="{w - pad_r + 8}" y="{yy + 4:.1f}" text-anchor="start" fill="#a78bfa" font-size="10">{frac * 100:.0f}%</text>')

    if len(samples) == 1:
        s0 = samples[0]
        kv0 = flare_kv_stats(s0["data"])["allocated_pct"] or 0.0
        t0 = s0["t_s"]
        a0 = s0["data"].get("active", 0)
        parts.append(f'<circle cx="{sx(t0):.1f}" cy="{sy_s(a0):.1f}" r="4" fill="{color}"/>')
        parts.append(f'<circle cx="{sx(t0):.1f}" cy="{sy_pct(kv0):.1f}" r="4" fill="#a78bfa"/>')
    else:
        act_pts = " ".join(f"{sx(s['t_s']):.1f},{sy_s(s['data'].get('active', 0)):.1f}" for s in samples)
        pend_pts = " ".join(f"{sx(s['t_s']):.1f},{sy_s(s['data'].get('pending', 0)):.1f}" for s in samples)
        kv_pts = " ".join(
            f"{sx(s['t_s']):.1f},{sy_pct(flare_kv_stats(s['data'])['allocated_pct'] or 0.0):.1f}"
            for s in samples
        )
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{act_pts}"/>')
        parts.append(f'<polyline fill="none" stroke="#fb7185" stroke-width="2.0" points="{pend_pts}"/>')
        parts.append(f'<polyline fill="none" stroke="#a78bfa" stroke-width="1.8" stroke-dasharray="5 3" points="{kv_pts}"/>')

    # Interactive sample hover strips
    spans = _hover_band_spans([sx(s["t_s"]) for s in samples], float(pad_l), float(w - pad_r))
    for s, (bx, bw) in zip(samples, spans):
        sd = s.get("data") or {}
        kv_pct = flare_kv_stats(sd).get("allocated_pct")
        tip = _tip_attr([
            f"t={float(s.get('t_s') or 0.0):.1f}s",
            f"Active slots: {_fmt_count(sd.get('active', 0))}",
            f"Pending queue: {_fmt_count(sd.get('pending', 0))}",
            f"KV alloc: {_fmt(kv_pct, 1, '%')}",
        ])
        parts.append(
            f'<rect class="hover-band" x="{bx:.1f}" y="{pad_t}" width="{bw:.1f}" height="{ph}" '
            f'fill="{color}" fill-opacity="0" data-tip="{tip}"/>'
        )

    parts.append(f'<text x="{pad_l}" y="15" fill="#cbd5e1" font-size="11" font-weight="600">Helios Internals — Active Slots (blue), Pending Queue (red), Allocated KV Pool % (purple dashed)</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _render_pareto_svg(artifacts: list[dict[str, Any]]) -> str:
    """Render InferenceMAX-style Interactivity (X) vs Total Output Throughput (Y) Pareto SVG."""
    has_multi_stage = any(len(a.get("stages") or []) >= 2 for a in artifacts)
    if not has_multi_stage and len(artifacts) < 2:
        return ""

    series: list[dict[str, Any]] = []
    for idx, a in enumerate(artifacts):
        stages = a.get("stages") or []
        if not stages and isinstance(a.get("primary"), dict):
            stages = [a["primary"]]
        use_stage_lbl = len(stages) >= 2
        art_label = str((a.get("meta") or {}).get("label") or f"Run {idx + 1}")
        pts: list[dict[str, Any]] = []
        for s_i, st in enumerate(stages):
            if not isinstance(st, dict):
                continue
            stp = st.get("throughput") or {}
            slat = st.get("latency") or {}
            ttft_d = slat.get("ttft_ms") or {}
            x_val = (stp.get("user_decode_tok_s") or {}).get("p50")
            y_val = stp.get("in_window_output_tok_s")
            if x_val is None or y_val is None:
                continue
            xf = float(x_val)
            yf = float(y_val)
            if xf <= 0.0 or yf <= 0.0:
                continue
            st_name = str(st.get("stage_name") or "").strip()
            stage_disp = st_name or f"S{s_i + 1}"
            lbl = stage_disp if use_stage_lbl else art_label
            slo_raw = stp.get("slo_goodput_pct")
            slo_val = float(slo_raw) if slo_raw is not None else None
            pts.append({
                "x": xf,
                "y": yf,
                "label": lbl,
                "stage_name": stage_disp,
                "art_label": art_label,
                "slo_pct": slo_val,
                "ttft_p50": ttft_d.get("p50"),
                "ttft_p99": ttft_d.get("p99"),
            })

        gold_pt: tuple[float, float] | None = None
        ks = a.get("knee_summary")
        if isinstance(ks, dict):
            kx = ks.get("user_p50_tok_s")
            ky = ks.get("max_goodput_tok_s")
            if kx is not None and ky is not None and float(kx) > 0.0 and float(ky) > 0.0:
                gold_pt = (float(kx), float(ky))
        if gold_pt is None and pts:
            passing = [pt for pt in pts if pt["slo_pct"] is not None and pt["slo_pct"] >= 90.0]
            if passing:
                best = max(passing, key=lambda pt: pt["y"])
                gold_pt = (best["x"], best["y"])

        if pts:
            series.append({
                "label": art_label,
                "color": _PALETTE[idx % len(_PALETTE)],
                "points": pts,
                "gold": gold_pt,
            })

    if not series:
        return ""

    all_x = [pt["x"] for s in series for pt in s["points"]] + [s["gold"][0] for s in series if s["gold"] is not None]
    all_y = [pt["y"] for s in series for pt in s["points"]] + [s["gold"][1] for s in series if s["gold"] is not None]
    max_x = max(1.0, max(all_x) * 1.15)
    max_y = max(1.0, max(all_y) * 1.15)

    w, h = 860, 320
    pad_l, pad_r, pad_t, pad_b = 72, 28, 22, 48
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    def sx(x: float) -> float:
        return pad_l + (x / max_x) * pw

    def sy(y: float) -> float:
        return pad_t + ph - (y / max_y) * ph

    x_fmt_digits = 1 if max_x < 10.0 else 0
    y_fmt_digits = 1 if max_y < 10.0 else 0

    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Interactivity vs Throughput Pareto Curve">']

    # Horizontal & vertical gridlines + numeric tick labels
    for i in range(5):
        frac = i / 4.0
        yv = max_y * frac
        yy = sy(yv)
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" stroke="#263144" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yv:,.{y_fmt_digits}f}</text>')

        xv = max_x * frac
        xx = sx(xv)
        parts.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + ph}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{pad_t + ph + 16}" text-anchor="middle" fill="#94a3b8" font-size="11">{xv:,.{x_fmt_digits}f}</text>')

    # Plot axes border lines
    parts.append(f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{w - pad_r}" y2="{pad_t + ph}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" stroke="#334155" stroke-width="1.2"/>')

    # Axis titles
    x_title_x = pad_l + pw / 2.0
    y_title_y = pad_t + ph / 2.0
    parts.append(
        f'<text x="{x_title_x:.1f}" y="{h - 8}" text-anchor="middle" fill="#cbd5e1" font-size="11" font-weight="600">'
        f'Per-User Decode Speed (tok/s, Interactivity)</text>'
    )
    parts.append(
        f'<text x="18" y="{y_title_y:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="11" font-weight="600" '
        f'transform="rotate(-90 18 {y_title_y:.1f})">Total Output Throughput (tok/s)</text>'
    )

    # Series polylines, markers, stage annotations, and gold peak rings
    for s in series:
        color = s["color"]
        pts = s["points"]
        if len(pts) >= 2:
            poly_pts = " ".join(f"{sx(pt['x']):.1f},{sy(pt['y']):.1f}" for pt in pts)
            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2.4" '
                f'stroke-linejoin="round" stroke-linecap="round" points="{poly_pts}"/>'
            )
        for pt in pts:
            cx = sx(pt["x"])
            cy = sy(pt["y"])
            tip = _tip_attr([
                pt["art_label"],
                f"Stage: {pt['stage_name']}",
                f"Output: {_fmt(pt['y'], 1, ' tok/s')}",
                f"User p50: {_fmt(pt['x'], 1, ' tok/s')}",
                f"TTFT p50 / p99: {_fmt(pt['ttft_p50'], 1, 'ms')} / {_fmt(pt['ttft_p99'], 1, 'ms')}",
                f"SLO: {_fmt(pt['slo_pct'], 1, '%')}",
            ])
            parts.append(
                f'<circle class="chart-pt" cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" '
                f'fill="{color}" stroke="#0b1120" stroke-width="1.5" data-tip="{tip}"/>'
            )
            if cx > w - pad_r - 72:
                anchor = "end"
                tx = cx - 9.0
            else:
                anchor = "start"
                tx = cx + 9.0
            ty = cy + 14.0 if cy < pad_t + 20.0 else cy - 7.0
            parts.append(
                f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" fill="#e2e8f0" font-size="10" font-weight="600">'
                f'{_esc(pt["label"])}</text>'
            )
        if s["gold"] is not None:
            gx = sx(s["gold"][0])
            gy = sy(s["gold"][1])
            parts.append(
                f'<circle cx="{gx:.1f}" cy="{gy:.1f}" r="9.5" fill="none" stroke="#facc15" stroke-width="2.5" pointer-events="none"/>'
            )

    parts.append("</svg>")
    svg_html = "\n".join(parts)

    legend_items = [
        f'<span class="legend-pill"><span class="swatch" style="background:{s["color"]}"></span>{_esc(s["label"])}</span>'
        for s in series
    ]
    if any(s["gold"] is not None for s in series):
        legend_items.append(
            '<span class="legend-pill"><span class="swatch swatch-ring"></span>Peak SLO (&ge;90%) / Knee</span>'
        )

    subtitle = "Upper-right is better: higher per-user interactivity at higher total throughput. Gold ring = peak SLO-passing point (>=90%)."
    return (
        f'<div class="sub" style="margin-bottom:8px">{_esc(subtitle)}</div>'
        f'<div class="legend pareto-legend">{"".join(legend_items)}</div>'
        f'{svg_html}'
    )


_INLINE_JS = """(function(){
  var tip = document.getElementById("tb-tip");
  var activeBand = null;
  function clearBand() {
    if (activeBand && activeBand.classList && activeBand.classList.contains("hover-band")) {
      activeBand.setAttribute("fill-opacity", "0");
    }
    activeBand = null;
  }
  function hideTip() {
    clearBand();
    if (tip) { tip.hidden = true; }
  }
  document.addEventListener("pointermove", function(e) {
    if (!tip) { return; }
    var el = e.target && e.target.closest ? e.target.closest("[data-tip]") : null;
    if (!el) { hideTip(); return; }
    if (activeBand !== el) {
      clearBand();
      activeBand = el;
      if (el.classList && el.classList.contains("hover-band")) {
        el.setAttribute("fill-opacity", "0.14");
      }
    }
    var raw = el.getAttribute("data-tip") || "";
    if (!raw) { hideTip(); return; }
    tip.textContent = "";
    var lines = raw.split(" | ");
    for (var i = 0; i < lines.length; i++) {
      var row = document.createElement("div");
      if (i === 0) { row.className = "tb-tip-hd"; }
      row.textContent = lines[i];
      tip.appendChild(row);
    }
    tip.hidden = false;
    var tw = tip.offsetWidth || 200;
    var th = tip.offsetHeight || 60;
    var x = e.clientX + 14;
    var y = e.clientY + 14;
    if (x + tw > window.innerWidth - 8) { x = e.clientX - tw - 14; }
    if (y + th > window.innerHeight - 8) { y = e.clientY - th - 14; }
    tip.style.left = Math.max(8, x) + "px";
    tip.style.top = Math.max(8, y) + "px";
  });
  document.addEventListener("pointerleave", hideTip);
  window.addEventListener("scroll", hideTip, { passive: true });
  var copyBtn = document.getElementById("tb-copy-md");
  var mdEl = document.getElementById("tb-md-data");
  if (copyBtn && mdEl) {
    copyBtn.addEventListener("click", function() {
      var md = "";
      try { md = JSON.parse(mdEl.textContent || '""'); } catch (_) { return; }
      var done = function() {
        var orig = copyBtn.getAttribute("data-label") || "Copy Markdown";
        copyBtn.textContent = "Copied!";
        copyBtn.classList.add("action-btn-ok");
        setTimeout(function() {
          copyBtn.textContent = orig;
          copyBtn.classList.remove("action-btn-ok");
        }, 1600);
      };
      var fallback = function() {
        var ta = document.createElement("textarea");
        ta.value = md;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        try { document.execCommand("copy"); done(); } catch (_) {}
        document.body.removeChild(ta);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(md).then(done, fallback);
      } else {
        fallback();
      }
    });
  }
})();"""


def _md_cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def _delta_text(base: float | None, cand: float | None) -> str:
    if base is None or cand is None or base == 0:
        return "-"
    pct = (cand - base) / abs(base) * 100.0
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.1f}%"


def _build_markdown_summary(
    artifacts: list[dict[str, Any]],
    title: str,
    meta_subtitle: str,
    table_metrics: list[tuple[str, Any, int, str, bool]],
) -> str:
    """Build a compact GFM summary/comparison table for Copy Markdown."""
    cols = ["Metric"] + [_md_cell(a["meta"]["label"]) for a in artifacts]
    if len(artifacts) == 2:
        cols.append("Delta (B vs A)")
    aligns = ["---"] + ["---:"] * (len(cols) - 1)
    lines = [
        f"### {title}",
        "",
        meta_subtitle,
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for m_label, fn, digs, suf, _lib in table_metrics:
        vals = [fn(a["primary"]) for a in artifacts]
        row = [_md_cell(m_label)] + [_md_cell(_fmt(v, digs, suf)) for v in vals]
        if len(artifacts) == 2:
            row.append(_delta_text(vals[0], vals[1]))
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def render_html_report(artifacts: list[dict[str, Any]]) -> str:
    """Render a complete, zero-CDN standalone HTML report for 1+ artifacts."""
    if not artifacts:
        raise ValueError("render_html_report requires at least one artifact")

    is_cmp = len(artifacts) >= 2
    title = (
        f"tokbench Comparison — {' vs '.join(a['meta']['label'] for a in artifacts)}"
        if is_cmp
        else f"tokbench — {artifacts[0]['meta']['label']}"
    )

    audit = audit_comparability(artifacts) if is_cmp else []

    slo_summaries = [_slo_policy_summary(a) for a in artifacts]
    if len(set(slo_summaries)) == 1:
        slo_display = slo_summaries[0]
    else:
        slo_display = "; ".join(f"{a['meta']['label']}: {s}" for a, s in zip(artifacts, slo_summaries))
    slo_caption = f"SLO: {slo_display}"

    # Legend pills (including hardware) & run notes metadata bar
    legend_pills: list[str] = []
    note_rows: list[str] = []
    for i, a in enumerate(artifacts):
        meta = a["meta"]
        color = _PALETTE[i % len(_PALETTE)]
        detail_parts = [str(meta["engine_detected"]), str(meta["model"])]
        hw = str(meta.get("hardware") or "").strip()
        if hw:
            detail_parts.append(hw)
        detail_str = " · ".join(_esc(p) for p in detail_parts)
        legend_pills.append(
            f'<span class="legend-pill"><span class="swatch" style="background:{color}"></span>'
            f'{_esc(meta["label"])} <span class="muted">({detail_str})</span></span>'
        )
        note = str(meta.get("notes") or "").strip()
        if note:
            if is_cmp:
                note_rows.append(
                    f'<div class="meta-note"><span class="dot" style="background:{color}"></span>'
                    f'<strong>{_esc(meta["label"])}</strong>: {_esc(note)}</div>'
                )
            else:
                note_rows.append(f'<div class="meta-note"><strong>Notes:</strong> {_esc(note)}</div>')
    legend_html = "".join(legend_pills)
    notes_html = f'<div class="meta-notes">{"".join(note_rows)}</div>' if note_rows else ""

    # Audit banner
    audit_html = ""
    if audit:
        items = "".join(
            f'<div class="audit-row audit-{_esc(c["level"].lower())}">'
            f'<span class="audit-tag">{_esc(c["level"])}</span>'
            f'<strong>{_esc(c["check"])}</strong>: {_esc(c["detail"])}</div>'
            for c in audit
        )
        audit_html = f'<section class="card"><h2>Comparability Audit</h2>{items}</section>'

    # Goodput knee summary (when present on primary artifact)
    knee_html = _render_knee_summary_section(artifacts[0])

    # KPI cards
    p0 = artifacts[0]["primary"]
    p1 = artifacts[1]["primary"] if len(artifacts) == 2 else None

    def kpi_card(
        label: str,
        v0: Any,
        v1: Any,
        *,
        digits: int = 1,
        suffix: str = "",
        lower_is_better: bool = False,
        caption: str | None = None,
    ) -> str:
        cap_html = (
            f'<div class="muted" style="font-size:11px;margin-top:4px">{_esc(caption)}</div>'
            if caption
            else ""
        )
        if len(artifacts) == 1:
            return (
                f'<div class="kpi"><div class="kpi-label">{_esc(label)}</div>'
                f'<div class="kpi-val">{_fmt(v0, digits, suffix)}</div>{cap_html}</div>'
            )
        if len(artifacts) == 2:
            badge = _delta_badge(v0, v1, lower_is_better=lower_is_better)
            return (
                f'<div class="kpi"><div class="kpi-label">{_esc(label)} {badge}</div>'
                f'<div class="kpi-pair">'
                f'<div><span class="dot" style="background:{_PALETTE[0]}"></span><strong>{_fmt(v0, digits, suffix)}</strong></div>'
                f'<div><span class="dot" style="background:{_PALETTE[1]}"></span><strong>{_fmt(v1, digits, suffix)}</strong></div>'
                f'</div>{cap_html}</div>'
            )
        vals = "".join(
            f'<div><span class="dot" style="background:{_PALETTE[i % len(_PALETTE)]}"></span>'
            f'<strong>{_fmt(v, digits, suffix)}</strong></div>'
            for i, v in enumerate(v0)
        )
        return f'<div class="kpi"><div class="kpi-label">{_esc(label)}</div><div class="kpi-pair">{vals}</div>{cap_html}</div>'

    def extract_all(fn: Any) -> tuple[Any, Any]:
        if len(artifacts) <= 2:
            return fn(p0), (fn(p1) if p1 else None)
        return [fn(a["primary"]) for a in artifacts], None

    def _med_tpot(p: dict[str, Any]) -> Any:
        v = p["latency"].get("median_tpot_ms")
        if v is not None:
            return v
        u50 = (p["throughput"].get("user_decode_tok_s") or {}).get("p50")
        return round(1000.0 / u50, 2) if u50 and u50 > 0 else None

    def _step_lat(p: dict[str, Any], k: str) -> Any:
        bg = p["latency"].get("burst_gap_ms") or {}
        return bg.get(k) if bg.get("count") else p["latency"]["itl_ms"].get(k)

    has_reasoning = any(_has_reasoning(a["primary"]) for a in artifacts)

    kpi_specs = [
        ("Output Throughput", lambda p: p["throughput"]["in_window_output_tok_s"], 1, " tok/s", False, None),
        ("Per-User Speed p50", lambda p: (p["throughput"].get("user_decode_tok_s") or {}).get("p50"), 1, " tok/s", False, None),
        ("Median TPOT", _med_tpot, 1, " ms/tok", True, None),
        ("SLO Goodput", lambda p: p["throughput"].get("slo_goodput_pct"), 1, "%", False, slo_caption),
        ("Prefill Throughput", lambda p: p["throughput"]["in_window_prefill_tok_s"], 0, " tok/s", False, None),
        ("TTFT p50", lambda p: p["latency"]["ttft_ms"]["p50"], 1, " ms", True, None),
        ("TTFT p99", lambda p: p["latency"]["ttft_ms"]["p99"], 1, " ms", True, None),
        ("Decode Time Stalled", lambda p: p["latency"]["stalls"]["pct_decode_time_stalled_gt_250ms"], 1, "%", True, None),
    ]
    if has_reasoning:
        r0 = p0.get("reasoning") if isinstance(p0.get("reasoning"), dict) else {}
        think_cap = (
            f"{_fmt(r0.get('reasoning_request_pct'), 1, '%')} reasoning requests"
            if len(artifacts) == 1 and r0.get("reasoning_request_pct") is not None
            else None
        )
        kpi_specs.extend([
            ("TTFA p50", lambda p: _reasoning_ttfa(p, "p50"), 1, " ms", True, "Time to First Answer"),
            ("TTFA p99", lambda p: _reasoning_ttfa(p, "p99"), 1, " ms", True, "Time to First Answer"),
            ("Think Share (p50)", lambda p: _reasoning_think_pct(p, "p50"), 1, "%", False, think_cap),
        ])
    kpis_html = "".join(
        kpi_card(lbl, *extract_all(fn), digits=d, suffix=s, lower_is_better=lib, caption=cap)
        for lbl, fn, d, s, lib, cap in kpi_specs
    )

    # Multi-repeat summary sections (when --repeats or --discard-first was used)
    repeat_sections = [sec for a in artifacts if (sec := _render_repeats_section(a))]

    # Interactivity vs Throughput Pareto chart (multi-stage sweeps or multi-run comparisons)
    pareto_inner = _render_pareto_svg(artifacts)
    pareto_section = (
        f'<section id="pareto" class="card"><h2>Interactivity vs. Throughput Pareto Curve</h2>{pareto_inner}</section>'
        if pareto_inner
        else ""
    )

    # Prefill Waves vs Decode Stalls & TTFT timeline (when timeline carries prefill/stall/ttft signal)
    prefill_stalls_svg = _svg_prefill_stalls_chart(artifacts)
    prefill_stalls_section = (
        f'<section id="prefill-stalls" class="card">'
        f'<h2>Prefill Waves vs. Decode Stalls &amp; TTFT Timeline</h2>'
        f'{prefill_stalls_svg}</section>'
        if prefill_stalls_svg
        else ""
    )

    # Latency & User-Speed Percentile Range Bars
    pct_range_svg = _svg_percentile_range_chart(artifacts)
    pct_range_section = (
        f'<section class="card">'
        f'<h2>Latency &amp; User-Speed Percentile Ranges (p10 &#8594; p50 &#8594; p90 &#8594; p99)</h2>'
        f'{pct_range_svg}</section>'
        if pct_range_svg
        else ""
    )

    # Detailed table
    table_metrics = [
        ("Output tok/s (in-window)", lambda p: p["throughput"]["in_window_output_tok_s"], 1, "", False),
        ("Per-user speed p50 (tok/s)", lambda p: (p["throughput"].get("user_decode_tok_s") or {}).get("p50"), 1, "", False),
        ("Per-user speed p10 (tok/s)", lambda p: (p["throughput"].get("user_decode_tok_s") or {}).get("p10"), 1, "", False),
        ("Median TPOT (ms/tok)", _med_tpot, 1, "", True),
        ("SLO goodput %", lambda p: p["throughput"].get("slo_goodput_pct"), 1, "%", False),
        ("Prefill tok/s (total)", lambda p: p["throughput"]["in_window_prefill_tok_s"], 0, "", False),
        ("Prefill tok/s (uncached)", lambda p: p["throughput"]["in_window_uncached_prefill_tok_s"], 0, "", False),
        ("Requests / min", lambda p: p["throughput"]["completed_requests_per_min"], 1, "", False),
        ("TTFT p50 (ms)", lambda p: p["latency"]["ttft_ms"]["p50"], 1, "", True),
        ("TTFT p90 (ms)", lambda p: p["latency"]["ttft_ms"]["p90"], 1, "", True),
        ("TTFT p99 (ms)", lambda p: p["latency"]["ttft_ms"]["p99"], 1, "", True),
        ("Step/Burst cadence p50 (ms)", lambda p: _step_lat(p, "p50"), 1, "", True),
        ("Step/Burst cadence p99 (ms)", lambda p: _step_lat(p, "p99"), 1, "", True),
        ("Stalls > 250ms", lambda p: p["latency"]["stalls"]["gt_250ms"], 0, "", True),
        ("Stalls > 1000ms", lambda p: p["latency"]["stalls"]["gt_1000ms"], 0, "", True),
        ("Avg prompt tokens", lambda p: p["comparability"]["avg_prompt_tokens"], 0, "", False),
        ("Avg output tokens", lambda p: p["comparability"]["avg_completion_tokens"], 0, "", False),
        ("Reported cache hit %", lambda p: p["comparability"]["reported_cache_hit_pct"], 1, "%", False),
        ("Early EOS %", lambda p: p["comparability"]["early_eos_pct"], 1, "%", False),
        ("Error rate %", lambda p: p["comparability"]["error_rate_pct"], 2, "%", True),
    ]
    if has_reasoning:
        table_metrics.extend([
            ("TTFA p50 (ms)", lambda p: _reasoning_ttfa(p, "p50"), 1, "", True),
            ("TTFA p99 (ms)", lambda p: _reasoning_ttfa(p, "p99"), 1, "", True),
            ("Think share p50 (%)", lambda p: _reasoning_think_pct(p, "p50"), 1, "%", False),
        ])
    if any(_sanity_clean_pct(a["primary"]) is not None for a in artifacts):
        table_metrics.append(("Sanity clean %", _sanity_clean_pct, 1, "%", False))
    if any(_sanity_json_pct(a["primary"]) is not None for a in artifacts):
        table_metrics.append(("JSON valid %", _sanity_json_pct, 1, "%", False))
    if any(_sanity_tool_pct(a["primary"]) is not None for a in artifacts):
        table_metrics.append(("Tool calls valid %", _sanity_tool_pct, 1, "%", False))
    th_cols = "".join(f"<th>{_esc(a['meta']['label'])}</th>" for a in artifacts)
    if len(artifacts) == 2:
        th_cols += "<th>Delta (B vs A)</th>"

    has_open_loop = any(
        isinstance(a["primary"].get("open_loop"), dict) and bool(a["primary"]["open_loop"])
        for a in artifacts
    )

    tr_rows = []
    for m_label, fn, digs, suf, lib in table_metrics:
        vals = [fn(a["primary"]) for a in artifacts]
        tds = "".join(f"<td>{_fmt(v, digs, suf)}</td>" for v in vals)
        if len(artifacts) == 2:
            tds += f"<td>{_delta_badge(vals[0], vals[1], lower_is_better=lib)}</td>"
        if m_label == "SLO goodput %":
            label_cell = (
                f'<td>{_esc(m_label)}'
                f'<div class="muted" style="font-size:11px;margin-top:4px">{_esc(slo_caption)}</div></td>'
            )
        else:
            label_cell = f"<td>{_esc(m_label)}</td>"
        tr_rows.append(f"<tr>{label_cell}{tds}</tr>")

        if m_label == "Requests / min" and has_open_loop:
            rps_tds: list[str] = []
            qw_tds: list[str] = []
            ach_vals: list[float | None] = []
            q99_vals: list[float | None] = []
            for a in artifacts:
                ol = a["primary"].get("open_loop")
                if isinstance(ol, dict) and ol:
                    ach = ol.get("achieved_rps")
                    tgt = ol.get("target_rps")
                    ach_vals.append(ach)
                    cap_blk = int(ol.get("cap_blocked_count") or 0)
                    cap_note = f' <span class="muted">({cap_blk:,} cap-blocked)</span>' if cap_blk > 0 else ""
                    if ach is not None or tgt is not None:
                        rps_tds.append(f"<td>{_fmt(ach, 2)} / {_fmt(tgt, 2)}{cap_note}</td>")
                    else:
                        rps_tds.append("<td>-</td>")
                    qw = ol.get("queue_wait_ms") or {}
                    q50 = qw.get("p50")
                    q99 = qw.get("p99")
                    q99_vals.append(q99 if q99 is not None else q50)
                    if q50 is not None or q99 is not None:
                        qw_tds.append(f"<td>{_fmt(q50, 1)} / {_fmt(q99, 1)}</td>")
                    else:
                        qw_tds.append("<td>-</td>")
                else:
                    ach_vals.append(None)
                    q99_vals.append(None)
                    rps_tds.append("<td>-</td>")
                    qw_tds.append("<td>-</td>")
            if len(artifacts) == 2:
                rps_tds.append(f"<td>{_delta_badge(ach_vals[0], ach_vals[1], lower_is_better=False)}</td>")
                qw_tds.append(f"<td>{_delta_badge(q99_vals[0], q99_vals[1], lower_is_better=True)}</td>")
            tr_rows.append(f'<tr><td>Achieved / Target RPS</td>{"".join(rps_tds)}</tr>')
            tr_rows.append(f'<tr><td>Queue wait p50 / p99 (ms)</td>{"".join(qw_tds)}</tr>')

    if any(isinstance(a.get("canary"), dict) and bool(a["canary"]) for a in artifacts):
        can_tds: list[str] = []
        can_bools: list[bool | None] = []
        for a in artifacts:
            c = a.get("canary")
            if isinstance(c, dict) and c:
                c_ok = bool(c.get("passed"))
                can_bools.append(c_ok)
                c_tot = int(c.get("total_probes") or 0)
                c_post = int(c.get("post_passed") or 0)
                c_lbl = (f"PASS {c_post}/{c_tot}" if c_ok else f"FAIL {c_post}/{c_tot}") if c_tot > 0 else ("PASS" if c_ok else "FAIL")
                c_cls = "badge-good" if c_ok else "badge-bad"
                can_tds.append(f'<td><span class="delta-badge {c_cls}">{_esc(c_lbl)}</span></td>')
            else:
                can_bools.append(None)
                can_tds.append("<td>-</td>")
        if len(artifacts) == 2:
            if can_bools[0] is True and can_bools[1] is False:
                can_tds.append('<td><span class="delta-badge badge-bad">REGRESSED</span></td>')
            elif can_bools[0] is False and can_bools[1] is True:
                can_tds.append('<td><span class="delta-badge badge-good">FIXED</span></td>')
            else:
                can_tds.append("<td>-</td>")
        tr_rows.append(f'<tr><td>Canary integrity</td>{"".join(can_tds)}</tr>')

    sanity_sections = [sec for a in artifacts if (sec := _render_sanity_canary_section(a))]

    # Full-Diagnostic Suite Scorecard & Multi-Stage Tables + Engine-Agnostic Client Diagnostics
    extra_sections: list[str] = []
    for a in artifacts:
        sc_list = a.get("suite_scorecard") or []
        if sc_list:
            sc_rows = "".join(
                f'<div class="audit-row audit-{"pass" if s["grade"] == "STRONG" else ("warn" if s["grade"] == "OK" else "fail")}">'
                f'<span class="audit-tag">{_esc(s["grade"])}</span>'
                f'<strong>{_esc(s["axis"])}</strong> ({_esc(s["stage"])}, C={s["concurrency"]}): {_esc(s["note"])}</div>'
                for s in sc_list
            )
            extra_sections.append(
                f'<section class="card"><h2>Full-Diagnostic Engine Scorecard — {_esc(a["meta"]["label"])}</h2>{sc_rows}</section>'
            )
        if len(a.get("stages") or []) > 1:
            st_rows = []
            for st in a["stages"]:
                stp, slat, scmp = st["throughput"], st["latency"], st["comparability"]
                st_rows.append(
                    f"<tr><td>{_esc(st['stage_name'])}</td>"
                    f"<td>{_fmt(stp['in_window_output_tok_s'], 1)}</td>"
                    f"<td>{_fmt((stp.get('user_decode_tok_s') or {}).get('p50'), 1)}</td>"
                    f"<td>{_fmt(slat['ttft_ms']['p50'], 1, 'ms')}</td>"
                    f"<td>{_fmt(slat['ttft_ms']['p99'], 1, 'ms')}</td>"
                    f"<td>{_fmt(slat['stalls'].get('pct_decode_time_stalled_gt_250ms'), 1, '%')}</td>"
                    f"<td>{_fmt(scmp.get('reported_cache_hit_pct'), 1, '%')}</td>"
                    f"<td>{_fmt(stp.get('slo_goodput_pct'), 1, '%')}</td>"
                    f"<td>{_fmt(scmp['error_rate_pct'], 1, '%')}</td></tr>"
                )
            extra_sections.append(
                f'<section class="card"><h2>Multi-Stage Breakdown — {_esc(a["meta"]["label"])}</h2>'
                f'<table><thead><tr><th>Stage</th><th>Out tok/s</th><th>User p50</th><th>TTFT p50</th>'
                f'<th>TTFT p99</th><th>Stalled %</th><th>Cache %</th><th>SLO %</th><th>Err %</th></tr></thead>'
                f'<tbody>{"".join(st_rows)}</tbody></table></section>'
            )
        c_diags = a["primary"].get("client_diagnostics") or []
        if c_diags:
            cd_rows = "".join(
                f'<div class="audit-row audit-{_esc(d["severity"].lower())}">'
                f'<span class="audit-tag">{_esc(d["severity"].upper())}</span>'
                f'<strong>{_esc(d["area"])}</strong>: {_esc(d["message"])}</div>'
                for d in c_diags
            )
            extra_sections.append(
                f'<section class="card"><h2>Workload Diagnostics — {_esc(a["meta"]["label"])}</h2>{cd_rows}</section>'
            )

    # Flare & Non-Flare server telemetry panels
    flare_sections: list[str] = []
    for idx, a in enumerate(artifacts):
        tel = a["primary"].get("telemetry") or {}
        if tel.get("engine_detected") == "flare" and tel.get("summary"):
            fs = tel["summary"]
            findings = "".join(
                f'<div class="audit-row audit-{_esc(f["severity"])}">'
                f'<span class="audit-tag">{_esc(f["severity"].upper())}</span>'
                f'<strong>{_esc(f["area"])}</strong>: {_esc(f["message"])}</div>'
                for f in tel.get("diagnostics", [])
            )
            chart = _svg_flare_telemetry_chart(a, _PALETTE[idx % len(_PALETTE)])
            flare_sections.append(
                f'<section class="card">'
                f'<h2>Flare Helios Internal Diagnostics — {_esc(a["meta"]["label"])}</h2>'
                f'<div class="kpi-grid kpi-grid-sm">'
                f'<div class="kpi"><div class="kpi-label">Active / Pending Slots</div><div class="kpi-val">{fs["avg_active_slots"]:.1f} / {fs["avg_pending_queue"]:.1f}</div></div>'
                f'<div class="kpi"><div class="kpi-label">GPU Replay Busy</div><div class="kpi-val">{fs["gpu_busy_pct"]:.1f}%</div></div>'
                f'<div class="kpi"><div class="kpi-label">RAM PLE Wait (% GPU)</div><div class="kpi-val">{fs["ple_readiness_wait_pct_of_gpu"]:.2f}%</div></div>'
                f'<div class="kpi"><div class="kpi-label">Peak KV Occupancy</div><div class="kpi-val">{_fmt(fs["peak_kv_occupancy_pct"], 1, "%")}</div></div>'
                f'<div class="kpi"><div class="kpi-label">Draft Acceptance</div><div class="kpi-val">{_fmt(fs["draft_acceptance_rate"] * 100 if fs["draft_acceptance_rate"] is not None else None, 1, "%")}</div></div>'
                f'<div class="kpi"><div class="kpi-label">Prefix Reuse</div><div class="kpi-val">{fs["prefix_reuse_pct"]:.1f}%</div></div>'
                f'</div>'
                f'{chart}'
                f'<div style="margin-top:12px">{findings}</div>'
                f'</section>'
            )
        elif (
            tel.get("engine_detected") in _NON_FLARE_TITLES
            and isinstance(tel.get("summary"), dict)
            and any(v is not None for v in tel["summary"].values())
        ):
            gs = tel["summary"]
            tiles: list[str] = []
            if gs.get("avg_running") is not None or gs.get("max_running") is not None:
                tiles.append(
                    f'<div class="kpi"><div class="kpi-label">Active / Running (avg / max)</div>'
                    f'<div class="kpi-val">{_fmt(gs.get("avg_running"), 1)} / {_fmt_count(gs.get("max_running"))}</div></div>'
                )
            if gs.get("avg_waiting") is not None or gs.get("max_waiting") is not None:
                tiles.append(
                    f'<div class="kpi"><div class="kpi-label">Queue / Waiting (avg / max)</div>'
                    f'<div class="kpi-val">{_fmt(gs.get("avg_waiting"), 1)} / {_fmt_count(gs.get("max_waiting"))}</div></div>'
                )
            if gs.get("avg_kv_usage_pct") is not None or gs.get("peak_kv_usage_pct") is not None:
                tiles.append(
                    f'<div class="kpi"><div class="kpi-label">KV Cache % (avg / peak)</div>'
                    f'<div class="kpi-val">{_fmt(gs.get("avg_kv_usage_pct"), 1, "%")} / {_fmt(gs.get("peak_kv_usage_pct"), 1, "%")}</div></div>'
                )
            if gs.get("prefix_cache_hit_pct") is not None:
                tiles.append(
                    f'<div class="kpi"><div class="kpi-label">Prefix Cache Hit %</div>'
                    f'<div class="kpi-val">{_fmt(gs.get("prefix_cache_hit_pct"), 1, "%")}</div></div>'
                )
            if tiles:
                eng_title = _NON_FLARE_TITLES[tel["engine_detected"]]
                flare_sections.append(
                    f'<section class="card">'
                    f'<h2>{_esc(eng_title)} — {_esc(a["meta"]["label"])}</h2>'
                    f'<div class="kpi-grid kpi-grid-sm">{"".join(tiles)}</div>'
                    f'</section>'
                )

    # Rolling checkpoint progression tables (when present)
    checkpoint_sections: list[str] = []
    for a in artifacts:
        cps = a["primary"].get("checkpoints") or []
        if not cps:
            continue
        cp_rows = []
        for cp in cps:
            kv = (cp.get("flare") or {}).get("avg_kv_pct")
            cp_rows.append(
                f"<tr><td>{_esc(cp['label'])}</td>"
                f"<td>{_fmt(cp['interval_output_tok_s'], 1)}</td>"
                f"<td>{_fmt(cp['cumulative_output_tok_s'], 1)}</td>"
                f"<td>{_fmt(cp['interval_prefill_tok_s'], 0)}</td>"
                f"<td>{_fmt(cp['interval_ttft_p50_ms'], 1, 'ms')}</td>"
                f"<td>{_fmt(cp['interval_ttft_p99_ms'], 1, 'ms')}</td>"
                f"<td>{_fmt(cp['interval_itl_p50_ms'], 1, 'ms')}</td>"
                f"<td>{_fmt(cp['interval_stalls_gt_250ms'], 0)}</td>"
                f"<td>{_fmt(kv, 1, '%')}</td></tr>"
            )
        stab = a["primary"].get("stability")
        stab_banner = ""
        if isinstance(stab, dict) and stab.get("grade"):
            g = str(stab["grade"])
            g_cls = "pass" if g == "STEADY" else ("warn" if g == "DRIFT" else "fail")
            fl = float(stab.get("first_to_last_pct") or 0.0)
            fl_s = f"+{fl:.1f}%" if fl >= 0 else f"{fl:.1f}%"
            stab_banner = (
                f'<div class="audit-row audit-{g_cls}" style="margin-bottom:10px">'
                f'<span class="audit-tag">{_esc(g)}</span>'
                f'<strong>Soak Stability ({int(stab.get("checkpoint_count", 0))} intervals):</strong> '
                f'{_fmt(stab.get("min_tok_s"), 1)}–{_fmt(stab.get("max_tok_s"), 1)} tok/s · '
                f'1st→last {fl_s} · CV {_fmt(stab.get("cv_pct"), 1, "%")}</div>'
            )
        checkpoint_sections.append(
            f'<section class="card">'
            f'<h2>Rolling Checkpoints — {_esc(a["meta"]["label"])}</h2>'
            f'{stab_banner}'
            f'<table><thead><tr><th>Interval</th><th>Int tok/s</th><th>Cum tok/s</th>'
            f'<th>Prefill/s</th><th>TTFT p50</th><th>TTFT p99</th><th>ITL p50</th>'
            f'<th>Stalls &gt;250ms</th><th>Avg KV%</th></tr></thead>'
            f'<tbody>{"".join(cp_rows)}</tbody></table></section>'
        )

    cfg0 = artifacts[0]["config"]
    p0 = artifacts[0]["primary"]
    partial_note = (
        f" · PARTIAL ({p0['measure_seconds']}s/{p0.get('planned_measure_seconds') or cfg0.get('duration_seconds')}s)"
        if (artifacts[0].get("stopped_early") or p0.get("stopped_early"))
        else ""
    )
    transport_note = " · Transport: async" if cfg0.get("transport") == "async" else ""
    prompts_base0 = _path_basename(cfg0.get("prompts_file"))
    trace_note = f" · Trace: {prompts_base0}" if prompts_base0 else ""
    corpus_base0 = _path_basename(cfg0.get("corpus_dir"))
    corpus_note = f" · Corpus: {corpus_base0}" if corpus_base0 else ""
    ep_host0 = format_endpoint_host((artifacts[0].get("meta") or {}).get("base_url"))
    ep_note = f"Endpoint: {ep_host0} · " if ep_host0 else ""
    meta_subtitle = (
        f"{ep_note}"
        f"Scenario: {cfg0['scenario_name']} ({cfg0['mode']}) · "
        f"Seed: {cfg0['seed']} · Fingerprint: {cfg0['workload_fingerprint']} · "
        f"Window: {p0['measure_seconds']}s{partial_note}{transport_note}{trace_note}{corpus_note} · "
        f"SLO: {slo_display}"
    )

    # Diagnostics & internals wrappers with anchor IDs
    internals_block = (
        f'<div id="internals">{"".join(flare_sections)}</div>'
        if flare_sections
        else ""
    )
    diag_inner = "".join(extra_sections) + "".join(sanity_sections) + "".join(checkpoint_sections)
    if diag_inner:
        diagnostics_block = f'<div id="diagnostics">{diag_inner}</div>'
        has_diagnostics = True
    elif audit_html:
        audit_html = audit_html.replace('<section class="card">', '<section id="diagnostics" class="card">', 1)
        diagnostics_block = ""
        has_diagnostics = True
    else:
        diagnostics_block = ""
        has_diagnostics = False

    # Dynamic section jump pills (only for sections present in this report)
    jump_items: list[tuple[str, str]] = [("#overview", "Overview")]
    if pareto_section:
        jump_items.append(("#pareto", "Pareto"))
    jump_items.append(("#timeline", "Timeline"))
    if prefill_stalls_section:
        jump_items.append(("#prefill-stalls", "Prefill & Stalls"))
    jump_items.append(("#latency", "Latency"))
    if internals_block:
        jump_items.append(("#internals", "Internals"))
    if has_diagnostics:
        jump_items.append(("#diagnostics", "Diagnostics"))
    jump_pills_html = "".join(
        f'<a class="jump-pill" href="{href}">{_esc(lbl)}</a>'
        for href, lbl in jump_items
    )

    # Embedded Markdown payload for Copy Markdown button (escaped against </script> & raw HTML tags)
    md_summary = _build_markdown_summary(artifacts, title, meta_subtitle, table_metrics)
    md_json = (
        json.dumps(md_summary)
        .replace("</", "<\\/")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{_esc(title)}</title>
<style>
  :root {{
    --bg: #0b1120; --card: #111827; --border: #1f2937;
    --text: #e2e8f0; --muted: #94a3b8;
  }}
  html {{ scroll-behavior: smooth; }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; color: var(--text);
    background-color: var(--bg);
    background-image:
      radial-gradient(ellipse 900px 420px at 15% -10%, rgba(56, 189, 248, 0.11), transparent 70%),
      radial-gradient(ellipse 760px 380px at 88% 0%, rgba(167, 139, 250, 0.09), transparent 70%);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.45;
  }}
  .wrap {{ max-width: 1220px; margin: 0 auto; }}
  header {{ margin-bottom: 18px; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; font-weight: 700; letter-spacing: -0.01em; }}
  h2 {{ margin: 0 0 12px; font-size: 15px; font-weight: 600; color: #f8fafc; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 10px; }}
  .action-bar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding: 8px 12px; margin-bottom: 12px;
    background: rgba(17, 24, 39, 0.85); border: 1px solid #243247; border-radius: 10px;
  }}
  .jump-pills {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .jump-pill {{
    display: inline-flex; align-items: center; padding: 4px 10px; border-radius: 999px;
    font-size: 12px; font-weight: 500; color: #cbd5e1; text-decoration: none;
    background: #162033; border: 1px solid #26354d;
    transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
  }}
  .jump-pill:hover {{ background: #1e2d47; border-color: #38bdf8; color: #f8fafc; }}
  .action-btns {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .action-btn {{
    appearance: none; cursor: pointer; font: inherit; font-size: 12px; font-weight: 600;
    color: #e2e8f0; background: #172338; border: 1px solid #2d405e; border-radius: 7px;
    padding: 5px 11px; transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
  }}
  .action-btn:hover {{ background: #20314f; border-color: #38bdf8; color: #ffffff; }}
  .action-btn-ok {{ background: rgba(34, 197, 94, 0.22); border-color: #22c55e; color: #86efac; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 10px; }}
  .legend-pill {{
    display: inline-flex; align-items: center; gap: 7px; padding: 5px 10px;
    background: #162033; border: 1px solid #26354d; border-radius: 999px; font-size: 12px;
  }}
  .meta-notes {{ margin-top: 8px; font-size: 12px; color: var(--muted); display: flex; flex-direction: column; gap: 4px; }}
  .meta-note strong {{ color: #cbd5e1; }}
  .swatch, .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; }}
  .swatch-ring {{ background: transparent; border: 2px solid #facc15; }}
  .pareto-legend {{ margin-bottom: 10px; }}
  .dot {{ width: 8px; height: 8px; margin-right: 6px; }}
  .muted {{ color: var(--muted); }}
  .card {{
    background: rgba(17, 24, 39, 0.94); border: 1px solid #223045; border-radius: 10px;
    padding: 16px 18px; margin-bottom: 16px;
    box-shadow: 0 4px 18px rgba(2, 6, 23, 0.28);
    transition: border-color 0.18s ease;
  }}
  .card:hover {{ border-color: #2e415e; }}
  .knee-card {{
    border-color: rgba(250, 204, 21, 0.45);
    background: linear-gradient(135deg, rgba(250, 204, 21, 0.06), rgba(56, 189, 248, 0.05) 60%, var(--card));
  }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 16px;
  }}
  .kpi-grid-sm {{ grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); }}
  .kpi {{
    background: #141e31; border: 1px solid #223047; border-radius: 8px; padding: 12px 14px;
    font-variant-numeric: tabular-nums; transition: border-color 0.15s ease, transform 0.15s ease;
  }}
  .kpi:hover {{ border-color: #334a6d; transform: translateY(-1px); }}
  .kpi-label {{ font-size: 12px; color: var(--muted); margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; }}
  .kpi-val {{ font-size: 22px; font-weight: 700; color: #f8fafc; font-variant-numeric: tabular-nums; }}
  .kpi-pair {{ display: flex; flex-direction: column; gap: 3px; font-size: 16px; font-variant-numeric: tabular-nums; }}
  .delta-badge {{ font-size: 11px; font-weight: 700; padding: 2px 6px; border-radius: 5px; font-variant-numeric: tabular-nums; }}
  .badge-good {{ background: rgba(34, 197, 94, 0.18); color: #86efac; }}
  .badge-bad {{ background: rgba(239, 68, 68, 0.2); color: #fca5a5; }}
  .badge-neutral {{ background: rgba(148, 163, 184, 0.18); color: #cbd5e1; }}
  .rep-badge {{
    display: inline-block; font-size: 10px; font-weight: 700; padding: 1px 6px;
    border-radius: 4px; background: rgba(56, 189, 248, 0.16); color: #7dd3fc; margin-left: 6px;
  }}
  .agg-row td {{ background: rgba(56, 189, 248, 0.06); border-bottom: 1px solid #2b3b54; }}
  .rep-row td:first-child {{ color: #f8fafc; font-weight: 600; }}
  .chart-svg {{ width: 100%; height: auto; display: block; }}
  .hover-band {{ cursor: crosshair; transition: fill-opacity 0.08s ease; }}
  .chart-pt {{ cursor: pointer; }}
  .chart-pair {{ display: grid; grid-template-columns: 1fr; gap: 16px; }}
  .chart-pair > .card {{ margin-bottom: 0; }}
  @media (min-width: 1080px) {{
    .chart-pair {{ grid-template-columns: repeat(2, minmax(0, 1fr)); margin-bottom: 16px; }}
  }}
  @media (max-width: 1079px) {{
    .chart-pair {{ margin-bottom: 16px; }}
  }}
  .tb-tip {{
    position: fixed; z-index: 9999; pointer-events: none; max-width: 360px;
    padding: 8px 11px; border-radius: 8px; font-size: 12px; line-height: 1.45;
    background: rgba(11, 17, 32, 0.96); color: #e2e8f0;
    border: 1px solid #334155; box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55);
    font-variant-numeric: tabular-nums;
  }}
  .tb-tip-hd {{ font-weight: 700; color: #f8fafc; margin-bottom: 3px; border-bottom: 1px solid #1e293b; padding-bottom: 2px; }}
  .audit-row {{
    padding: 8px 10px; border-radius: 6px; margin-bottom: 6px; font-size: 13px; border-left: 3px solid transparent;
  }}
  .audit-pass, .audit-info {{ background: rgba(34,197,94,0.10); border-color: #22c55e; }}
  .audit-warn, .audit-medium {{ background: rgba(245,158,11,0.12); border-color: #f59e0b; }}
  .audit-fail, .audit-high {{ background: rgba(239,68,68,0.14); border-color: #ef4444; }}
  .audit-tag {{
    display: inline-block; font-size: 10px; font-weight: 700; padding: 1px 6px;
    border-radius: 4px; background: rgba(255,255,255,0.08); margin-right: 8px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }}
  th, td {{ padding: 8px 10px; text-align: right; border-bottom: 1px solid #1e293b; }}
  th:first-child, td:first-child {{ text-align: left; color: #cbd5e1; }}
  th {{ color: #94a3b8; font-weight: 600; font-size: 12px; }}
  tbody tr:hover td {{ background: rgba(56, 189, 248, 0.04); }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; color: #cbd5e1; }}
  footer {{ text-align: center; color: #64748b; font-size: 11px; margin-top: 20px; }}
  @media print {{
    body {{
      background: #0b1120 !important; color: #e2e8f0 !important; padding: 10px;
      -webkit-print-color-adjust: exact; print-color-adjust: exact;
    }}
    .action-bar, .tb-tip {{ display: none !important; }}
    .card {{ break-inside: avoid; page-break-inside: avoid; box-shadow: none; }}
    .chart-pair {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{_esc(title)}</h1>
    <div class="sub">{_esc(meta_subtitle)}</div>
    <div class="action-bar">
      <nav class="jump-pills" aria-label="Report sections">{jump_pills_html}</nav>
      <div class="action-btns">
        <button type="button" class="action-btn" id="tb-copy-md" data-label="Copy Markdown">Copy Markdown</button>
        <button type="button" class="action-btn" onclick="window.print()">Print / PDF</button>
      </div>
    </div>
    <div class="legend">{legend_html}</div>
    {notes_html}
  </header>

  {audit_html}

  {knee_html}

  <div id="overview" class="kpi-grid">{kpis_html}</div>

  {"".join(repeat_sections)}

  {pareto_section}

  <section id="timeline" class="card">
    <h2>Steady-State Throughput &amp; Active Concurrency Timeline</h2>
    {_svg_timeline_chart(artifacts)}
  </section>

  {prefill_stalls_section}

  <div id="latency">
    {pct_range_section}
    <div class="chart-pair">
      <section class="card">
        <h2>Per-Traffic-Class TTFT Breakdown</h2>
        {_svg_class_ttft_chart(artifacts)}
      </section>

      <section class="card">
        <h2>Inter-Token Latency &amp; Decode Stalls</h2>
        {_svg_itl_histogram(artifacts)}
      </section>
    </div>
  </div>

  {internals_block}

  {diagnostics_block}

  <section class="card">
    <h2>Detailed Summary Metrics</h2>
    <table>
      <thead><tr><th>Metric</th>{th_cols}</tr></thead>
      <tbody>{"".join(tr_rows)}</tbody>
    </table>
  </section>

  <footer>Generated by tokbench (zero-CDN standalone HTML report)</footer>
</div>
<div id="tb-tip" class="tb-tip" hidden></div>
<script type="application/json" id="tb-md-data">{md_json}</script>
<script>{_INLINE_JS}</script>
</body>
</html>
"""


def write_html_report(artifacts: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_html_report(artifacts), encoding="utf-8")
