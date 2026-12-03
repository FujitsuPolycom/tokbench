"""Self-contained, zero-CDN HTML visual report generator for single & side-by-side runs."""

from __future__ import annotations

from datetime import datetime, timezone
import html
import json
from pathlib import Path
from typing import Any

from .compare import audit_comparability
from .flare_diag import (
    build_flare_suite_synthesis,
    explain_flare_comparison,
    format_maintainer_triage_markdown,
)
from .scenarios import format_context_label
from .telemetry import flare_kv_stats
from .tui import format_endpoint_host

_PALETTE = ("#38bdf8", "#f97316", "#a78bfa", "#34d399", "#fb7185", "#facc15")

_DEFAULT_SLO_TTFT_MS: dict[str, float] = {
    "interactive": 2000.0,
    "chat_multiturn": 2000.0,
    "agentic_multiturn": 3000.0,
    "long_decode": 3000.0,
    "heavy_prefill": 10000.0,
}
_SLO_CLASS_LABELS: dict[str, str] = {
    "interactive": "Chat",
    "chat_multiturn": "Bot",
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


def _run_state_info(meta: dict[str, Any] | None) -> tuple[str, str] | None:
    """Return ('COLD'|'WARM', detail) when meta['run_state'] is known, else None."""
    if not isinstance(meta, dict):
        return None
    rs = meta.get("run_state")
    if not isinstance(rs, dict):
        return None
    st = str(rs.get("state") or "").strip().lower()
    if st not in ("cold", "warm"):
        return None
    return st.upper(), str(rs.get("detail") or "").strip()


def _run_state_pill_html(meta: dict[str, Any] | None, *, include_detail: bool = False) -> str:
    info = _run_state_info(meta)
    if info is None:
        return ""
    tag, detail = info
    cls = "state-cold" if tag == "COLD" else "state-warm"
    title_attr = f' title="{_esc(detail)}"' if detail else ""
    pill = f'<span class="state-badge {cls}"{title_attr}>{_esc(tag)}</span>'
    if include_detail and detail:
        return f'{pill} <span class="muted">({_esc(detail)})</span>'
    return pill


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


def _render_abort_resilience_section(artifact: dict[str, Any]) -> str:
    """Render compact Disconnect / Abort Resilience & Leak Check card when aborts occurred."""
    primary = artifact.get("primary") or {}
    ar = primary.get("abort_resilience")
    if not isinstance(ar, dict):
        return ""
    aborted_count = int(ar.get("aborted_count") or 0)
    if aborted_count <= 0:
        return ""

    cancel_rate = ar.get("cancel_rate")
    prefill_aborts = int(ar.get("prefill_aborts") or 0)
    decode_aborts = int(ar.get("decode_aborts") or 0)
    surviving_ok = ar.get("surviving_completed_ok")
    surviving_err = int(ar.get("surviving_errors") or 0)
    surviving_err_pct = ar.get("surviving_error_rate_pct")
    post_slots = ar.get("post_drain_active_slots")
    post_kv_pct = ar.get("post_drain_kv_alloc_pct")
    leak_suspected = bool(ar.get("leak_suspected"))

    rate_badge = ""
    if cancel_rate is not None:
        rate_pct = float(cancel_rate) * 100.0
        rate_badge = f' <span class="delta-badge badge-neutral">{_fmt(rate_pct, 0, "%")} rate</span>'

    abort_sub = f"prefill {prefill_aborts:,} · decode {decode_aborts:,}"
    err_cls = "badge-good" if surviving_err == 0 else "badge-bad"
    err_badge = f'<span class="delta-badge {err_cls}">{surviving_err:,} err</span>'
    ok_sub = (
        f'<div class="muted" style="font-size:11px;margin-top:4px">{int(surviving_ok):,} surviving ok</div>'
        if surviving_ok is not None
        else ""
    )

    is_leak = leak_suspected or (post_slots is not None and int(post_slots) > 0)
    if post_slots is not None:
        slots_val = _fmt(int(post_slots), 0)
        slots_badge = (
            '<span class="delta-badge badge-bad">LEAK SUSPECTED</span>'
            if is_leak
            else '<span class="delta-badge badge-good">NO LEAK</span>'
        )
        slots_sub = ""
    elif is_leak:
        slots_val = "n/a"
        slots_badge = '<span class="delta-badge badge-bad">LEAK SUSPECTED</span>'
        slots_sub = '<div class="muted" style="font-size:11px;margin-top:4px">engine telemetry unavailable</div>'
    else:
        slots_val = "n/a"
        slots_badge = '<span class="delta-badge badge-neutral">N/A</span>'
        slots_sub = '<div class="muted" style="font-size:11px;margin-top:4px">engine telemetry unavailable</div>'

    tiles = [
        (
            f'<div class="kpi"><div class="kpi-label">Intentional Aborts{rate_badge}</div>'
            f'<div class="kpi-val">{_fmt(aborted_count, 0)}</div>'
            f'<div class="muted" style="font-size:11px;margin-top:4px">{_esc(abort_sub)}</div></div>'
        ),
        (
            f'<div class="kpi"><div class="kpi-label">Surviving Error Rate {err_badge}</div>'
            f'<div class="kpi-val">{_fmt(surviving_err_pct, 1, "%")}</div>{ok_sub}</div>'
        ),
        (
            f'<div class="kpi"><div class="kpi-label">Post-Drain Active Slots {slots_badge}</div>'
            f'<div class="kpi-val">{_esc(slots_val)}</div>{slots_sub}</div>'
        ),
    ]

    if post_kv_pct is not None:
        tiles.append(
            f'<div class="kpi"><div class="kpi-label">Post-Drain KV Pool %</div>'
            f'<div class="kpi-val">{_fmt(float(post_kv_pct), 1, "%")}</div></div>'
        )

    warn_html = ""
    if is_leak:
        warn_html = (
            '<div class="audit-row audit-fail" style="margin-top:10px;margin-bottom:0">'
            '<span class="audit-tag">LEAK SUSPECTED</span>'
            '<strong>Post-drain telemetry indicates retained active slots or KV allocations after client disconnects.</strong></div>'
        )

    lbl = str((artifact.get("meta") or {}).get("label") or "Run")
    return (
        f'<section class="card">'
        f'<h2>Disconnect / Abort Resilience &amp; Leak Check — {_esc(lbl)}</h2>'
        f'<div class="kpi-grid kpi-grid-sm" style="margin-bottom:0">{"".join(tiles)}</div>'
        f"{warn_html}</section>"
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


_MATRIX_CTX_PALETTE = (
    "#38bdf8",
    "#34d399",
    "#f97316",
    "#a78bfa",
    "#fb7185",
    "#facc15",
    "#2dd4bf",
    "#e879f9",
)


def _matrix_context_pairs(mat: dict[str, Any]) -> list[tuple[int, str]]:
    """Return ordered (context_tokens, context_label) pairs for a matrix payload."""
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


def _matrix_prefill_lookups(
    mat: dict[str, Any],
) -> tuple[dict[int, dict[str, Any]], dict[str, dict[str, Any]]]:
    by_tok: dict[int, dict[str, Any]] = {}
    by_lbl: dict[str, dict[str, Any]] = {}
    for row in mat.get("prefill_rows") or []:
        if not isinstance(row, dict):
            continue
        if row.get("context_tokens") is not None:
            try:
                by_tok[int(row["context_tokens"])] = row
            except (TypeError, ValueError):
                pass
        lbl = str(row.get("context_label") or "").strip()
        if lbl:
            by_lbl[lbl] = row
    return by_tok, by_lbl


def _svg_matrix_prefill_chart(
    matrix_arts: list[tuple[int, dict[str, Any], dict[str, Any]]],
) -> str:
    """Grouped bar chart of pure cold prefill tok/s & TTFT ms across context lengths."""
    has_ok = False
    ctx_pairs: list[tuple[int, str]] = []
    seen_ctxs: set[int] = set()
    lookups: list[tuple[dict[int, dict[str, Any]], dict[str, dict[str, Any]]]] = []

    for _orig_idx, _art, mat in matrix_arts:
        p_tok, p_lbl = _matrix_prefill_lookups(mat)
        lookups.append((p_tok, p_lbl))
        for row in mat.get("prefill_rows") or []:
            if not isinstance(row, dict):
                continue
            try:
                tok = int(row.get("context_tokens", 0))
            except (TypeError, ValueError):
                tok = 0
            lbl = str(row.get("context_label") or format_context_label(tok)).strip()
            if tok not in seen_ctxs:
                seen_ctxs.add(tok)
                ctx_pairs.append((tok, lbl))
            if str(row.get("status") or "").lower() == "ok" and _opt_float(row.get("prefill_tok_s")) is not None:
                has_ok = True

    if not has_ok or not ctx_pairs:
        return ""

    max_pf = 10.0
    max_ttft = 10.0
    for p_tok, p_lbl in lookups:
        for tok, lbl in ctx_pairs:
            row = p_tok.get(tok) or p_lbl.get(lbl)
            if not isinstance(row, dict) or str(row.get("status") or "").lower() != "ok":
                continue
            pf = _opt_float(row.get("prefill_tok_s"))
            ttft = _opt_float(row.get("ttft_ms"))
            if pf is not None:
                max_pf = max(max_pf, pf)
            if ttft is not None:
                max_ttft = max(max_ttft, ttft)
    max_pf *= 1.18
    max_ttft *= 1.22

    w, h = 920, 275
    pad_l, pad_r, pad_t, pad_b = 70, 68, 30, 44
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    def sy_pf(v: float) -> float:
        return pad_t + ph - (max(0.0, v) / max(1e-6, max_pf)) * ph

    def sy_ttft(v: float) -> float:
        return pad_t + ph - (max(0.0, v) / max(1e-6, max_ttft)) * ph

    parts = [
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Cold Prefill Throughput and TTFT">'
    ]
    for i in range(5):
        frac = i / 4.0
        yy = pad_t + ph * (1.0 - frac)
        pf_v = max_pf * frac
        tt_v = max_ttft * frac
        parts.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" stroke="#263144" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{pf_v:,.0f}</text>'
        )
        parts.append(
            f'<text x="{w - pad_r + 8}" y="{yy + 4:.1f}" text-anchor="start" fill="#facc15" font-size="10">{tt_v:,.0f}ms</text>'
        )

    n_arts = len(matrix_arts)
    group_w = pw / max(1, len(ctx_pairs))
    bar_slot = min(56.0, (group_w * 0.76) / max(1, n_arts))
    single_ttft_pts: list[tuple[float, float]] = []

    for ci, (tok, ctx_lbl) in enumerate(ctx_pairs):
        gx = pad_l + ci * group_w
        cx = gx + group_w / 2.0
        parts.append(
            f'<text x="{cx:.1f}" y="{h - 14}" text-anchor="middle" fill="#e2e8f0" font-size="12" font-weight="600">'
            f'{_esc(ctx_lbl)}</text>'
        )
        start_x = cx - (bar_slot * n_arts) / 2.0
        for ai, ((orig_idx, art, _mat), (p_tok, p_lbl)) in enumerate(zip(matrix_arts, lookups)):
            color = _PALETTE[orig_idx % len(_PALETTE)]
            art_lbl = str((art.get("meta") or {}).get("label") or f"Run {orig_idx + 1}")
            row = p_tok.get(tok) or p_lbl.get(ctx_lbl)
            bx = start_x + ai * bar_slot + 3.0
            bw = max(8.0, bar_slot - 6.0)
            bar_cx = bx + bw / 2.0
            if not isinstance(row, dict):
                continue
            st = str(row.get("status") or "ok").lower()
            hdr = f"Context: {ctx_lbl}" if n_arts == 1 else f"Context: {ctx_lbl} — {art_lbl}"
            if st == "ok":
                pf_val = _opt_float(row.get("prefill_tok_s"))
                srv_pf = _opt_float(row.get("server_prefill_tok_s"))
                ttft_ms = _opt_float(row.get("ttft_ms"))
                tip = _tip_attr([
                    hdr,
                    f"Prompt Tok: {_fmt_count(row.get('actual_prompt_tokens'))}",
                    f"TTFT: {_fmt(ttft_ms, 1, ' ms')}",
                    f"Client Prefill: {_fmt(pf_val, 1, ' tok/s')}",
                    f"Server Prefill: {_fmt(srv_pf, 1, ' tok/s')}",
                ])
                if pf_val is not None:
                    yy = sy_pf(pf_val)
                    bh = max(2.0, (pad_t + ph) - yy)
                    parts.append(
                        f'<rect x="{bx:.1f}" y="{yy:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" '
                        f'fill="{color}" fill-opacity="0.80" stroke="{color}" stroke-width="1" data-tip="{tip}"/>'
                    )
                    pf_short = f"{pf_val / 1000.0:.1f}k" if pf_val >= 1000.0 else f"{pf_val:.0f}"
                    parts.append(
                        f'<text x="{bar_cx:.1f}" y="{max(pad_t + 11, yy - 5):.1f}" text-anchor="middle" '
                        f'fill="#e2e8f0" font-size="9.5" font-weight="600">{_esc(pf_short)}</text>'
                    )
                if ttft_ms is not None:
                    ty = sy_ttft(ttft_ms)
                    if n_arts == 1:
                        single_ttft_pts.append((bar_cx, ty))
                    d_pts = (
                        f"{bar_cx:.1f},{ty - 5.0:.1f} {bar_cx + 5.0:.1f},{ty:.1f} "
                        f"{bar_cx:.1f},{ty + 5.0:.1f} {bar_cx - 5.0:.1f},{ty:.1f}"
                    )
                    parts.append(
                        f'<polygon class="chart-pt" points="{d_pts}" fill="#facc15" stroke="#0b1120" '
                        f'stroke-width="1.3" data-tip="{tip}"/>'
                    )
                    if n_arts <= 2:
                        tt_short = f"{ttft_ms / 1000.0:.2f}s" if ttft_ms >= 1000.0 else f"{ttft_ms:.0f}ms"
                        ty_lbl = ty - 9.0 if ty > pad_t + 22 else ty + 14.0
                        parts.append(
                            f'<text x="{bar_cx:.1f}" y="{ty_lbl:.1f}" text-anchor="middle" '
                            f'fill="#fde047" font-size="9">{_esc(tt_short)}</text>'
                        )
                parts.append(
                    f'<rect class="hover-band" x="{bx:.1f}" y="{pad_t}" width="{bw:.1f}" height="{ph}" rx="3" '
                    f'fill="{color}" fill-opacity="0" data-tip="{tip}"/>'
                )
            elif st == "skipped":
                reason = str(row.get("skip_reason") or "").strip()
                skip_txt = f"SKIP ({reason})" if reason else "SKIP"
                tip = _tip_attr([hdr, f"Status: {skip_txt}"])
                parts.append(
                    f'<text x="{bar_cx:.1f}" y="{pad_t + ph - 6:.1f}" text-anchor="middle" '
                    f'fill="#fbbf24" font-size="9.5" font-weight="600" data-tip="{tip}">SKIP</text>'
                )
            else:
                err_msg = str(row.get("error") or "").strip()
                tip_parts = [hdr, "Status: ERROR"]
                if err_msg:
                    tip_parts.append(f"Error: {err_msg}")
                tip = _tip_attr(tip_parts)
                parts.append(
                    f'<text x="{bar_cx:.1f}" y="{pad_t + ph - 6:.1f}" text-anchor="middle" '
                    f'fill="#fca5a5" font-size="9.5" font-weight="600" data-tip="{tip}">ERR</text>'
                )

    if len(single_ttft_pts) >= 2:
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in single_ttft_pts)
        parts.append(
            f'<polyline fill="none" stroke="#facc15" stroke-width="1.8" stroke-dasharray="4 3" '
            f'stroke-opacity="0.75" points="{poly}" pointer-events="none"/>'
        )

    parts.append(
        f'<text x="{pad_l}" y="16" fill="#cbd5e1" font-size="11" font-weight="600">'
        f'Pure Cold Prefill Speed (bars, tok/s, left) &amp; TTFT (amber diamonds, ms, right)</text>'
    )
    parts.append("</svg>")
    svg_html = "\n".join(parts)

    legend_html = ""
    if n_arts >= 2:
        pills = [
            f'<span class="legend-pill"><span class="swatch" style="background:{_PALETTE[orig_idx % len(_PALETTE)]}"></span>'
            f'{_esc((art.get("meta") or {}).get("label") or f"Run {orig_idx + 1}")}</span>'
            for orig_idx, art, _mat in matrix_arts
        ]
        pills.append(
            '<span class="legend-pill"><span class="swatch" style="background:#facc15"></span>TTFT (ms)</span>'
        )
        legend_html = f'<div class="legend pareto-legend">{"".join(pills)}</div>'

    return (
        f'<div class="matrix-subhead">Pure Cold Prefill Speed &amp; TTFT</div>'
        f"{legend_html}{svg_html}"
    )


def _render_matrix_heatmap_table(
    mat: dict[str, Any],
    *,
    heading: str,
    color: str | None = None,
) -> str:
    """Render an interactive color-coded Context x Concurrency decode throughput heatmap."""
    concs = [int(c) for c in (mat.get("concurrencies") or []) if isinstance(c, (int, float)) and int(c) > 0]
    ctx_pairs = _matrix_context_pairs(mat)
    if not concs or not ctx_pairs:
        return ""

    by_tok, by_lbl = _matrix_decode_lookups(mat)
    ok_vals = [
        v
        for cell in (mat.get("decode_cells") or [])
        if isinstance(cell, dict)
        and str(cell.get("status") or "ok").lower() == "ok"
        and (v := _opt_float(cell.get("output_tok_s"))) is not None
        and v > 0.0
    ]
    max_tok_s = max(ok_vals) if ok_vals else 1.0

    th_cells = "".join(f"<th>C={c}</th>" for c in concs)
    rows_html: list[str] = []
    for ctx_tok, ctx_lbl in ctx_pairs:
        tds = [f"<td><strong>{_esc(ctx_lbl)}</strong></td>"]
        for conc in concs:
            cell = by_tok.get((ctx_tok, conc)) or by_lbl.get((ctx_lbl, conc))
            if not isinstance(cell, dict):
                tds.append('<td class="muted">-</td>')
                continue
            st = str(cell.get("status") or "ok").lower()
            if st == "skipped":
                reason = str(cell.get("skip_reason") or "").strip()
                skip_txt = f"SKIP ({reason})" if reason else "SKIP"
                tip = _tip_attr([f"{ctx_lbl} @ C={conc}", f"Status: {skip_txt}"])
                tds.append(
                    f'<td class="matrix-cell" style="background:rgba(245,158,11,0.09)" data-tip="{tip}">'
                    f'<span class="matrix-skip">{_esc(skip_txt)}</span></td>'
                )
            elif st == "error":
                err_cnt = int(cell.get("errors") or 0)
                tip_parts = [f"{ctx_lbl} @ C={conc}", "Status: ERROR"]
                if err_cnt > 0:
                    tip_parts.append(f"Errors: {err_cnt:,}")
                tip = _tip_attr(tip_parts)
                tds.append(
                    f'<td class="matrix-cell" style="background:rgba(239,68,68,0.12)" data-tip="{tip}">'
                    f'<span class="delta-badge badge-bad">ERR</span></td>'
                )
            else:
                out_val = _opt_float(cell.get("output_tok_s"))
                usr_val = _opt_float(cell.get("user_p50_tok_s"))
                ttft_val = _opt_float(cell.get("ttft_p50_ms"))
                tpot_val = _opt_float(cell.get("tpot_ms"))
                stall_val = _opt_float(cell.get("stalled_pct"))
                kv_val = _opt_float(cell.get("kv_peak_pct"))
                san_val = _opt_float(cell.get("sanity_clean_pct"))
                loop_cnt = int(cell.get("loop_count") or 0)

                ratio = max(0.0, min(1.0, (out_val or 0.0) / max(1e-6, max_tok_s)))
                alpha = 0.06 + 0.28 * ratio

                if loop_cnt > 0:
                    warn_badge = ' <span class="delta-badge badge-bad">LOOP</span>'
                elif san_val is not None and san_val < 98.0:
                    warn_badge = ' <span class="delta-badge badge-bad">WARN</span>'
                else:
                    warn_badge = ""

                tip_parts = [
                    f"{ctx_lbl} @ C={conc}",
                    f"Output: {_fmt(out_val, 1, ' tok/s')}",
                    f"User p50: {_fmt(usr_val, 1, ' tok/s')}",
                    f"TTFT p50: {_fmt(ttft_val, 1, ' ms')}",
                    f"TPOT: {_fmt(tpot_val, 1, ' ms')}",
                    f"Stalls: {_fmt(stall_val, 1, '%')}",
                    f"KV peak: {_fmt(kv_val, 1, '%')}",
                    f"Sanity: {_fmt(san_val, 1, '%')}",
                ]
                if loop_cnt > 0:
                    tip_parts.append(f"Loops: {loop_cnt:,}")
                tip = _tip_attr(tip_parts)

                tds.append(
                    f'<td class="matrix-cell" style="background:rgba(20,184,166,{alpha:.3f})" data-tip="{tip}">'
                    f'<div><strong>{_fmt(out_val, 1)} tok/s</strong>{warn_badge}</div>'
                    f'<div class="muted matrix-sub">({_fmt(usr_val, 1)} tok/s)</div></td>'
                )
        rows_html.append(f"<tr>{''.join(tds)}</tr>")

    dot_html = f'<span class="dot" style="background:{color}"></span>' if color else ""
    return (
        f'<div class="matrix-subhead">{dot_html}{_esc(heading)} '
        f'<span class="muted" style="font-weight:400">(bold = total output tok/s, muted = per-user p50 tok/s)</span></div>'
        f'<div class="table-scroll"><table class="matrix-table">'
        f'<thead><tr><th>Context</th>{th_cells}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody></table></div>'
    )


def _render_matrix_delta_table(
    art_a: dict[str, Any],
    mat_a: dict[str, Any],
    art_b: dict[str, Any],
    mat_b: dict[str, Any],
) -> str:
    """Render a cell-by-cell B vs A percentage delta table for 2 matrix artifacts."""
    concs = sorted({
        int(c)
        for m in (mat_a, mat_b)
        for c in (m.get("concurrencies") or [])
        if isinstance(c, (int, float)) and int(c) > 0
    })
    ctx_pairs: list[tuple[int, str]] = []
    seen_ctxs: set[int] = set()
    for m in (mat_a, mat_b):
        for tok, lbl in _matrix_context_pairs(m):
            if tok not in seen_ctxs:
                seen_ctxs.add(tok)
                ctx_pairs.append((tok, lbl))
    if not concs or not ctx_pairs:
        return ""

    a_tok, a_lbl = _matrix_decode_lookups(mat_a)
    b_tok, b_lbl = _matrix_decode_lookups(mat_b)
    lbl_a = str((art_a.get("meta") or {}).get("label") or "Run A")
    lbl_b = str((art_b.get("meta") or {}).get("label") or "Run B")

    th_cells = "".join(f"<th>C={c}</th>" for c in concs)
    rows_html: list[str] = []
    for ctx_tok, ctx_lbl in ctx_pairs:
        tds = [f"<td><strong>{_esc(ctx_lbl)}</strong></td>"]
        for conc in concs:
            ca = a_tok.get((ctx_tok, conc)) or a_lbl.get((ctx_lbl, conc))
            cb = b_tok.get((ctx_tok, conc)) or b_lbl.get((ctx_lbl, conc))
            st_a = str(ca.get("status") or "ok").lower() if isinstance(ca, dict) else "missing"
            st_b = str(cb.get("status") or "ok").lower() if isinstance(cb, dict) else "missing"

            if st_a == "ok" and st_b == "ok":
                a_out = _opt_float(ca.get("output_tok_s"))
                b_out = _opt_float(cb.get("output_tok_s"))
                a_usr = _opt_float(ca.get("user_p50_tok_s"))
                b_usr = _opt_float(cb.get("user_p50_tok_s"))
                a_ttft = _opt_float(ca.get("ttft_p50_ms"))
                b_ttft = _opt_float(cb.get("ttft_p50_ms"))
                badge = _delta_badge(a_out, b_out, lower_is_better=False) or '<span class="muted">-</span>'
                bg_style = ""
                if a_out and b_out is not None:
                    pct = (b_out - a_out) / abs(a_out) * 100.0
                    if pct >= 1.0:
                        bg_style = ' style="background:rgba(34,197,94,0.08)"'
                    elif pct <= -1.0:
                        bg_style = ' style="background:rgba(239,68,68,0.08)"'
                tip = _tip_attr([
                    f"{ctx_lbl} @ C={conc} ({lbl_b} vs {lbl_a})",
                    f"Output: {_fmt(a_out, 1)} -> {_fmt(b_out, 1)} tok/s ({_delta_text(a_out, b_out)})",
                    f"User p50: {_fmt(a_usr, 1)} -> {_fmt(b_usr, 1)} tok/s ({_delta_text(a_usr, b_usr)})",
                    f"TTFT p50: {_fmt(a_ttft, 1)} -> {_fmt(b_ttft, 1)} ms ({_delta_text(a_ttft, b_ttft)})",
                ])
                tds.append(
                    f'<td class="matrix-cell"{bg_style} data-tip="{tip}">'
                    f"<div>{badge}</div>"
                    f'<div class="muted matrix-sub">{_fmt(a_out, 1)} &rarr; {_fmt(b_out, 1)}</div></td>'
                )
            elif st_a == "skipped" and st_b == "skipped":
                tip = _tip_attr([f"{ctx_lbl} @ C={conc}", "Both runs skipped"])
                tds.append(
                    f'<td class="matrix-cell" data-tip="{tip}"><span class="matrix-skip">SKIP</span></td>'
                )
            else:
                tip = _tip_attr([f"{ctx_lbl} @ C={conc}", f"{lbl_a}: {st_a}", f"{lbl_b}: {st_b}"])
                tds.append(
                    f'<td class="matrix-cell muted" data-tip="{tip}">{_esc(st_a)} / {_esc(st_b)}</td>'
                )
        rows_html.append(f"<tr>{''.join(tds)}</tr>")

    return (
        f'<div class="matrix-subhead">Cell-by-Cell Decode Matrix Delta (B vs A: {_esc(lbl_b)} vs {_esc(lbl_a)})</div>'
        f'<div class="table-scroll"><table class="matrix-table">'
        f'<thead><tr><th>Context</th>{th_cells}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody></table></div>'
    )


def _svg_matrix_scaling_chart(
    mat: dict[str, Any],
    *,
    title_suffix: str = "",
) -> str:
    """Line chart of decode output tok/s vs concurrency, one curve per context length."""
    concs = [int(c) for c in (mat.get("concurrencies") or []) if isinstance(c, (int, float)) and int(c) > 0]
    ctx_pairs = _matrix_context_pairs(mat)
    if len(concs) < 2 or not ctx_pairs:
        return ""

    by_tok, by_lbl = _matrix_decode_lookups(mat)
    series: list[dict[str, Any]] = []
    max_y = 10.0

    for ci, (ctx_tok, ctx_lbl) in enumerate(ctx_pairs):
        vals: list[float | None] = []
        cells: list[dict[str, Any] | None] = []
        has_any = False
        for conc in concs:
            cell = by_tok.get((ctx_tok, conc)) or by_lbl.get((ctx_lbl, conc))
            if isinstance(cell, dict) and str(cell.get("status") or "ok").lower() == "ok":
                ov = _opt_float(cell.get("output_tok_s"))
                if ov is not None:
                    has_any = True
                    max_y = max(max_y, ov)
                vals.append(ov)
                cells.append(cell)
            else:
                vals.append(None)
                cells.append(None)
        if has_any:
            series.append({
                "label": ctx_lbl,
                "color": _MATRIX_CTX_PALETTE[ci % len(_MATRIX_CTX_PALETTE)],
                "vals": vals,
                "cells": cells,
            })

    if not series:
        return ""

    max_y *= 1.15
    w, h = 920, 275
    pad_l, pad_r, pad_t, pad_b = 68, 28, 30, 44
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    xs = _trend_x_coords(len(concs), float(pad_l), float(pw))

    def sy(v: float) -> float:
        return pad_t + ph - (max(0.0, v) / max(1e-6, max_y)) * ph

    parts = [
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Decode Scaling Curves by Context Length">'
    ]
    for i in range(5):
        frac = i / 4.0
        yv = max_y * frac
        yy = sy(yv)
        parts.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" stroke="#263144" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yv:,.0f}</text>'
        )

    for x, conc in zip(xs, concs):
        parts.append(
            f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + ph}" stroke="#1e293b" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{h - 14}" text-anchor="middle" fill="#e2e8f0" font-size="12" font-weight="600">'
            f'C={conc}</text>'
        )

    for s in series:
        color = s["color"]
        for seg in _svg_polyline_segments(xs, s["vals"], sy):
            if len(seg) >= 2:
                poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in seg)
                parts.append(
                    f'<polyline fill="none" stroke="{color}" stroke-width="2.4" '
                    f'stroke-linejoin="round" stroke-linecap="round" points="{poly}" pointer-events="none"/>'
                )
        for x, conc, val, cell in zip(xs, concs, s["vals"], s["cells"]):
            if val is None or not isinstance(cell, dict):
                continue
            cy = sy(val)
            tip = _tip_attr([
                f"{s['label']} @ C={conc}",
                f"Output: {_fmt(val, 1, ' tok/s')}",
                f"User p50: {_fmt(_opt_float(cell.get('user_p50_tok_s')), 1, ' tok/s')}",
                f"TTFT p50: {_fmt(_opt_float(cell.get('ttft_p50_ms')), 1, ' ms')}",
                f"TPOT: {_fmt(_opt_float(cell.get('tpot_ms')), 1, ' ms')}",
                f"Stalls: {_fmt(_opt_float(cell.get('stalled_pct')), 1, '%')}",
                f"KV peak: {_fmt(_opt_float(cell.get('kv_peak_pct')), 1, '%')}",
            ])
            parts.append(
                f'<circle class="chart-pt" cx="{x:.1f}" cy="{cy:.1f}" r="5" '
                f'fill="{color}" stroke="#0b1120" stroke-width="1.5" data-tip="{tip}"/>'
            )

    heading_txt = (
        f"Decode Output Throughput Scaling by Context Length (tok/s) — {title_suffix}"
        if title_suffix
        else "Decode Output Throughput Scaling by Context Length (tok/s)"
    )
    parts.append(
        f'<text x="{pad_l}" y="16" fill="#cbd5e1" font-size="11" font-weight="600">{_esc(heading_txt)}</text>'
    )
    parts.append("</svg>")
    svg_html = "\n".join(parts)

    legend_pills = "".join(
        f'<span class="legend-pill"><span class="swatch" style="background:{s["color"]}"></span>{_esc(s["label"])}</span>'
        for s in series
    )
    sub_hdr = f"Decode Scaling Curves — {title_suffix}" if title_suffix else "Decode Scaling Curves by Context Length"
    return (
        f'<div class="matrix-subhead">{_esc(sub_hdr)}</div>'
        f'<div class="legend pareto-legend">{legend_pills}</div>'
        f"{svg_html}"
    )


def _render_matrix_section(artifacts: list[dict[str, Any]]) -> str:
    """Render Pure Prefill & Decode Matrix KPIs, Prefill SVG, Heatmap(s), Delta Table, and Scaling Curves."""
    matrix_arts: list[tuple[int, dict[str, Any], dict[str, Any]]] = [
        (idx, a, a["matrix"])
        for idx, a in enumerate(artifacts)
        if isinstance(a.get("matrix"), dict) and bool(a["matrix"])
    ]
    if not matrix_arts:
        return ""

    def _peak_tile(
        label: str,
        val_key: str,
        ctx_key: str,
        *,
        digits: int = 1,
        suffix: str = " tok/s",
    ) -> str:
        vals = [_opt_float((m.get("peaks") or {}).get(val_key)) for _, _, m in matrix_arts]
        ctxs = [str((m.get("peaks") or {}).get(ctx_key) or "").strip() for _, _, m in matrix_arts]
        if len(matrix_arts) == 1:
            sub_html = (
                f'<div class="muted" style="font-size:11px;margin-top:4px">{_esc(ctxs[0])}</div>'
                if ctxs[0]
                else ""
            )
            return (
                f'<div class="kpi"><div class="kpi-label">{_esc(label)}</div>'
                f'<div class="kpi-val">{_fmt(vals[0], digits, suffix)}</div>{sub_html}</div>'
            )
        badge = _delta_badge(vals[0], vals[1], lower_is_better=False) if len(matrix_arts) == 2 else ""
        rows: list[str] = []
        for (orig_idx, _a, _m), v, c_txt in zip(matrix_arts, vals, ctxs):
            col = _PALETTE[orig_idx % len(_PALETTE)]
            c_part = f' <span class="muted" style="font-size:11px">({_esc(c_txt)})</span>' if c_txt else ""
            rows.append(
                f'<div><span class="dot" style="background:{col}"></span>'
                f'<strong>{_fmt(v, digits, suffix)}</strong>{c_part}</div>'
            )
        return (
            f'<div class="kpi"><div class="kpi-label">{_esc(label)} {badge}</div>'
            f'<div class="kpi-pair">{"".join(rows)}</div></div>'
        )

    m0 = matrix_arts[0][2]
    n_ctxs = len(_matrix_context_pairs(m0))
    n_concs = len(m0.get("concurrencies") or [])
    grid_sub_parts: list[str] = []
    kv_budget = m0.get("kv_budget_tokens")
    if isinstance(kv_budget, (int, float)) and int(kv_budget) > 0:
        grid_sub_parts.append(f"KV budget {_fmt_count(int(kv_budget))} tok")
    max_ml = m0.get("max_model_len")
    if isinstance(max_ml, (int, float)) and int(max_ml) > 0:
        grid_sub_parts.append(f"max_len {_fmt_count(int(max_ml))}")
    max_tok = m0.get("max_tokens")
    if isinstance(max_tok, (int, float)) and int(max_tok) > 0:
        grid_sub_parts.append(f"max_tokens {int(max_tok)}")
    grid_sub = (
        f'<div class="muted" style="font-size:11px;margin-top:4px">{_esc(" · ".join(grid_sub_parts))}</div>'
        if grid_sub_parts
        else ""
    )

    kpi_tiles = [
        _peak_tile("Peak Single-User Decode (C=1)", "single_user_decode_tok_s", "single_user_context", digits=1),
        _peak_tile("Peak Aggregate Decode", "aggregate_decode_tok_s", "aggregate_cell", digits=1),
        _peak_tile("Peak Cold Prefill", "cold_prefill_tok_s", "cold_prefill_context", digits=0),
        (
            f'<div class="kpi"><div class="kpi-label">Matrix Grid</div>'
            f'<div class="kpi-val">{n_ctxs} contexts &times; {n_concs} concurrencies</div>{grid_sub}</div>'
        ),
    ]

    prefill_html = _svg_matrix_prefill_chart(matrix_arts)

    heatmap_blocks: list[str] = []
    for orig_idx, art, mat in matrix_arts:
        art_lbl = str((art.get("meta") or {}).get("label") or f"Run {orig_idx + 1}")
        hdr = (
            "Decode Throughput Heatmap (Context × Concurrency)"
            if len(matrix_arts) == 1
            else f"Decode Throughput Heatmap — {art_lbl}"
        )
        col = _PALETTE[orig_idx % len(_PALETTE)] if len(matrix_arts) >= 2 else None
        hm = _render_matrix_heatmap_table(mat, heading=hdr, color=col)
        if hm:
            heatmap_blocks.append(hm)

    delta_html = ""
    if len(matrix_arts) == 2:
        delta_html = _render_matrix_delta_table(
            matrix_arts[0][1], matrix_arts[0][2], matrix_arts[1][1], matrix_arts[1][2]
        )

    scaling_blocks: list[str] = []
    for orig_idx, art, mat in matrix_arts:
        art_lbl = str((art.get("meta") or {}).get("label") or f"Run {orig_idx + 1}")
        suf = "" if len(matrix_arts) == 1 else art_lbl
        sc = _svg_matrix_scaling_chart(mat, title_suffix=suf)
        if sc:
            scaling_blocks.append(sc)
    if len(scaling_blocks) == 2:
        scaling_html = f'<div class="chart-pair"><div>{scaling_blocks[0]}</div><div>{scaling_blocks[1]}</div></div>'
    else:
        scaling_html = "".join(scaling_blocks)

    if len(matrix_arts) == 1:
        sec_title = f'Pure Prefill &amp; Decode Matrix — {_esc((matrix_arts[0][1].get("meta") or {}).get("label") or "Run")}'
    else:
        sec_title = "Pure Prefill &amp; Decode Matrix Comparison"

    return (
        f'<section id="matrix" class="card matrix-card">'
        f"<h2>{sec_title}</h2>"
        f'<div class="kpi-grid kpi-grid-sm">{"".join(kpi_tiles)}</div>'
        f"{prefill_html}"
        f'{"".join(heatmap_blocks)}'
        f"{delta_html}"
        f"{scaling_html}"
        f"</section>"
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
  function bindCopyBtn(btnId, dataId, fallbackLbl) {
    var btn = document.getElementById(btnId);
    var el = document.getElementById(dataId);
    if (!btn || !el) { return; }
    btn.addEventListener("click", function() {
      var md = "";
      try { md = JSON.parse(el.textContent || '""'); } catch (_) { return; }
      var done = function() {
        var orig = btn.getAttribute("data-label") || fallbackLbl;
        btn.textContent = "Copied!";
        btn.classList.add("action-btn-ok");
        setTimeout(function() {
          btn.textContent = orig;
          btn.classList.remove("action-btn-ok");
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
  bindCopyBtn("tb-copy-md", "tb-md-data", "Copy Markdown");
  bindCopyBtn("tb-copy-triage", "tb-triage-data", "Copy Triage MD");
})();"""


_REPORT_CSS = """  :root {
    --bg: #0b1120; --card: #111827; --border: #1f2937;
    --text: #e2e8f0; --muted: #94a3b8;
  }
  html { scroll-behavior: smooth; }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 24px; color: var(--text);
    background-color: var(--bg);
    background-image:
      radial-gradient(ellipse 900px 420px at 15% -10%, rgba(56, 189, 248, 0.11), transparent 70%),
      radial-gradient(ellipse 760px 380px at 88% 0%, rgba(167, 139, 250, 0.09), transparent 70%);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.45;
  }
  .wrap { max-width: 1220px; margin: 0 auto; }
  header { margin-bottom: 18px; }
  h1 { margin: 0 0 6px; font-size: 22px; font-weight: 700; letter-spacing: -0.01em; }
  h2 { margin: 0 0 12px; font-size: 15px; font-weight: 600; color: #f8fafc; }
  .sub { color: var(--muted); font-size: 13px; margin-bottom: 10px; }
  .action-bar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding: 8px 12px; margin-bottom: 12px;
    background: rgba(17, 24, 39, 0.85); border: 1px solid #243247; border-radius: 10px;
  }
  .jump-pills { display: flex; flex-wrap: wrap; gap: 6px; }
  .jump-pill {
    display: inline-flex; align-items: center; padding: 4px 10px; border-radius: 999px;
    font-size: 12px; font-weight: 500; color: #cbd5e1; text-decoration: none;
    background: #162033; border: 1px solid #26354d;
    transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
  }
  .jump-pill:hover { background: #1e2d47; border-color: #38bdf8; color: #f8fafc; }
  .action-btns { display: flex; flex-wrap: wrap; gap: 8px; }
  .action-btn {
    appearance: none; cursor: pointer; font: inherit; font-size: 12px; font-weight: 600;
    color: #e2e8f0; background: #172338; border: 1px solid #2d405e; border-radius: 7px;
    padding: 5px 11px; transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
  }
  .action-btn:hover { background: #20314f; border-color: #38bdf8; color: #ffffff; }
  .action-btn-ok { background: rgba(34, 197, 94, 0.22); border-color: #22c55e; color: #86efac; }
  .legend { display: flex; flex-wrap: wrap; gap: 10px; }
  .legend-pill {
    display: inline-flex; align-items: center; gap: 7px; padding: 5px 10px;
    background: #162033; border: 1px solid #26354d; border-radius: 999px; font-size: 12px;
  }
  .meta-notes { margin-top: 8px; font-size: 12px; color: var(--muted); display: flex; flex-direction: column; gap: 4px; }
  .meta-note strong { color: #cbd5e1; }
  .swatch, .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; }
  .swatch-ring { background: transparent; border: 2px solid #facc15; }
  .pareto-legend { margin-bottom: 10px; }
  .dot { width: 8px; height: 8px; margin-right: 6px; }
  .muted { color: var(--muted); }
  .card {
    background: rgba(17, 24, 39, 0.94); border: 1px solid #223045; border-radius: 10px;
    padding: 16px 18px; margin-bottom: 16px;
    box-shadow: 0 4px 18px rgba(2, 6, 23, 0.28);
    transition: border-color 0.18s ease;
  }
  .card:hover { border-color: #2e415e; }
  .knee-card {
    border-color: rgba(250, 204, 21, 0.45);
    background: linear-gradient(135deg, rgba(250, 204, 21, 0.06), rgba(56, 189, 248, 0.05) 60%, var(--card));
  }
  .matrix-card {
    border-color: rgba(56, 189, 248, 0.35);
    background: linear-gradient(135deg, rgba(20, 184, 166, 0.06), rgba(56, 189, 248, 0.04) 55%, var(--card));
  }
  .matrix-subhead { margin: 16px 0 8px; font-size: 13px; font-weight: 600; color: #cbd5e1; }
  .matrix-table th, .matrix-table td { text-align: center; vertical-align: middle; }
  .matrix-table th:first-child, .matrix-table td:first-child { text-align: left; color: #e2e8f0; }
  .matrix-cell { border-radius: 4px; cursor: default; }
  .matrix-sub { font-size: 11px; margin-top: 2px; }
  .matrix-skip {
    display: inline-block; font-size: 11px; font-weight: 600; padding: 2px 6px;
    border-radius: 4px; background: rgba(245, 158, 11, 0.14); color: #fbbf24;
  }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 16px;
  }
  .kpi-grid-sm { grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); }
  .kpi {
    background: #141e31; border: 1px solid #223047; border-radius: 8px; padding: 12px 14px;
    font-variant-numeric: tabular-nums; transition: border-color 0.15s ease, transform 0.15s ease;
  }
  .kpi:hover { border-color: #334a6d; transform: translateY(-1px); }
  .kpi-label { font-size: 12px; color: var(--muted); margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; }
  .kpi-val { font-size: 22px; font-weight: 700; color: #f8fafc; font-variant-numeric: tabular-nums; }
  .kpi-pair { display: flex; flex-direction: column; gap: 3px; font-size: 16px; font-variant-numeric: tabular-nums; }
  .delta-badge { font-size: 11px; font-weight: 700; padding: 2px 6px; border-radius: 5px; font-variant-numeric: tabular-nums; }
  .badge-good { background: rgba(34, 197, 94, 0.18); color: #86efac; }
  .badge-bad { background: rgba(239, 68, 68, 0.2); color: #fca5a5; }
  .badge-neutral { background: rgba(148, 163, 184, 0.18); color: #cbd5e1; }
  .rep-badge {
    display: inline-block; font-size: 10px; font-weight: 700; padding: 1px 6px;
    border-radius: 4px; background: rgba(56, 189, 248, 0.16); color: #7dd3fc; margin-left: 6px;
  }
  .state-badge {
    display: inline-block; font-size: 10px; font-weight: 700; letter-spacing: 0.04em;
    padding: 1px 6px; border-radius: 4px; vertical-align: middle;
  }
  .state-cold {
    background: rgba(56, 189, 248, 0.18); color: #7dd3fc; border: 1px solid rgba(56, 189, 248, 0.35);
  }
  .state-warm {
    background: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.35);
  }
  .wb-wrap { margin: 14px 0 12px; }
  .wb-title { font-size: 12px; font-weight: 600; color: #cbd5e1; margin-bottom: 6px; }
  .wb-bar {
    display: flex; width: 100%; height: 14px; border-radius: 7px; overflow: hidden;
    background: #1e293b; border: 1px solid #2b3b54;
  }
  .wb-seg { height: 100%; transition: width 0.2s ease; }
  .wb-dec { background: #34d399; }
  .wb-pf { background: #38bdf8; }
  .wb-ple { background: #f97316; }
  .wb-host { background: #475569; }
  .wb-legend { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 6px; font-size: 12px; color: #cbd5e1; }
  .wb-leg-item { display: inline-flex; align-items: center; gap: 5px; }
  .wb-swatch { display: inline-block; width: 9px; height: 9px; border-radius: 2px; }
  .depth-bar-track {
    display: inline-block; width: 64px; height: 7px; border-radius: 4px;
    background: #1e293b; overflow: hidden; vertical-align: middle; margin-right: 6px;
  }
  .depth-bar-fill { display: block; height: 100%; background: #38bdf8; border-radius: 4px; }
  .row-warn td { background: rgba(245, 158, 11, 0.10); }
  .agg-row td { background: rgba(56, 189, 248, 0.06); border-bottom: 1px solid #2b3b54; }
  .rep-row td:first-child { color: #f8fafc; font-weight: 600; }
  .chart-svg { width: 100%; height: auto; display: block; }
  .hover-band { cursor: crosshair; transition: fill-opacity 0.08s ease; }
  .chart-pt { cursor: pointer; }
  .chart-pair { display: grid; grid-template-columns: 1fr; gap: 16px; }
  .chart-pair > .card { margin-bottom: 0; }
  @media (min-width: 1080px) {
    .chart-pair { grid-template-columns: repeat(2, minmax(0, 1fr)); margin-bottom: 16px; }
  }
  @media (max-width: 1079px) {
    .chart-pair { margin-bottom: 16px; }
  }
  .tb-tip {
    position: fixed; z-index: 9999; pointer-events: none; max-width: 360px;
    padding: 8px 11px; border-radius: 8px; font-size: 12px; line-height: 1.45;
    background: rgba(11, 17, 32, 0.96); color: #e2e8f0;
    border: 1px solid #334155; box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55);
    font-variant-numeric: tabular-nums;
  }
  .tb-tip-hd { font-weight: 700; color: #f8fafc; margin-bottom: 3px; border-bottom: 1px solid #1e293b; padding-bottom: 2px; }
  .audit-row {
    padding: 8px 10px; border-radius: 6px; margin-bottom: 6px; font-size: 13px; border-left: 3px solid transparent;
  }
  .audit-pass, .audit-info { background: rgba(34,197,94,0.10); border-color: #22c55e; }
  .audit-warn, .audit-medium { background: rgba(245,158,11,0.12); border-color: #f59e0b; }
  .audit-fail, .audit-high { background: rgba(239,68,68,0.14); border-color: #ef4444; }
  .audit-tag {
    display: inline-block; font-size: 10px; font-weight: 700; padding: 1px 6px;
    border-radius: 4px; background: rgba(255,255,255,0.08); margin-right: 8px;
  }
  .table-scroll { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
  th, td { padding: 8px 10px; text-align: right; border-bottom: 1px solid #1e293b; }
  th:first-child, td:first-child { text-align: left; color: #cbd5e1; }
  th.tl, td.tl { text-align: left; }
  th { color: #94a3b8; font-weight: 600; font-size: 12px; }
  tbody tr:hover td { background: rgba(56, 189, 248, 0.04); }
  code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; color: #cbd5e1; }
  footer { text-align: center; color: #64748b; font-size: 11px; margin-top: 20px; }
  @media print {
    body {
      background: #0b1120 !important; color: #e2e8f0 !important; padding: 10px;
      -webkit-print-color-adjust: exact; print-color-adjust: exact;
    }
    .action-bar, .tb-tip { display: none !important; }
    .card { break-inside: avoid; page-break-inside: avoid; box-shadow: none; }
    .chart-pair { grid-template-columns: 1fr; }
  }"""


def _safe_json_for_script(text: str) -> str:
    """Serialize string as JSON safe to embed inside a <script type='application/json'> block."""
    return (
        json.dumps(text)
        .replace("</", "<\\/")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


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


def _render_flare_deep_html(artifact: dict[str, Any]) -> str:
    """Render Wall-Time Budget bar, Speculative (batch, width) + Depth tables, and KV/Selene forensics."""
    tel = (artifact.get("primary") or {}).get("telemetry") or {}
    prof = tel.get("prom_profile") if isinstance(tel.get("prom_profile"), dict) else {}
    synth = artifact.get("flare_synthesis") if isinstance(artifact.get("flare_synthesis"), dict) else None
    if synth is None and len(artifact.get("stages") or []) > 1:
        synth = build_flare_suite_synthesis(artifact["stages"])

    blocks: list[str] = []

    # 1. Cross-stage synthesis tiles (for multi-stage Flare runs)
    if synth and synth.get("stage_count", 0) > 1:
        syn_tiles: list[str] = []
        rf = synth.get("roofline") or {}
        if rf.get("effective_weight_bw_gbs") is not None:
            bw_s = _fmt(rf.get("effective_weight_bw_gbs"), 0, " GB/s")
            base_st = _esc(rf.get("base_stage") or "-")
            syn_tiles.append(
                f'<div class="kpi"><div class="kpi-label">Weight BW Roofline ({base_st})</div>'
                f'<div class="kpi-val">{bw_s}</div></div>'
            )
        sc = synth.get("scaling")
        if isinstance(sc, dict) and sc.get("throughput_gain_x") is not None:
            gx_s = f"{float(sc['throughput_gain_x']):.2f}x"
            eff_s = _fmt(sc.get("scaling_efficiency_pct"), 1, "%")
            syn_tiles.append(
                f'<div class="kpi"><div class="kpi-label">Batch Scaling ({_esc(sc.get("from_stage"))} &#8594; {_esc(sc.get("to_stage"))})</div>'
                f'<div class="kpi-val">{gx_s}</div>'
                f'<div class="muted" style="font-size:11px;margin-top:4px">{eff_s} of {float(sc["ideal_gain_x"]):.1f}x ideal</div></div>'
            )
        interf = synth.get("interference")
        if isinstance(interf, dict) and interf.get("gap_p99_multiplier") is not None:
            mult_s = f"{float(interf['gap_p99_multiplier']):.2f}x"
            st_d = float(interf.get("stall_pct_delta") or 0.0)
            st_sign = "+" if st_d >= 0 else ""
            syn_tiles.append(
                f'<div class="kpi"><div class="kpi-label">Prefill Interference (Gap p99)</div>'
                f'<div class="kpi-val">{mult_s}</div>'
                f'<div class="muted" style="font-size:11px;margin-top:4px">stalls {st_sign}{st_d:.1f}pp</div></div>'
            )
        if syn_tiles:
            blocks.append(f'<div class="kpi-grid kpi-grid-sm" style="margin-top:12px">{"".join(syn_tiles)}</div>')

    # 2. Stacked Wall-Time Budget Bar
    wb = prof.get("wall_budget") if isinstance(prof.get("wall_budget"), dict) else None
    if wb:
        dec_p = float(wb.get("decode_spec_gpu_pct") or 0.0)
        pf_p = float(wb.get("prefill_other_gpu_pct") or 0.0)
        ple_p = float(wb.get("ple_readiness_wait_pct") or 0.0)
        host_p = float(wb.get("host_bubble_pct") or 0.0)
        segs: list[str] = []
        legs: list[str] = []
        if wb.get("has_spec_gpu_split"):
            if dec_p > 0:
                segs.append(f'<div class="wb-seg wb-dec" style="width:{dec_p:.1f}%" title="Decode/Spec GPU {dec_p:.1f}%"></div>')
            legs.append(f'<span class="wb-leg-item"><span class="wb-swatch wb-dec"></span>Decode/Spec GPU <strong>{dec_p:.1f}%</strong></span>')
            if pf_p > 0:
                segs.append(f'<div class="wb-seg wb-pf" style="width:{pf_p:.1f}%" title="Prefill/Other GPU {pf_p:.1f}%"></div>')
            legs.append(f'<span class="wb-leg-item"><span class="wb-swatch wb-pf"></span>Prefill/Other GPU <strong>{pf_p:.1f}%</strong></span>')
        else:
            if pf_p > 0:
                segs.append(f'<div class="wb-seg wb-dec" style="width:{pf_p:.1f}%" title="Active GPU {pf_p:.1f}%"></div>')
            legs.append(f'<span class="wb-leg-item"><span class="wb-swatch wb-dec"></span>Active GPU <strong>{pf_p:.1f}%</strong></span>')
        if ple_p > 0:
            segs.append(f'<div class="wb-seg wb-ple" style="width:{ple_p:.1f}%" title="PLE/Engram Wait {ple_p:.1f}%"></div>')
            legs.append(f'<span class="wb-leg-item"><span class="wb-swatch wb-ple"></span>PLE/Engram Wait <strong>{ple_p:.1f}%</strong></span>')
        if host_p > 0:
            segs.append(f'<div class="wb-seg wb-host" style="width:{host_p:.1f}%" title="Host/Submit Bubble {host_p:.1f}%"></div>')
        legs.append(f'<span class="wb-leg-item"><span class="wb-swatch wb-host"></span>Host/Submit Bubble <strong>{host_p:.1f}%</strong></span>')

        sub_notes: list[str] = []
        sp_pct = wb.get("scheduler_probe_pct_of_sched")
        if sp_pct is not None and float(sp_pct) > 0:
            sub_notes.append(f"Scheduler probes: {float(sp_pct):.1f}% of execs")
        cp_ms = float(wb.get("checkpoint_extra_ms") or 0.0)
        if cp_ms > 0:
            sub_notes.append(f"Checkpoint capture: {cp_ms:.1f}ms ({float(wb.get('checkpoint_pct_of_wall') or 0.0):.2f}% wall)")
        eng_d = prof.get("engram") if isinstance(prof.get("engram"), dict) else None
        if eng_d and int(eng_d.get("disk_reads") or 0) > 0:
            sub_notes.append(
                f"Engram disk: {eng_d['disk_reads']:,} reads ({eng_d['disk_mb']:.1f}MB · "
                f"plan {eng_d['plan_ms']:.0f}ms / wait {eng_d['wait_ms']:.0f}ms / copy {eng_d['complete_ms']:.0f}ms)"
            )
        sub_html = f'<div class="muted" style="font-size:11px;margin-top:5px">{_esc(" · ".join(sub_notes))}</div>' if sub_notes else ""
        blocks.append(
            f'<div class="wb-wrap"><div class="wb-title">Wall-Time Budget Breakdown</div>'
            f'<div class="wb-bar">{"".join(segs)}</div>'
            f'<div class="wb-legend">{"".join(legs)}</div>{sub_html}</div>'
        )

    # 3. KV Deep & Selene Host-Cache / Codec / Grammar strip
    kv_p = prof.get("kv_cache") if isinstance(prof.get("kv_cache"), dict) else None
    hc_p = prof.get("host_cache") if isinstance(prof.get("host_cache"), dict) else None
    gr_p = prof.get("grammar") if isinstance(prof.get("grammar"), dict) else None
    deep_tiles: list[str] = []
    if kv_p:
        deep_tiles.append(
            f'<div class="kpi"><div class="kpi-label">KV Preemptions</div>'
            f'<div class="kpi-val">{int(kv_p.get("preemptions") or 0):,}</div></div>'
        )
        if kv_p.get("snapshot_backing_pct") is not None:
            deep_tiles.append(
                f'<div class="kpi"><div class="kpi-label">Snapshot Backing Pages</div>'
                f'<div class="kpi-val">{_fmt(kv_p.get("snapshot_backing_pct"), 1, "%")}</div>'
                f'<div class="muted" style="font-size:11px;margin-top:4px">{int(kv_p.get("snapshot_backing_pages") or 0):,} pages</div></div>'
            )
        if kv_p.get("gpu_hit_rate_pct") is not None:
            deep_tiles.append(
                f'<div class="kpi"><div class="kpi-label">GPU Prefix Hit Rate</div>'
                f'<div class="kpi-val">{_fmt(kv_p.get("gpu_hit_rate_pct"), 1, "%")}</div>'
                f'<div class="muted" style="font-size:11px;margin-top:4px">{kv_p.get("cache_hits", 0):,}/{kv_p.get("cache_lookups", 0):,} lookups</div></div>'
            )
        if kv_p.get("checkpoint_skips"):
            sk_s = ", ".join(f"{k}={v}" for k, v in sorted(kv_p["checkpoint_skips"].items()))
            deep_tiles.append(
                f'<div class="kpi"><div class="kpi-label">Checkpoint Skips</div>'
                f'<div class="kpi-val">{sum(kv_p["checkpoint_skips"].values()):,}</div>'
                f'<div class="muted" style="font-size:11px;margin-top:4px">{_esc(sk_s)}</div></div>'
            )
    if hc_p:
        if hc_p.get("restores_by_tier"):
            rt_s = " / ".join(f"{k}:{v}" for k, v in sorted(hc_p["restores_by_tier"].items()))
            deep_tiles.append(
                f'<div class="kpi"><div class="kpi-label">Selene Restores</div>'
                f'<div class="kpi-val" style="font-size:16px">{_esc(rt_s)}</div></div>'
            )
        lo_p = hc_p.get("lookup_outcomes") or {}
        if lo_p.get("cost_rejected"):
            tx_m = hc_p.get("est_transfer_avg_ms")
            pf_m = hc_p.get("est_prefill_avg_ms")
            sub_cr = f"tx {tx_m:.1f}ms vs pf {pf_m:.1f}ms" if (tx_m is not None and pf_m is not None) else "slower than prefill"
            deep_tiles.append(
                f'<div class="kpi"><div class="kpi-label">Host Cost-Rejected</div>'
                f'<div class="kpi-val">{int(lo_p["cost_rejected"]):,}</div>'
                f'<div class="muted" style="font-size:11px;margin-top:4px">{_esc(sub_cr)}</div></div>'
            )
        if hc_p.get("outbound_gbs") or hc_p.get("inbound_gbs"):
            ob_s = f"{hc_p['outbound_gbs']:.2f}" if hc_p.get("outbound_gbs") else "-"
            ib_s = f"{hc_p['inbound_gbs']:.2f}" if hc_p.get("inbound_gbs") else "-"
            deep_tiles.append(
                f'<div class="kpi"><div class="kpi-label">Selene DMA (out / in)</div>'
                f'<div class="kpi-val" style="font-size:17px">{ob_s} / {ib_s} GB/s</div></div>'
            )
        cd = hc_p.get("codec") if isinstance(hc_p.get("codec"), dict) else None
        if cd:
            deep_tiles.append(
                f'<div class="kpi"><div class="kpi-label">KV Codec ({_esc(cd.get("placement"))})</div>'
                f'<div class="kpi-val">{_fmt(cd.get("compression_ratio"), 2, "x")}</div>'
                f'<div class="muted" style="font-size:11px;margin-top:4px">{_fmt(cd.get("throughput_gbs"), 1, " GB/s")} · CRC err {int(cd.get("crc_failures") or 0)}</div></div>'
            )
    if gr_p and int(gr_p.get("constrained_max_inflight") or 0) > 0:
        deep_tiles.append(
            f'<div class="kpi"><div class="kpi-label">Constrained Max Inflight</div>'
            f'<div class="kpi-val">{int(gr_p["constrained_max_inflight"])}</div>'
            f'<div class="muted" style="font-size:11px;margin-top:4px">{int(gr_p.get("mixed_grammar_decode_steps") or 0):,} mixed steps</div></div>'
        )
    if deep_tiles:
        blocks.append(f'<div class="kpi-grid kpi-grid-sm" style="margin-top:12px">{"".join(deep_tiles)}</div>')

    # 4. Speculative (batch, width) Efficiency Table + Depth Acceptance Bars
    spec_prof = prof.get("speculative") if isinstance(prof.get("speculative"), dict) else {}
    spec_cells = (
        synth.get("merged_spec_cells")
        if (synth and synth.get("merged_spec_cells"))
        else (spec_prof.get("cells") or [])
    )
    spec_depths = (
        synth.get("merged_spec_depths")
        if (synth and synth.get("merged_spec_depths"))
        else (spec_prof.get("by_depth") or [])
    )
    overdraft_pairs = {
        (int(o["batch"]), int(o["wide_width"]))
        for o in (spec_prof.get("overdraft_warnings") or [])
    }
    if spec_cells:
        sc_rows: list[str] = []
        for c in spec_cells[:16]:
            is_od = (int(c["batch"]), int(c["width"])) in overdraft_pairs
            r_cls = ' class="row-warn"' if is_od else ""
            od_tag = ' <span class="delta-badge badge-bad">over-draft</span>' if is_od else ""
            sc_rows.append(
                f"<tr{r_cls}><td>B={c['batch']}</td><td>w={c['width']}{od_tag}</td>"
                f"<td>{int(c['rounds']):,}</td><td>{_fmt(c.get('ms_per_step'), 2, 'ms')}</td>"
                f"<td>{_fmt(c.get('tok_per_step'), 2)}</td><td><strong>{_fmt(c.get('tok_per_s'), 1)}</strong></td>"
                f"<td>{_fmt(c.get('accept_pct'), 1, '%')}</td></tr>"
            )
        blocks.append(
            '<div class="matrix-subhead">Speculative Decode (Batch &times; Width Efficiency)</div>'
            '<div class="table-scroll"><table><thead><tr>'
            '<th>Batch</th><th>Width</th><th>Rounds</th><th>ms/step</th><th>tok/step</th><th>Net tok/s</th><th>Accept %</th>'
            f'</tr></thead><tbody>{"".join(sc_rows)}</tbody></table></div>'
        )
    if spec_depths:
        dp_rows: list[str] = []
        for d in spec_depths[:12]:
            tot_a = float(d.get("total_accept_pct") or 0.0)
            bar_html = (
                f'<span class="depth-bar-track"><span class="depth-bar-fill" style="width:{min(100.0, max(0.0, tot_a)):.1f}%"></span></span>'
                f"<strong>{tot_a:.1f}%</strong>"
            )
            mtp_s = (
                f"{d['mtp_accept_pct']:.1f}% ({d['mtp_accepted']:,}/{d['mtp_offered']:,})"
                if d.get("mtp_accept_pct") is not None
                else "-"
            )
            cpy_s = (
                f"{d['copy_accept_pct']:.1f}% ({d['copy_accepted']:,}/{d['copy_offered']:,})"
                if d.get("copy_accept_pct") is not None
                else "-"
            )
            dp_rows.append(
                f"<tr><td>d{d['depth']}</td><td>{mtp_s}</td><td>{cpy_s}</td><td>{bar_html}</td></tr>"
            )
        blocks.append(
            '<div class="matrix-subhead">Draft Acceptance by Depth (MTP vs Copy)</div>'
            '<div class="table-scroll"><table><thead><tr>'
            '<th>Depth</th><th>MTP Accept</th><th>Copy Accept</th><th>Combined</th>'
            f'</tr></thead><tbody>{"".join(dp_rows)}</tbody></table></div>'
        )

    return "".join(blocks)


def _render_flare_rca_html(artifacts: list[dict[str, Any]]) -> str:
    """Render Hyperflare Cross-Run Root-Cause Attribution card for 2-run Flare comparisons."""
    if len(artifacts) != 2:
        return ""
    rca = explain_flare_comparison(artifacts[0], artifacts[1])
    if not rca or not rca.get("drivers"):
        return ""
    rows: list[str] = []
    for drv in rca["drivers"]:
        d_dir = drv["direction"]
        cls = "audit-fail" if d_dir == "regression" else ("audit-pass" if d_dir == "improvement" else "audit-warn")
        tag = "REGRESSION" if d_dir == "regression" else ("IMPROVEMENT" if d_dir == "improvement" else "SHIFT")
        rows.append(
            f'<div class="audit-row {cls}">'
            f'<span class="audit-tag">{tag}</span>'
            f'<strong>{_esc(drv["area"])}</strong>: {_esc(drv["summary"])}</div>'
        )
    return f'<section class="card"><h2>Hyperflare Root-Cause Attribution (B vs A)</h2>{"".join(rows)}</section>'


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
        rs_pill = _run_state_pill_html(meta)
        rs_html = f" {rs_pill}" if rs_pill else ""
        legend_pills.append(
            f'<span class="legend-pill"><span class="swatch" style="background:{color}"></span>'
            f'{_esc(meta["label"])} <span class="muted">({detail_str})</span>{rs_html}</span>'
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

    # Audit banner & Hyperflare A/B root-cause attribution
    audit_html = ""
    if audit:
        items = "".join(
            f'<div class="audit-row audit-{_esc(c["level"].lower())}">'
            f'<span class="audit-tag">{_esc(c["level"])}</span>'
            f'<strong>{_esc(c["check"])}</strong>: {_esc(c["detail"])}</div>'
            for c in audit
        )
        audit_html = f'<section class="card"><h2>Comparability Audit</h2>{items}</section>'
    flare_rca_html = _render_flare_rca_html(artifacts)

    # Goodput knee summary (when present on primary artifact)
    knee_html = _render_knee_summary_section(artifacts[0])

    # Pure Prefill & Decode Matrix section (when present on 1+ artifacts)
    matrix_html = _render_matrix_section(artifacts)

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

    run_state_infos = [_run_state_info(a.get("meta")) for a in artifacts]
    if any(info is not None for info in run_state_infos):
        rs_tds: list[str] = []
        for a, info in zip(artifacts, run_state_infos):
            if info is None:
                rs_tds.append("<td>-</td>")
            else:
                rs_tds.append(f'<td>{_run_state_pill_html(a.get("meta"), include_detail=True)}</td>')
        if len(artifacts) == 2:
            if (
                run_state_infos[0] is not None
                and run_state_infos[1] is not None
                and run_state_infos[0][0] != run_state_infos[1][0]
            ):
                rs_tds.append('<td><span class="delta-badge badge-bad">MISMATCH</span></td>')
            else:
                rs_tds.append("<td>-</td>")
        tr_rows.append(f'<tr><td>Server state</td>{"".join(rs_tds)}</tr>')

    sanity_sections = [sec for a in artifacts if (sec := _render_sanity_canary_section(a))]
    abort_sections = [sec for a in artifacts if (sec := _render_abort_resilience_section(a))]

    stress_cards: list[str] = []
    for a in artifacts:
        sv = a.get("stress_verdict")
        if not isinstance(sv, dict):
            continue
        sv_v = str(sv.get("verdict") or "SURVIVED")
        sv_lbl = sv_v.replace("_", " ")
        sv_cls = "audit-pass" if sv_v == "SURVIVED" else ("audit-warn" if sv_v == "WARN" else "audit-fail")
        sv_cnt = sv.get("summary_counts") or {}
        sv_prof = str(sv.get("profile_summary") or "").strip()
        prof_html = (
            f'<div class="muted" style="font-size:12px;margin:4px 0 10px">Auto-sized profile: {_esc(sv_prof)}</div>'
            if sv_prof
            else ""
        )
        chk_rows: list[str] = []
        for chk in sv.get("checks") or []:
            if not isinstance(chk, dict):
                continue
            cst = str(chk.get("status") or "PASS").upper()
            c_cls = "audit-pass" if cst == "PASS" else ("audit-warn" if cst == "WARN" else "audit-fail")
            chk_rows.append(
                f'<div class="audit-row {c_cls}">'
                f'<span class="audit-tag">{_esc(cst)}</span>'
                f'<strong>{_esc(chk.get("name"))}</strong>: {_esc(chk.get("detail"))}</div>'
            )
        pk_kv_v = sv_cnt.get("peak_kv_alloc_pct")
        pk_kv_s = f"{float(pk_kv_v):.1f}%" if pk_kv_v is not None else "-"
        stress_cards.append(
            f'<section class="card">'
            f'<h2>Chaos Stress Survival &amp; Leak Audit — {_esc(a["meta"]["label"])}</h2>'
            f'<div class="audit-row {sv_cls}" style="margin-bottom:10px">'
            f'<span class="audit-tag">{_esc(sv_lbl)}</span>'
            f'<strong>{int(sv_cnt.get("passed") or 0)}/{int(sv_cnt.get("total_checks") or 0)} checks passed</strong> '
            f'({int(sv_cnt.get("total_requests_ok") or 0):,} ok · {int(sv_cnt.get("total_client_aborts") or 0):,} aborts · '
            f'{int(sv_cnt.get("total_unexpected_errors") or 0):,} err · peak KV {pk_kv_s} · '
            f'{int(sv_cnt.get("total_preemptions") or 0)} preemptions)</div>'
            f'{prof_html}'
            f'{"".join(chk_rows)}'
            f'</section>'
        )
    stress_html = "".join(stress_cards)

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
            finding_items: list[str] = []
            for f in tel.get("diagnostics", []):
                prio_f = str(f.get("priority") or "").upper()
                tag_f = prio_f if prio_f in ("P0", "P1", "P2", "OK") else str(f.get("severity") or "info").upper()
                sub_f = f" ({_esc(f['subsystem'])})" if f.get("subsystem") else ""
                hint_f = f'<div class="muted" style="font-size:11px;margin-top:3px">Next: {_esc(f["hint"])}</div>' if f.get("hint") else ""
                finding_items.append(
                    f'<div class="audit-row audit-{_esc(f["severity"])}">'
                    f'<span class="audit-tag">{_esc(tag_f)}</span>'
                    f'<strong>{_esc(f["area"])}</strong>{sub_f}: {_esc(f["message"])}{hint_f}</div>'
                )
            findings = "".join(finding_items)
            chart = _svg_flare_telemetry_chart(a, _PALETTE[idx % len(_PALETTE)])
            deep_html = _render_flare_deep_html(a)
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
                f'{deep_html}'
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
    token_sizing0 = str(cfg0.get("token_sizing") or "").strip()
    if token_sizing0:
        cal_cpt0 = cfg0.get("calibrated_chars_per_token")
        if cal_cpt0:
            sizing_note = f" · Sizing: {token_sizing0} ({float(cal_cpt0):.2f} ch/tok)"
        else:
            sizing_note = f" · Sizing: {token_sizing0}"
    else:
        sizing_note = ""
    if cfg0.get("no_thinking"):
        thinking_note = " · Thinking: OFF"
    elif cfg0.get("reasoning_effort"):
        thinking_note = f" · Effort: {cfg0['reasoning_effort']}"
    else:
        thinking_note = ""
    ep_host0 = format_endpoint_host((artifacts[0].get("meta") or {}).get("base_url"))
    ep_note = f"Endpoint: {ep_host0} · " if ep_host0 else ""
    rs0_info = _run_state_info(artifacts[0].get("meta")) if len(artifacts) == 1 else None
    if rs0_info is not None:
        rs0_tag, rs0_det = rs0_info
        rs_note = f" · State: {rs0_tag} ({rs0_det})" if rs0_det else f" · State: {rs0_tag}"
    else:
        rs_note = ""
    meta_subtitle = (
        f"{ep_note}"
        f"Scenario: {cfg0['scenario_name']} ({cfg0['mode']}) · "
        f"Seed: {cfg0['seed']} · Fingerprint: {cfg0['workload_fingerprint']} · "
        f"Window: {p0['measure_seconds']}s{partial_note}{transport_note}{trace_note}{corpus_note} · "
        f"SLO: {slo_display}{sizing_note}{thinking_note}{rs_note}"
    )

    # Diagnostics & internals wrappers with anchor IDs
    internals_block = (
        f'<div id="internals">{"".join(flare_sections)}</div>'
        if flare_sections
        else ""
    )
    diag_inner = (
        "".join(extra_sections)
        + "".join(sanity_sections)
        + "".join(abort_sections)
        + "".join(checkpoint_sections)
    )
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
    if matrix_html:
        jump_items.append(("#matrix", "Matrix"))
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
    md_json = _safe_json_for_script(md_summary)
    has_flare_art = any((a.get("meta") or {}).get("engine_detected") == "flare" for a in artifacts)
    if has_flare_art:
        flare_primary_art = next(a for a in artifacts if (a.get("meta") or {}).get("engine_detected") == "flare")
        triage_md = format_maintainer_triage_markdown(flare_primary_art)
        triage_json = _safe_json_for_script(triage_md)
        triage_btn_html = '<button type="button" class="action-btn" id="tb-copy-triage" data-label="Copy Triage MD">Copy Triage MD</button>'
        triage_script_html = f'<script type="application/json" id="tb-triage-data">{triage_json}</script>'
    else:
        triage_btn_html = ""
        triage_script_html = ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{_esc(title)}</title>
<style>
{_REPORT_CSS}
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
        {triage_btn_html}
        <button type="button" class="action-btn" onclick="window.print()">Print / PDF</button>
      </div>
    </div>
    <div class="legend">{legend_html}</div>
    {notes_html}
  </header>

  {audit_html}

  {stress_html}

  {flare_rca_html}

  {knee_html}

  {matrix_html}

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
{triage_script_html}
<script>{_INLINE_JS}</script>
</body>
</html>
"""


def write_html_report(artifacts: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_html_report(artifacts), encoding="utf-8")


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _parse_utc_timestamp(raw: Any) -> datetime | None:
    text = str(raw or "").strip()
    if not text:
        return None
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _trend_ttfa_p50(primary: dict[str, Any]) -> float | None:
    r = primary.get("reasoning")
    if not isinstance(r, dict):
        return None
    if "reasoning_request_count" in r and int(r.get("reasoning_request_count") or 0) <= 0:
        return None
    ttfa = r.get("ttfa_ms")
    if isinstance(ttfa, dict):
        return _opt_float(ttfa.get("p50"))
    return None


def _extract_trend_points(artifacts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort artifacts chronologically by created_utc and extract per-run trend points."""

    def _sort_key(art: dict[str, Any]) -> tuple[int, float, str]:
        raw = str(art.get("created_utc") or "").strip()
        dt = _parse_utc_timestamp(raw)
        if dt is not None:
            return (0, dt.timestamp(), "")
        if raw:
            return (1, 0.0, raw)
        return (2, 0.0, "")

    ordered = sorted(artifacts, key=_sort_key)
    points: list[dict[str, Any]] = []
    for idx, art in enumerate(ordered, start=1):
        meta = art.get("meta") or {}
        cfg = art.get("config") or {}
        primary = art.get("primary") or {}
        tp = primary.get("throughput") or {}
        lat = primary.get("latency") or {}
        ttft = lat.get("ttft_ms") or {}
        stalls = lat.get("stalls") or {}
        comp = primary.get("comparability") or {}

        raw_utc = str(art.get("created_utc") or "").strip()
        dt = _parse_utc_timestamp(raw_utc)
        if dt is not None:
            x_time = dt.strftime("%m-%d %H:%M")
            time_utc = dt.strftime("%Y-%m-%d %H:%M")
        elif raw_utc:
            x_time = f"#{idx}"
            time_utc = raw_utc[:16].replace("T", " ")
        else:
            x_time = f"#{idx}"
            time_utc = "-"

        label = str(meta.get("label") or f"Run {idx}")
        x_tag = label if len(label) <= 14 else (label[:12] + "..")
        endpoint = format_endpoint_host(meta.get("base_url")) or str(meta.get("base_url") or "-")
        scenario = str(cfg.get("scenario_name") or "-")
        model = str(meta.get("model") or "-")
        fp = str(cfg.get("workload_fingerprint") or "-")
        rs_pt = _run_state_info(meta)

        points.append({
            "run_idx": idx,
            "created_utc": raw_utc,
            "time_utc": time_utc,
            "x_time": x_time,
            "x_tag": x_tag,
            "label": label,
            "endpoint": endpoint,
            "scenario": scenario,
            "model": model,
            "fp": fp,
            "run_state": rs_pt[0] if rs_pt is not None else "",
            "run_state_detail": rs_pt[1] if rs_pt is not None else "",
            "output_tok_s": _opt_float(tp.get("in_window_output_tok_s")),
            "prefill_tok_s": _opt_float(tp.get("in_window_prefill_tok_s")),
            "user_p50": _opt_float((tp.get("user_decode_tok_s") or {}).get("p50")),
            "ttft_p50": _opt_float(ttft.get("p50")),
            "ttft_p99": _opt_float(ttft.get("p99")),
            "ttfa_p50": _trend_ttfa_p50(primary),
            "stalled_pct": _opt_float(stalls.get("pct_decode_time_stalled_gt_250ms")),
            "slo_pct": _opt_float(tp.get("slo_goodput_pct")),
            "error_rate_pct": _opt_float(comp.get("error_rate_pct")),
            "sanity_clean_pct": _sanity_clean_pct(primary),
        })
    return points


def _trend_x_coords(n: int, pad_l: float, pw: float) -> list[float]:
    if n <= 0:
        return []
    if n == 1:
        return [pad_l + pw * 0.5]
    inset = min(24.0, pw * 0.06)
    span = max(1.0, pw - 2.0 * inset)
    return [pad_l + inset + (i / (n - 1)) * span for i in range(n)]


def _trend_x_tick_indices(n: int, max_ticks: int = 8) -> list[int]:
    if n <= max_ticks:
        return list(range(n))
    step = max(1, (n - 1 + max_ticks - 2) // (max_ticks - 1))
    idxs = list(range(0, n, step))
    if idxs[-1] != n - 1:
        if len(idxs) >= 2 and (n - 1 - idxs[-1]) < max(1, step // 2):
            idxs[-1] = n - 1
        else:
            idxs.append(n - 1)
    return idxs


def _svg_polyline_segments(
    xs: list[float],
    vals: list[float | None],
    sy_fn: Any,
) -> list[list[tuple[float, float]]]:
    segs: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []
    for x, v in zip(xs, vals):
        if v is None:
            if cur:
                segs.append(cur)
                cur = []
        else:
            cur.append((x, sy_fn(v)))
    if cur:
        segs.append(cur)
    return segs


def _append_trend_grid_and_x(
    parts: list[str],
    points: list[dict[str, Any]],
    xs: list[float],
    *,
    w: int,
    h: int,
    pad_l: int,
    pad_r: int,
    pad_t: int,
    ph: int,
    max_left: float,
    left_fmt: Any,
    max_right: float | None = None,
    right_fmt: Any = None,
    right_color: str = "#94a3b8",
) -> None:
    """Append horizontal gridlines, Y-axis labels, and 2-line X-axis run labels."""
    for i in range(5):
        frac = i / 4.0
        yy = pad_t + ph * (1.0 - frac)
        parts.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" stroke="#263144" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">'
            f'{_esc(left_fmt(max_left * frac))}</text>'
        )
        if max_right is not None and right_fmt is not None:
            parts.append(
                f'<text x="{w - pad_r + 8}" y="{yy + 4:.1f}" text-anchor="start" fill="{right_color}" font-size="10">'
                f'{_esc(right_fmt(max_right * frac))}</text>'
            )

    tick_idxs = _trend_x_tick_indices(len(points))
    for i in tick_idxs:
        xx = xs[i]
        pt = points[i]
        parts.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + ph}" stroke="#1e293b" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{pad_t + ph + 16}" text-anchor="middle" fill="#cbd5e1" font-size="10.5" font-weight="600">'
            f'{_esc(pt["x_time"])}</text>'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{pad_t + ph + 30}" text-anchor="middle" fill="#64748b" font-size="9.5">'
            f'{_esc(pt["x_tag"])}</text>'
        )


def _svg_trend_throughput_chart(points: list[dict[str, Any]]) -> str:
    """Chart 1: Output Throughput (left, solid sky-blue + area) & Prefill Throughput (right, dashed violet)."""
    w, h = 920, 275
    pad_l, pad_r, pad_t, pad_b = 64, 66, 30, 48
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    out_vals = [pt["output_tok_s"] for pt in points]
    pf_vals = [pt["prefill_tok_s"] for pt in points]
    max_out = max([v for v in out_vals if v is not None] or [10.0])
    max_out = max(10.0, max_out * 1.15)
    max_pf = max([v for v in pf_vals if v is not None] or [10.0])
    max_pf = max(10.0, max_pf * 1.15)

    xs = _trend_x_coords(len(points), float(pad_l), float(pw))

    def sy_out(v: float) -> float:
        return pad_t + ph - (max(0.0, v) / max_out) * ph

    def sy_pf(v: float) -> float:
        return pad_t + ph - (max(0.0, v) / max_pf) * ph

    parts = [
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Output and Prefill Throughput Trend">'
    ]
    _append_trend_grid_and_x(
        parts,
        points,
        xs,
        w=w,
        h=h,
        pad_l=pad_l,
        pad_r=pad_r,
        pad_t=pad_t,
        ph=ph,
        max_left=max_out,
        left_fmt=lambda v: f"{v:,.0f}",
        max_right=max_pf,
        right_fmt=lambda v: f"{v:,.0f}",
        right_color="#a78bfa",
    )

    # Hover bands behind series
    spans = _hover_band_spans(xs, float(pad_l), float(w - pad_r))
    tips: list[str] = []
    for i, (pt, (bx, bw)) in enumerate(zip(points, spans)):
        prev_out = points[i - 1]["output_tok_s"] if i > 0 else None
        d_prev = _delta_text(prev_out, pt["output_tok_s"]) if i > 0 else ""
        out_line = f"Output: {_fmt(pt['output_tok_s'], 1, ' tok/s')}" + (f" ({d_prev} vs prev)" if d_prev and d_prev != "-" else "")
        rs_tip = (
            f"State: {pt['run_state']}" + (f" ({pt['run_state_detail']})" if pt.get("run_state_detail") else "")
            if pt.get("run_state")
            else ""
        )
        tip = _tip_attr([
            f"Run #{pt['run_idx']} — {pt['label']}",
            f"Time: {pt['time_utc']} UTC" if pt["time_utc"] != "-" else "",
            rs_tip,
            out_line,
            f"Prefill: {_fmt(pt['prefill_tok_s'], 0, ' tok/s')}",
            f"{pt['endpoint']} · {pt['scenario']}",
        ])
        tips.append(tip)
        parts.append(
            f'<rect class="hover-band" x="{bx:.1f}" y="{pad_t}" width="{bw:.1f}" height="{ph}" '
            f'fill="#38bdf8" fill-opacity="0" data-tip="{tip}"/>'
        )

    # Output area + solid sky-blue line
    for seg in _svg_polyline_segments(xs, out_vals, sy_out):
        if len(seg) >= 2:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in seg)
            area = f"{seg[0][0]:.1f},{pad_t + ph:.1f} {poly} {seg[-1][0]:.1f},{pad_t + ph:.1f}"
            parts.append(f'<polygon points="{area}" fill="#38bdf8" fill-opacity="0.12" pointer-events="none"/>')
            parts.append(
                f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.4" stroke-linejoin="round" '
                f'stroke-linecap="round" points="{poly}" pointer-events="none"/>'
            )

    # Prefill dashed violet line
    for seg in _svg_polyline_segments(xs, pf_vals, sy_pf):
        if len(seg) >= 2:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in seg)
            parts.append(
                f'<polyline fill="none" stroke="#a78bfa" stroke-width="2.0" stroke-dasharray="5 3" '
                f'stroke-linejoin="round" points="{poly}" pointer-events="none"/>'
            )

    # Data circles
    r_main = "5.5" if len(points) == 1 else "4.4"
    r_sec = "4.8" if len(points) == 1 else "3.8"
    for x, pt, tip in zip(xs, points, tips):
        if pt["prefill_tok_s"] is not None:
            yp = sy_pf(pt["prefill_tok_s"])
            parts.append(
                f'<circle class="chart-pt" cx="{x:.1f}" cy="{yp:.1f}" r="{r_sec}" '
                f'fill="#a78bfa" stroke="#0b1120" stroke-width="1.3" data-tip="{tip}"/>'
            )
        if pt["output_tok_s"] is not None:
            yo = sy_out(pt["output_tok_s"])
            parts.append(
                f'<circle class="chart-pt" cx="{x:.1f}" cy="{yo:.1f}" r="{r_main}" '
                f'fill="#38bdf8" stroke="#0b1120" stroke-width="1.5" data-tip="{tip}"/>'
            )
            if len(points) == 1:
                parts.append(
                    f'<text x="{x:.1f}" y="{max(pad_t + 12, yo - 10):.1f}" text-anchor="middle" '
                    f'fill="#e2e8f0" font-size="11" font-weight="600">{_fmt(pt["output_tok_s"], 1, " tok/s")}</text>'
                )

    parts.append(
        f'<text x="{pad_l}" y="16" fill="#cbd5e1" font-size="11" font-weight="600">'
        f'Output Throughput (tok/s, sky-blue solid, left) &amp; Prefill Throughput (tok/s, violet dashed, right)</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_trend_interactivity_slo_chart(points: list[dict[str, Any]]) -> str:
    """Chart 2: Per-User Speed p50 (left, emerald solid) & SLO Goodput % (right, amber dashed 0-100%)."""
    w, h = 920, 275
    pad_l, pad_r, pad_t, pad_b = 64, 58, 30, 48
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    usr_vals = [pt["user_p50"] for pt in points]
    slo_vals = [pt["slo_pct"] for pt in points]
    max_usr = max([v for v in usr_vals if v is not None] or [10.0])
    max_usr = max(10.0, max_usr * 1.15)

    xs = _trend_x_coords(len(points), float(pad_l), float(pw))

    def sy_usr(v: float) -> float:
        return pad_t + ph - (max(0.0, v) / max_usr) * ph

    def sy_slo(v: float) -> float:
        return pad_t + ph - (min(100.0, max(0.0, v)) / 100.0) * ph

    parts = [
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Per-User Speed and SLO Goodput Trend">'
    ]
    _append_trend_grid_and_x(
        parts,
        points,
        xs,
        w=w,
        h=h,
        pad_l=pad_l,
        pad_r=pad_r,
        pad_t=pad_t,
        ph=ph,
        max_left=max_usr,
        left_fmt=lambda v: f"{v:,.1f}" if max_usr < 20.0 else f"{v:,.0f}",
        max_right=100.0,
        right_fmt=lambda v: f"{v:.0f}%",
        right_color="#facc15",
    )

    spans = _hover_band_spans(xs, float(pad_l), float(w - pad_r))
    tips: list[str] = []
    for pt, (bx, bw) in zip(points, spans):
        tip = _tip_attr([
            f"Run #{pt['run_idx']} — {pt['label']}",
            f"Time: {pt['time_utc']} UTC" if pt["time_utc"] != "-" else "",
            f"Per-User Speed p50: {_fmt(pt['user_p50'], 1, ' tok/s')}",
            f"SLO Goodput: {_fmt(pt['slo_pct'], 1, '%')}",
        ])
        tips.append(tip)
        parts.append(
            f'<rect class="hover-band" x="{bx:.1f}" y="{pad_t}" width="{bw:.1f}" height="{ph}" '
            f'fill="#34d399" fill-opacity="0" data-tip="{tip}"/>'
        )

    for seg in _svg_polyline_segments(xs, usr_vals, sy_usr):
        if len(seg) >= 2:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in seg)
            area = f"{seg[0][0]:.1f},{pad_t + ph:.1f} {poly} {seg[-1][0]:.1f},{pad_t + ph:.1f}"
            parts.append(f'<polygon points="{area}" fill="#34d399" fill-opacity="0.10" pointer-events="none"/>')
            parts.append(
                f'<polyline fill="none" stroke="#34d399" stroke-width="2.4" stroke-linejoin="round" '
                f'stroke-linecap="round" points="{poly}" pointer-events="none"/>'
            )

    for seg in _svg_polyline_segments(xs, slo_vals, sy_slo):
        if len(seg) >= 2:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in seg)
            parts.append(
                f'<polyline fill="none" stroke="#facc15" stroke-width="2.0" stroke-dasharray="5 3" '
                f'stroke-linejoin="round" points="{poly}" pointer-events="none"/>'
            )

    r_main = "5.5" if len(points) == 1 else "4.4"
    r_sec = "4.8" if len(points) == 1 else "3.8"
    for x, pt, tip in zip(xs, points, tips):
        if pt["slo_pct"] is not None:
            ys = sy_slo(pt["slo_pct"])
            parts.append(
                f'<circle class="chart-pt" cx="{x:.1f}" cy="{ys:.1f}" r="{r_sec}" '
                f'fill="#facc15" stroke="#0b1120" stroke-width="1.3" data-tip="{tip}"/>'
            )
        if pt["user_p50"] is not None:
            yu = sy_usr(pt["user_p50"])
            parts.append(
                f'<circle class="chart-pt" cx="{x:.1f}" cy="{yu:.1f}" r="{r_main}" '
                f'fill="#34d399" stroke="#0b1120" stroke-width="1.5" data-tip="{tip}"/>'
            )
            if len(points) == 1:
                parts.append(
                    f'<text x="{x:.1f}" y="{max(pad_t + 12, yu - 10):.1f}" text-anchor="middle" '
                    f'fill="#e2e8f0" font-size="11" font-weight="600">{_fmt(pt["user_p50"], 1, " tok/s")}</text>'
                )

    parts.append(
        f'<text x="{pad_l}" y="16" fill="#cbd5e1" font-size="11" font-weight="600">'
        f'Per-User Speed p50 (tok/s, emerald solid, left) &amp; SLO Goodput (%, amber dashed, right)</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_trend_latency_chart(points: list[dict[str, Any]]) -> str:
    """Chart 3: TTFT p50 (cyan solid), TTFT p99 (orange solid), and optional TTFA p50 (magenta dashed)."""
    w, h = 920, 275
    pad_l, pad_r, pad_t, pad_b = 68, 28, 30, 48
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    p50_vals = [pt["ttft_p50"] for pt in points]
    p99_vals = [pt["ttft_p99"] for pt in points]
    ttfa_vals = [pt["ttfa_p50"] for pt in points]
    has_ttfa = any(v is not None for v in ttfa_vals)

    all_ms = [v for v in p50_vals + p99_vals + (ttfa_vals if has_ttfa else []) if v is not None]
    max_ms = max(10.0, (max(all_ms) if all_ms else 10.0) * 1.15)

    xs = _trend_x_coords(len(points), float(pad_l), float(pw))

    def sy_ms(v: float) -> float:
        return pad_t + ph - (max(0.0, v) / max_ms) * ph

    parts = [
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="TTFT and TTFA Latency Trend">'
    ]
    _append_trend_grid_and_x(
        parts,
        points,
        xs,
        w=w,
        h=h,
        pad_l=pad_l,
        pad_r=pad_r,
        pad_t=pad_t,
        ph=ph,
        max_left=max_ms,
        left_fmt=lambda v: f"{v:,.0f}ms",
    )

    spans = _hover_band_spans(xs, float(pad_l), float(w - pad_r))
    tips: list[str] = []
    for pt, (bx, bw) in zip(points, spans):
        tip_lines = [
            f"Run #{pt['run_idx']} — {pt['label']}",
            f"Time: {pt['time_utc']} UTC" if pt["time_utc"] != "-" else "",
            f"TTFT p50: {_fmt(pt['ttft_p50'], 1, ' ms')}",
            f"TTFT p99: {_fmt(pt['ttft_p99'], 1, ' ms')}",
        ]
        if has_ttfa:
            tip_lines.append(f"TTFA p50: {_fmt(pt['ttfa_p50'], 1, ' ms')}")
        tip = _tip_attr(tip_lines)
        tips.append(tip)
        parts.append(
            f'<rect class="hover-band" x="{bx:.1f}" y="{pad_t}" width="{bw:.1f}" height="{ph}" '
            f'fill="#f97316" fill-opacity="0" data-tip="{tip}"/>'
        )

    for seg in _svg_polyline_segments(xs, p99_vals, sy_ms):
        if len(seg) >= 2:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in seg)
            parts.append(
                f'<polyline fill="none" stroke="#f97316" stroke-width="2.4" stroke-linejoin="round" '
                f'stroke-linecap="round" points="{poly}" pointer-events="none"/>'
            )

    for seg in _svg_polyline_segments(xs, p50_vals, sy_ms):
        if len(seg) >= 2:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in seg)
            parts.append(
                f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.2" stroke-linejoin="round" '
                f'stroke-linecap="round" points="{poly}" pointer-events="none"/>'
            )

    if has_ttfa:
        for seg in _svg_polyline_segments(xs, ttfa_vals, sy_ms):
            if len(seg) >= 2:
                poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in seg)
                parts.append(
                    f'<polyline fill="none" stroke="#e879f9" stroke-width="2.0" stroke-dasharray="5 3" '
                    f'stroke-linejoin="round" points="{poly}" pointer-events="none"/>'
                )

    r_dot = "5.2" if len(points) == 1 else "4.2"
    for x, pt, tip in zip(xs, points, tips):
        if pt["ttft_p99"] is not None:
            y99 = sy_ms(pt["ttft_p99"])
            parts.append(
                f'<circle class="chart-pt" cx="{x:.1f}" cy="{y99:.1f}" r="{r_dot}" '
                f'fill="#f97316" stroke="#0b1120" stroke-width="1.4" data-tip="{tip}"/>'
            )
        if pt["ttft_p50"] is not None:
            y50 = sy_ms(pt["ttft_p50"])
            parts.append(
                f'<circle class="chart-pt" cx="{x:.1f}" cy="{y50:.1f}" r="{r_dot}" '
                f'fill="#38bdf8" stroke="#0b1120" stroke-width="1.4" data-tip="{tip}"/>'
            )
        if has_ttfa and pt["ttfa_p50"] is not None:
            ya = sy_ms(pt["ttfa_p50"])
            parts.append(
                f'<circle class="chart-pt" cx="{x:.1f}" cy="{ya:.1f}" r="{r_dot}" '
                f'fill="#e879f9" stroke="#0b1120" stroke-width="1.4" data-tip="{tip}"/>'
            )

    title_txt = (
        "TTFT p50 (cyan solid) · TTFT p99 (orange solid) · TTFA p50 (magenta dashed) [ms]"
        if has_ttfa
        else "TTFT p50 (cyan solid) · TTFT p99 (orange solid) [ms]"
    )
    parts.append(
        f'<text x="{pad_l}" y="16" fill="#cbd5e1" font-size="11" font-weight="600">{_esc(title_txt)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_trend_reliability_chart(points: list[dict[str, Any]]) -> str:
    """Chart 4: Decode Time Stalled >250ms (%) (coral bars/line) & Error Rate (%) (red line)."""
    w, h = 920, 265
    pad_l, pad_r, pad_t, pad_b = 64, 28, 30, 48
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    st_vals = [pt["stalled_pct"] for pt in points]
    err_vals = [pt["error_rate_pct"] for pt in points]
    all_pct = [v for v in st_vals + err_vals if v is not None]
    max_pct = min(100.0, max(5.0, (max(all_pct) if all_pct else 0.0) * 1.2))

    xs = _trend_x_coords(len(points), float(pad_l), float(pw))

    def sy_pct(v: float) -> float:
        return pad_t + ph - (min(max_pct, max(0.0, v)) / max_pct) * ph

    parts = [
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Decode Stalls and Error Rate Trend">'
    ]
    _append_trend_grid_and_x(
        parts,
        points,
        xs,
        w=w,
        h=h,
        pad_l=pad_l,
        pad_r=pad_r,
        pad_t=pad_t,
        ph=ph,
        max_left=max_pct,
        left_fmt=lambda v: f"{v:.1f}%" if max_pct < 10.0 else f"{v:.0f}%",
    )

    spans = _hover_band_spans(xs, float(pad_l), float(w - pad_r))
    tips: list[str] = []
    for pt, (bx, bw) in zip(points, spans):
        tip_lines = [
            f"Run #{pt['run_idx']} — {pt['label']}",
            f"Time: {pt['time_utc']} UTC" if pt["time_utc"] != "-" else "",
            f"Decode Stalled >250ms: {_fmt(pt['stalled_pct'], 1, '%')}",
            f"Error Rate: {_fmt(pt['error_rate_pct'], 2, '%')}",
        ]
        if pt["sanity_clean_pct"] is not None:
            tip_lines.append(f"Sanity Clean: {_fmt(pt['sanity_clean_pct'], 1, '%')}")
        tip = _tip_attr(tip_lines)
        tips.append(tip)
        parts.append(
            f'<rect class="hover-band" x="{bx:.1f}" y="{pad_t}" width="{bw:.1f}" height="{ph}" '
            f'fill="#fb7185" fill-opacity="0" data-tip="{tip}"/>'
        )

    # Coral bars for Decode Time Stalled >250ms (%)
    bar_w = min(28.0, max(6.0, (pw / max(1, len(points))) * 0.34))
    for x, pt, tip in zip(xs, points, tips):
        st = pt["stalled_pct"]
        if st is not None and st > 0.0:
            yy = sy_pct(st)
            bh = max(2.0, (pad_t + ph) - yy)
            parts.append(
                f'<rect x="{x - bar_w / 2.0:.1f}" y="{yy:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="2.5" '
                f'fill="#fb7185" fill-opacity="0.35" stroke="#fb7185" stroke-opacity="0.8" stroke-width="1" data-tip="{tip}"/>'
            )

    # Coral trend line over stall bars
    for seg in _svg_polyline_segments(xs, st_vals, sy_pct):
        if len(seg) >= 2:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in seg)
            parts.append(
                f'<polyline fill="none" stroke="#fb7185" stroke-width="2.0" stroke-linejoin="round" '
                f'points="{poly}" pointer-events="none"/>'
            )

    # Red Error Rate line
    for seg in _svg_polyline_segments(xs, err_vals, sy_pct):
        if len(seg) >= 2:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in seg)
            parts.append(
                f'<polyline fill="none" stroke="#ef4444" stroke-width="2.2" stroke-linejoin="round" '
                f'points="{poly}" pointer-events="none"/>'
            )

    r_dot = "5.0" if len(points) == 1 else "4.0"
    for x, pt, tip in zip(xs, points, tips):
        if pt["stalled_pct"] is not None:
            ys = sy_pct(pt["stalled_pct"])
            parts.append(
                f'<circle class="chart-pt" cx="{x:.1f}" cy="{ys:.1f}" r="{r_dot}" '
                f'fill="#fb7185" stroke="#0b1120" stroke-width="1.3" data-tip="{tip}"/>'
            )
        if pt["error_rate_pct"] is not None:
            ye = sy_pct(pt["error_rate_pct"])
            parts.append(
                f'<circle class="chart-pt" cx="{x:.1f}" cy="{ye:.1f}" r="{r_dot}" '
                f'fill="#ef4444" stroke="#0b1120" stroke-width="1.3" data-tip="{tip}"/>'
            )

    parts.append(
        f'<text x="{pad_l}" y="16" fill="#cbd5e1" font-size="11" font-weight="600">'
        f'Decode Time Stalled &gt;250ms (%, coral bars/line) &amp; Error Rate (%, red line)</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _build_trend_markdown_summary(
    points: list[dict[str, Any]],
    title: str,
    meta_subtitle: str,
) -> str:
    """Build a GFM trend ledger table for Copy Markdown."""
    cols = [
        "#",
        "Time (UTC)",
        "Label",
        "Endpoint",
        "Scenario",
        "Output/s",
        "Δ Prev",
        "User p50",
        "TTFT p50",
        "TTFT p99",
        "Stalls%",
        "SLO%",
        "Sanity%",
        "fp",
    ]
    aligns = ["---:", "---", "---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---"]
    lines = [
        f"### {title}",
        "",
        meta_subtitle,
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for i, pt in enumerate(points):
        prev_out = points[i - 1]["output_tok_s"] if i > 0 else None
        d_prev = _delta_text(prev_out, pt["output_tok_s"]) if i > 0 else "-"
        row = [
            str(pt["run_idx"]),
            _md_cell(pt["time_utc"]),
            _md_cell(pt["label"]),
            _md_cell(pt["endpoint"]),
            _md_cell(pt["scenario"]),
            _fmt(pt["output_tok_s"], 1),
            d_prev,
            _fmt(pt["user_p50"], 1),
            _fmt(pt["ttft_p50"], 1, "ms"),
            _fmt(pt["ttft_p99"], 1, "ms"),
            _fmt(pt["stalled_pct"], 1, "%"),
            _fmt(pt["slo_pct"], 1, "%"),
            _fmt(pt["sanity_clean_pct"], 1, "%"),
            _md_cell(pt["fp"]),
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def render_trend_html_report(artifacts: list[dict[str, Any]], *, title: str | None = None) -> str:
    """Render a standalone zero-CDN HTML historical trend dashboard across 1+ benchmark artifacts."""
    if not artifacts:
        raise ValueError("render_trend_html_report requires at least 1 artifact")

    points = _extract_trend_points(artifacts)
    n = len(points)
    first = points[0]
    latest = points[-1]

    # Resolve unique scenarios & models preserving order
    scenarios: list[str] = []
    models: list[str] = []
    for pt in points:
        if pt["scenario"] and pt["scenario"] != "-" and pt["scenario"] not in scenarios:
            scenarios.append(pt["scenario"])
        if pt["model"] and pt["model"] != "-" and pt["model"] not in models:
            models.append(pt["model"])

    run_word = "run" if n == 1 else "runs"
    if title is None:
        if len(scenarios) == 1:
            scen_disp = scenarios[0]
        elif len(scenarios) > 1:
            extra_s = "…" if len(scenarios) > 2 else ""
            scen_disp = ", ".join(scenarios[:2]) + extra_s
        else:
            scen_disp = "benchmark"
        resolved_title = f"tokbench Trend — {scen_disp} ({n} {run_word})"
    else:
        resolved_title = title

    times = [pt["time_utc"] for pt in points if pt["time_utc"] != "-"]
    sub_parts: list[str] = []
    if len(times) >= 2 and times[0] != times[-1]:
        sub_parts.append(f"Span: {times[0]} → {times[-1]} UTC")
    elif times:
        sub_parts.append(f"Time: {times[0]} UTC")
    if models:
        m_lbl = "Model" if len(models) == 1 else "Models"
        sub_parts.append(f"{m_lbl}: {', '.join(models)}")
    if scenarios:
        s_lbl = "Scenario" if len(scenarios) == 1 else "Scenarios"
        sub_parts.append(f"{s_lbl}: {', '.join(scenarios)}")
    sub_parts.append(f"Runs: {n}")
    meta_subtitle = " · ".join(sub_parts)

    # Trend Headline KPI Grid comparing Latest Run vs Run 1
    def _trend_kpi(
        label: str,
        cur_val: float | None,
        base_val: float | None,
        *,
        digits: int = 1,
        suffix: str = "",
        lower_is_better: bool = False,
    ) -> str:
        badge = _delta_badge(base_val, cur_val, lower_is_better=lower_is_better) if n >= 2 else ""
        base_sub = (
            f'<div class="muted" style="font-size:11px;margin-top:4px">Run 1: {_fmt(base_val, digits, suffix)}</div>'
            if n >= 2 and base_val is not None
            else ""
        )
        return (
            f'<div class="kpi"><div class="kpi-label">{_esc(label)} {badge}</div>'
            f'<div class="kpi-val">{_fmt(cur_val, digits, suffix)}</div>{base_sub}</div>'
        )

    out_nums = [pt["output_tok_s"] for pt in points if pt["output_tok_s"] is not None]
    if out_nums:
        spread_sub = (
            f'<div class="muted" style="font-size:11px;margin-top:4px">'
            f'Output: {_fmt(min(out_nums), 1)}–{_fmt(max(out_nums), 1)} tok/s</div>'
        )
    else:
        spread_sub = ""

    kpi_tiles = [
        _trend_kpi("Latest Output tok/s", latest["output_tok_s"], first["output_tok_s"], digits=1, suffix=" tok/s"),
        _trend_kpi("Latest Per-User p50", latest["user_p50"], first["user_p50"], digits=1, suffix=" tok/s"),
        _trend_kpi("Latest TTFT p99", latest["ttft_p99"], first["ttft_p99"], digits=1, suffix=" ms", lower_is_better=True),
        _trend_kpi("Latest Decode Stalls", latest["stalled_pct"], first["stalled_pct"], digits=1, suffix="%", lower_is_better=True),
        _trend_kpi("Latest SLO Goodput", latest["slo_pct"], first["slo_pct"], digits=1, suffix="%"),
        (
            f'<div class="kpi"><div class="kpi-label">Runs Tracked</div>'
            f'<div class="kpi-val">{_fmt(n, 0)}</div>{spread_sub}</div>'
        ),
    ]

    # Chronological Run Ledger Table rows
    ledger_rows: list[str] = []
    for i, pt in enumerate(points):
        if i == 0:
            delta_td = '<span class="muted">-</span>'
        else:
            badge_prev = _delta_badge(points[i - 1]["output_tok_s"], pt["output_tok_s"], lower_is_better=False)
            delta_td = badge_prev if badge_prev else '<span class="muted">-</span>'
        rs_tag_pt = str(pt.get("run_state") or "")
        if rs_tag_pt in ("COLD", "WARM"):
            rs_cls_pt = "state-cold" if rs_tag_pt == "COLD" else "state-warm"
            rs_det_pt = str(pt.get("run_state_detail") or "")
            rs_title_pt = f' title="{_esc(rs_det_pt)}"' if rs_det_pt else ""
            rs_badge_td = f' <span class="state-badge {rs_cls_pt}"{rs_title_pt}>{_esc(rs_tag_pt)}</span>'
        else:
            rs_badge_td = ""
        ledger_rows.append(
            f"<tr>"
            f"<td>{pt['run_idx']}</td>"
            f'<td class="tl">{_esc(pt["time_utc"])}</td>'
            f'<td class="tl"><strong>{_esc(pt["label"])}</strong>{rs_badge_td}</td>'
            f'<td class="tl">{_esc(pt["endpoint"])}</td>'
            f'<td class="tl">{_esc(pt["scenario"])}</td>'
            f"<td>{_fmt(pt['output_tok_s'], 1)}</td>"
            f"<td>{delta_td}</td>"
            f"<td>{_fmt(pt['user_p50'], 1)}</td>"
            f"<td>{_fmt(pt['ttft_p50'], 1, 'ms')}</td>"
            f"<td>{_fmt(pt['ttft_p99'], 1, 'ms')}</td>"
            f"<td>{_fmt(pt['stalled_pct'], 1, '%')}</td>"
            f"<td>{_fmt(pt['slo_pct'], 1, '%')}</td>"
            f"<td>{_fmt(pt['sanity_clean_pct'], 1, '%')}</td>"
            f"<td><code>{_esc(pt['fp'])}</code></td>"
            f"</tr>"
        )

    jump_items = [
        ("#summary", "Summary"),
        ("#throughput", "Throughput"),
        ("#latency", "Latency"),
        ("#reliability", "Reliability"),
        ("#ledger", "Run Ledger"),
    ]
    jump_pills_html = "".join(
        f'<a class="jump-pill" href="{href}">{_esc(lbl)}</a>'
        for href, lbl in jump_items
    )

    md_summary = _build_trend_markdown_summary(points, resolved_title, meta_subtitle)
    md_json = _safe_json_for_script(md_summary)

    chart_throughput = _svg_trend_throughput_chart(points)
    chart_interactivity = _svg_trend_interactivity_slo_chart(points)
    chart_latency = _svg_trend_latency_chart(points)
    chart_reliability = _svg_trend_reliability_chart(points)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{_esc(resolved_title)}</title>
<style>
{_REPORT_CSS}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{_esc(resolved_title)}</h1>
    <div class="sub">{_esc(meta_subtitle)}</div>
    <div class="action-bar">
      <nav class="jump-pills" aria-label="Trend report sections">{jump_pills_html}</nav>
      <div class="action-btns">
        <button type="button" class="action-btn" id="tb-copy-md" data-label="Copy Markdown">Copy Markdown</button>
        <button type="button" class="action-btn" onclick="window.print()">Print / PDF</button>
      </div>
    </div>
  </header>

  <div id="summary" class="kpi-grid">{"".join(kpi_tiles)}</div>

  <div id="throughput">
    <section class="card">
      <h2>Output &amp; Prefill Throughput Trend</h2>
      {chart_throughput}
    </section>

    <section class="card">
      <h2>Per-User Speed p50 &amp; SLO Goodput Trend</h2>
      {chart_interactivity}
    </section>
  </div>

  <section id="latency" class="card">
    <h2>TTFT &amp; Time-to-First-Answer Latency Trend</h2>
    {chart_latency}
  </section>

  <section id="reliability" class="card">
    <h2>Decode Stalls &amp; Error Rate Trend</h2>
    {chart_reliability}
  </section>

  <section id="ledger" class="card">
    <h2>Chronological Run Ledger</h2>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th class="tl">Time (UTC)</th>
            <th class="tl">Label</th>
            <th class="tl">Endpoint</th>
            <th class="tl">Scenario</th>
            <th>Output/s</th>
            <th>&Delta; Prev</th>
            <th>User p50</th>
            <th>TTFT p50</th>
            <th>TTFT p99</th>
            <th>Stalls%</th>
            <th>SLO%</th>
            <th>Sanity%</th>
            <th>fp</th>
          </tr>
        </thead>
        <tbody>{"".join(ledger_rows)}</tbody>
      </table>
    </div>
  </section>

  <footer>Generated by tokbench (zero-CDN standalone HTML trend dashboard)</footer>
</div>
<div id="tb-tip" class="tb-tip" hidden></div>
<script type="application/json" id="tb-md-data">{md_json}</script>
<script>{_INLINE_JS}</script>
</body>
</html>
"""


def write_trend_html_report(
    artifacts: list[dict[str, Any]],
    output_path: str | Path,
    *,
    title: str | None = None,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_trend_html_report(artifacts, title=title), encoding="utf-8")
    return out
