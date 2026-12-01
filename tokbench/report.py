"""Self-contained, zero-CDN HTML visual report generator for single & side-by-side runs."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from .compare import audit_comparability
from .telemetry import flare_kv_stats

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

    show = canary is not None or (
        sanity is not None and ((clean_pct is not None and clean_pct < 100.0) or json_checked > 0 or json_trunc > 0)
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
    for idx, a in enumerate(artifacts):
        color = _PALETTE[idx % len(_PALETTE)]
        tl = a["primary"].get("timeline") or []
        if not tl:
            continue
        if len(tl) == 1:
            parts.append(f'<circle cx="{sx(tl[0]["t_s"]):.1f}" cy="{sy(tl[0]["output_tok_s"]):.1f}" r="4" fill="{color}"/>')
        else:
            pts_tok = " ".join(f"{sx(pt['t_s']):.1f},{sy(pt['output_tok_s']):.1f}" for pt in tl)
            pts_act = " ".join(f"{sx(pt['t_s']):.1f},{sy_c(pt['active_requests']):.1f}" for pt in tl)
            if len(artifacts) == 1:
                area = f"{sx(tl[0]['t_s']):.1f},{pad_t + ph:.1f} {pts_tok} {sx(tl[-1]['t_s']):.1f},{pad_t + ph:.1f}"
                parts.append(f'<polygon points="{area}" fill="{color}" fill-opacity="0.12"/>')
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.3" stroke-dasharray="4 3" stroke-opacity="0.55" points="{pts_act}"/>')
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="{pts_tok}"/>')

    parts.append(f'<text x="{pad_l}" y="14" fill="#cbd5e1" font-size="11" font-weight="600">Output tok/s (solid) &amp; Active In-Flight Concurrency (dashed)</text>')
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
            p50 = (cd.get("ttft_ms") or {}).get("p50")
            p99 = (cd.get("ttft_ms") or {}).get("p99")
            bx = start_x + ai * bar_slot + 2
            bw = max(6.0, bar_slot - 6)
            if p99 is not None:
                y99 = sy(p99)
                h99 = max(1.0, (pad_t + ph) - y99)
                parts.append(f'<rect x="{bx:.1f}" y="{y99:.1f}" width="{bw:.1f}" height="{h99:.1f}" rx="3" fill="{color}" fill-opacity="0.32" stroke="{color}" stroke-width="1"/>')
                parts.append(f'<text x="{bx + bw / 2:.1f}" y="{max(pad_t + 10, y99 - 4):.1f}" text-anchor="middle" fill="#cbd5e1" font-size="9">{p99:.0f}</text>')
            if p50 is not None:
                y50 = sy(p50)
                h50 = max(1.0, (pad_t + ph) - y50)
                parts.append(f'<rect x="{bx:.1f}" y="{y50:.1f}" width="{bw:.1f}" height="{h50:.1f}" rx="3" fill="{color}" fill-opacity="0.92"/>')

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
    max_pct = 10.0
    using_burst = False
    for a in artifacts:
        b_hist = a["primary"]["latency"].get("burst_gap_histogram")
        if b_hist and sum(b_hist.values()) > 0:
            hist = b_hist
            using_burst = True
        else:
            hist = a["primary"]["latency"].get("itl_histogram") or {}
        total = max(1, sum(hist.values()))
        vals = [hist.get(k, 0) / total * 100.0 for k, _ in buckets]
        max_pct = max(max_pct, max(vals))
        pct_series.append(vals)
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
        parts.append(f'<text x="{cx:.1f}" y="{h - 14}" text-anchor="middle" fill="#cbd5e1" font-size="11">{blabel}</text>')
        start_x = cx - (bar_slot * len(artifacts)) / 2.0
        for ai, vals in enumerate(pct_series):
            color = _PALETTE[ai % len(_PALETTE)]
            v = vals[bi]
            bx = start_x + ai * bar_slot + 1.5
            bw = max(5.0, bar_slot - 3)
            yy = sy(v)
            bh = max(0.0, (pad_t + ph) - yy)
            if bh > 0.5:
                parts.append(f'<rect x="{bx:.1f}" y="{yy:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{color}" fill-opacity="0.88"/>')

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
        parts.append(f'<circle cx="{sx(s0["t_s"]):.1f}" cy="{sy_s(s0["data"].get("active", 0)):.1f}" r="4" fill="{color}"/>')
        parts.append(f'<circle cx="{sx(s0["t_s"]):.1f}" cy="{sy_pct(kv0):.1f}" r="4" fill="#a78bfa"/>')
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
    parts.append(f'<text x="{pad_l}" y="15" fill="#cbd5e1" font-size="11" font-weight="600">Helios Internals — Active Slots (blue), Pending Queue (red), Allocated KV Pool % (purple dashed)</text>')
    parts.append("</svg>")
    return "\n".join(parts)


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
    kpis_html = "".join(
        kpi_card(lbl, *extract_all(fn), digits=d, suffix=s, lower_is_better=lib, caption=cap)
        for lbl, fn, d, s, lib, cap in kpi_specs
    )

    # Multi-repeat summary sections (when --repeats or --discard-first was used)
    repeat_sections = [sec for a in artifacts if (sec := _render_repeats_section(a))]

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
    if any(_sanity_clean_pct(a["primary"]) is not None for a in artifacts):
        table_metrics.append(("Sanity clean %", _sanity_clean_pct, 1, "%", False))
    if any(_sanity_json_pct(a["primary"]) is not None for a in artifacts):
        table_metrics.append(("JSON valid %", _sanity_json_pct, 1, "%", False))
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
    meta_subtitle = (
        f"Scenario: {cfg0['scenario_name']} ({cfg0['mode']}) · "
        f"Seed: {cfg0['seed']} · Fingerprint: {cfg0['workload_fingerprint']} · "
        f"Window: {p0['measure_seconds']}s{partial_note}{transport_note}{trace_note}{corpus_note} · "
        f"SLO: {slo_display}"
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
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.45;
  }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  header {{ margin-bottom: 18px; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; font-weight: 700; letter-spacing: -0.01em; }}
  h2 {{ margin: 0 0 12px; font-size: 15px; font-weight: 600; color: #f8fafc; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 12px; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 10px; }}
  .legend-pill {{
    display: inline-flex; align-items: center; gap: 7px; padding: 5px 10px;
    background: #162033; border: 1px solid #26354d; border-radius: 999px; font-size: 12px;
  }}
  .meta-notes {{ margin-top: 8px; font-size: 12px; color: var(--muted); display: flex; flex-direction: column; gap: 4px; }}
  .meta-note strong {{ color: #cbd5e1; }}
  .swatch, .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; }}
  .dot {{ width: 8px; height: 8px; margin-right: 6px; }}
  .muted {{ color: var(--muted); }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 16px 18px; margin-bottom: 16px;
  }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 16px;
  }}
  .kpi-grid-sm {{ grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); }}
  .kpi {{
    background: #141e31; border: 1px solid #223047; border-radius: 8px; padding: 12px 14px;
  }}
  .kpi-label {{ font-size: 12px; color: var(--muted); margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; }}
  .kpi-val {{ font-size: 22px; font-weight: 700; color: #f8fafc; }}
  .kpi-pair {{ display: flex; flex-direction: column; gap: 3px; font-size: 16px; }}
  .delta-badge {{ font-size: 11px; font-weight: 700; padding: 2px 6px; border-radius: 5px; }}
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
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 10px; text-align: right; border-bottom: 1px solid #1e293b; }}
  th:first-child, td:first-child {{ text-align: left; color: #cbd5e1; }}
  th {{ color: #94a3b8; font-weight: 600; font-size: 12px; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; color: #cbd5e1; }}
  footer {{ text-align: center; color: #64748b; font-size: 11px; margin-top: 20px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{_esc(title)}</h1>
    <div class="sub">{_esc(meta_subtitle)}</div>
    <div class="legend">{legend_html}</div>
    {notes_html}
  </header>

  {audit_html}

  <div class="kpi-grid">{kpis_html}</div>

  {"".join(repeat_sections)}

  <section class="card">
    <h2>Steady-State Throughput &amp; Active Concurrency Timeline</h2>
    {_svg_timeline_chart(artifacts)}
  </section>

  <section class="card">
    <h2>Per-Traffic-Class TTFT Breakdown</h2>
    {_svg_class_ttft_chart(artifacts)}
  </section>

  <section class="card">
    <h2>Inter-Token Latency &amp; Decode Stalls</h2>
    {_svg_itl_histogram(artifacts)}
  </section>

  {"".join(extra_sections)}

  {"".join(sanity_sections)}

  {"".join(flare_sections)}

  {"".join(checkpoint_sections)}

  <section class="card">
    <h2>Detailed Summary Metrics</h2>
    <table>
      <thead><tr><th>Metric</th>{th_cols}</tr></thead>
      <tbody>{"".join(tr_rows)}</tbody>
    </table>
  </section>

  <footer>Generated by tokbench (zero-CDN standalone HTML report)</footer>
</div>
</body>
</html>
"""


def write_html_report(artifacts: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_html_report(artifacts), encoding="utf-8")
