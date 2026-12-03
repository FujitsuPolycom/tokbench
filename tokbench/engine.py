"""Execution engine supporting closed-loop, open-loop, sweep, and full-diagnostic suite modes."""

from __future__ import annotations

import concurrent.futures
import copy
import hashlib
import json
import math
import os
import platform
import random
import re
import socket
import statistics
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

from . import SCHEMA_VERSION, __version__
from .client import OpenAISSEClient, RequestRecord
from .corpus import (
    CHARS_PER_TOKEN,
    DeterministicPromptFactory,
    GeneratedRequest,
    make_calibration_request,
    measure_request_prompt_chars,
)
from .flare_diag import build_flare_suite_synthesis
from .sanity import evaluate_canary_pair, run_canary_suite, summarize_sanity
from .scenarios import assign_lanes, format_context_label
from .stress import (
    ChaosSamplingFuzzer,
    build_auto_sized_stress_plan,
    evaluate_stress_survival,
    resolve_sampling_bounds,
)
from .telemetry import (
    TelemetrySidecar,
    capture_post_drain_health,
    capture_pre_run_state,
    discover_model,
    fetch_flare_prom_snapshot,
    flare_kv_stats,
    parse_prometheus_text,
)
from .tui import LiveMonitor

SLO_TTFT_MS_BY_CLASS: dict[str, float] = {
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
SLO_DEFAULT_TTFT_MS = 2500.0
SLO_MIN_USER_TOK_S = 15.0

_SLO_CLASS_TAGS: dict[str, str] = {
    "interactive": "Chat",
    "chat_multiturn": "Bot",
    "agentic_multiturn": "Code",
    "heavy_prefill": "Docs",
    "long_decode": "Long",
    "structured_json": "JSON",
    "tool_calling": "Tool",
    "vision": "Vis",
    "doc_small": "DocS",
    "doc_medium": "DocM",
    "doc_large": "DocL",
}


def _fmt_slo_ms(ms: float) -> str:
    val = float(ms)
    if val >= 1000.0:
        sec = val / 1000.0
        if abs(sec - round(sec)) < 1e-6:
            return f"{int(round(sec))}s"
        return f"{round(sec, 2):g}s"
    if abs(val - round(val)) < 1e-6:
        return f"{int(round(val))}ms"
    return f"{round(val, 1):g}ms"


def build_slo_policy(scenario: dict[str, Any]) -> dict[str, Any]:
    """Build active SLO thresholds and human-readable summary for a scenario or stage."""
    effective_map: dict[str, float] = {k: float(v) for k, v in SLO_TTFT_MS_BY_CLASS.items()}
    active_order: list[str] = []

    def _ingest_classes(cls_list: Any, *, record_active: bool = True) -> None:
        if not isinstance(cls_list, list):
            return
        for cls_spec in cls_list:
            if not isinstance(cls_spec, dict):
                continue
            cname = cls_spec.get("name")
            if not cname or not isinstance(cname, str):
                continue
            if record_active and cname not in active_order:
                active_order.append(cname)
            override = cls_spec.get("slo_ttft_ms")
            if override is not None:
                effective_map[cname] = float(override)

    is_suite = scenario.get("mode") == "suite" and isinstance(scenario.get("suite_stages"), list)
    if is_suite:
        _ingest_classes(scenario.get("classes"), record_active=False)
        for st in scenario["suite_stages"]:
            if isinstance(st, dict):
                _ingest_classes(st.get("classes"), record_active=True)
        if not active_order:
            _ingest_classes(scenario.get("classes"), record_active=True)
    else:
        _ingest_classes(scenario.get("classes"), record_active=True)

    active_map: dict[str, float] = {
        cname: effective_map.get(cname, float(SLO_DEFAULT_TTFT_MS))
        for cname in active_order
    }

    min_usr_s = (
        f"{int(round(SLO_MIN_USER_TOK_S))}"
        if abs(SLO_MIN_USER_TOK_S - round(SLO_MIN_USER_TOK_S)) < 1e-6
        else f"{SLO_MIN_USER_TOK_S:g}"
    )
    if active_map:
        by_threshold: dict[float, list[str]] = {}
        for cname, thresh in active_map.items():
            tag = _SLO_CLASS_TAGS.get(cname, cname)
            tags = by_threshold.setdefault(thresh, [])
            if tag not in tags:
                tags.append(tag)
        ttft_parts = [
            f"{_fmt_slo_ms(thresh)}({','.join(tags)})"
            for thresh, tags in sorted(by_threshold.items(), key=lambda kv: kv[0])
        ]
        summary_str = f"usr>={min_usr_s}/s, TTFT<={'/'.join(ttft_parts)}"
    else:
        summary_str = f"usr>={min_usr_s}/s, TTFT<={_fmt_slo_ms(SLO_DEFAULT_TTFT_MS)}"

    return {
        "min_user_tok_s": SLO_MIN_USER_TOK_S,
        "default_ttft_ms": SLO_DEFAULT_TTFT_MS,
        "ttft_ms_by_class": effective_map,
        "active_classes_ttft_ms": active_map,
        "summary": summary_str,
    }


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(p * len(ordered)) - 1))
    return ordered[idx]


def summarize_dist(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0, "mean": None, "p10": None, "p50": None,
            "p90": None, "p95": None, "p99": None, "min": None, "max": None,
        }
    return {
        "count": len(values),
        "mean": round(sum(values) / len(values), 2),
        "p10": round(percentile(values, 0.10) or 0.0, 2),
        "p50": round(statistics.median(values), 2),
        "p90": round(percentile(values, 0.90) or 0.0, 2),
        "p95": round(percentile(values, 0.95) or 0.0, 2),
        "p99": round(percentile(values, 0.99) or 0.0, 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
    }


def _passes_slo(rec: RequestRecord, ttft_ms_by_class: dict[str, float] | None = None) -> bool:
    if rec.status != "ok" or rec.ttft_ms is None:
        return False
    ttft_map = ttft_ms_by_class if ttft_ms_by_class is not None else SLO_TTFT_MS_BY_CLASS
    ttft_budget = ttft_map.get(rec.traffic_class, SLO_DEFAULT_TTFT_MS)
    if rec.ttft_ms > ttft_budget:
        return False
    if rec.effective_completion_tokens > 1:
        spd = rec.user_decode_tok_s
        if spd is None or spd < SLO_MIN_USER_TOK_S:
            return False
    return True


def build_client_diagnostics(
    *,
    by_class: dict[str, Any],
    stalls: dict[str, Any],
    comparability: dict[str, Any],
    user_tok_s: dict[str, Any],
    slo_goodput_pct: float | None,
    open_loop_info: dict[str, Any] | None = None,
    window_seconds: float = 0.0,
    stopped_early: bool = False,
    sanity: dict[str, Any] | None = None,
    abort_resilience: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Engine-agnostic bottleneck findings derived purely from client SSE observations."""
    findings: list[dict[str, str]] = []
    stalled_pct = stalls.get("pct_decode_time_stalled_gt_250ms") or 0.0
    if stalled_pct >= 5.0:
        findings.append({
            "severity": "high" if stalled_pct >= 12.0 else "medium",
            "area": "decode_stalls",
            "message": (
                f"{stalled_pct:.1f}% of all decode time was spent frozen in >250ms gaps "
                f"({stalls.get('gt_250ms', 0)} stalls >250ms, {stalls.get('gt_1000ms', 0)} >1s). "
                "Indicates chunked-prefill head-of-line blocking, scheduler stalls, or host/PLE waits."
            ),
        })

    inter = by_class.get("interactive")
    if inter:
        t50 = (inter.get("ttft_ms") or {}).get("p50")
        t99 = (inter.get("ttft_ms") or {}).get("p99")
        if t50 and t99 and t99 >= max(1500.0, t50 * 4.0):
            findings.append({
                "severity": "high" if t99 >= 4000.0 else "medium",
                "area": "ttft_tail_spike",
                "message": (
                    f"Interactive TTFT p99 ({t99:,.0f}ms) is {t99 / max(1.0, t50):.1f}x its median ({t50:,.0f}ms). "
                    "Short prompts are queuing behind heavy prefills or admission limits."
                ),
            })

    if user_tok_s.get("p10") is not None and user_tok_s["p10"] < SLO_MIN_USER_TOK_S:
        slo_txt = f"{slo_goodput_pct:.1f}%" if slo_goodput_pct is not None else "n/a"
        findings.append({
            "severity": "medium",
            "area": "slow_user_tail",
            "message": (
                f"Bottom 10% of users streamed at only {user_tok_s['p10']:.1f} tok/s "
                f"(median {user_tok_s.get('p50') or 0:.1f} tok/s; SLO goodput {slo_txt})."
            ),
        })

    if open_loop_info and open_loop_info.get("cap_blocked_count", 0) > 0:
        findings.append({
            "severity": "high",
            "area": "open_loop_saturation",
            "message": (
                f"Open-loop hit max in-flight cap {open_loop_info['cap_blocked_count']} times "
                f"(achieved {open_loop_info['achieved_rps']:.2f} vs target {open_loop_info['target_rps']:.2f} req/s; "
                f"client queue wait p99={open_loop_info['queue_wait_ms']['p99']}ms)."
            ),
        })

    if comparability.get("error_rate_pct", 0.0) > 1.0:
        findings.append({
            "severity": "high",
            "area": "errors",
            "message": f"Server returned {comparability['errors']} errors ({comparability['error_rate_pct']:.1f}%).",
        })

    dispatched = max(1, comparability.get("dispatched_in_window", 0))
    cancel_pct = comparability.get("cancelled_at_shutdown", 0) / dispatched * 100.0
    if stopped_early:
        findings.append({
            "severity": "info",
            "area": "stopped_early",
            "message": (
                f"Benchmark stopped early by user after {window_seconds:.1f}s measured "
                f"({comparability.get('completed_ok', 0)} completed requests; partial results)."
            ),
        })
    elif cancel_pct > 5.0:
        findings.append({
            "severity": "medium",
            "area": "drain_truncation",
            "message": (
                f"{comparability['cancelled_at_shutdown']} requests ({cancel_pct:.1f}%) did not finish within "
                "drain_seconds. Increase --drain for slower runs to avoid tail censoring."
            ),
        })

    if comparability.get("early_eos_pct", 0.0) >= 25.0:
        findings.append({
            "severity": "info",
            "area": "early_eos",
            "message": (
                f"{comparability['early_eos_pct']:.1f}% of requests stopped before max_tokens. "
                "Verify matching avg output tokens when comparing across engines."
            ),
        })

    drift = comparability.get("half_window_drift")
    if isinstance(drift, dict):
        tp_shift = drift.get("throughput_shift_pct")
        ple_shift = drift.get("ple_wait_shift_pp")
        completed_ok_n = int(comparability.get("completed_ok", 0) or 0)
        tp_triggered = (
            window_seconds >= 20.0
            and completed_ok_n >= 10
            and tp_shift is not None
            and abs(tp_shift) >= 12.0
        )
        ple_triggered = ple_shift is not None and abs(ple_shift) >= 1.5
        if tp_triggered or ple_triggered:
            sev = (
                "medium"
                if (
                    (ple_shift is not None and abs(ple_shift) >= 2.0)
                    or (tp_triggered and tp_shift is not None and abs(tp_shift) >= 18.0)
                )
                else "info"
            )
            parts: list[str] = []
            first_tp = drift.get("first_half_output_tok_s")
            second_tp = drift.get("second_half_output_tok_s")
            if first_tp is not None and second_tp is not None and tp_shift is not None:
                parts.append(
                    f"output {first_tp:.1f} -> {second_tp:.1f} tok/s ({tp_shift:+.1f}%)"
                )
            first_ple_v = drift.get("first_half_ple_wait_pct")
            second_ple_v = drift.get("second_half_ple_wait_pct")
            if first_ple_v is not None and second_ple_v is not None and ple_shift is not None:
                parts.append(
                    f"PLE wait {first_ple_v:.2f}% -> {second_ple_v:.2f}% ({ple_shift:+.2f}pp)"
                )
            detail = "; ".join(parts) if parts else "1st-half vs 2nd-half metric shift"
            findings.append({
                "severity": sev,
                "area": "cold_cache_drift",
                "message": (
                    f"Half-window drift detected (1st half -> 2nd half): {detail}. "
                    "Likely cold-cache warming or non-stationary load; run with --discard-first --repeats 2 for warm-to-warm A/B runs."
                ),
            })

    if isinstance(sanity, dict):
        checked_n = int(sanity.get("checked_count") or 0)
        clean_pct = float(sanity.get("clean_pct", 100.0))
        json_pct = sanity.get("json_valid_pct")
        json_checked = int(sanity.get("json_checked") or 0)
        json_valid_n = int(sanity.get("json_valid_count") or 0)
        json_trunc_n = int(sanity.get("json_truncated_count") or 0)
        json_invalid_n = max(0, json_checked - json_valid_n)
        tool_pct = sanity.get("tool_valid_pct")
        tool_checked = int(sanity.get("tool_checked") or 0)
        tool_valid_n = int(sanity.get("tool_valid_count") or 0)
        tool_trunc_n = int(sanity.get("tool_truncated_count") or 0)
        tool_leak_n = int(sanity.get("tool_leak_count") or 0)
        tool_invalid_n = max(0, tool_checked - tool_valid_n)
        tool_corrupt = tool_leak_n > 0 or (tool_pct is not None and float(tool_pct) < 95.0)
        base_corrupt = checked_n >= 5 and (
            clean_pct < 98.0 or (json_pct is not None and float(json_pct) < 95.0)
        )
        if base_corrupt or tool_corrupt:
            sev = (
                "high"
                if (
                    clean_pct < 90.0
                    or (json_pct is not None and float(json_pct) < 85.0)
                    or tool_leak_n > 0
                    or (tool_pct is not None and float(tool_pct) < 85.0)
                )
                else "medium"
            )
            detail_parts: list[str] = []
            loops_n = int(sanity.get("loop_count") or 0)
            empty_n = int(sanity.get("empty_count") or 0)
            garb_n = int(sanity.get("garbled_count") or 0)
            if loops_n:
                detail_parts.append(f"{loops_n} repetition loop(s)")
            if empty_n:
                detail_parts.append(f"{empty_n} empty")
            if garb_n:
                detail_parts.append(f"{garb_n} garbled UTF-8")
            if json_invalid_n:
                detail_parts.append(f"{json_invalid_n}/{json_checked} invalid JSON/schema")
            if tool_invalid_n:
                detail_parts.append(f"{tool_invalid_n}/{tool_checked} invalid tool call(s)")
            if tool_leak_n:
                detail_parts.append(f"{tool_leak_n} raw tool-tag leak(s)")
            breakdown = ", ".join(detail_parts) if detail_parts else "output anomalies detected"
            extra_notes = ""
            if json_pct is not None:
                extra_notes += f"; JSON valid {float(json_pct):.1f}%"
            if tool_pct is not None:
                extra_notes += f"; Tool valid {float(tool_pct):.1f}%"
            findings.append({
                "severity": sev,
                "area": "output_corruption",
                "message": (
                    f"Output sanity degraded: {clean_pct:.1f}% clean across {checked_n} completed responses"
                    f"{extra_notes} ({breakdown}). Inspect sample issues or run with --canary."
                ),
            })
        json_total = json_checked + json_trunc_n
        if json_trunc_n > 0 and (json_checked == 0 or (json_trunc_n / max(1, json_total)) >= 0.15):
            findings.append({
                "severity": "info",
                "area": "json_truncated",
                "message": (
                    f"{json_trunc_n}/{json_total} structured-JSON responses hit max_tokens before finishing "
                    "(often thinking/reasoning preamble exhausting output budget — not output corruption). "
                    "Raise --output-scale (e.g. 2.0) or disable thinking via --extra-body."
                ),
            })
        tool_total = tool_checked + tool_trunc_n
        if tool_trunc_n > 0 and (tool_checked == 0 or (tool_trunc_n / max(1, tool_total)) >= 0.15):
            findings.append({
                "severity": "info",
                "area": "tool_truncated",
                "message": (
                    f"{tool_trunc_n}/{tool_total} tool-calling responses hit max_tokens before finishing "
                    "(often thinking/reasoning preamble exhausting output budget — not output corruption). "
                    "Raise --output-scale (e.g. 2.0) or disable thinking via --extra-body."
                ),
            })

    if isinstance(abort_resilience, dict) and abort_resilience.get("leak_suspected"):
        post_slots = abort_resilience.get("post_drain_active_slots")
        aborted_cnt = int(abort_resilience.get("aborted_count") or 0)
        findings.append({
            "severity": "high",
            "area": "kv_slot_leak",
            "message": (
                f"Post-drain active slots remained at {post_slots} after {aborted_cnt} client aborts — "
                "possible KV page or active slot leak!"
            ),
        })

    if not findings:
        slo_txt = f"{slo_goodput_pct:.1f}%" if slo_goodput_pct is not None else "n/a"
        findings.append({
            "severity": "info",
            "area": "smooth",
            "message": (
                f"Smooth streaming profile: {stalled_pct:.1f}% decode stall time, "
                f"median user speed {user_tok_s.get('p50') or 0:.1f} tok/s, "
                f"SLO goodput {slo_txt}."
            ),
        })
    return findings


def build_suite_scorecard(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Grade each stage of a `full-diagnostic` gauntlet into STRONG / OK / WEAK."""
    cards: list[dict[str, Any]] = []
    for st in stages:
        name = st.get("stage_name", "stage")
        axis = st.get("axis") or name
        tp = st["throughput"]
        lat = st["latency"]
        cmp_d = st["comparability"]
        tel = (st.get("telemetry") or {}).get("summary") or {}

        out_s = tp["in_window_output_tok_s"]
        usr_p50 = (tp.get("user_decode_tok_s") or {}).get("p50") or 0.0
        ttft_p50 = lat["ttft_ms"].get("p50") or 0.0
        ttft_p99 = lat["ttft_ms"].get("p99") or 0.0
        stalled_pct = lat["stalls"].get("pct_decode_time_stalled_gt_250ms") or 0.0
        cache_pct = cmp_d.get("reported_cache_hit_pct")
        if cache_pct is None and tel:
            cache_pct = tel.get("prefix_reuse_pct")
        err_pct = cmp_d.get("error_rate_pct", 0.0)
        slo_pct = tp.get("slo_goodput_pct") or 0.0

        grade = "OK"
        note = ""
        if err_pct >= 2.0:
            grade = "WEAK"
            note = f"{cmp_d['errors']} errors ({err_pct:.1f}%)"
        elif name == "interactive-c4":
            if ttft_p50 <= 600 and usr_p50 >= 40 and slo_pct >= 95:
                grade = "STRONG"
            elif ttft_p50 >= 2000 or usr_p50 < 20 or slo_pct < 75:
                grade = "WEAK"
            note = f"TTFT p50 {ttft_p50:.0f}ms · user {usr_p50:.1f} tok/s · SLO {slo_pct:.0f}%"
        elif name == "decode-c32":
            ple_w = tel.get("ple_readiness_wait_pct_of_gpu")
            if usr_p50 >= 35 and stalled_pct < 5:
                grade = "STRONG"
            elif usr_p50 < 18 or stalled_pct >= 15:
                grade = "WEAK"
            ple_txt = f" · PLE wait {ple_w:.1f}%" if ple_w is not None else ""
            note = f"{out_s:,.0f} tok/s · user {usr_p50:.1f} tok/s · stalled {stalled_pct:.1f}%{ple_txt}"
        elif name == "prefix-agentic":
            if cache_pct is not None and cache_pct >= 45.0 and ttft_p50 <= 1200:
                grade = "STRONG"
            elif cache_pct is not None and cache_pct < 15.0:
                grade = "WEAK"
            elif ttft_p50 >= 2500:
                grade = "WEAK"
            c_txt = f"{cache_pct:.1f}%" if cache_pct is not None else "unreported"
            note = f"prefix reuse {c_txt} · TTFT p50 {ttft_p50:.0f}ms · {out_s:,.0f} tok/s"
        elif name == "prefill-storm":
            inter_t99 = ((st.get("by_class") or {}).get("interactive") or {}).get("ttft_ms", {}).get("p99") or ttft_p99
            if stalled_pct < 5.0 and inter_t99 <= 2000:
                grade = "STRONG"
            elif stalled_pct >= 15.0 or inter_t99 >= 5000:
                grade = "WEAK"
            note = f"stalled {stalled_pct:.1f}% (>250ms: {lat['stalls']['gt_250ms']}) · inter TTFT p99 {inter_t99:.0f}ms"
        elif name == "mixed-c32":
            if slo_pct >= 85 and stalled_pct < 10 and usr_p50 >= 25:
                grade = "STRONG"
            elif slo_pct < 60 or stalled_pct >= 20 or usr_p50 < 15:
                grade = "WEAK"
            note = f"{out_s:,.0f} tok/s · user {usr_p50:.1f}/s · TTFT p99 {ttft_p99:.0f}ms · SLO {slo_pct:.0f}%"
        elif name == "kv-pressure":
            pend = tel.get("avg_pending_queue", 0.0)
            if err_pct == 0 and pend < 1.0 and slo_pct >= 75:
                grade = "STRONG"
            elif pend >= 4.0 or slo_pct < 50 or stalled_pct >= 25:
                grade = "WEAK"
            p_txt = f" · pending {pend:.1f}" if tel else ""
            note = f"{out_s:,.0f} tok/s · TTFT p99 {ttft_p99:.0f}ms · stalled {stalled_pct:.1f}%{p_txt}"
        elif name == "long-context":
            inter_t99 = ((st.get("by_class") or {}).get("interactive") or {}).get("ttft_ms", {}).get("p99") or ttft_p99
            if err_pct == 0 and stalled_pct < 12.0 and slo_pct >= 75:
                grade = "STRONG"
            elif err_pct >= 1.0 or stalled_pct >= 25.0 or slo_pct < 50:
                grade = "WEAK"
            note = f"{out_s:,.0f} tok/s · stalled {stalled_pct:.1f}% · inter TTFT p99 {inter_t99:.0f}ms · SLO {slo_pct:.0f}%"
        elif name in ("wave-fuzz", "kv-thrash"):
            ar = st.get("abort_resilience") if isinstance(st.get("abort_resilience"), dict) else {}
            san = st.get("sanity") if isinstance(st.get("sanity"), dict) else {}
            ab_n = int(ar.get("aborted_count") or 0)
            bad_s = (
                int(san.get("loop_count") or 0)
                + int(san.get("garbled_count") or 0)
                + int(san.get("empty_count") or 0)
            )
            pk_kv = (
                tel.get("peak_kv_allocated_pct")
                if tel.get("peak_kv_allocated_pct") is not None
                else tel.get("peak_kv_usage_pct")
            )
            if err_pct == 0 and bad_s == 0 and not ar.get("leak_suspected"):
                grade = "STRONG"
            elif err_pct > 0 or bad_s > 0 or ar.get("leak_suspected"):
                grade = "WEAK"
            kv_txt = f" · KV {float(pk_kv):.0f}%" if pk_kv is not None else ""
            note = f"{out_s:,.0f} tok/s · {ab_n} aborts · {cmp_d['errors']} err · {bad_s} bad{kv_txt}"
        elif name == "grammar-storm":
            san = st.get("sanity") if isinstance(st.get("sanity"), dict) else {}
            j_chk = int(san.get("json_checked") or 0)
            j_ok = int(san.get("json_valid_count") or 0)
            t_chk = int(san.get("tool_checked") or 0)
            t_ok = int(san.get("tool_valid_count") or 0)
            t_lk = int(san.get("tool_leak_count") or 0)
            j_pct = (j_ok / j_chk * 100.0) if j_chk > 0 else 100.0
            t_pct = (t_ok / t_chk * 100.0) if t_chk > 0 else 100.0
            if err_pct == 0 and t_lk == 0 and j_pct >= 98.0 and t_pct >= 98.0:
                grade = "STRONG"
            elif err_pct > 0 or t_lk > 0 or j_pct < 85.0 or t_pct < 85.0:
                grade = "WEAK"
            note = f"JSON {j_pct:.0f}% · Tool {t_pct:.0f}% · {t_lk} leaks · {cmp_d['errors']} err"
        elif name == "recovery-check":
            if err_pct == 0 and stalled_pct < 5.0 and ttft_p50 <= 1200:
                grade = "STRONG"
            elif err_pct > 0 or stalled_pct >= 12.0 or ttft_p50 >= 2500:
                grade = "WEAK"
            note = f"TTFT p50 {ttft_p50:.0f}ms · user {usr_p50:.1f} tok/s · stalled {stalled_pct:.1f}% · {cmp_d['errors']} err"
        else:
            note = f"{out_s:,.0f} tok/s · TTFT p50 {ttft_p50:.0f}ms · SLO {slo_pct:.0f}%"

        cards.append({
            "stage": name,
            "axis": axis,
            "concurrency": st["concurrency"],
            "grade": grade,
            "output_tok_s": out_s,
            "user_p50_tok_s": usr_p50,
            "ttft_p50_ms": ttft_p50,
            "ttft_p99_ms": ttft_p99,
            "stalled_pct": stalled_pct,
            "cache_hit_pct": cache_pct,
            "slo_goodput_pct": slo_pct,
            "note": note,
        })
    return cards


class _ChunkScaleEstimator:
    """Tracks EMA of exact usage.completion_tokens / raw SSE chunks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._scale: float = 1.0
        self._samples: int = 0

    def current_scale(self) -> float:
        with self._lock:
            return self._scale

    def observe(self, rec: RequestRecord) -> None:
        if rec.status != "ok" or rec.token_count_source != "usage" or not rec.completion_tokens:
            return
        raw_sum = sum(e.raw_token_count for e in rec.events)
        if raw_sum <= 0:
            return
        ratio = max(0.5, min(16.0, rec.completion_tokens / float(raw_sum)))
        with self._lock:
            if self._samples == 0:
                self._scale = ratio
            else:
                alpha = 0.25 if self._samples < 12 else 0.12
                self._scale = (1.0 - alpha) * self._scale + alpha * ratio
            self._samples += 1


def parse_duration_seconds(value: str | float | int) -> float:
    """Parse positive seconds or human durations like '90', '90s', '2m', '1m30s', '0.5m'."""
    if isinstance(value, (int, float)):
        val = float(value)
        if val < 0:
            raise ValueError(f"Duration must be >= 0: {value!r}")
        return val
    s = str(value).strip().lower()
    if not s:
        raise ValueError("Empty duration")
    try:
        val = float(s)
        if val < 0:
            raise ValueError(f"Duration must be >= 0: {value!r}")
        return val
    except ValueError:
        if s.startswith("-"):
            raise ValueError(f"Duration must be >= 0: {value!r}")

    total = 0.0
    pos = 0
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*([hms])", s):
        if m.start() != pos:
            raise ValueError(f"Invalid duration: {value!r}")
        num = float(m.group(1))
        unit = m.group(2)
        total += num * (3600.0 if unit == "h" else 60.0 if unit == "m" else 1.0)
        pos = m.end()
    if pos != len(s):
        raise ValueError(f"Invalid duration: {value!r}")
    return total


def format_duration_short(seconds: float) -> str:
    sec_int = int(round(seconds))
    if sec_int >= 60 and sec_int % 60 == 0:
        return f"{sec_int // 60}m"
    if sec_int >= 60:
        return f"{sec_int // 60}m{sec_int % 60:02d}s"
    return f"{sec_int}s"


def _compute_checkpoints(
    records: list[RequestRecord],
    *,
    window_start_perf: float,
    window_end_perf: float,
    checkpoint_seconds: float,
    telemetry_summary: dict[str, Any],
    fallback_tok_scale: float = 1.0,
) -> list[dict[str, Any]]:
    """Compute exact interval & cumulative rolling averages at each checkpoint."""
    if checkpoint_seconds <= 0:
        return []
    measure_s = max(0.001, window_end_perf - window_start_perf)
    if checkpoint_seconds >= measure_s * 0.99 and abs(measure_s - checkpoint_seconds) > 0.5:
        return []

    boundaries: list[tuple[float, float]] = []
    t = 0.0
    while t + checkpoint_seconds <= measure_s + 1e-6:
        boundaries.append((t, min(measure_s, t + checkpoint_seconds)))
        t += checkpoint_seconds
    if measure_s - t >= max(1.0, checkpoint_seconds * 0.2):
        boundaries.append((t, measure_s))

    scaled_reqs: list[tuple[RequestRecord, float]] = []
    for rec in records:
        raw_sum = sum(e.raw_token_count for e in rec.events)
        if raw_sum <= 0:
            continue
        if rec.status == "ok" and rec.completion_tokens is not None and rec.completion_tokens > 0:
            scale = rec.completion_tokens / float(raw_sum)
        else:
            scale = fallback_tok_scale
        scaled_reqs.append((rec, scale))

    tel_samples = (telemetry_summary or {}).get("samples") or []
    is_flare = (telemetry_summary or {}).get("engine_detected") == "flare"

    out: list[dict[str, Any]] = []
    cum_out_tokens = 0.0
    cum_prefill_tokens = 0
    cum_ttfts: list[float] = []
    cum_burst_gaps: list[float] = []
    cum_stalls_250 = 0
    cum_completed = 0
    cum_errors = 0

    for idx, (t0, t1) in enumerate(boundaries, start=1):
        dt = max(0.001, t1 - t0)
        iv_out_tok = 0.0
        iv_prefill_tok = 0
        iv_ttfts: list[float] = []
        iv_burst_gaps: list[float] = []
        iv_stalls_250 = 0

        for rec, scale in scaled_reqs:
            if rec.first_token_perf is not None:
                ft_rel = rec.first_token_perf - window_start_perf
                if t0 <= ft_rel < t1:
                    ptok = rec.prompt_tokens if rec.prompt_tokens is not None else rec.target_prompt_tokens
                    iv_prefill_tok += ptok
                    if rec.ttft_ms is not None and not rec.is_cooldown:
                        iv_ttfts.append(rec.ttft_ms)

            prev_t: float | None = None
            for ev in rec.events:
                rel = ev.t_perf - window_start_perf
                if t0 <= rel < t1:
                    iv_out_tok += ev.raw_token_count * scale
                    if prev_t is not None:
                        gap_ms = max(0.0, (ev.t_perf - prev_t) * 1000.0)
                        if gap_ms >= 1.0:
                            iv_burst_gaps.append(gap_ms)
                        if gap_ms >= 250.0:
                            iv_stalls_250 += 1
                prev_t = ev.t_perf

        iv_completed = sum(
            1 for r in records
            if not r.is_cooldown and r.status == "ok" and t0 <= (r.finished_perf - window_start_perf) < t1
        )
        iv_errors = sum(
            1 for r in records
            if not r.is_cooldown and r.status in ("http_error", "client_error") and t0 <= (r.finished_perf - window_start_perf) < t1
        )

        cum_out_tokens += iv_out_tok
        cum_prefill_tokens += iv_prefill_tok
        cum_ttfts.extend(iv_ttfts)
        cum_burst_gaps.extend(iv_burst_gaps)
        cum_stalls_250 += iv_stalls_250
        cum_completed += iv_completed
        cum_errors += iv_errors

        flare_iv: dict[str, Any] = {}
        if is_flare and tel_samples:
            win_s = [s["data"] for s in tel_samples if t0 <= s.get("t_s", -1.0) <= t1]
            if win_s:
                avg_act = sum(d.get("active", 0) for d in win_s) / len(win_s)
                avg_pend = sum(d.get("pending", 0) for d in win_s) / len(win_s)
                allocs = [flare_kv_stats(d)["allocated_pct"] for d in win_s]
                allocs_f = [v for v in allocs if v is not None]
                flare_iv = {
                    "avg_active": round(avg_act, 1),
                    "avg_pending": round(avg_pend, 1),
                    "avg_kv_pct": round(sum(allocs_f) / len(allocs_f), 1) if allocs_f else None,
                }
                if len(win_s) >= 2:
                    d_gpu = max(0, win_s[-1].get("replay_gpu_ns", 0) - win_s[0].get("replay_gpu_ns", 0))
                    d_ple = max(0, win_s[-1].get("replay_readiness_wait_ns", 0) - win_s[0].get("replay_readiness_wait_ns", 0))
                    flare_iv["ple_wait_pct_of_gpu"] = round(d_ple / d_gpu * 100.0, 1) if d_gpu > 0 else 0.0

        gap_p50 = round(statistics.median(iv_burst_gaps), 1) if iv_burst_gaps else None
        gap_p99 = round(percentile(iv_burst_gaps, 0.99) or 0.0, 1) if iv_burst_gaps else None
        out.append({
            "index": idx,
            "label": f"{format_duration_short(t0)}-{format_duration_short(t1)}",
            "at_label": format_duration_short(t1),
            "start_s": round(t0, 2),
            "end_s": round(t1, 2),
            "interval_output_tok_s": round(iv_out_tok / dt, 1),
            "cumulative_output_tok_s": round(cum_out_tokens / max(0.001, t1), 1),
            "interval_prefill_tok_s": round(iv_prefill_tok / dt, 0),
            "interval_ttft_p50_ms": round(statistics.median(iv_ttfts), 1) if iv_ttfts else None,
            "interval_ttft_p99_ms": round(percentile(iv_ttfts, 0.99) or 0.0, 1) if iv_ttfts else None,
            "cumulative_ttft_p50_ms": round(statistics.median(cum_ttfts), 1) if cum_ttfts else None,
            "interval_burst_gap_p50_ms": gap_p50,
            "interval_burst_gap_p99_ms": gap_p99,
            # Legacy alias synced to burst_gap so checkpoints never show 0.0ms noise
            "interval_itl_p50_ms": gap_p50,
            "interval_itl_p99_ms": gap_p99,
            "interval_stalls_gt_250ms": iv_stalls_250,
            "cumulative_stalls_gt_250ms": cum_stalls_250,
            "interval_completed": iv_completed,
            "interval_errors": iv_errors,
            "flare": flare_iv or None,
        })
    return out


def compute_checkpoint_stability(
    checkpoints: list[dict[str, Any]],
    *,
    checkpoint_seconds: float,
    error_rate_pct: float = 0.0,
) -> dict[str, Any] | None:
    """Summarize interval-to-interval stability across rolling checkpoints (e.g. 5x1m soak)."""
    if not checkpoints or len(checkpoints) < 2:
        return None
    # Exclude a tiny trailing stub (<50% of nominal checkpoint interval) if >=2 full intervals exist
    full_cps = [
        cp for cp in checkpoints
        if checkpoint_seconds <= 0 or (float(cp.get("end_s", 0.0)) - float(cp.get("start_s", 0.0))) >= checkpoint_seconds * 0.5
    ]
    used = full_cps if len(full_cps) >= 2 else checkpoints
    vals = [float(cp["interval_output_tok_s"]) for cp in used if cp.get("interval_output_tok_s") is not None]
    if len(vals) < 2:
        return None
    mean_v = sum(vals) / len(vals)
    min_v = min(vals)
    max_v = max(vals)
    stdev_v = statistics.pstdev(vals) if len(vals) >= 2 else 0.0
    cv_pct = (stdev_v / mean_v * 100.0) if mean_v > 0 else 0.0
    first_v, last_v = vals[0], vals[-1]
    first_to_last_pct = ((last_v - first_v) / first_v * 100.0) if first_v > 0 else 0.0
    max_stalls = max((int(cp.get("interval_stalls_gt_250ms") or 0) for cp in used), default=0)
    tot_errs = sum(int(cp.get("interval_errors") or 0) for cp in used)

    if tot_errs == 0 and error_rate_pct < 0.1 and abs(first_to_last_pct) < 6.0 and cv_pct < 6.0:
        grade = "STEADY"
    elif error_rate_pct < 1.0 and abs(first_to_last_pct) < 15.0 and cv_pct < 15.0:
        grade = "DRIFT"
    else:
        grade = "UNSTABLE"

    return {
        "checkpoint_count": len(used),
        "interval_seconds": round(checkpoint_seconds, 1) if checkpoint_seconds > 0 else None,
        "min_tok_s": round(min_v, 1),
        "max_tok_s": round(max_v, 1),
        "mean_tok_s": round(mean_v, 1),
        "cv_pct": round(cv_pct, 1),
        "first_to_last_pct": round(first_to_last_pct, 1),
        "max_interval_stalls_250ms": max_stalls,
        "total_interval_errors": tot_errs,
        "grade": grade,
    }


def _hash_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:16]


def compute_workload_fingerprint(
    scenario: dict[str, Any],
    seed: int,
    prompt_scale: float,
    output_scale: float,
    *,
    extra_body: dict[str, Any] | None = None,
    run_nonce_mode: str = "auto",
    echo_assistant: bool = False,
    warmup_seconds: float = 0.0,
    duration_seconds: float = 0.0,
    prompts_file_hash: str | None = None,
    replay_timing: bool = False,
    token_sizing: str = "strict",
    cancel_rate: float = 0.0,
) -> str:
    """Stable hash of the workload shape + options for apples-to-apples comparability."""
    canonical = {
        "name": scenario.get("name"),
        "mode": scenario.get("mode"),
        "concurrency": scenario.get("concurrency"),
        "rps": scenario.get("rps"),
        "stages": scenario.get("stages"),
        "suite_stages": scenario.get("suite_stages"),
        "temperature": scenario.get("temperature"),
        "classes": scenario.get("classes"),
        "seed": seed,
        "prompt_scale": round(prompt_scale, 4),
        "output_scale": round(output_scale, 4),
        "extra_body": extra_body or {},
        "run_nonce_mode": run_nonce_mode,
        "echo_assistant": echo_assistant,
        "warmup_seconds": round(warmup_seconds, 2),
        "duration_seconds": round(duration_seconds, 2),
        "token_sizing": token_sizing,
    }
    if cancel_rate > 0.0:
        canonical["cancel_rate"] = round(cancel_rate, 3)
    if scenario.get("min_concurrency_ratio") is not None:
        canonical["min_concurrency_ratio"] = round(float(scenario["min_concurrency_ratio"]), 4)
    if scenario.get("fluctuate_dwell_seconds") is not None:
        canonical["fluctuate_dwell_seconds"] = [round(float(x), 3) for x in scenario["fluctuate_dwell_seconds"]]
    if scenario.get("random_class_per_request"):
        canonical["random_class_per_request"] = True
    if scenario.get("rps_stages") is not None:
        canonical["rps_stages"] = scenario.get("rps_stages")
    if scenario.get("mode") in ("find-max", "find-knee"):
        canonical["knee_start_rps"] = scenario.get("knee_start_rps", scenario.get("rps"))
        canonical["knee_max_rps"] = scenario.get("knee_max_rps")
        canonical["knee_target_slo_pct"] = scenario.get("knee_target_slo_pct")
        canonical["knee_max_steps"] = scenario.get("knee_max_steps")
    if scenario.get("mode") == "matrix":
        canonical["matrix_concurrencies"] = scenario.get("matrix_concurrencies")
        canonical["matrix_contexts"] = scenario.get("matrix_contexts")
        canonical["matrix_max_tokens"] = scenario.get("matrix_max_tokens")
        if scenario.get("matrix_prefill_only"):
            canonical["matrix_prefill_only"] = True
        if scenario.get("matrix_decode_only"):
            canonical["matrix_decode_only"] = True
    if prompts_file_hash is not None:
        canonical["prompts_file_hash"] = prompts_file_hash
    if replay_timing:
        canonical["replay_timing"] = True
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


_VALID_REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh")


def _merge_thinking_extra_body(
    extra_body: dict[str, Any] | None,
    *,
    no_thinking: bool = False,
    reasoning_effort: str | None = None,
) -> dict[str, Any] | None:
    """Merge --no-thinking and --reasoning-effort into extra_body without clobbering user fields."""
    if extra_body is None and not no_thinking and not reasoning_effort:
        return None
    merged: dict[str, Any] = copy.deepcopy(extra_body) if extra_body else {}
    if no_thinking:
        raw_ctk = merged.get("chat_template_kwargs")
        ctk = dict(raw_ctk) if isinstance(raw_ctk, dict) else {}
        if "enable_thinking" not in ctk:
            ctk["enable_thinking"] = False
        merged["chat_template_kwargs"] = ctk
    if reasoning_effort:
        merged.setdefault("reasoning_effort", reasoning_effort)
        raw_ctk = merged.get("chat_template_kwargs")
        ctk = dict(raw_ctk) if isinstance(raw_ctk, dict) else {}
        ctk.setdefault("reasoning_effort", reasoning_effort)
        merged["chat_template_kwargs"] = ctk
    return merged


def _make_abort_spec_fn(
    cancel_rate: float,
    seed: int,
) -> Callable[[GeneratedRequest], tuple[float | None, int | None]] | None:
    """Return a deterministic per-request abort spec function, or None when cancel_rate <= 0."""
    if cancel_rate <= 0.0:
        return None

    def _spec(req: GeneratedRequest) -> tuple[float | None, int | None]:
        digest = hashlib.blake2b(f"{seed}:{req.request_id}".encode("utf-8"), digest_size=24).digest()
        u = int.from_bytes(digest[:8], "little") / float(1 << 64)
        if u >= cancel_rate:
            return (None, None)
        u2 = int.from_bytes(digest[8:16], "little") / float(1 << 64)
        if (digest[16] & 1) == 0:
            return (round(40.0 + u2 * 220.0, 1), None)
        return (None, 3 + int(u2 * 18))

    return _spec


def _probe_post_drain_metrics(
    client: OpenAISSEClient,
    engine_detected: str,
) -> tuple[int | None, float | None]:
    """Poll /metrics once after drain settles to detect leaked active slots or KV allocation."""
    try:
        if engine_detected == "flare":
            status, snap = client.get_json(f"{client.metrics_path}?format=json", timeout=2.0)
            if status == 200 and isinstance(snap, dict):
                active_val = snap.get("active")
                post_active = int(round(float(active_val))) if active_val is not None else None
                post_kv = flare_kv_stats(snap)["allocated_pct"]
                return post_active, post_kv
        elif engine_detected in ("vllm", "sglang", "llamacpp", "flare-prom", "prometheus"):
            status, text = client.get_text(client.metrics_path, timeout=2.0)
            if status == 200 and text:
                snap = TelemetrySidecar._extract_generic_prom(parse_prometheus_text(text))
                run_val = snap.get("running")
                post_active = int(round(float(run_val))) if run_val is not None else None
                kv_ratio = snap.get("kv_cache_usage_ratio")
                post_kv = round(float(kv_ratio) * 100.0, 1) if kv_ratio is not None else None
                return post_active, post_kv
    except Exception:
        pass
    return None, None


def _fetch_flare_metrics_json(client: OpenAISSEClient, *, timeout: float = 2.0) -> dict[str, Any] | None:
    """Fetch a single Flare JSON /metrics snapshot if exposed, else None."""
    try:
        status, payload = client.get_json(f"{client.metrics_path}?format=json", timeout=timeout)
        if status == 200 and isinstance(payload, dict) and all(
            k in payload for k in ("prefill_tokens", "generated_tokens", "replay_gpu_ns", "total_pages")
        ):
            return payload
    except Exception:
        pass
    return None


def _compute_flare_prefill_tok_s(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> float | None:
    """Compute server-side prefill tok/s from before/after Flare JSON metrics snapshots."""
    if not isinstance(before, dict) or not isinstance(after, dict):
        return None
    try:
        d_pf = int(after.get("prefill_tokens") or 0) - int(before.get("prefill_tokens") or 0)
        if d_pf <= 0:
            return None
        d_sec = 0.0
        if "gpu_prefill_seconds" in after and "gpu_prefill_seconds" in before:
            d_sec = float(after["gpu_prefill_seconds"]) - float(before["gpu_prefill_seconds"])
        elif "prefill_gpu_ns" in after and "prefill_gpu_ns" in before:
            d_sec = (float(after["prefill_gpu_ns"]) - float(before["prefill_gpu_ns"])) / 1e9
        elif "gpu_replay_seconds" in after and "gpu_replay_seconds" in before:
            d_sec = float(after["gpu_replay_seconds"]) - float(before["gpu_replay_seconds"])
        elif "replay_gpu_ns" in after and "replay_gpu_ns" in before:
            d_sec = (float(after["replay_gpu_ns"]) - float(before["replay_gpu_ns"])) / 1e9
        if d_sec > 0.0:
            return round(d_pf / d_sec, 1)
    except (TypeError, ValueError):
        pass
    return None


def _make_matrix_fallback_stage(
    *,
    stage_name: str,
    prefill_rows: list[dict[str, Any]],
    slo_policy: dict[str, Any],
    engine_detected: str,
    stopped_early: bool = False,
) -> dict[str, Any]:
    """Synthesize a valid primary stage dict when matrix mode runs no decode cells (e.g. --prefill-only)."""
    ok_rows = [r for r in prefill_rows if r.get("status") == "ok" and r.get("ttft_ms") is not None]
    err_rows = [r for r in prefill_rows if r.get("status") == "error"]
    disp_n = len(ok_rows) + len(err_rows)
    ttfts = [float(r["ttft_ms"]) for r in ok_rows]
    ptoks = [int(r["actual_prompt_tokens"]) for r in ok_rows if r.get("actual_prompt_tokens")]
    pf_rates = [float(r["prefill_tok_s"]) for r in ok_rows if r.get("prefill_tok_s") is not None]
    meas_s = round(max(0.01, sum(ttfts) / 1000.0), 2) if ttfts else 0.01
    peak_pf = round(max(pf_rates), 2) if pf_rates else 0.0
    empty_hist = {
        "lt_20ms": 0, "20_50ms": 0, "50_100ms": 0, "100_250ms": 0,
        "250_500ms": 0, "500_1000ms": 0, "gt_1000ms": 0,
    }
    stage: dict[str, Any] = {
        "stage_name": stage_name,
        "concurrency": 1,
        "warmup_seconds": 0.0,
        "measure_seconds": meas_s,
        "checkpoint_seconds": None,
        "slo_policy": slo_policy,
        "throughput": {
            "in_window_output_tok_s": 0.0,
            "in_window_prefill_tok_s": peak_pf,
            "in_window_uncached_prefill_tok_s": peak_pf if ok_rows else None,
            "in_window_combined_tok_s": peak_pf,
            "completed_requests_per_min": round(len(ok_rows) / meas_s * 60.0, 2) if ok_rows else 0.0,
            "completed_output_tok_s_check": 0.0,
            "user_decode_tok_s": summarize_dist([]),
            "slo_goodput_pct": None,
            "in_window_output_tokens": 0.0,
            "in_window_prefill_tokens": sum(ptoks),
            "in_window_cached_tokens": None,
            "in_window_sse_events": 0,
        },
        "latency": {
            "ttft_ms": summarize_dist(ttfts),
            "tpot_ms": summarize_dist([]),
            "median_tpot_ms": None,
            "avg_tpot_ms": None,
            "itl_ms": summarize_dist([]),
            "burst_gap_ms": summarize_dist([]),
            "e2e_ms": summarize_dist(ttfts),
            "stalls": {
                "gt_100ms": 0,
                "gt_250ms": 0,
                "gt_500ms": 0,
                "gt_1000ms": 0,
                "pct_decode_time_stalled_gt_250ms": 0.0,
            },
            "itl_histogram": dict(empty_hist),
            "burst_gap_histogram": dict(empty_hist),
        },
        "reasoning": None,
        "comparability": {
            "dispatched_in_window": disp_n,
            "completed_ok": len(ok_rows),
            "errors": len(err_rows),
            "cancelled_at_shutdown": 0,
            "error_rate_pct": round(len(err_rows) / disp_n * 100.0, 2) if disp_n > 0 else 0.0,
            "avg_prompt_tokens": round(sum(ptoks) / len(ptoks), 1) if ptoks else None,
            "avg_completion_tokens": None,
            "reported_cache_hit_pct": None,
            "early_eos_count": 0,
            "early_eos_pct": 0.0,
            "token_count_sources": {},
            "prompt_token_sources": {},
            "sample_errors": [str(r["error"]) for r in err_rows if r.get("error")][:5],
            "half_window_drift": {},
        },
        "sanity": summarize_sanity([], None),
        "client_diagnostics": [],
        "by_class": {},
        "checkpoints": [],
        "timeline": [],
        "telemetry": {
            "engine_detected": engine_detected,
            "sample_count": 0,
            "samples": [],
        },
        "requests": [],
    }
    if stopped_early:
        stage["stopped_early"] = True
    return stage


def _bucket_gap(hist: dict[str, int], gap_ms: float) -> None:
    if gap_ms < 20.0:
        hist["lt_20ms"] += 1
    elif gap_ms < 50.0:
        hist["20_50ms"] += 1
    elif gap_ms < 100.0:
        hist["50_100ms"] += 1
    elif gap_ms < 250.0:
        hist["100_250ms"] += 1
    elif gap_ms < 500.0:
        hist["250_500ms"] += 1
    elif gap_ms < 1000.0:
        hist["500_1000ms"] += 1
    else:
        hist["gt_1000ms"] += 1


def aggregate_stage(
    records: list[RequestRecord],
    *,
    window_start_perf: float,
    window_end_perf: float,
    warmup_seconds: float,
    concurrency: int,
    telemetry_summary: dict[str, Any],
    checkpoint_seconds: float = 0.0,
    open_loop_info: dict[str, Any] | None = None,
    slo_policy: dict[str, Any] | None = None,
    stopped_early: bool = False,
    planned_measure_seconds: float | None = None,
    expected_schemas: dict[str, dict[str, Any]] | None = None,
    expected_tools: dict[str, list[dict[str, Any]]] | None = None,
    cancel_rate: float = 0.0,
    post_drain_active_slots: int | None = None,
    post_drain_kv_alloc_pct: float | None = None,
) -> dict[str, Any]:
    """Compute unbiased steady-state metrics, per-class stats, stalls, and 1s time-series."""
    measure_s = max(0.001, window_end_perf - window_start_perf)
    half_s = measure_s / 2.0
    mid_perf = window_start_perf + half_s
    total_buckets = max(1, int(math.ceil(measure_s)))

    in_window_output_tokens = 0.0
    first_half_output_tokens = 0.0
    second_half_output_tokens = 0.0
    in_window_prefill_tokens = 0
    in_window_cached_tokens = 0
    any_cached_reported = False
    in_window_events = 0

    ts_out_tok = [0.0] * total_buckets
    ts_prefill_tok = [0.0] * total_buckets
    ts_ttft_ms: list[list[float]] = [[] for _ in range(total_buckets)]
    ts_stalls_250 = [0] * total_buckets
    ts_active_time = [0.0] * total_buckets

    # Exact time-weighted active concurrency per 1-second bucket (never exceeds C!)
    for rec in records:
        s_rel = rec.sent_perf - window_start_perf
        e_rel = rec.finished_perf - window_start_perf
        if e_rel <= 0.0 or s_rel >= measure_s:
            continue
        b0 = max(0, int(math.floor(max(0.0, s_rel))))
        b1 = min(total_buckets - 1, int(math.floor(min(measure_s - 1e-6, e_rel))))
        for b in range(b0, b1 + 1):
            b_end = min(measure_s, float(b + 1))
            ov = max(0.0, min(b_end, e_rel) - max(float(b), s_rel))
            ts_active_time[b] += ov

    # Median coalescing tok_scale from completed usage-backed requests (for cancelled requests)
    ok_scales = [
        r.completion_tokens / float(sum(e.raw_token_count for e in r.events))
        for r in records
        if r.status == "ok" and r.completion_tokens and r.events and sum(e.raw_token_count for e in r.events) > 0
    ]
    fallback_tok_scale = statistics.median(ok_scales) if ok_scales else 1.0

    all_itl_ms: list[float] = []
    all_burst_gap_ms: list[float] = []
    class_itl_ms: dict[str, list[float]] = {}
    class_burst_gap_ms: dict[str, list[float]] = {}
    stall_counts = {"gt_100ms": 0, "gt_250ms": 0, "gt_500ms": 0, "gt_1000ms": 0}
    total_decode_gap_ms = 0.0
    stalled_gap_ms_250 = 0.0
    empty_hist = lambda: {
        "lt_20ms": 0, "20_50ms": 0, "50_100ms": 0, "100_250ms": 0,
        "250_500ms": 0, "500_1000ms": 0, "gt_1000ms": 0,
    }
    itl_hist = empty_hist()
    burst_gap_hist = empty_hist()

    for rec in records:
        if not rec.events:
            continue
        raw_sum = sum(e.raw_token_count for e in rec.events)
        if raw_sum <= 0:
            continue
        if rec.status == "ok" and rec.completion_tokens is not None and rec.completion_tokens > 0:
            tok_scale = rec.completion_tokens / float(raw_sum)
        else:
            tok_scale = fallback_tok_scale

        if rec.first_token_perf is not None:
            ft_rel = rec.first_token_perf - window_start_perf
            ptok = rec.prompt_tokens if rec.prompt_tokens is not None else rec.target_prompt_tokens
            if 0.0 <= ft_rel < measure_s:
                in_window_prefill_tokens += ptok
                if rec.cached_tokens is not None:
                    any_cached_reported = True
                    in_window_cached_tokens += rec.cached_tokens
                b = min(total_buckets - 1, int(ft_rel))
                if rec.ttft_ms is not None and not rec.is_cooldown:
                    ts_ttft_ms[b].append(rec.ttft_ms)
            # Prorate 1s prefill timeline smoothly across [sent_perf, first_token_perf] overlap
            s_rel_pf = rec.sent_perf - window_start_perf
            if ptok > 0 and ft_rel > 0.0 and s_rel_pf < measure_s:
                pf_span = rec.first_token_perf - rec.sent_perf
                if pf_span <= 1.0:
                    if 0.0 <= ft_rel < measure_s:
                        ts_prefill_tok[min(total_buckets - 1, int(ft_rel))] += ptok
                else:
                    pf_rate = ptok / pf_span
                    pb0 = max(0, int(math.floor(max(0.0, s_rel_pf))))
                    pb1 = min(total_buckets - 1, int(math.floor(min(measure_s - 1e-6, ft_rel))))
                    for pb in range(pb0, pb1 + 1):
                        ov = max(0.0, min(float(pb + 1), ft_rel) - max(float(pb), s_rel_pf))
                        if ov > 0.0:
                            ts_prefill_tok[pb] += pf_rate * ov

        prev_t: float | None = None
        for ev in rec.events:
            t_rel = ev.t_perf - window_start_perf
            if 0.0 <= t_rel < measure_s:
                w_tok = ev.raw_token_count * tok_scale
                in_window_output_tokens += w_tok
                if ev.t_perf < mid_perf:
                    first_half_output_tokens += w_tok
                else:
                    second_half_output_tokens += w_tok
                in_window_events += 1
                b = min(total_buckets - 1, int(t_rel))
                ts_out_tok[b] += w_tok

                if prev_t is not None:
                    gap_ms = max(0.0, (ev.t_perf - prev_t) * 1000.0)
                    all_itl_ms.append(gap_ms)
                    class_itl_ms.setdefault(rec.traffic_class, []).append(gap_ms)
                    _bucket_gap(itl_hist, gap_ms)
                    if gap_ms >= 1.0:
                        all_burst_gap_ms.append(gap_ms)
                        class_burst_gap_ms.setdefault(rec.traffic_class, []).append(gap_ms)
                        _bucket_gap(burst_gap_hist, gap_ms)
                    total_decode_gap_ms += gap_ms
                    if gap_ms >= 100.0:
                        stall_counts["gt_100ms"] += 1
                    if gap_ms >= 250.0:
                        stall_counts["gt_250ms"] += 1
                        stalled_gap_ms_250 += gap_ms
                        ts_stalls_250[b] += 1
                    if gap_ms >= 500.0:
                        stall_counts["gt_500ms"] += 1
                    if gap_ms >= 1000.0:
                        stall_counts["gt_1000ms"] += 1
            prev_t = ev.t_perf

    # Exclude cooldown background requests from per-request stats!
    dispatched_in_window = [
        r for r in records
        if not r.is_cooldown and window_start_perf <= r.sent_perf < window_end_perf
    ]
    aborted_recs = [
        r for r in dispatched_in_window
        if r.status == "client_aborted" or getattr(r, "client_aborted", False)
    ]
    surviving_dispatched = [
        r for r in dispatched_in_window
        if r.status != "client_aborted" and not getattr(r, "client_aborted", False)
    ]
    completed_ok = [r for r in dispatched_in_window if r.status == "ok"]
    errors = [r for r in dispatched_in_window if r.status in ("http_error", "client_error")]
    cancelled = [r for r in dispatched_in_window if r.status == "cancelled_shutdown"]

    if not completed_ok and not errors:
        completed_ok = [
            r for r in records
            if not r.is_cooldown and r.status == "ok" and r.finished_perf >= window_start_perf and r.sent_perf < window_end_perf
        ]

    # Include TTFT from ALL dispatched in-window requests that received a first token (prevents right-censoring!)
    ttfts = [r.ttft_ms for r in dispatched_in_window if r.ttft_ms is not None]
    if not ttfts:
        ttfts = [r.ttft_ms for r in completed_ok if r.ttft_ms is not None]
    e2es = [r.e2e_ms for r in completed_ok]
    user_speeds = [r.user_decode_tok_s for r in completed_ok if r.user_decode_tok_s is not None]
    tpots = [r.tpot_ms for r in completed_ok if r.tpot_ms is not None]

    # Per-class names & effective SLO policy
    class_names = sorted({r.traffic_class for r in records if not r.is_cooldown})
    stage_slo_policy = (
        slo_policy
        if slo_policy is not None
        else build_slo_policy({"classes": [{"name": cname} for cname in class_names]})
    )
    slo_ttft_map = stage_slo_policy.get("ttft_ms_by_class")

    # SLO Goodput denominator includes errors and drain-cancellations, but excludes intentional client aborts!
    slo_pool = surviving_dispatched if surviving_dispatched else completed_ok
    slo_denom = len(slo_pool)
    slo_pass = sum(1 for r in slo_pool if _passes_slo(r, slo_ttft_map))
    slo_goodput_pct = round(slo_pass / slo_denom * 100.0, 1) if slo_denom > 0 else None

    prompt_toks = [r.prompt_tokens for r in completed_ok if r.prompt_tokens is not None]
    comp_toks = [r.effective_completion_tokens for r in completed_ok]
    cached_toks = [r.cached_tokens for r in completed_ok if r.cached_tokens is not None]
    early_eos_count = sum(1 for r in completed_ok if r.early_eos)

    usage_source_counts: dict[str, int] = {}
    prompt_source_counts: dict[str, int] = {}
    for r in completed_ok:
        usage_source_counts[r.token_count_source] = usage_source_counts.get(r.token_count_source, 0) + 1
        psrc = "usage" if r.prompt_tokens is not None else "estimated_target"
        prompt_source_counts[psrc] = prompt_source_counts.get(psrc, 0) + 1

    # Per-class summary
    by_class: dict[str, Any] = {}
    for cname in class_names:
        c_disp = [r for r in dispatched_in_window if r.traffic_class == cname]
        c_surv = [r for r in surviving_dispatched if r.traffic_class == cname]
        c_ok = [r for r in completed_ok if r.traffic_class == cname]
        c_err = [r for r in errors if r.traffic_class == cname]
        c_ttft = [r.ttft_ms for r in c_disp if r.ttft_ms is not None] or [r.ttft_ms for r in c_ok if r.ttft_ms is not None]
        c_e2e = [r.e2e_ms for r in c_ok]
        c_usr = [r.user_decode_tok_s for r in c_ok if r.user_decode_tok_s is not None]
        c_tpot = [r.tpot_ms for r in c_ok if r.tpot_ms is not None]
        c_pool = c_surv if c_surv else c_ok
        c_denom = len(c_pool)
        c_slo = sum(1 for r in c_pool if _passes_slo(r, slo_ttft_map))
        c_ptok = [r.prompt_tokens for r in c_ok if r.prompt_tokens is not None]
        c_otok = [r.effective_completion_tokens for r in c_ok]
        c_cached = [r.cached_tokens for r in c_ok if r.cached_tokens is not None]
        c_early = sum(1 for r in c_ok if r.early_eos)
        by_class[cname] = {
            "completed": len(c_ok),
            "errors": len(c_err),
            "avg_prompt_tokens": round(sum(c_ptok) / len(c_ptok), 1) if c_ptok else None,
            "avg_completion_tokens": round(sum(c_otok) / len(c_otok), 1) if c_otok else None,
            "cache_hit_pct": (
                round(sum(c_cached) / max(1, sum(c_ptok)) * 100.0, 1)
                if c_cached and c_ptok
                else None
            ),
            "early_eos_pct": round(c_early / len(c_ok) * 100.0, 1) if c_ok else 0.0,
            "slo_goodput_pct": round(c_slo / c_denom * 100.0, 1) if c_denom > 0 else None,
            "user_tok_s": summarize_dist(c_usr),
            "tpot_ms": summarize_dist(c_tpot),
            "ttft_ms": summarize_dist(c_ttft),
            "itl_ms": summarize_dist(class_itl_ms.get(cname, [])),
            "burst_gap_ms": summarize_dist(class_burst_gap_ms.get(cname, [])),
            "e2e_ms": summarize_dist(c_e2e),
        }

    # Build normalized 1-second timeline (handles fractional final bucket cleanly)
    timeline = []
    for sec in range(total_buckets):
        bw = max(0.05, min(1.0, measure_s - sec))
        timeline.append({
            "t_s": sec,
            "output_tok_s": round(ts_out_tok[sec] / bw, 1),
            "prefill_tok_s": int(round(ts_prefill_tok[sec] / bw)),
            "active_requests": round(ts_active_time[sec] / bw, 1),
            "ttft_p50_ms": round(statistics.median(ts_ttft_ms[sec]), 1) if ts_ttft_ms[sec] else None,
            "stalls_gt_250ms": ts_stalls_250[sec],
        })

    output_tok_s = in_window_output_tokens / measure_s
    prefill_tok_s = in_window_prefill_tokens / measure_s
    uncached_prefill_tok_s = (
        round(max(0, in_window_prefill_tokens - in_window_cached_tokens) / measure_s, 2)
        if any_cached_reported
        else None
    )
    completed_span_tok_s = sum(comp_toks) / measure_s

    total_dispatched = len(dispatched_in_window)
    err_denom = len(surviving_dispatched) if aborted_recs else total_dispatched
    error_rate_pct = (len(errors) / err_denom * 100.0) if err_denom > 0 else 0.0

    compact_requests = [
        {
            "id": r.request_id,
            "class": r.traffic_class,
            "lane": r.lane_id,
            "turn": r.turn_index,
            "cache_mode": r.expected_cache_mode,
            "sent_rel_s": round(r.sent_perf - window_start_perf, 3),
            "queue_wait_ms": round(r.queue_wait_ms, 2) if r.queue_wait_ms is not None else None,
            "ttft_ms": round(r.ttft_ms, 2) if r.ttft_ms is not None else None,
            "e2e_ms": round(r.e2e_ms, 2),
            "user_tok_s": round(r.user_decode_tok_s, 2) if r.user_decode_tok_s is not None else None,
            "prompt_tokens": r.prompt_tokens,
            "completion_tokens": r.effective_completion_tokens,
            "cached_tokens": r.cached_tokens,
            "max_tokens": r.max_tokens,
            "finish_reason": r.finish_reason,
            "status": r.status,
            "error": r.error_message,
        }
        for r in dispatched_in_window
    ]

    checkpoints = _compute_checkpoints(
        records,
        window_start_perf=window_start_perf,
        window_end_perf=window_end_perf,
        checkpoint_seconds=checkpoint_seconds,
        telemetry_summary=telemetry_summary,
        fallback_tok_scale=fallback_tok_scale,
    )
    stability = compute_checkpoint_stability(
        checkpoints,
        checkpoint_seconds=checkpoint_seconds,
        error_rate_pct=error_rate_pct,
    )

    user_tok_dist = summarize_dist(user_speeds)
    tpot_dist = summarize_dist(tpots)
    stalls_dict = {
        **stall_counts,
        "pct_decode_time_stalled_gt_250ms": (
            round(stalled_gap_ms_250 / total_decode_gap_ms * 100.0, 2)
            if total_decode_gap_ms > 0
            else 0.0
        ),
    }
    # Half-window cold-cache / non-stationarity drift check
    first_tok_s = first_half_output_tokens / half_s
    second_tok_s = second_half_output_tokens / half_s
    throughput_shift_pct = (
        round((second_tok_s - first_tok_s) / first_tok_s * 100.0, 1)
        if first_tok_s > 0.0
        else None
    )
    first_ple: float | None = None
    second_ple: float | None = None
    ple_shift_pp: float | None = None
    if (telemetry_summary or {}).get("engine_detected") == "flare":
        raw_samples = (telemetry_summary or {}).get("samples") or []
        in_win_samples = sorted(
            (
                s for s in raw_samples
                if isinstance(s, dict)
                and isinstance(s.get("data"), dict)
                and 0.0 <= float(s.get("t_s", -1.0)) <= measure_s
            ),
            key=lambda s: float(s["t_s"]),
        )
        first_half_s = [s for s in in_win_samples if float(s["t_s"]) <= half_s]
        second_half_s = [s for s in in_win_samples if float(s["t_s"]) >= half_s]
        if len(first_half_s) >= 2 and len(second_half_s) >= 2:
            s_start = first_half_s[0]["data"]
            s_mid_1 = first_half_s[-1]["data"]
            s_mid_2 = second_half_s[0]["data"]
            s_end = second_half_s[-1]["data"]
            d_gpu_1 = max(0, int(s_mid_1.get("replay_gpu_ns", 0)) - int(s_start.get("replay_gpu_ns", 0)))
            d_ple_1 = max(0, int(s_mid_1.get("replay_readiness_wait_ns", 0)) - int(s_start.get("replay_readiness_wait_ns", 0)))
            d_gpu_2 = max(0, int(s_end.get("replay_gpu_ns", 0)) - int(s_mid_2.get("replay_gpu_ns", 0)))
            d_ple_2 = max(0, int(s_end.get("replay_readiness_wait_ns", 0)) - int(s_mid_2.get("replay_readiness_wait_ns", 0)))
            if d_gpu_1 > 0:
                first_ple = d_ple_1 / d_gpu_1 * 100.0
            if d_gpu_2 > 0:
                second_ple = d_ple_2 / d_gpu_2 * 100.0
            if first_ple is not None and second_ple is not None:
                ple_shift_pp = round(second_ple - first_ple, 2)

    half_window_drift = {
        "first_half_output_tok_s": round(first_tok_s, 1),
        "second_half_output_tok_s": round(second_tok_s, 1),
        "throughput_shift_pct": throughput_shift_pct,
        "first_half_ple_wait_pct": round(first_ple, 2) if first_ple is not None else None,
        "second_half_ple_wait_pct": round(second_ple, 2) if second_ple is not None else None,
        "ple_wait_shift_pp": ple_shift_pp,
    }

    comparability_dict = {
        "dispatched_in_window": total_dispatched,
        "completed_ok": len(completed_ok),
        "errors": len(errors),
        "cancelled_at_shutdown": len(cancelled),
        "error_rate_pct": round(error_rate_pct, 2),
        "avg_prompt_tokens": round(sum(prompt_toks) / len(prompt_toks), 1) if prompt_toks else None,
        "avg_completion_tokens": round(sum(comp_toks) / len(comp_toks), 1) if comp_toks else None,
        "reported_cache_hit_pct": (
            round(sum(cached_toks) / max(1, sum(prompt_toks)) * 100.0, 1)
            if cached_toks and prompt_toks
            else None
        ),
        "early_eos_count": early_eos_count,
        "early_eos_pct": round(early_eos_count / len(completed_ok) * 100.0, 1) if completed_ok else 0.0,
        "token_count_sources": usage_source_counts,
        "prompt_token_sources": prompt_source_counts,
        "sample_errors": [r.error_message for r in errors[:5] if r.error_message],
        "half_window_drift": half_window_drift,
    }
    sanity = summarize_sanity(completed_ok, expected_schemas, expected_tools=expected_tools)
    reasoning_recs = [r for r in completed_ok if getattr(r, "has_reasoning", False)]
    reasoning_summary: dict[str, Any] | None = None
    if reasoning_recs:
        ttfa_vals = [r.ttfa_ms for r in reasoning_recs if r.ttfa_ms is not None]
        think_vals = [r.think_pct for r in reasoning_recs if r.think_pct is not None]
        reasoning_summary = {
            "reasoning_request_count": len(reasoning_recs),
            "reasoning_request_pct": round(len(reasoning_recs) / max(1, len(completed_ok)) * 100.0, 1),
            "ttfa_ms": summarize_dist(ttfa_vals),
            "think_pct": summarize_dist(think_vals),
        }
    abort_resilience: dict[str, Any] | None = None
    if cancel_rate > 0.0 or aborted_recs:
        abort_resilience = {
            "cancel_rate": round(float(cancel_rate), 3),
            "aborted_count": len(aborted_recs),
            "prefill_aborts": sum(1 for r in aborted_recs if getattr(r, "abort_phase", None) == "prefill"),
            "decode_aborts": sum(1 for r in aborted_recs if getattr(r, "abort_phase", None) == "decode"),
            "surviving_completed_ok": len(completed_ok),
            "surviving_errors": len(errors),
            "surviving_error_rate_pct": round(error_rate_pct, 2),
            "post_drain_active_slots": post_drain_active_slots,
            "post_drain_kv_alloc_pct": post_drain_kv_alloc_pct,
            "leak_suspected": bool(post_drain_active_slots is not None and post_drain_active_slots > 0),
        }

    client_diags = build_client_diagnostics(
        by_class=by_class,
        stalls=stalls_dict,
        comparability=comparability_dict,
        user_tok_s=user_tok_dist,
        slo_goodput_pct=slo_goodput_pct,
        open_loop_info=open_loop_info,
        window_seconds=measure_s,
        stopped_early=stopped_early,
        sanity=sanity,
        abort_resilience=abort_resilience,
    )

    out: dict[str, Any] = {
        "concurrency": concurrency,
        "warmup_seconds": round(warmup_seconds, 2),
        "measure_seconds": round(measure_s, 2),
        "checkpoint_seconds": round(checkpoint_seconds, 2) if checkpoint_seconds > 0 else None,
        "slo_policy": stage_slo_policy,
        "throughput": {
            "in_window_output_tok_s": round(output_tok_s, 2),
            "in_window_prefill_tok_s": round(prefill_tok_s, 2),
            "in_window_uncached_prefill_tok_s": uncached_prefill_tok_s,
            "in_window_combined_tok_s": round(output_tok_s + prefill_tok_s, 2),
            "completed_requests_per_min": round(len(completed_ok) / measure_s * 60.0, 2),
            "completed_output_tok_s_check": round(completed_span_tok_s, 2),
            "user_decode_tok_s": user_tok_dist,
            "slo_goodput_pct": slo_goodput_pct,
            "in_window_output_tokens": round(in_window_output_tokens, 1),
            "in_window_prefill_tokens": in_window_prefill_tokens,
            "in_window_cached_tokens": in_window_cached_tokens if any_cached_reported else None,
            "in_window_sse_events": in_window_events,
        },
        "latency": {
            "ttft_ms": summarize_dist(ttfts),
            "tpot_ms": tpot_dist,
            "median_tpot_ms": tpot_dist["p50"],
            "avg_tpot_ms": tpot_dist["mean"],
            "itl_ms": summarize_dist(all_itl_ms),
            "burst_gap_ms": summarize_dist(all_burst_gap_ms),
            "e2e_ms": summarize_dist(e2es),
            "stalls": stalls_dict,
            "itl_histogram": itl_hist,
            "burst_gap_histogram": burst_gap_hist,
        },
        "reasoning": reasoning_summary,
        "comparability": comparability_dict,
        "sanity": sanity,
        "client_diagnostics": client_diags,
        "by_class": by_class,
        "checkpoints": checkpoints,
        "timeline": timeline,
        "telemetry": telemetry_summary,
        "requests": compact_requests,
    }
    if open_loop_info:
        out["open_loop"] = open_loop_info
    if abort_resilience is not None:
        out["abort_resilience"] = abort_resilience
    if stability is not None:
        out["stability"] = stability
    if stopped_early:
        out["stopped_early"] = True
        if planned_measure_seconds is not None:
            out["planned_measure_seconds"] = round(planned_measure_seconds, 2)
    return out


class _LiveCheckpointTracker:
    """Emits live rolling-average checkpoints during the measurement window."""

    def __init__(
        self,
        *,
        interval_s: float,
        window_start_perf: float,
        monitor: LiveMonitor | None,
        checkpoint_cb: Any,
    ) -> None:
        self.interval_s = interval_s
        self.window_start_perf = window_start_perf
        self.monitor = monitor
        self.checkpoint_cb = checkpoint_cb
        self.next_mark_s = interval_s if interval_s > 0 else float("inf")
        self.prev_mark_s = 0.0
        self.prev_emit_perf = window_start_perf
        self.idx = 0
        self._lock = threading.Lock()
        self._iv_tokens = 0.0
        self._cum_tokens = 0.0
        self._iv_ttfts: list[float] = []
        self._iv_burst_gaps: list[float] = []
        self._iv_stalls_250 = 0
        self._iv_completed = 0
        self._iv_errors = 0

    def on_token(self, count: float, *, first_ttft_ms: float | None = None, gap_ms: float | None = None) -> None:
        if self.interval_s <= 0:
            return
        now = time.perf_counter()
        if now < self.window_start_perf:
            return
        with self._lock:
            self._iv_tokens += count
            self._cum_tokens += count
            if first_ttft_ms is not None:
                self._iv_ttfts.append(first_ttft_ms)
            if gap_ms is not None:
                if gap_ms >= 1.0:
                    self._iv_burst_gaps.append(gap_ms)
                if gap_ms >= 250.0:
                    self._iv_stalls_250 += 1

    def on_request_end(self, status: str) -> None:
        if self.interval_s <= 0:
            return
        if time.perf_counter() < self.window_start_perf:
            return
        with self._lock:
            if status == "ok":
                self._iv_completed += 1
            elif status in ("http_error", "client_error"):
                self._iv_errors += 1

    def _emit_one(self, mark_s: float, now_perf: float, telemetry: TelemetrySidecar) -> None:
        dt = max(0.05, now_perf - self.prev_emit_perf)
        cum_dt = max(0.05, now_perf - self.window_start_perf)
        with self._lock:
            iv_tok = self._iv_tokens
            cum_tok = self._cum_tokens
            iv_ttfts = list(self._iv_ttfts)
            iv_gaps = list(self._iv_burst_gaps)
            iv_stalls = self._iv_stalls_250
            iv_comp = self._iv_completed
            iv_err = self._iv_errors
            self._iv_tokens = 0.0
            self._iv_ttfts.clear()
            self._iv_burst_gaps.clear()
            self._iv_stalls_250 = 0
            self._iv_completed = 0
            self._iv_errors = 0

        self.idx += 1
        kv_pct: float | None = None
        if telemetry.engine_detected == "flare" and telemetry.samples:
            kv_pct = flare_kv_stats(telemetry.samples[-1]["data"])["allocated_pct"]

        gap_p50 = round(statistics.median(iv_gaps), 1) if iv_gaps else None
        cp = {
            "index": self.idx,
            "label": f"{format_duration_short(self.prev_mark_s)}-{format_duration_short(mark_s)}",
            "at_label": format_duration_short(mark_s),
            "interval_output_tok_s": round(iv_tok / dt, 1),
            "cumulative_output_tok_s": round(cum_tok / cum_dt, 1),
            "interval_ttft_p50_ms": round(statistics.median(iv_ttfts), 1) if iv_ttfts else None,
            "interval_ttft_p99_ms": round(percentile(iv_ttfts, 0.99) or 0.0, 1) if iv_ttfts else None,
            "interval_burst_gap_p50_ms": gap_p50,
            "interval_itl_p50_ms": gap_p50,
            "interval_stalls_gt_250ms": iv_stalls,
            "interval_completed": iv_comp,
            "interval_errors": iv_err,
            "kv_pct": kv_pct,
        }
        if self.monitor:
            self.monitor.record_checkpoint(cp)
        if self.checkpoint_cb:
            self.checkpoint_cb(cp)
        self.prev_mark_s = mark_s
        self.prev_emit_perf = now_perf

    def poll(self, elapsed_s: float, telemetry: TelemetrySidecar) -> None:
        if self.interval_s <= 0 or elapsed_s < self.next_mark_s:
            return
        now = time.perf_counter()
        while elapsed_s >= self.next_mark_s:
            mark = self.next_mark_s
            self._emit_one(mark, now, telemetry)
            self.next_mark_s += self.interval_s

    def flush_final(self, measure_s: float, telemetry: TelemetrySidecar) -> None:
        if self.interval_s <= 0:
            return
        if measure_s - self.prev_mark_s >= max(1.0, self.interval_s * 0.2):
            self._emit_one(measure_s, time.perf_counter(), telemetry)


class ConcurrencyWave:
    """Deterministic seeded time-schedule fluctuating target concurrency in [min_c, max_c]."""

    def __init__(
        self,
        *,
        min_c: int,
        max_c: int,
        seed: int,
        dwell_seconds: tuple[float, float] = (4.0, 9.0),
    ) -> None:
        self.max_c = max(1, int(max_c))
        self.min_c = max(1, min(self.max_c, int(min_c)))
        self.seed = int(seed)
        self._dwell_lo = max(0.15, float(dwell_seconds[0]))
        self._dwell_hi = max(self._dwell_lo, float(dwell_seconds[1]))
        self._rng = random.Random(self.seed ^ 0x51A7E123)
        self._steps: list[tuple[float, int]] = []
        self._horizon: float = 0.0
        self._last_level: int | None = None
        self._lock = threading.Lock()
        self._extend_to(120.0)

    def _extend_to(self, t_s: float) -> None:
        while self._horizon <= t_s + 30.0:
            if self.min_c >= self.max_c:
                lvl = self.max_c
            else:
                choices = [c for c in range(self.min_c, self.max_c + 1) if c != self._last_level]
                lvl = self._rng.choice(choices) if choices else self.max_c
            dwell = self._rng.uniform(self._dwell_lo, self._dwell_hi)
            self._horizon += dwell
            self._steps.append((self._horizon, lvl))
            self._last_level = lvl

    def target_at(self, elapsed_s: float) -> int:
        t = max(0.0, float(elapsed_s))
        with self._lock:
            if t >= self._horizon:
                self._extend_to(t)
            for end_t, lvl in self._steps:
                if t < end_t:
                    return lvl
            return self._steps[-1][1]


def _pick_weighted_class(rng: random.Random, class_pool: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministically sample a traffic class spec by weight."""
    total_w = sum(max(1, int(c.get("weight", 1))) for c in class_pool)
    pick = rng.uniform(0.0, float(total_w))
    acc = 0.0
    for cspec in class_pool:
        acc += float(max(1, int(cspec.get("weight", 1))))
        if pick <= acc:
            return cspec
    return class_pool[-1]


class _ToolTrackingFactoryProxy:
    """Thin proxy around a prompt factory to capture req.expected_tools on async paths."""

    def __init__(self, inner: Any, expected_tools: dict[str, list[dict[str, Any]]]) -> None:
        self._inner = inner
        self._expected_tools = expected_tools

    def next_request(self, lane_id: int, cls_spec: dict[str, Any]) -> GeneratedRequest:
        req = self._inner.next_request(lane_id, cls_spec)
        exp_tools = getattr(req, "expected_tools", None)
        if exp_tools:
            self._expected_tools[req.request_id] = exp_tools
        return req

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _run_closed_loop_stage(
    client: OpenAISSEClient,
    model: str,
    scenario: dict[str, Any],
    *,
    concurrency: int,
    warmup_seconds: float,
    duration_seconds: float,
    drain_seconds: float,
    stagger_seconds: float,
    seed: int,
    run_nonce: str,
    prompt_scale: float,
    output_scale: float,
    echo_assistant: bool = False,
    progress_cb: Any = None,
    monitor: LiveMonitor | None = None,
    stage_prefix: str = "",
    checkpoint_seconds: float = 0.0,
    checkpoint_cb: Any = None,
    stop_early: threading.Event | None = None,
    transport: str = "threads",
    insecure_tls: bool = False,
    trace_entries: list[dict[str, Any]] | None = None,
    cancel_rate: float = 0.0,
    initial_chars_per_token: float = CHARS_PER_TOKEN,
    calibrate_during_warmup: bool = False,
    calibrated_cpt_out: list[float | None] | None = None,
    sampling_fuzzer: Any = None,
) -> dict[str, Any]:
    lane_classes = assign_lanes(scenario["classes"], concurrency)
    min_c_ratio = scenario.get("min_concurrency_ratio")
    concurrency_wave: ConcurrencyWave | None = None
    if min_c_ratio is not None and float(min_c_ratio) < 1.0 and concurrency > 1:
        wave_min_c = max(1, int(concurrency * float(min_c_ratio)))
        raw_dwell = scenario.get("fluctuate_dwell_seconds") or [4.0, 9.0]
        concurrency_wave = ConcurrencyWave(
            min_c=wave_min_c,
            max_c=concurrency,
            seed=seed,
            dwell_seconds=(float(raw_dwell[0]), float(raw_dwell[1])),
        )
    random_class_pool: list[dict[str, Any]] | None = (
        list(scenario["classes"])
        if (bool(scenario.get("random_class_per_request")) and trace_entries is None and scenario.get("classes"))
        else None
    )
    if trace_entries is not None:
        from .replay import TracePromptFactory

        factory: Any = TracePromptFactory(
            trace_entries,
            seed=seed,
            run_nonce=run_nonce,
            prompt_scale=prompt_scale,
            output_scale=output_scale,
            echo_assistant=echo_assistant,
        )
    else:
        factory = DeterministicPromptFactory(
            seed=seed,
            run_nonce=run_nonce,
            prompt_scale=prompt_scale,
            output_scale=output_scale,
            echo_assistant=echo_assistant,
            lane_classes=lane_classes,
            chars_per_token=initial_chars_per_token,
        )

    abort_spec_fn = _make_abort_spec_fn(cancel_rate, seed)
    warmup_calibrated = [False]
    post_drain_active_slots: int | None = None
    post_drain_kv_alloc_pct: float | None = None

    telemetry = TelemetrySidecar(
        client,
        poll_interval_s=1.0,
        on_sample=(monitor.on_telemetry if monitor else None),
    )
    detected_engine = telemetry.probe()
    if monitor:
        monitor.set_engine(detected_engine)
        default_st_lbl = (
            f"C={concurrency_wave.min_c}-{concurrency}"
            if concurrency_wave is not None
            else f"C={concurrency}"
        )
        monitor.set_stage(stage_prefix.strip() or default_st_lbl, concurrency)
        monitor.set_lane_classes([c["name"] for c in lane_classes])
        monitor.set_class_specs(scenario.get("classes"))

    stage_start_perf = time.perf_counter()
    window_start_perf = stage_start_perf + warmup_seconds
    window_end_perf = window_start_perf + duration_seconds
    cp_tracker = _LiveCheckpointTracker(
        interval_s=checkpoint_seconds,
        window_start_perf=window_start_perf,
        monitor=monitor,
        checkpoint_cb=checkpoint_cb,
    )

    telemetry.start(window_start_perf)
    expected_tools: dict[str, list[dict[str, Any]]] = {}

    if transport == "async":
        from .async_client import run_async_closed_loop_records

        interrupted = False
        try:
            (
                records,
                effective_start_perf,
                effective_end_perf,
                effective_warmup_s,
                stopped_early,
                expected_schemas,
            ) = run_async_closed_loop_records(
                base_url=f"{client.origin}{client.chat_path}",
                api_key=client.api_key,
                timeout_seconds=client.timeout_seconds,
                insecure_tls=insecure_tls,
                include_stream_options=client._include_stream_options,
                temperature=client.temperature,
                seed=seed,
                extra_body=client.extra_body,
                model=model,
                lane_classes=lane_classes,
                factory=_ToolTrackingFactoryProxy(factory, expected_tools),
                telemetry=telemetry,
                cp_tracker=cp_tracker,
                concurrency=concurrency,
                warmup_seconds=warmup_seconds,
                duration_seconds=duration_seconds,
                drain_seconds=drain_seconds,
                stagger_seconds=stagger_seconds,
                echo_assistant=echo_assistant,
                capture_text=True,
                progress_cb=progress_cb,
                monitor=monitor,
                stage_prefix=stage_prefix,
                stop_early=stop_early,
                abort_spec_fn=abort_spec_fn,
                concurrency_wave=concurrency_wave,
                random_class_pool=random_class_pool,
                sampling_fuzzer=sampling_fuzzer,
            )
        except KeyboardInterrupt:
            interrupted = True
            raise
        finally:
            if cancel_rate > 0.0 and not interrupted:
                if stop_early is not None:
                    stop_early.wait(0.35)
                else:
                    time.sleep(0.35)
                post_drain_active_slots, post_drain_kv_alloc_pct = _probe_post_drain_metrics(
                    client, detected_engine
                )
            telemetry.stop()
    else:
        factory_lock = threading.Lock()
        records = []
        expected_schemas = {}
        records_lock = threading.Lock()

        drain_stop = threading.Event()
        hard_cancel = threading.Event()
        inflight_counter = [0]
        in_window_active = [0]
        inflight_lock = threading.Lock()
        scale_est = _ChunkScaleEstimator()

        def lane_worker(lane_id: int, cls_spec: dict[str, Any]) -> None:
            if stagger_seconds > 0 and concurrency > 1:
                delay = (lane_id / float(concurrency)) * stagger_seconds
                if drain_stop.wait(delay):
                    return

            think_rng = random.Random(seed ^ (lane_id * 0x9E3779B1))
            cls_rng = random.Random(seed ^ (lane_id * 0x517CC1B7) ^ 0xA5A5A5A5)
            active_cls: dict[str, Any] | None = None
            seq_idx = 0

            while not drain_stop.is_set() and not hard_cancel.is_set():
                now_dispatch = time.perf_counter()
                is_cooldown = now_dispatch >= window_end_perf
                # During cooldown, stop spawning once all in-window requests have finished!
                if is_cooldown:
                    with inflight_lock:
                        if in_window_active[0] <= 0:
                            break
                elif concurrency_wave is not None and lane_id >= concurrency_wave.target_at(now_dispatch - stage_start_perf):
                    if drain_stop.wait(0.05):
                        return
                    continue

                with factory_lock:
                    if random_class_pool:
                        if (
                            active_cls is not None
                            and active_cls.get("kind") in ("agentic_multiturn", "chat_multiturn")
                            and hasattr(factory, "has_open_session")
                            and factory.has_open_session(lane_id)
                        ):
                            cur_cls = active_cls
                        else:
                            cur_cls = _pick_weighted_class(cls_rng, random_class_pool)
                            active_cls = cur_cls
                    else:
                        cur_cls = cls_spec
                    req = factory.next_request(lane_id, cur_cls)

                think_min, think_max = cur_cls.get("think_time_ms", [0, 0])
                need_echo = (
                    cur_cls.get("kind") in ("agentic_multiturn", "chat_multiturn")
                    and (echo_assistant or bool(cur_cls.get("echo_assistant", False)))
                )
                exp_schema = getattr(req, "expected_schema", None)
                exp_tools = getattr(req, "expected_tools", None)
                if exp_schema is not None or exp_tools:
                    with records_lock:
                        if exp_schema is not None:
                            expected_schemas[req.request_id] = exp_schema
                        if exp_tools:
                            expected_tools[req.request_id] = exp_tools

                is_in_win = (not is_cooldown) and (window_start_perf <= now_dispatch < window_end_perf)
                with inflight_lock:
                    inflight_counter[0] += 1
                    if is_in_win:
                        in_window_active[0] += 1

                if monitor:
                    monitor.on_request_start(
                        lane_id, req.traffic_class, req.max_tokens, req.turn_index, req.target_prompt_tokens
                    )
                req_sent = time.perf_counter()
                req_state = [None]

                def _on_tok(cnt: int, is_r: bool, _lid: int = lane_id, _sent: float = req_sent, _st: list[Any] = req_state) -> None:
                    now_t = time.perf_counter()
                    scaled_cnt = cnt * scale_est.current_scale() if cnt == 1 else float(cnt)
                    if monitor:
                        monitor.on_token(_lid, scaled_cnt, is_r)
                    if checkpoint_seconds > 0:
                        if _st[0] is None:
                            cp_tracker.on_token(scaled_cnt, first_ttft_ms=(now_t - _sent) * 1000.0)
                        else:
                            cp_tracker.on_token(scaled_cnt, gap_ms=(now_t - _st[0]) * 1000.0)
                        _st[0] = now_t

                req_chars = (
                    measure_request_prompt_chars(req)
                    if (calibrate_during_warmup and req_sent < window_start_perf)
                    else 0
                )
                abort_ms: float | None = None
                abort_chunks: int | None = None
                if abort_spec_fn is not None:
                    spec = abort_spec_fn(req)
                    if spec is not None:
                        abort_ms, abort_chunks = spec
                if sampling_fuzzer is not None:
                    sampling_fuzzer.mutate_request(
                        req,
                        seq_index=seq_idx,
                        will_abort=(abort_ms is not None or abort_chunks is not None),
                    )
                seq_idx += 1

                try:
                    tok_cb = _on_tok if (monitor or checkpoint_seconds > 0) else None
                    rec = client.send_streaming(
                        model,
                        req,
                        cancel_event=hard_cancel,
                        on_token=tok_cb,
                        capture_text=True,
                        is_cooldown=is_cooldown,
                        abort_after_ms=abort_ms,
                        abort_after_chunks=abort_chunks,
                    )
                finally:
                    with inflight_lock:
                        inflight_counter[0] -= 1
                        if is_in_win:
                            in_window_active[0] = max(0, in_window_active[0] - 1)

                scale_est.observe(rec)
                if (
                    calibrate_during_warmup
                    and req_chars > 0
                    and rec.status == "ok"
                    and rec.token_count_source == "usage"
                    and rec.prompt_tokens
                    and rec.sent_perf < window_start_perf
                    and hasattr(factory, "calibrate_chars_per_token")
                ):
                    factory.calibrate_chars_per_token(req_chars, rec.prompt_tokens)
                    warmup_calibrated[0] = True
                if need_echo and rec.status == "ok":
                    with factory_lock:
                        factory.record_assistant_reply(lane_id, rec.assistant_content, rec.assistant_reasoning)

                if monitor:
                    if rec.status != "client_aborted":
                        monitor.observe_prompt_tokens(rec.prompt_tokens, req.target_prompt_tokens, rec.cached_tokens)
                    monitor.on_request_end(lane_id, rec.status)
                if not is_cooldown:
                    cp_tracker.on_request_end(rec.status)

                with records_lock:
                    records.append(rec)

                if drain_stop.is_set() or hard_cancel.is_set():
                    break
                if think_max > 0:
                    pause_s = think_rng.uniform(think_min, think_max) / 1000.0
                    if drain_stop.wait(pause_s):
                        break

        def _emit_phase(phase: str, elapsed: float, total: float) -> None:
            label_p = f"{stage_prefix}{phase}" if stage_prefix else phase
            if monitor:
                monitor.set_phase(label_p, elapsed, total)
            if progress_cb:
                progress_cb(label_p, elapsed, total, inflight_counter[0], len(records))

        pool = concurrent.futures.ThreadPoolExecutor(max_workers=concurrency)
        futures = [pool.submit(lane_worker, i, lane_classes[i]) for i in range(concurrency)]
        stopped_early = False
        interrupted = False
        effective_start_perf = window_start_perf
        effective_end_perf = window_end_perf
        effective_warmup_s = warmup_seconds
        try:
            # Phase 1: Warmup
            while time.perf_counter() < window_start_perf:
                if stop_early is not None and stop_early.is_set():
                    stopped_early = True
                    break
                now = time.perf_counter()
                _emit_phase("warmup", now - stage_start_perf, warmup_seconds)
                time.sleep(min(0.15, max(0.02, window_start_perf - now)))

            if not stopped_early:
                # Phase 2: Steady-State Measurement Window
                telemetry.mark_window_start()
                while time.perf_counter() < window_end_perf:
                    if stop_early is not None and stop_early.is_set():
                        stopped_early = True
                        effective_end_perf = max(window_start_perf + 0.1, time.perf_counter())
                        break
                    now = time.perf_counter()
                    el = now - window_start_perf
                    cp_tracker.poll(el, telemetry)
                    _emit_phase("measure", el, duration_seconds)
                    time.sleep(min(0.15, max(0.02, window_end_perf - now)))

                actual_meas = max(0.1, effective_end_perf - window_start_perf)
                cp_tracker.poll(actual_meas, telemetry)
                cp_tracker.flush_final(actual_meas, telemetry)
                telemetry.mark_window_end()

                if not stopped_early:
                    # Phase 3: Loaded Cooldown Drain (keep full C until in-window requests finish!)
                    drain_deadline = time.perf_counter() + drain_seconds
                    while time.perf_counter() < drain_deadline:
                        if stop_early is not None and stop_early.is_set():
                            break
                        with inflight_lock:
                            rem_in_win = in_window_active[0]
                        if rem_in_win <= 0:
                            break
                        _emit_phase("drain", time.perf_counter() - window_end_perf, drain_seconds)
                        time.sleep(0.15)
            else:
                # Stopped during warmup: aggregate whatever ran so far cleanly
                effective_start_perf = stage_start_perf
                effective_end_perf = max(stage_start_perf + 0.1, time.perf_counter())
                effective_warmup_s = 0.0
                telemetry.mark_window_end()
        except KeyboardInterrupt:
            interrupted = True
            drain_stop.set()
            hard_cancel.set()
            client.abort_all_inflight()
            raise
        finally:
            drain_stop.set()
            hard_cancel.set()
            client.abort_all_inflight()
            concurrent.futures.wait(futures, timeout=3.0)
            pool.shutdown(wait=False, cancel_futures=True)
            if cancel_rate > 0.0 and not interrupted:
                if stop_early is not None:
                    stop_early.wait(0.35)
                else:
                    time.sleep(0.35)
                post_drain_active_slots, post_drain_kv_alloc_pct = _probe_post_drain_metrics(
                    client, detected_engine
                )
            telemetry.stop()

    if (
        calibrated_cpt_out is not None
        and calibrate_during_warmup
        and warmup_calibrated[0]
        and hasattr(factory, "chars_per_token")
    ):
        calibrated_cpt_out[0] = round(float(factory.chars_per_token), 3)

    actual_window_s = max(0.1, effective_end_perf - effective_start_perf)
    tel_summary = telemetry.summarize(window_seconds=actual_window_s, target_concurrency=concurrency)
    return aggregate_stage(
        records,
        window_start_perf=effective_start_perf,
        window_end_perf=effective_end_perf,
        warmup_seconds=effective_warmup_s,
        concurrency=concurrency,
        telemetry_summary=tel_summary,
        checkpoint_seconds=checkpoint_seconds,
        slo_policy=build_slo_policy(scenario),
        stopped_early=stopped_early,
        planned_measure_seconds=duration_seconds if stopped_early else None,
        expected_schemas=expected_schemas,
        expected_tools=expected_tools,
        cancel_rate=cancel_rate,
        post_drain_active_slots=post_drain_active_slots,
        post_drain_kv_alloc_pct=post_drain_kv_alloc_pct,
    )


def _run_open_loop_stage(
    client: OpenAISSEClient,
    model: str,
    scenario: dict[str, Any],
    *,
    max_inflight: int,
    rps: float,
    warmup_seconds: float,
    duration_seconds: float,
    drain_seconds: float,
    seed: int,
    run_nonce: str,
    prompt_scale: float,
    output_scale: float,
    echo_assistant: bool = False,
    progress_cb: Any = None,
    monitor: LiveMonitor | None = None,
    stage_prefix: str = "",
    checkpoint_seconds: float = 0.0,
    checkpoint_cb: Any = None,
    stop_early: threading.Event | None = None,
    transport: str = "threads",
    insecure_tls: bool = False,
    trace_entries: list[dict[str, Any]] | None = None,
    replay_timing: bool = False,
    cancel_rate: float = 0.0,
    initial_chars_per_token: float = CHARS_PER_TOKEN,
    calibrate_during_warmup: bool = False,
    calibrated_cpt_out: list[float | None] | None = None,
) -> dict[str, Any]:
    if not replay_timing and rps <= 0:
        raise ValueError("open-loop --rps must be > 0")

    classes = scenario["classes"]
    weights = [c["weight"] for c in classes]
    lane_classes = assign_lanes(classes, max(16, min(max_inflight, 64)))
    class_to_lanes: dict[str, list[int]] = {}
    for lid, cspec in enumerate(lane_classes):
        class_to_lanes.setdefault(cspec["name"], []).append(lid)

    if trace_entries is not None:
        from .replay import TracePromptFactory

        factory: Any = TracePromptFactory(
            trace_entries,
            seed=seed,
            run_nonce=run_nonce,
            prompt_scale=prompt_scale,
            output_scale=output_scale,
            echo_assistant=echo_assistant,
        )
    else:
        factory = DeterministicPromptFactory(
            seed=seed,
            run_nonce=run_nonce,
            prompt_scale=prompt_scale,
            output_scale=output_scale,
            echo_assistant=echo_assistant,
            lane_classes=lane_classes,
            chars_per_token=initial_chars_per_token,
        )

    abort_spec_fn = _make_abort_spec_fn(cancel_rate, seed)
    warmup_calibrated = [False]
    post_drain_active_slots: int | None = None
    post_drain_kv_alloc_pct: float | None = None

    arrival_rng = random.Random(seed ^ 0x51A7BEEF)
    if replay_timing:
        if not hasattr(factory, "has_timestamps") or not factory.has_timestamps():
            raise ValueError("--replay-timing requires a prompt trace containing timestamps")
        schedule = factory.build_replay_schedule(
            warmup_seconds=warmup_seconds,
            duration_seconds=duration_seconds,
        )
        total_issue_s = max(0.001, warmup_seconds + duration_seconds)
        effective_rps = (len(schedule) / total_issue_s) if schedule else max(0.01, float(rps or 1.0))
    else:
        effective_rps = float(rps)
        schedule = []
        t_cursor = 0.0
        total_issue_s = warmup_seconds + duration_seconds
        while t_cursor < total_issue_s:
            cls_spec = arrival_rng.choices(classes, weights=weights, k=1)[0]
            schedule.append((t_cursor, cls_spec))
            t_cursor += arrival_rng.expovariate(effective_rps)

    telemetry = TelemetrySidecar(
        client,
        poll_interval_s=1.0,
        on_sample=(monitor.on_telemetry if monitor else None),
    )
    detected_engine = telemetry.probe()
    if monitor:
        monitor.set_engine(detected_engine)
        default_stage_lbl = f"replay@{effective_rps:.1f}rps" if replay_timing else f"open@{effective_rps:.1f}rps"
        monitor.set_stage(stage_prefix.strip() or default_stage_lbl, max_inflight)
        monitor.set_class_specs(scenario.get("classes"))

    stage_start_perf = time.perf_counter()
    window_start_perf = stage_start_perf + warmup_seconds
    window_end_perf = window_start_perf + duration_seconds
    cp_tracker = _LiveCheckpointTracker(
        interval_s=checkpoint_seconds,
        window_start_perf=window_start_perf,
        monitor=monitor,
        checkpoint_cb=checkpoint_cb,
    )
    telemetry.start(window_start_perf)
    expected_tools: dict[str, list[dict[str, Any]]] = {}

    if transport == "async":
        from .async_client import run_async_open_loop_records

        interrupted = False
        try:
            (
                records,
                effective_start_perf,
                effective_end_perf,
                effective_warmup_s,
                stopped_early,
                open_loop_extra,
                expected_schemas,
            ) = run_async_open_loop_records(
                base_url=f"{client.origin}{client.chat_path}",
                api_key=client.api_key,
                timeout_seconds=client.timeout_seconds,
                insecure_tls=insecure_tls,
                include_stream_options=client._include_stream_options,
                temperature=client.temperature,
                seed=seed,
                extra_body=client.extra_body,
                model=model,
                schedule=schedule,
                class_to_lanes=class_to_lanes,
                factory=_ToolTrackingFactoryProxy(factory, expected_tools),
                telemetry=telemetry,
                cp_tracker=cp_tracker,
                max_inflight=max_inflight,
                rps=effective_rps,
                warmup_seconds=warmup_seconds,
                duration_seconds=duration_seconds,
                drain_seconds=drain_seconds,
                echo_assistant=echo_assistant,
                capture_text=True,
                progress_cb=progress_cb,
                monitor=monitor,
                stage_prefix=stage_prefix,
                stop_early=stop_early,
                abort_spec_fn=abort_spec_fn,
            )
        except KeyboardInterrupt:
            interrupted = True
            raise
        finally:
            if cancel_rate > 0.0 and not interrupted:
                if stop_early is not None:
                    stop_early.wait(0.35)
                else:
                    time.sleep(0.35)
                post_drain_active_slots, post_drain_kv_alloc_pct = _probe_post_drain_metrics(
                    client, detected_engine
                )
            telemetry.stop()
        in_window_dispatched = int(open_loop_extra.get("in_window_dispatched", 0))
        cap_blocked_count = int(open_loop_extra.get("cap_blocked_count", 0))
    else:
        factory_lock = threading.Lock()
        records = []
        expected_schemas = {}
        records_lock = threading.Lock()

        hard_cancel = threading.Event()
        sem = threading.Semaphore(max_inflight)
        inflight_counter = [0]
        inflight_lock = threading.Lock()
        free_slots: list[int] = list(range(max_inflight - 1, -1, -1))
        busy_virtual_lanes: set[int] = set()
        next_ephemeral_lane = [len(lane_classes) + 100]
        scale_est = _ChunkScaleEstimator()

        cap_blocked_count = 0
        in_window_dispatched = 0

        def run_one(req: GeneratedRequest, vis_slot: int, virt_lane: int, need_echo: bool, sched_perf: float) -> None:
            if monitor:
                monitor.on_request_start(
                    vis_slot, req.traffic_class, req.max_tokens, req.turn_index, req.target_prompt_tokens
                )
            req_sent = time.perf_counter()
            req_state = [None]

            def _on_tok(cnt: int, is_r: bool, _s: int = vis_slot, _sent: float = req_sent, _st: list[Any] = req_state) -> None:
                now_t = time.perf_counter()
                scaled_cnt = cnt * scale_est.current_scale() if cnt == 1 else float(cnt)
                if monitor:
                    monitor.on_token(_s, scaled_cnt, is_r)
                if checkpoint_seconds > 0:
                    if _st[0] is None:
                        cp_tracker.on_token(scaled_cnt, first_ttft_ms=(now_t - _sent) * 1000.0)
                    else:
                        cp_tracker.on_token(scaled_cnt, gap_ms=(now_t - _st[0]) * 1000.0)
                    _st[0] = now_t

            req_chars = (
                measure_request_prompt_chars(req)
                if (calibrate_during_warmup and req_sent < window_start_perf)
                else 0
            )
            abort_ms: float | None = None
            abort_chunks: int | None = None
            if abort_spec_fn is not None:
                spec = abort_spec_fn(req)
                if spec is not None:
                    abort_ms, abort_chunks = spec

            rec_status = "client_error"
            try:
                tok_cb = _on_tok if (monitor or checkpoint_seconds > 0) else None
                rec = client.send_streaming(
                    model,
                    req,
                    cancel_event=hard_cancel,
                    on_token=tok_cb,
                    capture_text=True,
                    scheduled_perf=sched_perf,
                    abort_after_ms=abort_ms,
                    abort_after_chunks=abort_chunks,
                )
                rec_status = rec.status
                scale_est.observe(rec)
                if (
                    calibrate_during_warmup
                    and req_chars > 0
                    and rec.status == "ok"
                    and rec.token_count_source == "usage"
                    and rec.prompt_tokens
                    and rec.sent_perf < window_start_perf
                    and hasattr(factory, "calibrate_chars_per_token")
                ):
                    factory.calibrate_chars_per_token(req_chars, rec.prompt_tokens)
                    warmup_calibrated[0] = True
                if monitor and rec.status != "client_aborted":
                    monitor.observe_prompt_tokens(rec.prompt_tokens, req.target_prompt_tokens, rec.cached_tokens)
                if need_echo and rec.status == "ok":
                    with factory_lock:
                        factory.record_assistant_reply(virt_lane, rec.assistant_content, rec.assistant_reasoning)
                with records_lock:
                    records.append(rec)
            finally:
                if monitor:
                    monitor.on_request_end(vis_slot, rec_status)
                cp_tracker.on_request_end(rec_status)
                with inflight_lock:
                    inflight_counter[0] -= 1
                    free_slots.append(vis_slot)
                    busy_virtual_lanes.discard(virt_lane)
                sem.release()

        def _emit_phase(phase: str, elapsed: float, total: float) -> None:
            label_p = f"{stage_prefix}{phase}" if stage_prefix else phase
            if monitor:
                monitor.set_phase(label_p, elapsed, total)
            if progress_cb:
                progress_cb(label_p, elapsed, total, inflight_counter[0], len(records))

        pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_inflight)
        futures: list[concurrent.futures.Future[Any]] = []
        window_started_marked = False
        stopped_early = False
        interrupted = False
        effective_start_perf = window_start_perf
        effective_end_perf = window_end_perf
        effective_warmup_s = warmup_seconds

        try:
            for offset_s, cls_spec in schedule:
                if stop_early is not None and stop_early.is_set():
                    stopped_early = True
                    break
                target_t = stage_start_perf + offset_s
                while True:
                    if stop_early is not None and stop_early.is_set():
                        stopped_early = True
                        break
                    now = time.perf_counter()
                    if not window_started_marked and now >= window_start_perf:
                        telemetry.mark_window_start()
                        window_started_marked = True
                    if now >= target_t:
                        break
                    phase = "warmup" if now < window_start_perf else "measure"
                    elapsed = (now - stage_start_perf) if phase == "warmup" else (now - window_start_perf)
                    total = warmup_seconds if phase == "warmup" else duration_seconds
                    if phase == "measure":
                        cp_tracker.poll(elapsed, telemetry)
                    _emit_phase(phase, elapsed, total)
                    time.sleep(min(0.15, target_t - now))

                if stopped_early or time.perf_counter() >= window_end_perf:
                    break

                # Detect cap-blocking explicitly so coordinated omission is never hidden
                acquired = sem.acquire(blocking=False)
                if not acquired:
                    if time.perf_counter() >= window_start_perf:
                        cap_blocked_count += 1
                    while time.perf_counter() < window_end_perf:
                        if stop_early is not None and stop_early.is_set():
                            stopped_early = True
                            break
                        if sem.acquire(timeout=min(0.15, max(0.02, window_end_perf - time.perf_counter()))):
                            acquired = True
                            break
                    if not acquired:
                        break

                if time.perf_counter() >= window_start_perf:
                    in_window_dispatched += 1

                with inflight_lock:
                    inflight_counter[0] += 1
                    vis_slot = free_slots.pop() if free_slots else 0
                    candidates = class_to_lanes.get(cls_spec["name"]) or []
                    idle_lanes = [l for l in candidates if l not in busy_virtual_lanes]
                    if idle_lanes:
                        virt_lane = arrival_rng.choice(idle_lanes)
                    else:
                        virt_lane = next_ephemeral_lane[0]
                        next_ephemeral_lane[0] += 1
                    busy_virtual_lanes.add(virt_lane)

                need_echo = (
                    cls_spec.get("kind") in ("agentic_multiturn", "chat_multiturn")
                    and (echo_assistant or bool(cls_spec.get("echo_assistant", False)))
                )
                with factory_lock:
                    req = factory.next_request(virt_lane, cls_spec)
                exp_schema = getattr(req, "expected_schema", None)
                exp_tools = getattr(req, "expected_tools", None)
                if exp_schema is not None or exp_tools:
                    with records_lock:
                        if exp_schema is not None:
                            expected_schemas[req.request_id] = exp_schema
                        if exp_tools:
                            expected_tools[req.request_id] = exp_tools
                futures.append(pool.submit(run_one, req, vis_slot, virt_lane, need_echo, target_t))

            while not stopped_early and time.perf_counter() < window_end_perf:
                if stop_early is not None and stop_early.is_set():
                    stopped_early = True
                    break
                now = time.perf_counter()
                if not window_started_marked and now >= window_start_perf:
                    telemetry.mark_window_start()
                    window_started_marked = True
                el = now - window_start_perf
                cp_tracker.poll(el, telemetry)
                _emit_phase("measure", el, duration_seconds)
                time.sleep(min(0.15, max(0.02, window_end_perf - now)))

            if stopped_early:
                now_stop = time.perf_counter()
                if now_stop < window_start_perf:
                    effective_start_perf = stage_start_perf
                    effective_end_perf = max(stage_start_perf + 0.1, now_stop)
                    effective_warmup_s = 0.0
                else:
                    effective_end_perf = max(window_start_perf + 0.1, now_stop)

            actual_meas = max(0.1, effective_end_perf - effective_start_perf)
            if effective_start_perf >= window_start_perf:
                cp_tracker.poll(actual_meas, telemetry)
                cp_tracker.flush_final(actual_meas, telemetry)
            telemetry.mark_window_end()

            if not stopped_early:
                drain_deadline = time.perf_counter() + drain_seconds
                while time.perf_counter() < drain_deadline:
                    if stop_early is not None and stop_early.is_set():
                        break
                    if all(f.done() for f in futures):
                        break
                    _emit_phase("drain", time.perf_counter() - window_end_perf, drain_seconds)
                    time.sleep(0.15)
        except KeyboardInterrupt:
            interrupted = True
            hard_cancel.set()
            client.abort_all_inflight()
            raise
        finally:
            hard_cancel.set()
            client.abort_all_inflight()
            concurrent.futures.wait(futures, timeout=3.0)
            pool.shutdown(wait=False, cancel_futures=True)
            if cancel_rate > 0.0 and not interrupted:
                if stop_early is not None:
                    stop_early.wait(0.35)
                else:
                    time.sleep(0.35)
                post_drain_active_slots, post_drain_kv_alloc_pct = _probe_post_drain_metrics(
                    client, detected_engine
                )
            telemetry.stop()

    if (
        calibrated_cpt_out is not None
        and calibrate_during_warmup
        and warmup_calibrated[0]
        and hasattr(factory, "chars_per_token")
    ):
        calibrated_cpt_out[0] = round(float(factory.chars_per_token), 3)

    actual_window_s = max(0.1, effective_end_perf - effective_start_perf)
    q_waits = [
        r.queue_wait_ms
        for r in records
        if r.queue_wait_ms is not None and effective_start_perf <= r.sent_perf < effective_end_perf
    ]
    open_info = {
        "target_rps": round(effective_rps, 3),
        "achieved_rps": round(in_window_dispatched / max(0.001, actual_window_s), 3),
        "cap_blocked_count": cap_blocked_count,
        "queue_wait_ms": summarize_dist(q_waits),
    }

    tel_summary = telemetry.summarize(
        window_seconds=actual_window_s,
        target_concurrency=max_inflight,
        open_loop=True,
    )
    stage = aggregate_stage(
        records,
        window_start_perf=effective_start_perf,
        window_end_perf=effective_end_perf,
        warmup_seconds=effective_warmup_s,
        concurrency=max_inflight,
        telemetry_summary=tel_summary,
        checkpoint_seconds=checkpoint_seconds,
        open_loop_info=open_info,
        slo_policy=build_slo_policy(scenario),
        stopped_early=stopped_early,
        planned_measure_seconds=duration_seconds if stopped_early else None,
        expected_schemas=expected_schemas,
        expected_tools=expected_tools,
        cancel_rate=cancel_rate,
        post_drain_active_slots=post_drain_active_slots,
        post_drain_kv_alloc_pct=post_drain_kv_alloc_pct,
    )
    stage["target_rps"] = effective_rps
    return stage


_TRIAL_SUMMARY_METRICS: tuple[str, ...] = (
    "output_tok_s",
    "prefill_tok_s",
    "user_p50_tok_s",
    "ttft_p50_ms",
    "ttft_p99_ms",
    "stalled_pct",
    "slo_goodput_pct",
    "ple_wait_pct",
    "errors",
)


def _summarize_trial(artifact: dict[str, Any], *, trial_index: int | None = None) -> dict[str, Any]:
    primary = artifact["primary"]
    tp = primary.get("throughput") or {}
    lat = primary.get("latency") or {}
    cmp_d = primary.get("comparability") or {}
    tel_sum = (primary.get("telemetry") or {}).get("summary") or {}
    row: dict[str, Any] = {}
    if trial_index is not None:
        row["trial"] = trial_index
    row.update({
        "output_tok_s": tp.get("in_window_output_tok_s"),
        "prefill_tok_s": tp.get("in_window_prefill_tok_s"),
        "user_p50_tok_s": (tp.get("user_decode_tok_s") or {}).get("p50"),
        "ttft_p50_ms": (lat.get("ttft_ms") or {}).get("p50"),
        "ttft_p99_ms": (lat.get("ttft_ms") or {}).get("p99"),
        "stalled_pct": (lat.get("stalls") or {}).get("pct_decode_time_stalled_gt_250ms"),
        "slo_goodput_pct": tp.get("slo_goodput_pct"),
        "ple_wait_pct": tel_sum.get("ple_readiness_wait_pct_of_gpu"),
        "errors": cmp_d.get("errors", 0),
    })
    return row


def _knee_stage_passes(stage_res: dict[str, Any], target_slo: float) -> bool:
    """Return True if an open-loop knee probe stage satisfies error, SLO, and cap gates."""
    cmp_d = stage_res.get("comparability") or {}
    if float(cmp_d.get("error_rate_pct") or 0.0) > 2.0:
        return False
    tp = stage_res.get("throughput") or {}
    slo_pct = tp.get("slo_goodput_pct")
    if slo_pct is None or float(slo_pct) < target_slo:
        return False
    ol = stage_res.get("open_loop") or {}
    cap_blk = int(ol.get("cap_blocked_count") or 0)
    ach_rps = ol.get("achieved_rps")
    tgt_rps = ol.get("target_rps")
    if cap_blk > 0 and ach_rps is not None and tgt_rps and float(ach_rps) < float(tgt_rps) * 0.85:
        return False
    return True


def _run_benchmark_once(
    *,
    base_url: str,
    scenario: dict[str, Any],
    model: str | None = None,
    api_key: str | None = None,
    label: str | None = None,
    hardware: str | None = None,
    notes: str | None = None,
    mode_override: str | None = None,
    concurrency_override: int | None = None,
    rps_override: float | None = None,
    rps_stages_override: list[float] | None = None,
    warmup_override: float | None = None,
    duration_override: float | None = None,
    drain_override: float | None = None,
    seed: int = 42,
    run_nonce: str = "auto",
    prompt_scale: float = 1.0,
    output_scale: float = 1.0,
    temperature_override: float | None = None,
    echo_assistant: bool = False,
    insecure_tls: bool = False,
    include_stream_options: bool = True,
    timeout_seconds: float = 180.0,
    extra_body: dict[str, Any] | None = None,
    progress_cb: Any = None,
    use_tui: bool = False,
    checkpoint_seconds: float | None = None,
    checkpoint_cb: Any = None,
    trial_tag: str | None = None,
    stop_early: threading.Event | None = None,
    prompts_file: str | None = None,
    replay_timing: bool = False,
    corpus_dir: str | None = None,
    prompt_template: str | None = None,
    transport: str = "auto",
    run_canary: bool = False,
    target_slo_pct: float | None = None,
    knee_max_rps: float | None = None,
    knee_max_steps: int | None = None,
    cancel_rate: float | None = None,
    token_sizing: str = "strict",
    no_thinking: bool = False,
    reasoning_effort: str | None = None,
    matrix_concurrencies: list[int] | None = None,
    matrix_contexts: list[int] | None = None,
    matrix_max_tokens: int | None = None,
    matrix_prefill_only: bool = False,
    matrix_decode_only: bool = False,
    kv_budget_tokens: int | None = None,
    matrix_no_skip: bool = False,
) -> dict[str, Any]:
    """Execute a single benchmark trial (closed-loop, open-loop, sweep, find-max, matrix, or suite)."""
    if transport not in ("auto", "async", "threads"):
        raise ValueError(f"transport must be 'auto', 'async', or 'threads', got {transport!r}")
    if token_sizing not in ("strict", "approx"):
        raise ValueError(f"token_sizing must be 'strict' or 'approx', got {token_sizing!r}")
    if reasoning_effort is not None and reasoning_effort not in _VALID_REASONING_EFFORTS:
        raise ValueError(
            f"reasoning_effort must be None or one of {_VALID_REASONING_EFFORTS}, got {reasoning_effort!r}"
        )
    if matrix_prefill_only and matrix_decode_only:
        raise ValueError("matrix_prefill_only and matrix_decode_only cannot be combined")
    resolved_cancel_rate = (
        float(cancel_rate) if cancel_rate is not None else float(scenario.get("cancel_rate") or 0.0)
    )
    if not math.isfinite(resolved_cancel_rate) or not (0.0 <= resolved_cancel_rate < 0.9):
        raise ValueError(f"cancel_rate must be in [0.0, 0.9), got {resolved_cancel_rate!r}")
    if corpus_dir and prompts_file:
        raise ValueError("corpus_dir cannot be combined with prompts_file")
    if replay_timing and not prompts_file:
        raise ValueError("replay_timing=True requires prompts_file")

    merged_extra_body = _merge_thinking_extra_body(
        extra_body,
        no_thinking=bool(no_thinking),
        reasoning_effort=reasoning_effort,
    )

    mode = mode_override or scenario["mode"]
    if mode == "find-knee":
        mode = "find-max"
    warmup_s = scenario.get("warmup_seconds", 12.0) if warmup_override is None else warmup_override
    duration_s = scenario.get("duration_seconds", 75.0) if duration_override is None else duration_override
    drain_s = scenario.get("drain_seconds", 15.0) if drain_override is None else drain_override
    stagger_s = scenario.get("stagger_seconds", 3.0)
    temperature = scenario.get("temperature", 0.0) if temperature_override is None else temperature_override

    resolved_nonce = uuid.uuid4().hex[:10] if run_nonce == "auto" else run_nonce
    nonce_mode = "auto" if run_nonce == "auto" else "custom"

    trace_entries: list[dict[str, Any]] | None = None
    prompts_file_hash: str | None = None
    if prompts_file is not None:
        from .replay import TracePromptFactory, load_prompt_trace

        trace_entries = load_prompt_trace(prompts_file)
        prompts_file_hash = _hash_file_sha256(prompts_file)
        if replay_timing:
            probe_factory = TracePromptFactory(
                trace_entries,
                seed=seed,
                run_nonce=resolved_nonce,
                prompt_scale=prompt_scale,
                output_scale=output_scale,
                echo_assistant=echo_assistant,
            )
            if not probe_factory.has_timestamps():
                raise ValueError(
                    f"replay_timing=True requires timestamps in prompt trace {prompts_file!r}"
                )
            mode = "open-loop"
    elif corpus_dir is not None:
        from .replay import load_corpus_dir

        trace_entries, prompts_file_hash = load_corpus_dir(
            corpus_dir,
            template=prompt_template,
        )

    if checkpoint_seconds is None:
        resolved_cp_s = 60.0 if (mode not in ("sweep", "suite", "find-max", "matrix") and duration_s >= 90.0) else 0.0
    else:
        resolved_cp_s = max(0.0, float(checkpoint_seconds))

    client = OpenAISSEClient(
        base_url,
        api_key=api_key,
        timeout_seconds=timeout_seconds,
        insecure_tls=insecure_tls,
        include_stream_options=include_stream_options,
        temperature=temperature,
        seed=seed,
        extra_body=merged_extra_body,
    )

    discovered_model, available_models, server_caps = discover_model(client)
    resolved_model = model or discovered_model
    if not resolved_model:
        raise RuntimeError(
            f"Could not auto-detect model from {client.origin}{client.models_path}; please pass --model <MODEL_ID>."
        )

    # Snapshot cold/warm server state BEFORE calibration probe, canary, or warmup sends any request.
    pre_run_state = capture_pre_run_state(client)

    is_flare_target = (
        pre_run_state.get("source") == "flare_metrics"
        or str(server_caps.get("max_concurrency_source") or "").startswith("flare:")
    )
    init_sampling_bounds = resolve_sampling_bounds(server_caps, is_flare=is_flare_target)
    canary_min_temp = float(init_sampling_bounds["canary_min_temp"])
    if scenario.get("auto_size_stress") and temperature_override is None:
        temperature = float(init_sampling_bounds["temp_min"])
        client.temperature = temperature

    stop_event = stop_early if stop_early is not None else threading.Event()
    calibrated_cpt: float | None = None
    cal_tok_s: float | None = None
    initial_cpt = CHARS_PER_TOKEN
    allow_calibration = (
        token_sizing == "strict"
        and prompts_file is None
        and corpus_dir is None
    )
    if allow_calibration and not stop_event.is_set():
        try:
            cal_req = make_calibration_request(resolved_nonce)
            cal_rec = client.send_streaming(
                resolved_model,
                cal_req,
                cancel_event=stop_event,
                capture_text=False,
            )
            if cal_rec.status == "ok":
                eff_cal_out = max(1, int(cal_rec.effective_completion_tokens or 1))
                cal_tok_s = eff_cal_out / max(0.005, cal_rec.e2e_ms / 1000.0)
            if (
                cal_rec.status == "ok"
                and cal_rec.token_count_source == "usage"
                and cal_rec.prompt_tokens
                and cal_rec.prompt_tokens >= 40
            ):
                cal_chars = measure_request_prompt_chars(cal_req)
                initial_cpt = max(1.8, min(7.5, cal_chars / float(cal_rec.prompt_tokens)))
                calibrated_cpt = round(initial_cpt, 3)
        except Exception:
            pass
    cal_cpt_box: list[float | None] = [calibrated_cpt]

    effective_scenario = dict(scenario)
    effective_scenario["mode"] = mode
    effective_scenario["temperature"] = temperature
    if concurrency_override is not None:
        effective_scenario["concurrency"] = concurrency_override
    if rps_override is not None:
        effective_scenario["rps"] = rps_override

    stress_profile: dict[str, Any] | None = None
    effective_run_canary = bool(run_canary) or bool(effective_scenario.get("auto_canary"))
    if effective_scenario.get("auto_size_stress") and mode == "suite":
        init_flare_snap: dict[str, Any] | None = None
        try:
            st_fl, fl_data = client.get_json(f"{client.metrics_path}?format=json", timeout=2.0)
            if st_fl == 200 and isinstance(fl_data, dict) and "total_pages" in fl_data:
                init_flare_snap = fl_data
        except Exception:
            pass
        effective_scenario, stress_profile = build_auto_sized_stress_plan(
            server_caps=server_caps,
            flare_metrics_snap=init_flare_snap,
            cal_tok_s=cal_tok_s,
            concurrency_override=concurrency_override,
            duration_override=duration_override,
            warmup_override=warmup_override,
            drain_override=drain_override,
            seed=seed,
            base_scenario=effective_scenario,
        )
        if temperature_override is None:
            temperature = float(effective_scenario["temperature"])
            client.temperature = temperature
        else:
            effective_scenario["temperature"] = temperature
        canary_min_temp = float(stress_profile["min_temperature"])
        if not use_tui and progress_cb is not None:
            sys.stderr.write(
                f"\r\x1b[K[tokbench] Auto-sized stress-chaos ({stress_profile['source']}): "
                f"{stress_profile['summary_line']}\n"
            )
            sys.stderr.flush()

    resolved_knee_start_rps: float | None = None
    resolved_knee_max_rps: float | None = None
    resolved_knee_target_slo: float | None = None
    resolved_knee_max_steps: int | None = None
    if mode == "find-max":
        resolved_knee_start_rps = float(
            rps_override
            if rps_override is not None
            else effective_scenario.get("knee_start_rps", effective_scenario.get("rps", 1.0))
        )
        resolved_knee_max_rps = float(
            knee_max_rps
            if knee_max_rps is not None
            else effective_scenario.get("knee_max_rps", 64.0)
        )
        resolved_knee_target_slo = float(
            target_slo_pct
            if target_slo_pct is not None
            else effective_scenario.get("knee_target_slo_pct", 90.0)
        )
        resolved_knee_max_steps = max(
            2,
            int(
                knee_max_steps
                if knee_max_steps is not None
                else effective_scenario.get("knee_max_steps", 7)
            ),
        )
        if resolved_knee_start_rps <= 0.0:
            raise ValueError(f"find-max start RPS must be > 0, got {resolved_knee_start_rps!r}")
        if resolved_knee_max_rps < resolved_knee_start_rps:
            resolved_knee_max_rps = resolved_knee_start_rps
        if not (0.0 < resolved_knee_target_slo <= 100.0):
            raise ValueError(f"target_slo_pct must be in (0, 100], got {resolved_knee_target_slo!r}")
        effective_scenario["knee_start_rps"] = resolved_knee_start_rps
        effective_scenario["knee_max_rps"] = resolved_knee_max_rps
        effective_scenario["knee_target_slo_pct"] = resolved_knee_target_slo
        effective_scenario["knee_max_steps"] = resolved_knee_max_steps

    m_cs: list[int] = []
    m_ctxs: list[int] = []
    m_max_tok: int = 512
    if mode == "matrix":
        raw_m_cs = (
            matrix_concurrencies
            if matrix_concurrencies is not None
            else (effective_scenario.get("matrix_concurrencies") or [1, 4, 8])
        )
        m_cs = sorted({int(c) for c in raw_m_cs if int(c) > 0})
        if not m_cs:
            raise ValueError(f"matrix_concurrencies must contain at least one positive integer, got {raw_m_cs!r}")
        raw_m_ctxs = (
            matrix_contexts
            if matrix_contexts is not None
            else (effective_scenario.get("matrix_contexts") or [0, 8192, 32768])
        )
        m_ctxs = sorted({int(x) for x in raw_m_ctxs if int(x) >= 0})
        if not m_ctxs:
            raise ValueError(f"matrix_contexts must contain at least one non-negative integer, got {raw_m_ctxs!r}")
        raw_m_max = (
            matrix_max_tokens
            if matrix_max_tokens is not None
            else effective_scenario.get("matrix_max_tokens", 512)
        )
        m_max_tok = max(16, int(raw_m_max))
        effective_scenario["matrix_concurrencies"] = m_cs
        effective_scenario["matrix_contexts"] = m_ctxs
        effective_scenario["matrix_max_tokens"] = m_max_tok
        effective_scenario["concurrency"] = max(m_cs)
        if matrix_prefill_only:
            effective_scenario["matrix_prefill_only"] = True
        if matrix_decode_only:
            effective_scenario["matrix_decode_only"] = True

    raw_rps_stages = (
        rps_stages_override
        if rps_stages_override is not None
        else effective_scenario.get("rps_stages")
    )
    rps_list: list[float] | None = None
    if raw_rps_stages is not None:
        rps_list = [float(r) for r in raw_rps_stages]
        if not rps_list or any(r <= 0 for r in rps_list):
            raise ValueError(f"rps_stages must be a non-empty list of positive floats, got {raw_rps_stages!r}")
        effective_scenario["rps_stages"] = rps_list

    if corpus_dir is not None and trace_entries:
        seen_doc_classes: list[str] = []
        for te in trace_entries:
            tc = te.get("traffic_class")
            if isinstance(tc, str) and tc and tc not in seen_doc_classes:
                seen_doc_classes.append(tc)
        if seen_doc_classes:
            slo_scen = dict(effective_scenario)
            slo_scen["classes"] = [{"name": c} for c in seen_doc_classes]
            slo_policy = build_slo_policy(slo_scen)
        else:
            slo_policy = build_slo_policy(effective_scenario)
    else:
        slo_policy = build_slo_policy(effective_scenario)
    workload_fp = compute_workload_fingerprint(
        effective_scenario,
        seed,
        prompt_scale,
        output_scale,
        extra_body=merged_extra_body,
        run_nonce_mode=nonce_mode,
        echo_assistant=echo_assistant,
        warmup_seconds=warmup_s,
        duration_seconds=duration_s,
        prompts_file_hash=prompts_file_hash,
        replay_timing=replay_timing,
        token_sizing=token_sizing,
        cancel_rate=resolved_cancel_rate,
    )
    started_utc = datetime.now(timezone.utc).isoformat()
    wall_t0 = time.perf_counter()

    if mode == "suite":
        init_c = int(effective_scenario["suite_stages"][0]["concurrency"])
        eff_max_c = max(
            (int(st.get("concurrency", 1)) for st in effective_scenario["suite_stages"]),
            default=init_c,
        )
    elif mode == "sweep":
        if rps_list:
            init_c = int(concurrency_override or effective_scenario.get("concurrency", 64))
            eff_max_c = init_c
        else:
            stage_cs = effective_scenario.get("stages") or [1]
            init_c = int(stage_cs[0])
            eff_max_c = max((int(c) for c in stage_cs), default=init_c)
    elif mode in ("open-loop", "find-max"):
        default_c = 96 if mode == "find-max" else 64
        init_c = int(concurrency_override or effective_scenario.get("concurrency", default_c))
        eff_max_c = init_c
    elif mode == "matrix":
        init_c = max(m_cs)
        eff_max_c = max(m_cs)
    else:
        init_c = int(concurrency_override or effective_scenario.get("concurrency", 32))
        eff_max_c = init_c

    if transport == "async" or (transport == "auto" and eff_max_c >= 64):
        effective_transport = "async"
    else:
        effective_transport = "threads"

    eff_progress_cb = progress_cb
    if trial_tag and progress_cb is not None and not use_tui:
        _orig_cb = progress_cb

        def _tagged_progress_cb(phase: str, elapsed: float, total: float, inflight: int, completed: int) -> None:
            _orig_cb(f"{trial_tag}:{phase}", elapsed, total, inflight, completed)

        eff_progress_cb = _tagged_progress_cb

    monitor: LiveMonitor | None = None
    if use_tui:
        tui_title = label or resolved_model
        if trial_tag:
            tui_title = f"{tui_title} [{trial_tag}]"
        monitor = LiveMonitor(
            title=tui_title,
            scenario_name=effective_scenario.get("name", "custom"),
            model=resolved_model,
            concurrency=init_c,
            mode=mode,
            endpoint=base_url,
            enable_render=True,
            stop_event=stop_event,
            scenario_description=str(effective_scenario.get("description") or ""),
            class_specs=effective_scenario.get("classes"),
        )
        monitor.start()

    stages: list[dict[str, Any]] = []
    knee_summary: dict[str, Any] | None = None
    knee_primary_stage: dict[str, Any] | None = None
    matrix_dict: dict[str, Any] | None = None
    matrix_fallback_stage: dict[str, Any] | None = None
    matrix_engine_detected: str = "generic"
    pre_canary: list[dict[str, Any]] | None = None
    post_canary: list[dict[str, Any]] | None = None
    pre_prom_snap: list[tuple[str, dict[str, str], float]] | None = None
    post_drain_health: dict[str, Any] | None = None
    try:
        if effective_run_canary and not stop_event.is_set():
            pre_canary = run_canary_suite(client, resolved_model, min_temperature=canary_min_temp)

        if effective_scenario.get("auto_size_stress") and not stop_event.is_set():
            pre_prom_snap = fetch_flare_prom_snapshot(client, timeout=2.0)

        if mode == "suite":
            suite_stages = effective_scenario["suite_stages"]
            is_auto_stress = bool(effective_scenario.get("auto_size_stress"))
            for idx, st_spec in enumerate(suite_stages):
                if stop_event.is_set():
                    break
                if idx > 0 and stop_event.wait(1.5):  # brief isolation cooldown between suite stages
                    break
                st_c = int(st_spec["concurrency"])
                st_warm = (
                    float(st_spec.get("warmup_seconds", warmup_s))
                    if (warmup_override is None or is_auto_stress)
                    else warmup_s
                )
                st_dur = (
                    float(st_spec.get("duration_seconds", duration_s))
                    if (duration_override is None or is_auto_stress)
                    else duration_s
                )
                st_drain = (
                    float(st_spec.get("drain_seconds", drain_s))
                    if (drain_override is None or is_auto_stress)
                    else drain_s
                )
                st_scen: dict[str, Any] = {"classes": st_spec["classes"], "temperature": temperature}
                if st_spec.get("min_concurrency_ratio") is not None:
                    st_scen["min_concurrency_ratio"] = st_spec["min_concurrency_ratio"]
                if st_spec.get("fluctuate_dwell_seconds") is not None:
                    st_scen["fluctuate_dwell_seconds"] = st_spec["fluctuate_dwell_seconds"]
                if st_spec.get("random_class_per_request"):
                    st_scen["random_class_per_request"] = True
                st_cancel = (
                    float(st_spec["cancel_rate"])
                    if (cancel_rate is None and "cancel_rate" in st_spec)
                    else resolved_cancel_rate
                )
                st_echo = echo_assistant or bool(st_spec.get("echo_assistant", False))
                st_fuzzer: ChaosSamplingFuzzer | None = None
                if st_spec.get("fuzz_sampling"):
                    fuzz_bounds = (
                        stress_profile["sampling_bounds"]
                        if (stress_profile and isinstance(stress_profile.get("sampling_bounds"), dict))
                        else init_sampling_bounds
                    )
                    st_fuzzer = ChaosSamplingFuzzer(fuzz_bounds, seed=seed + idx * 1009)
                res = _run_closed_loop_stage(
                    client,
                    resolved_model,
                    st_scen,
                    concurrency=st_c,
                    warmup_seconds=st_warm,
                    duration_seconds=st_dur,
                    drain_seconds=st_drain,
                    stagger_seconds=min(stagger_s, st_warm * 0.4),
                    seed=seed + idx * 1009,
                    run_nonce=f"{resolved_nonce}-{st_spec['name']}",
                    prompt_scale=prompt_scale,
                    output_scale=output_scale,
                    echo_assistant=st_echo,
                    progress_cb=None if use_tui else eff_progress_cb,
                    monitor=monitor,
                    stage_prefix=f"[{idx + 1}/{len(suite_stages)}:{st_spec['name']}] ",
                    checkpoint_seconds=resolved_cp_s,
                    checkpoint_cb=None if use_tui else checkpoint_cb,
                    stop_early=stop_event,
                    transport=effective_transport,
                    insecure_tls=insecure_tls,
                    trace_entries=trace_entries,
                    cancel_rate=st_cancel,
                    initial_chars_per_token=(cal_cpt_box[0] if cal_cpt_box[0] is not None else initial_cpt),
                    calibrate_during_warmup=allow_calibration,
                    calibrated_cpt_out=cal_cpt_box,
                    sampling_fuzzer=st_fuzzer,
                )
                res["stage_name"] = st_spec["name"]
                res["axis"] = st_spec.get("axis", st_spec["name"])
                stages.append(res)
                if stop_event.is_set():
                    break
        elif mode == "sweep":
            if rps_list:
                max_c = int(concurrency_override or effective_scenario.get("concurrency", 64))
                for idx, r in enumerate(rps_list):
                    if stop_event.is_set():
                        break
                    if idx > 0 and stop_event.wait(1.5):
                        break
                    rps_val = float(r)
                    stage_label = f"{rps_val:g}rps"
                    stage_nonce = f"{resolved_nonce}-{stage_label}"
                    res = _run_open_loop_stage(
                        client,
                        resolved_model,
                        effective_scenario,
                        max_inflight=max_c,
                        rps=rps_val,
                        warmup_seconds=warmup_s,
                        duration_seconds=duration_s,
                        drain_seconds=drain_s,
                        seed=seed + idx * 1009,
                        run_nonce=stage_nonce,
                        prompt_scale=prompt_scale,
                        output_scale=output_scale,
                        echo_assistant=echo_assistant,
                        progress_cb=None if use_tui else eff_progress_cb,
                        monitor=monitor,
                        stage_prefix=f"{stage_label} ",
                        checkpoint_seconds=resolved_cp_s,
                        checkpoint_cb=None if use_tui else checkpoint_cb,
                        stop_early=stop_event,
                        transport=effective_transport,
                        insecure_tls=insecure_tls,
                        trace_entries=trace_entries,
                        cancel_rate=resolved_cancel_rate,
                        initial_chars_per_token=(cal_cpt_box[0] if cal_cpt_box[0] is not None else initial_cpt),
                        calibrate_during_warmup=allow_calibration,
                        calibrated_cpt_out=cal_cpt_box,
                    )
                    res["stage_name"] = stage_label
                    stages.append(res)
                    if stop_event.is_set():
                        break
            else:
                stage_concurrencies = effective_scenario.get("stages") or [1, 4, 8, 16, 32]
                for idx, c in enumerate(stage_concurrencies):
                    if stop_event.is_set():
                        break
                    if idx > 0 and stop_event.wait(1.5):
                        break
                    stage_nonce = f"{resolved_nonce}-c{c}"
                    res = _run_closed_loop_stage(
                        client,
                        resolved_model,
                        effective_scenario,
                        concurrency=int(c),
                        warmup_seconds=warmup_s,
                        duration_seconds=duration_s,
                        drain_seconds=drain_s,
                        stagger_seconds=min(stagger_s, warmup_s * 0.5),
                        seed=seed + idx * 1009,
                        run_nonce=stage_nonce,
                        prompt_scale=prompt_scale,
                        output_scale=output_scale,
                        echo_assistant=echo_assistant,
                        progress_cb=None if use_tui else eff_progress_cb,
                        monitor=monitor,
                        stage_prefix=f"C={c} ",
                        checkpoint_seconds=resolved_cp_s,
                        checkpoint_cb=None if use_tui else checkpoint_cb,
                        stop_early=stop_event,
                        transport=effective_transport,
                        insecure_tls=insecure_tls,
                        trace_entries=trace_entries,
                        cancel_rate=resolved_cancel_rate,
                        initial_chars_per_token=(cal_cpt_box[0] if cal_cpt_box[0] is not None else initial_cpt),
                        calibrate_during_warmup=allow_calibration,
                        calibrated_cpt_out=cal_cpt_box,
                    )
                    res["stage_name"] = f"C={c}"
                    stages.append(res)
                    if stop_event.is_set():
                        break
        elif mode == "open-loop":
            max_c = int(concurrency_override or effective_scenario.get("concurrency", 64))
            rps = float(rps_override or effective_scenario.get("rps", 3.0))
            res = _run_open_loop_stage(
                client,
                resolved_model,
                effective_scenario,
                max_inflight=max_c,
                rps=rps,
                warmup_seconds=warmup_s,
                duration_seconds=duration_s,
                drain_seconds=drain_s,
                seed=seed,
                run_nonce=resolved_nonce,
                prompt_scale=prompt_scale,
                output_scale=output_scale,
                echo_assistant=echo_assistant,
                progress_cb=None if use_tui else eff_progress_cb,
                monitor=monitor,
                checkpoint_seconds=resolved_cp_s,
                checkpoint_cb=None if use_tui else checkpoint_cb,
                stop_early=stop_event,
                transport=effective_transport,
                insecure_tls=insecure_tls,
                trace_entries=trace_entries,
                replay_timing=replay_timing,
                cancel_rate=resolved_cancel_rate,
                initial_chars_per_token=(cal_cpt_box[0] if cal_cpt_box[0] is not None else initial_cpt),
                calibrate_during_warmup=allow_calibration,
                calibrated_cpt_out=cal_cpt_box,
            )
            eff_stage_rps = float(res.get("target_rps", rps))
            res["stage_name"] = f"replay@{eff_stage_rps:.2f}rps" if replay_timing else f"open-loop@{rps:.2f}rps"
            stages.append(res)
        elif mode == "find-max":
            start_rps = float(resolved_knee_start_rps or 1.0)
            min_rps = max(0.05, float(effective_scenario.get("knee_min_rps", 0.1)))
            max_rps = float(resolved_knee_max_rps or 64.0)
            target_slo = float(resolved_knee_target_slo or 90.0)
            max_steps = int(resolved_knee_max_steps or 7)
            max_c = int(concurrency_override or effective_scenario.get("concurrency", 96))

            tested_rps: list[float] = []
            last_pass_rps: float | None = None
            last_pass_stage: dict[str, Any] | None = None
            first_fail_rps: float | None = None

            def _already_tested(val: float) -> bool:
                return any(abs(val - prev) <= max(1e-6, prev * 0.01) for prev in tested_rps)

            def _run_knee_probe(rps_val: float, step_idx: int) -> dict[str, Any]:
                stage_label = f"{rps_val:g}rps"
                stage_nonce = f"{resolved_nonce}-knee-{step_idx}-{stage_label}"
                probe_res = _run_open_loop_stage(
                    client,
                    resolved_model,
                    effective_scenario,
                    max_inflight=max_c,
                    rps=rps_val,
                    warmup_seconds=warmup_s,
                    duration_seconds=duration_s,
                    drain_seconds=drain_s,
                    seed=seed + step_idx * 1009,
                    run_nonce=stage_nonce,
                    prompt_scale=prompt_scale,
                    output_scale=output_scale,
                    echo_assistant=echo_assistant,
                    progress_cb=None if use_tui else eff_progress_cb,
                    monitor=monitor,
                    stage_prefix=f"knee[{step_idx + 1}/{max_steps}:{stage_label}] ",
                    checkpoint_seconds=resolved_cp_s,
                    checkpoint_cb=None if use_tui else checkpoint_cb,
                    stop_early=stop_event,
                    transport=effective_transport,
                    insecure_tls=insecure_tls,
                    trace_entries=trace_entries,
                    cancel_rate=resolved_cancel_rate,
                    initial_chars_per_token=(cal_cpt_box[0] if cal_cpt_box[0] is not None else initial_cpt),
                    calibrate_during_warmup=allow_calibration,
                    calibrated_cpt_out=cal_cpt_box,
                )
                probe_res["stage_name"] = stage_label
                return probe_res

            # Phase 1: Bidirectional exponential ramp (ramps UP if start passes,
            # or steps DOWN toward min_rps on smaller/slower GPUs if start fails).
            cur_rps = start_rps
            while len(stages) < max_steps and not stop_event.is_set():
                if _already_tested(cur_rps):
                    break
                if len(stages) > 0 and stop_event.wait(1.5):
                    break
                res = _run_knee_probe(cur_rps, len(stages))
                tested_rps.append(cur_rps)
                stages.append(res)
                if _knee_stage_passes(res, target_slo):
                    last_pass_rps = cur_rps
                    last_pass_stage = res
                    if first_fail_rps is not None:
                        # Stepped down from a failing start and found passing lower bound!
                        break
                    if cur_rps >= max_rps - 1e-6:
                        break
                    cur_rps = round(min(max_rps, cur_rps * 2.0), 2)
                else:
                    first_fail_rps = cur_rps
                    if last_pass_rps is not None:
                        # Ramped up from a passing start and crossed the knee!
                        break
                    if cur_rps <= min_rps + 1e-6:
                        break
                    cur_rps = round(max(min_rps, cur_rps / 2.0), 2)

            # Phase 2: Bisection refinement (up to 2 steps within max_steps)
            bisect_steps = 0
            while (
                bisect_steps < 2
                and len(stages) < max_steps
                and not stop_event.is_set()
                and last_pass_rps is not None
                and first_fail_rps is not None
                and (first_fail_rps - last_pass_rps) / max(0.01, last_pass_rps) >= 0.15
            ):
                mid = round((last_pass_rps + first_fail_rps) / 2.0, 2)
                if _already_tested(mid):
                    break
                if stop_event.wait(1.5):
                    break
                res = _run_knee_probe(mid, len(stages))
                tested_rps.append(mid)
                stages.append(res)
                bisect_steps += 1
                if _knee_stage_passes(res, target_slo):
                    last_pass_rps = mid
                    last_pass_stage = res
                else:
                    first_fail_rps = mid

            stages.sort(key=lambda s: float(s.get("target_rps", 0.0)))
            if last_pass_stage is not None and last_pass_rps is not None:
                kp_tp = last_pass_stage["throughput"]
                kp_lat = last_pass_stage["latency"]
                knee_summary = {
                    "max_goodput_rps": round(float(last_pass_rps), 2),
                    "max_goodput_tok_s": kp_tp.get("in_window_output_tok_s"),
                    "user_p50_tok_s": (kp_tp.get("user_decode_tok_s") or {}).get("p50"),
                    "ttft_p50_ms": (kp_lat.get("ttft_ms") or {}).get("p50"),
                    "ttft_p99_ms": (kp_lat.get("ttft_ms") or {}).get("p99"),
                    "slo_goodput_pct": kp_tp.get("slo_goodput_pct"),
                    "target_slo_pct": round(target_slo, 1),
                    "failed_at_rps": round(float(first_fail_rps), 2) if first_fail_rps is not None else None,
                    "ceiling_hit": bool(first_fail_rps is None and last_pass_rps >= max_rps - 1e-6),
                    "stages_tested": len(stages),
                }
                knee_primary_stage = last_pass_stage
            else:
                ref_stage = stages[0] if stages else None
                kp_tp = (ref_stage.get("throughput") or {}) if ref_stage else {}
                kp_lat = (ref_stage.get("latency") or {}) if ref_stage else {}
                knee_summary = {
                    "max_goodput_rps": None,
                    "max_goodput_tok_s": None,
                    "user_p50_tok_s": (kp_tp.get("user_decode_tok_s") or {}).get("p50"),
                    "ttft_p50_ms": (kp_lat.get("ttft_ms") or {}).get("p50"),
                    "ttft_p99_ms": (kp_lat.get("ttft_ms") or {}).get("p99"),
                    "slo_goodput_pct": kp_tp.get("slo_goodput_pct"),
                    "target_slo_pct": round(target_slo, 1),
                    "failed_at_rps": round(float(first_fail_rps if first_fail_rps is not None else start_rps), 2),
                    "ceiling_hit": False,
                    "stages_tested": len(stages),
                }
                knee_primary_stage = ref_stage
        elif mode == "matrix":
            raw_mml = server_caps.get("max_model_len") if isinstance(server_caps, dict) else None
            srv_max_model_len = int(raw_mml) if isinstance(raw_mml, int) and raw_mml > 0 else None
            raw_mc = server_caps.get("max_concurrency") if isinstance(server_caps, dict) else None
            srv_max_c = int(raw_mc) if isinstance(raw_mc, int) and raw_mc > 0 else None
            resolved_kv_budget = (
                int(kv_budget_tokens)
                if (kv_budget_tokens is not None and int(kv_budget_tokens) > 0)
                else None
            )

            init_flare_snap = _fetch_flare_metrics_json(client, timeout=2.0)
            if init_flare_snap is not None:
                matrix_engine_detected = "flare"
                if resolved_kv_budget is None:
                    cap_tok = init_flare_snap.get("capacity_tokens")
                    if isinstance(cap_tok, int) and cap_tok > 0:
                        resolved_kv_budget = cap_tok
                    else:
                        tp_n = int(init_flare_snap.get("total_pages") or 0)
                        pt_n = int(init_flare_snap.get("page_tokens") or 0)
                        if tp_n > 0 and pt_n > 0:
                            resolved_kv_budget = tp_n * pt_n
            else:
                probe_sidecar = TelemetrySidecar(client, poll_interval_s=1.0)
                matrix_engine_detected = probe_sidecar.probe()

            if monitor:
                monitor.set_engine(matrix_engine_detected)

            prefill_rows: list[dict[str, Any]] = []
            decode_cells: list[dict[str, Any]] = []

            # Phase 1 — Pure Cold Prefill Sweep (C=1)
            if not matrix_decode_only:
                pf_factory = DeterministicPromptFactory(
                    seed=seed,
                    run_nonce=f"{resolved_nonce}-pf",
                    prompt_scale=1.0,
                    output_scale=1.0,
                    chars_per_token=(cal_cpt_box[0] if cal_cpt_box[0] is not None else initial_cpt),
                )
                for ctx_idx, ctx_tok in enumerate(m_ctxs):
                    if stop_event.is_set():
                        break
                    ctx_lbl = format_context_label(ctx_tok)
                    eff_prompt = max(64, int(round((ctx_tok if ctx_tok > 0 else 256) * prompt_scale)))
                    if (not matrix_no_skip) and srv_max_model_len and (eff_prompt + 32 > srv_max_model_len):
                        prefill_rows.append({
                            "context_tokens": ctx_tok,
                            "context_label": ctx_lbl,
                            "status": "skipped",
                            "skip_reason": "max_model_len",
                            "actual_prompt_tokens": None,
                            "ttft_ms": None,
                            "prefill_tok_s": None,
                            "server_prefill_tok_s": None,
                            "error": None,
                        })
                        continue

                    pf_cls = {
                        "name": "interactive",
                        "weight": 1,
                        "kind": "cold",
                        "prompt_tokens": [eff_prompt, eff_prompt],
                        "output_tokens": [16, 16],
                        "think_time_ms": [0, 0],
                    }
                    pf_req = pf_factory.next_request(ctx_idx, pf_cls)
                    pf_req.max_tokens = 16
                    req_chars = measure_request_prompt_chars(pf_req)

                    if monitor:
                        monitor.set_stage(f"prefill:{ctx_lbl}", 1)
                        monitor.set_phase(f"prefill:{ctx_lbl}", float(ctx_idx), float(len(m_ctxs)))
                    if not use_tui and eff_progress_cb is not None:
                        eff_progress_cb(f"prefill:{ctx_lbl}", float(ctx_idx), float(len(m_ctxs)), 1, len(prefill_rows))

                    pf_before = _fetch_flare_metrics_json(client, timeout=1.5) if matrix_engine_detected == "flare" else None
                    rec = client.send_streaming(
                        resolved_model,
                        pf_req,
                        cancel_event=stop_event,
                        capture_text=False,
                    )
                    pf_after = (
                        _fetch_flare_metrics_json(client, timeout=1.5)
                        if (matrix_engine_detected == "flare" and rec.status == "ok")
                        else None
                    )

                    if (
                        allow_calibration
                        and rec.status == "ok"
                        and rec.token_count_source == "usage"
                        and rec.prompt_tokens
                        and rec.prompt_tokens >= 40
                    ):
                        initial_cpt = pf_factory.calibrate_chars_per_token(req_chars, rec.prompt_tokens)
                        cal_cpt_box[0] = round(initial_cpt, 3)

                    actual_ptok = (
                        int(rec.prompt_tokens)
                        if (rec.prompt_tokens is not None and rec.prompt_tokens > 0)
                        else eff_prompt
                    )
                    ttft_ms = round(rec.ttft_ms, 2) if rec.ttft_ms is not None else None
                    pf_tok_s = (
                        round(actual_ptok / (rec.ttft_ms / 1000.0), 1)
                        if (rec.ttft_ms is not None and rec.ttft_ms > 0)
                        else None
                    )
                    srv_pf_tok_s = _compute_flare_prefill_tok_s(pf_before, pf_after)
                    row_ok = rec.status == "ok" and ttft_ms is not None
                    prefill_rows.append({
                        "context_tokens": ctx_tok,
                        "context_label": ctx_lbl,
                        "status": "ok" if row_ok else "error",
                        "skip_reason": None,
                        "actual_prompt_tokens": actual_ptok,
                        "ttft_ms": ttft_ms,
                        "prefill_tok_s": pf_tok_s,
                        "server_prefill_tok_s": srv_pf_tok_s,
                        "error": None if row_ok else (rec.error_message or rec.status),
                    })

            # Phase 2 — Pure Sustained Decode Matrix (Concurrency x Context Length)
            if not matrix_prefill_only:
                cell_idx = 0
                total_cells = len(m_ctxs) * len(m_cs)
                for ctx_tok in m_ctxs:
                    if stop_event.is_set():
                        break
                    ctx_lbl = format_context_label(ctx_tok)
                    eff_prompt = max(64, int(round((ctx_tok if ctx_tok > 0 else 256) * prompt_scale)))
                    eff_out = max(16, int(round(m_max_tok * output_scale)))
                    for c in m_cs:
                        if stop_event.is_set():
                            break
                        cell_idx += 1

                        skip_reason: str | None = None
                        if not matrix_no_skip:
                            if srv_max_model_len and (eff_prompt + eff_out > srv_max_model_len):
                                skip_reason = "max_model_len"
                            elif srv_max_c and (c > srv_max_c):
                                skip_reason = "max_concurrency"
                            elif resolved_kv_budget and (c * (eff_prompt + eff_out) > resolved_kv_budget * 0.92):
                                skip_reason = "kv_cap"
                        if skip_reason is not None:
                            decode_cells.append({
                                "context_tokens": ctx_tok,
                                "context_label": ctx_lbl,
                                "concurrency": c,
                                "status": "skipped",
                                "skip_reason": skip_reason,
                                "output_tok_s": None,
                                "user_p50_tok_s": None,
                                "ttft_p50_ms": None,
                                "tpot_ms": None,
                                "stalled_pct": None,
                                "kv_peak_pct": None,
                                "sanity_clean_pct": None,
                                "loop_count": 0,
                                "completed_ok": 0,
                                "errors": 0,
                                "actual_prompt_tokens": None,
                            })
                            continue

                        if stages and stop_event.wait(0.5):
                            break

                        cell_scen = {
                            "name": f"{ctx_lbl}@C={c}",
                            "mode": "closed-loop",
                            "concurrency": c,
                            "temperature": temperature,
                            "classes": [{
                                "name": "interactive",
                                "weight": 1,
                                "kind": "cold",
                                "prompt_tokens": [eff_prompt, eff_prompt],
                                "output_tokens": [eff_out, eff_out],
                                "think_time_ms": [0, 0],
                                "slo_ttft_ms": max(3000.0, eff_prompt * 0.5),
                            }],
                        }
                        res = _run_closed_loop_stage(
                            client,
                            resolved_model,
                            cell_scen,
                            concurrency=c,
                            warmup_seconds=warmup_s,
                            duration_seconds=duration_s,
                            drain_seconds=drain_s,
                            stagger_seconds=min(stagger_s, warmup_s * 0.4),
                            seed=seed + cell_idx * 1009,
                            run_nonce=f"{resolved_nonce}-m-{ctx_lbl}-c{c}",
                            prompt_scale=1.0,
                            output_scale=1.0,
                            echo_assistant=echo_assistant,
                            progress_cb=None if use_tui else eff_progress_cb,
                            monitor=monitor,
                            stage_prefix=f"[{cell_idx}/{total_cells} {ctx_lbl} C={c}] ",
                            checkpoint_seconds=resolved_cp_s,
                            checkpoint_cb=None if use_tui else checkpoint_cb,
                            stop_early=stop_event,
                            transport=effective_transport,
                            insecure_tls=insecure_tls,
                            trace_entries=trace_entries,
                            cancel_rate=resolved_cancel_rate,
                            initial_chars_per_token=(cal_cpt_box[0] if cal_cpt_box[0] is not None else initial_cpt),
                            calibrate_during_warmup=False,
                            calibrated_cpt_out=cal_cpt_box,
                        )
                        res["stage_name"] = f"{ctx_lbl}@C={c}"
                        stages.append(res)

                        tp_c = res["throughput"]
                        lat_c = res["latency"]
                        cmp_c = res["comparability"]
                        san_c = res.get("sanity") or {}
                        tel_c = (res.get("telemetry") or {}).get("summary") or {}
                        kv_peak = (
                            tel_c.get("peak_kv_allocated_pct")
                            if tel_c.get("peak_kv_allocated_pct") is not None
                            else tel_c.get("peak_kv_usage_pct")
                        )
                        usr_p50_c = (tp_c.get("user_decode_tok_s") or {}).get("p50")
                        tpot_c = lat_c.get("median_tpot_ms")
                        if tpot_c is None:
                            tpot_c = lat_c.get("avg_tpot_ms")
                        if tpot_c is None and usr_p50_c and usr_p50_c > 0:
                            tpot_c = round(1000.0 / float(usr_p50_c), 2)
                        cell_ok = int(cmp_c.get("completed_ok") or 0) > 0
                        avg_ptok_c = cmp_c.get("avg_prompt_tokens")
                        decode_cells.append({
                            "context_tokens": ctx_tok,
                            "context_label": ctx_lbl,
                            "concurrency": c,
                            "status": "ok" if cell_ok else "error",
                            "skip_reason": None,
                            "output_tok_s": tp_c.get("in_window_output_tok_s"),
                            "user_p50_tok_s": usr_p50_c,
                            "ttft_p50_ms": (lat_c.get("ttft_ms") or {}).get("p50"),
                            "tpot_ms": tpot_c,
                            "stalled_pct": (lat_c.get("stalls") or {}).get("pct_decode_time_stalled_gt_250ms"),
                            "kv_peak_pct": kv_peak,
                            "sanity_clean_pct": (
                                san_c.get("clean_pct")
                                if int(san_c.get("checked_count") or 0) > 0
                                else 100.0
                            ),
                            "loop_count": int(san_c.get("loop_count") or 0),
                            "completed_ok": int(cmp_c.get("completed_ok") or 0),
                            "errors": int(cmp_c.get("errors") or 0),
                            "actual_prompt_tokens": int(round(float(avg_ptok_c))) if avg_ptok_c is not None else eff_prompt,
                        })

            ok_decode = [
                d for d in decode_cells
                if d.get("status") == "ok" and d.get("output_tok_s") is not None
            ]
            ok_prefill = [
                p for p in prefill_rows
                if p.get("status") == "ok" and p.get("prefill_tok_s") is not None
            ]
            c1_cells = [d for d in ok_decode if int(d["concurrency"]) == 1]
            if not c1_cells and ok_decode:
                min_c = min(int(d["concurrency"]) for d in ok_decode)
                c1_cells = [d for d in ok_decode if int(d["concurrency"]) == min_c]

            def _single_metric(cell: dict[str, Any]) -> float:
                v = cell.get("user_p50_tok_s")
                return float(v if v is not None else (cell.get("output_tok_s") or 0.0))

            best_single = max(c1_cells, key=_single_metric) if c1_cells else None
            best_agg = max(ok_decode, key=lambda d: float(d["output_tok_s"])) if ok_decode else None
            best_pf = max(ok_prefill, key=lambda p: float(p["prefill_tok_s"])) if ok_prefill else None

            peaks = {
                "single_user_decode_tok_s": (
                    round(_single_metric(best_single), 1) if best_single is not None else None
                ),
                "single_user_context": best_single["context_label"] if best_single is not None else None,
                "aggregate_decode_tok_s": (
                    round(float(best_agg["output_tok_s"]), 1) if best_agg is not None else None
                ),
                "aggregate_cell": (
                    f"{best_agg['context_label']} @ C={best_agg['concurrency']}"
                    if best_agg is not None
                    else None
                ),
                "cold_prefill_tok_s": (
                    round(float(best_pf["prefill_tok_s"]), 1) if best_pf is not None else None
                ),
                "cold_prefill_context": best_pf["context_label"] if best_pf is not None else None,
            }
            matrix_dict = {
                "concurrencies": m_cs,
                "contexts": m_ctxs,
                "context_labels": [format_context_label(x) for x in m_ctxs],
                "max_tokens": m_max_tok,
                "prefill_only": bool(matrix_prefill_only),
                "decode_only": bool(matrix_decode_only),
                "kv_budget_tokens": resolved_kv_budget,
                "max_model_len": srv_max_model_len,
                "prefill_rows": prefill_rows,
                "decode_cells": decode_cells,
                "peaks": peaks,
            }
            if not stages:
                fb_name = "prefill-only" if matrix_prefill_only else "matrix-skipped"
                matrix_fallback_stage = _make_matrix_fallback_stage(
                    stage_name=fb_name,
                    prefill_rows=prefill_rows,
                    slo_policy=slo_policy,
                    engine_detected=matrix_engine_detected,
                    stopped_early=stop_event.is_set(),
                )
        else:
            c = int(concurrency_override or effective_scenario.get("concurrency", 32))
            res = _run_closed_loop_stage(
                client,
                resolved_model,
                effective_scenario,
                concurrency=c,
                warmup_seconds=warmup_s,
                duration_seconds=duration_s,
                drain_seconds=drain_s,
                stagger_seconds=min(stagger_s, warmup_s * 0.5),
                seed=seed,
                run_nonce=resolved_nonce,
                prompt_scale=prompt_scale,
                output_scale=output_scale,
                echo_assistant=echo_assistant,
                progress_cb=None if use_tui else eff_progress_cb,
                monitor=monitor,
                checkpoint_seconds=resolved_cp_s,
                checkpoint_cb=None if use_tui else checkpoint_cb,
                stop_early=stop_event,
                transport=effective_transport,
                insecure_tls=insecure_tls,
                trace_entries=trace_entries,
                cancel_rate=resolved_cancel_rate,
                initial_chars_per_token=(cal_cpt_box[0] if cal_cpt_box[0] is not None else initial_cpt),
                calibrate_during_warmup=allow_calibration,
                calibrated_cpt_out=cal_cpt_box,
            )
            min_r = effective_scenario.get("min_concurrency_ratio")
            if min_r is not None and float(min_r) < 1.0 and c > 1:
                res["stage_name"] = f"C={max(1, int(c * float(min_r)))}-{c}"
            else:
                res["stage_name"] = f"C={c}"
            stages.append(res)

        if effective_scenario.get("auto_size_stress") and not stop_event.is_set():
            post_drain_health = capture_post_drain_health(client, pre_prom=pre_prom_snap, max_wait_s=2.5)

        if effective_run_canary and not stop_event.is_set():
            post_canary = run_canary_suite(client, resolved_model, min_temperature=canary_min_temp)
    finally:
        if monitor is not None:
            monitor.stop()
        client.close()

    wall_elapsed_s = round(time.perf_counter() - wall_t0, 2)
    engine_detected = (
        stages[-1]["telemetry"].get("engine_detected", "generic")
        if stages
        else matrix_engine_detected
    )
    resolved_label = label or f"{engine_detected}:{resolved_model}"
    scorecard = build_suite_scorecard(stages) if mode == "suite" else None
    flare_synthesis = (
        build_flare_suite_synthesis(stages)
        if (engine_detected == "flare" and len(stages) > 1)
        else None
    )
    was_stopped_early = stop_event.is_set() or any(bool(s.get("stopped_early")) for s in stages)

    if mode == "find-max" and knee_primary_stage is not None:
        primary_stage = knee_primary_stage
    elif mode == "matrix":
        if stages:
            primary_stage = max(
                stages,
                key=lambda s: float((s.get("throughput") or {}).get("in_window_output_tok_s") or 0.0),
            )
        else:
            primary_stage = matrix_fallback_stage
    elif effective_scenario.get("auto_size_stress") and stages:
        primary_stage = stages[0]
    else:
        primary_stage = stages[-1]

    run_state = dict(pre_run_state)
    if run_state.get("state") == "unknown":
        p_diags = primary_stage.get("client_diagnostics") if isinstance(primary_stage, dict) else None
        if isinstance(p_diags, list) and any(
            isinstance(d, dict) and d.get("area") == "cold_cache_drift" for d in p_diags
        ):
            run_state["state"] = "cold"
            run_state["source"] = "drift"
            run_state["detail"] = "cold-cache ramp detected"

    art_config: dict[str, Any] = {
        "scenario_name": effective_scenario.get("name", "custom"),
        "scenario_description": effective_scenario.get("description", ""),
        "mode": mode,
        "concurrency": effective_scenario.get("concurrency"),
        "rps": effective_scenario.get("rps"),
        "stages": effective_scenario.get("stages"),
        "rps_stages": rps_list,
        "warmup_seconds": warmup_s,
        "duration_seconds": duration_s,
        "drain_seconds": drain_s,
        "checkpoint_seconds": resolved_cp_s,
        "seed": seed,
        "run_nonce_mode": nonce_mode,
        "run_nonce": resolved_nonce,
        "prompt_scale": prompt_scale,
        "output_scale": output_scale,
        "temperature": temperature,
        "echo_assistant": echo_assistant,
        "extra_body": merged_extra_body or {},
        "workload_fingerprint": workload_fp,
        "slo_policy": slo_policy,
        "classes": effective_scenario.get("classes"),
        "transport": effective_transport,
        "prompts_file": prompts_file,
        "replay_timing": bool(replay_timing),
        "corpus_dir": corpus_dir,
        "prompt_template": prompt_template,
        "canary_enabled": bool(effective_run_canary),
        "token_sizing": token_sizing,
        "calibrated_chars_per_token": cal_cpt_box[0],
        "no_thinking": bool(no_thinking),
        "reasoning_effort": reasoning_effort,
        "cancel_rate": round(resolved_cancel_rate, 3),
    }
    if effective_scenario.get("min_concurrency_ratio") is not None:
        eff_c_cfg = int(effective_scenario.get("concurrency") or 1)
        art_config["min_concurrency_ratio"] = round(float(effective_scenario["min_concurrency_ratio"]), 4)
        art_config["min_concurrency"] = max(1, int(eff_c_cfg * float(effective_scenario["min_concurrency_ratio"])))
    if effective_scenario.get("random_class_per_request"):
        art_config["random_class_per_request"] = True
    if mode == "find-max" or target_slo_pct is not None:
        art_config["target_slo_pct"] = round(
            float(
                resolved_knee_target_slo
                if resolved_knee_target_slo is not None
                else (target_slo_pct if target_slo_pct is not None else 90.0)
            ),
            1,
        )
    if mode == "matrix":
        art_config["matrix_concurrencies"] = m_cs
        art_config["matrix_contexts"] = m_ctxs
        art_config["matrix_max_tokens"] = m_max_tok
        art_config["matrix_prefill_only"] = bool(matrix_prefill_only)
        art_config["matrix_decode_only"] = bool(matrix_decode_only)

    art: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "tool_version": __version__,
        "created_utc": started_utc,
        "wall_elapsed_seconds": wall_elapsed_s,
        "meta": {
            "label": resolved_label,
            "base_url": base_url,
            "model": resolved_model,
            "available_models": available_models,
            "server_capabilities": server_caps or None,
            "engine_detected": engine_detected,
            "run_state": run_state,
            "hardware": hardware,
            "notes": notes,
            "client_host": socket.gethostname(),
            "client_os": f"{platform.system()} {platform.release()}",
            "python_version": sys.version.split()[0],
            "pid": os.getpid(),
        },
        "config": art_config,
        "stages": stages,
        "suite_scorecard": scorecard,
        "primary": primary_stage,
    }
    if knee_summary is not None:
        art["knee_summary"] = knee_summary
    if flare_synthesis is not None:
        art["flare_synthesis"] = flare_synthesis
    if matrix_dict is not None:
        art["matrix"] = matrix_dict
    if effective_run_canary and pre_canary is not None:
        if post_canary is not None:
            art["canary"] = evaluate_canary_pair(pre_canary, post_canary)
        else:
            canary_partial = evaluate_canary_pair(pre_canary, [])
            canary_partial["post_skipped"] = True
            art["canary"] = canary_partial
    if stress_profile is not None:
        art["stress_profile"] = stress_profile
    if effective_scenario.get("auto_size_stress"):
        art["stress_verdict"] = evaluate_stress_survival(
            art,
            post_drain_health=post_drain_health,
            stress_profile=stress_profile,
        )
    if was_stopped_early:
        art["stopped_early"] = True
    return art


def run_benchmark(
    *,
    base_url: str,
    scenario: dict[str, Any],
    model: str | None = None,
    api_key: str | None = None,
    label: str | None = None,
    hardware: str | None = None,
    notes: str | None = None,
    mode_override: str | None = None,
    concurrency_override: int | None = None,
    rps_override: float | None = None,
    rps_stages_override: list[float] | None = None,
    warmup_override: float | None = None,
    duration_override: float | None = None,
    drain_override: float | None = None,
    seed: int = 42,
    run_nonce: str = "auto",
    prompt_scale: float = 1.0,
    output_scale: float = 1.0,
    temperature_override: float | None = None,
    echo_assistant: bool = False,
    insecure_tls: bool = False,
    include_stream_options: bool = True,
    timeout_seconds: float = 180.0,
    extra_body: dict[str, Any] | None = None,
    progress_cb: Any = None,
    use_tui: bool = False,
    checkpoint_seconds: float | None = None,
    checkpoint_cb: Any = None,
    repeats: int = 1,
    discard_first: bool = False,
    stop_early: threading.Event | None = None,
    prompts_file: str | None = None,
    replay_timing: bool = False,
    corpus_dir: str | None = None,
    prompt_template: str | None = None,
    transport: str = "auto",
    run_canary: bool = False,
    target_slo_pct: float | None = None,
    knee_max_rps: float | None = None,
    knee_max_steps: int | None = None,
    cancel_rate: float | None = None,
    token_sizing: str = "strict",
    no_thinking: bool = False,
    reasoning_effort: str | None = None,
    matrix_concurrencies: list[int] | None = None,
    matrix_contexts: list[int] | None = None,
    matrix_max_tokens: int | None = None,
    matrix_prefill_only: bool = False,
    matrix_decode_only: bool = False,
    kv_budget_tokens: int | None = None,
    matrix_no_skip: bool = False,
) -> dict[str, Any]:
    """Run a single-stage, sweep, open-loop, find-knee, matrix, or full-diagnostic suite benchmark."""
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats!r}")

    shared_stop = stop_early if stop_early is not None else threading.Event()
    common_kwargs: dict[str, Any] = {
        "base_url": base_url,
        "scenario": scenario,
        "model": model,
        "api_key": api_key,
        "label": label,
        "hardware": hardware,
        "notes": notes,
        "mode_override": mode_override,
        "concurrency_override": concurrency_override,
        "rps_override": rps_override,
        "rps_stages_override": rps_stages_override,
        "warmup_override": warmup_override,
        "duration_override": duration_override,
        "drain_override": drain_override,
        "seed": seed,
        "run_nonce": run_nonce,
        "prompt_scale": prompt_scale,
        "output_scale": output_scale,
        "temperature_override": temperature_override,
        "echo_assistant": echo_assistant,
        "insecure_tls": insecure_tls,
        "include_stream_options": include_stream_options,
        "timeout_seconds": timeout_seconds,
        "extra_body": extra_body,
        "progress_cb": progress_cb,
        "use_tui": use_tui,
        "checkpoint_seconds": checkpoint_seconds,
        "checkpoint_cb": checkpoint_cb,
        "stop_early": shared_stop,
        "prompts_file": prompts_file,
        "replay_timing": replay_timing,
        "corpus_dir": corpus_dir,
        "prompt_template": prompt_template,
        "transport": transport,
        "run_canary": run_canary,
        "target_slo_pct": target_slo_pct,
        "knee_max_rps": knee_max_rps,
        "knee_max_steps": knee_max_steps,
        "cancel_rate": cancel_rate,
        "token_sizing": token_sizing,
        "no_thinking": no_thinking,
        "reasoning_effort": reasoning_effort,
        "matrix_concurrencies": matrix_concurrencies,
        "matrix_contexts": matrix_contexts,
        "matrix_max_tokens": matrix_max_tokens,
        "matrix_prefill_only": matrix_prefill_only,
        "matrix_decode_only": matrix_decode_only,
        "kv_budget_tokens": kv_budget_tokens,
        "matrix_no_skip": matrix_no_skip,
    }

    if repeats == 1 and not discard_first:
        return _run_benchmark_once(**common_kwargs)

    total_wall_t0 = time.perf_counter()
    discarded_summary: dict[str, Any] | None = None
    initial_pre_state: str | None = None
    if discard_first:
        if not use_tui and progress_cb is not None:
            sys.stderr.write("\r\x1b[K[tokbench] Running discarded warm-up trial (--discard-first)...\n")
            sys.stderr.flush()
        discarded_art = _run_benchmark_once(**common_kwargs, trial_tag="warmup-discard")
        discarded_rs = (discarded_art.get("meta") or {}).get("run_state")
        if isinstance(discarded_rs, dict) and discarded_rs.get("state") in ("cold", "warm"):
            initial_pre_state = str(discarded_rs["state"])
        discarded_summary = _summarize_trial(discarded_art)
        if shared_stop.is_set():
            discarded_art["wall_elapsed_seconds"] = round(time.perf_counter() - total_wall_t0, 2)
            discarded_art["stopped_early"] = True
            return discarded_art

    measured_artifacts: list[dict[str, Any]] = []
    trial_summaries: list[dict[str, Any]] = []
    for t_idx in range(1, repeats + 1):
        if shared_stop.is_set():
            break
        if not use_tui and progress_cb is not None:
            sys.stderr.write(f"\r\x1b[K[tokbench] Running measured trial {t_idx}/{repeats}...\n")
            sys.stderr.flush()
        art = _run_benchmark_once(**common_kwargs, trial_tag=f"trial {t_idx}/{repeats}")
        measured_artifacts.append(art)
        trial_summaries.append(_summarize_trial(art, trial_index=t_idx))
        if shared_stop.is_set():
            break

    aggregate: dict[str, Any] = {}
    for key in _TRIAL_SUMMARY_METRICS:
        vals = [row[key] for row in trial_summaries if row.get(key) is not None]
        if vals:
            aggregate[key] = {
                "median": round(statistics.median(vals), 2),
                "min": round(min(vals), 2),
                "max": round(max(vals), 2),
            }
        else:
            aggregate[key] = None

    med_out = (aggregate.get("output_tok_s") or {}).get("median")
    if med_out is not None:
        rep_idx0 = min(
            range(len(trial_summaries)),
            key=lambda i: abs((trial_summaries[i].get("output_tok_s") or 0.0) - med_out),
        )
    else:
        rep_idx0 = 0
    rep_idx_1based = rep_idx0 + 1

    base_artifact = measured_artifacts[rep_idx0]
    base_artifact["wall_elapsed_seconds"] = round(time.perf_counter() - total_wall_t0, 2)
    if discard_first:
        cur_rs = base_artifact["meta"].get("run_state")
        updated_rs: dict[str, Any] = dict(cur_rs) if isinstance(cur_rs, dict) else {}
        updated_rs["state"] = "warm"
        updated_rs["source"] = "discard_first"
        kv_c = updated_rs.get("prior_kv_cached_pct")
        if isinstance(kv_c, (int, float)) and kv_c >= 1.0:
            updated_rs["detail"] = f"Run 1 discarded · {kv_c:.0f}% KV cached"
        else:
            updated_rs["detail"] = "Run 1 discarded"
        if initial_pre_state:
            updated_rs["initial_state"] = initial_pre_state
        base_artifact["meta"]["run_state"] = updated_rs
    if shared_stop.is_set():
        base_artifact["stopped_early"] = True
    base_artifact["repeats"] = {
        "count": len(trial_summaries),
        "planned_count": repeats,
        "discarded_first": bool(discard_first),
        "discarded_summary": discarded_summary,
        "representative_index": rep_idx_1based,
        "trials": trial_summaries,
        "aggregate": aggregate,
    }
    return base_artifact
