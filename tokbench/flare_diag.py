"""Deep Hyperflare (Helios + Selene) Prometheus diffing, bottleneck triage, and A/B root-cause analysis.

Reads only standard Prometheus counters/gauges already exported by Helios at `GET /metrics`
(zero server changes required) and degrades gracefully on older Flare builds or non-Flare engines.
"""

from __future__ import annotations

from typing import Any

PromRow = tuple[str, dict[str, str], float]


def _index_prom(rows: list[PromRow]) -> dict[tuple[str, tuple[tuple[str, str], ...]], float]:
    out: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
    for name, labels, val in rows:
        key = (name, tuple(sorted(labels.items())))
        out[key] = val
    return out


def _diff_scalar(
    start_map: dict[tuple[str, tuple[tuple[str, str], ...]], float],
    end_map: dict[tuple[str, tuple[tuple[str, str], ...]], float],
    metric_name: str,
) -> float | None:
    key = (metric_name, ())
    if key not in end_map:
        return None
    ev = end_map[key]
    sv = start_map.get(key, 0.0) if start_map else 0.0
    return max(0.0, ev - sv)


def _end_scalar(
    end_map: dict[tuple[str, tuple[tuple[str, str], ...]], float],
    metric_name: str,
) -> float | None:
    key = (metric_name, ())
    return end_map.get(key)


def _diff_by_single_label(
    start_map: dict[tuple[str, tuple[tuple[str, str], ...]], float],
    end_map: dict[tuple[str, tuple[tuple[str, str], ...]], float],
    metric_name: str,
    label_key: str,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for (name, ltuple), ev in end_map.items():
        if name != metric_name:
            continue
        ld = dict(ltuple)
        lv = ld.get(label_key)
        if lv is None:
            continue
        sv = start_map.get((name, ltuple), 0.0) if start_map else 0.0
        diff = max(0.0, ev - sv)
        out[lv] = out.get(lv, 0.0) + diff
    return out


def _diff_by_labels(
    start_map: dict[tuple[str, tuple[tuple[str, str], ...]], float],
    end_map: dict[tuple[str, tuple[tuple[str, str], ...]], float],
    metric_name: str,
) -> dict[tuple[tuple[str, str], ...], float]:
    out: dict[tuple[tuple[str, str], ...], float] = {}
    for (name, ltuple), ev in end_map.items():
        if name != metric_name:
            continue
        sv = start_map.get((name, ltuple), 0.0) if start_map else 0.0
        diff = max(0.0, ev - sv)
        if diff > 0.0:
            out[ltuple] = diff
    return out


def _safe_int(val: float | None) -> int:
    if val is None:
        return 0
    return max(0, int(round(val)))


def _fmt_num_md(val: float | int | None, digits: int = 1, suffix: str = "") -> str:
    if val is None:
        return "-"
    if isinstance(val, int) and digits == 0:
        return f"{val:,}{suffix}"
    return f"{float(val):,.{digits}f}{suffix}"


def _md_esc(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def extract_flare_prometheus_profile(
    prom_start: list[PromRow],
    prom_end: list[PromRow],
    *,
    window_seconds: float,
    replay_gpu_ns: int,
    replay_readiness_wait_ns: int,
    total_kv_pages: int = 0,
    page_tokens: int = 0,
) -> dict[str, Any]:
    """Build a structured Helios + Selene diagnostic profile from start/end Prometheus scrapes."""
    if not prom_end:
        return {}

    s_map = _index_prom(prom_start)
    e_map = _index_prom(prom_end)
    win_s = max(0.05, float(window_seconds))
    wall_ns = win_s * 1e9

    # 1. Speculative (batch, width) efficiency matrix + per-depth MTP vs copy curve
    spec_rounds = _diff_by_labels(s_map, e_map, "flare_speculative_rounds_total")
    spec_gpu_ns_map = _diff_by_labels(s_map, e_map, "flare_speculative_gpu_nanoseconds_total")
    spec_emit = _diff_by_labels(s_map, e_map, "flare_speculative_emitted_tokens_total")
    spec_off = _diff_by_labels(s_map, e_map, "flare_speculative_offered_drafts_total")
    spec_acc = _diff_by_labels(s_map, e_map, "flare_speculative_accepted_drafts_total")

    spec_cells: list[dict[str, Any]] = []
    total_spec_gpu_ns = 0.0
    bw_keys: set[tuple[int, int]] = set()
    for ltuple in spec_rounds:
        ld = dict(ltuple)
        if "batch" in ld and "width" in ld:
            try:
                bw_keys.add((int(ld["batch"]), int(ld["width"])))
            except ValueError:
                pass
    for b, w in sorted(bw_keys):
        ltuple = (("batch", str(b)), ("width", str(w)))
        rds = _safe_int(spec_rounds.get(ltuple))
        if rds <= 0:
            continue
        g_ns = float(spec_gpu_ns_map.get(ltuple, 0.0))
        total_spec_gpu_ns += g_ns
        emitted = _safe_int(spec_emit.get(ltuple))
        offered = _safe_int(spec_off.get(ltuple))
        accepted = _safe_int(spec_acc.get(ltuple))
        gpu_ms = g_ns / 1e6
        ms_step = (gpu_ms / rds) if rds > 0 else None
        tok_step = (emitted / rds) if rds > 0 else None
        tok_s = (emitted / (g_ns / 1e9)) if g_ns > 0 else None
        acc_pct = (accepted / offered * 100.0) if offered > 0 else None
        spec_cells.append({
            "batch": b,
            "width": w,
            "rounds": rds,
            "gpu_ms": round(gpu_ms, 2),
            "ms_per_step": round(ms_step, 2) if ms_step is not None else None,
            "emitted_tokens": emitted,
            "tok_per_step": round(tok_step, 2) if tok_step is not None else None,
            "tok_per_s": round(tok_s, 1) if tok_s is not None else None,
            "offered_drafts": offered,
            "accepted_drafts": accepted,
            "accept_pct": round(acc_pct, 1) if acc_pct is not None else None,
        })

    # Detect width over-drafting at the same batch (wider width achieves >=8% lower tok/s)
    by_batch: dict[int, list[dict[str, Any]]] = {}
    for cell in spec_cells:
        if cell["rounds"] >= 5 and cell["tok_per_s"] is not None:
            by_batch.setdefault(cell["batch"], []).append(cell)
    overdraft_warnings: list[dict[str, Any]] = []
    for batch, b_cells in sorted(by_batch.items()):
        if len(b_cells) < 2:
            continue
        b_sorted = sorted(b_cells, key=lambda c: c["width"])
        best_narrow = b_sorted[0]
        for cand in b_sorted[1:]:
            if best_narrow["tok_per_s"] and cand["tok_per_s"] is not None:
                loss_pct = (best_narrow["tok_per_s"] - cand["tok_per_s"]) / best_narrow["tok_per_s"] * 100.0
                if loss_pct >= 8.0:
                    overdraft_warnings.append({
                        "batch": batch,
                        "narrow_width": best_narrow["width"],
                        "narrow_tok_s": best_narrow["tok_per_s"],
                        "narrow_ms": best_narrow["ms_per_step"],
                        "wide_width": cand["width"],
                        "wide_tok_s": cand["tok_per_s"],
                        "wide_ms": cand["ms_per_step"],
                        "loss_pct": round(loss_pct, 1),
                    })
                elif cand["tok_per_s"] > best_narrow["tok_per_s"]:
                    best_narrow = cand

    # Per-depth MTP vs copy draft acceptance curve
    draft_src_diffs = _diff_by_labels(s_map, e_map, "flare_speculative_drafts_total")
    depth_acc: dict[int, dict[str, int]] = {}
    for ltuple, val in draft_src_diffs.items():
        ld = dict(ltuple)
        try:
            depth = int(ld.get("depth", "0"))
        except ValueError:
            continue
        if depth <= 0:
            continue
        src = ld.get("source", "")
        outc = ld.get("outcome", "")
        if src not in ("mtp", "copy") or outc not in ("offered", "accepted"):
            continue
        bucket = depth_acc.setdefault(
            depth,
            {"mtp_offered": 0, "mtp_accepted": 0, "copy_offered": 0, "copy_accepted": 0},
        )
        bucket[f"{src}_{outc}"] += _safe_int(val)

    by_depth: list[dict[str, Any]] = []
    for depth in sorted(depth_acc):
        d = depth_acc[depth]
        m_off, m_acc = d["mtp_offered"], d["mtp_accepted"]
        c_off, c_acc = d["copy_offered"], d["copy_accepted"]
        t_off, t_acc = m_off + c_off, m_acc + c_acc
        if t_off <= 0:
            continue
        by_depth.append({
            "depth": depth,
            "mtp_offered": m_off,
            "mtp_accepted": m_acc,
            "mtp_accept_pct": round(m_acc / m_off * 100.0, 1) if m_off > 0 else None,
            "copy_offered": c_off,
            "copy_accepted": c_acc,
            "copy_accept_pct": round(c_acc / c_off * 100.0, 1) if c_off > 0 else None,
            "total_offered": t_off,
            "total_accepted": t_acc,
            "total_accept_pct": round(t_acc / t_off * 100.0, 1) if t_off > 0 else None,
        })

    hist_en = _end_scalar(e_map, "flare_history_drafts_enabled")
    speculative: dict[str, Any] = {}
    if spec_cells or by_depth or hist_en is not None:
        speculative = {
            "history_drafts_enabled": bool(hist_en >= 0.5) if hist_en is not None else None,
            "total_spec_gpu_ms": round(total_spec_gpu_ns / 1e6, 2),
            "cells": spec_cells,
            "by_depth": by_depth,
            "overdraft_warnings": overdraft_warnings,
        }

    # 2. Scheduler execution breakdown (ordinary vs discovery / timing_refresh / acceptance_learning)
    sched_ns_map = _diff_by_single_label(s_map, e_map, "flare_scheduler_execution_nanoseconds_total", "reason")
    sched_ex_map = _diff_by_single_label(s_map, e_map, "flare_scheduler_executions_total", "reason")
    sched_total_ns = sum(sched_ns_map.values())
    probe_reasons = ("discovery", "timing_refresh", "acceptance_learning")
    sched_probe_ns = sum(sched_ns_map.get(r, 0.0) for r in probe_reasons)
    sched_by_reason: dict[str, dict[str, Any]] = {}
    for reason in ("ordinary", *probe_reasons):
        ex_c = _safe_int(sched_ex_map.get(reason))
        r_ns = float(sched_ns_map.get(reason, 0.0))
        if ex_c > 0 or r_ns > 0.0:
            sched_by_reason[reason] = {
                "executions": ex_c,
                "ms": round(r_ns / 1e6, 2),
                "pct": round(r_ns / sched_total_ns * 100.0, 2) if sched_total_ns > 0 else 0.0,
            }

    # 3. Engram / Disk-backed embedding breakdown
    eng_reads = _safe_int(_diff_scalar(s_map, e_map, "flare_engram_disk_reads_total"))
    eng_bytes = _safe_int(_diff_scalar(s_map, e_map, "flare_engram_disk_bytes_total"))
    eng_plan_ns = float(_diff_scalar(s_map, e_map, "flare_engram_disk_plan_nanoseconds_total") or 0.0)
    eng_sub_ns = float(_diff_scalar(s_map, e_map, "flare_engram_disk_submit_nanoseconds_total") or 0.0)
    eng_wait_ns = float(_diff_scalar(s_map, e_map, "flare_engram_disk_wait_nanoseconds_total") or 0.0)
    eng_comp_ns = float(_diff_scalar(s_map, e_map, "flare_engram_disk_complete_nanoseconds_total") or 0.0)
    eng_cache_bytes = _end_scalar(e_map, "flare_engram_cache_bytes")
    eng_total_ns = eng_plan_ns + eng_sub_ns + eng_wait_ns + eng_comp_ns
    engram: dict[str, Any] = {}
    if eng_reads > 0 or eng_total_ns > 0.0 or eng_cache_bytes is not None:
        engram = {
            "disk_reads": eng_reads,
            "disk_mb": round(eng_bytes / (1024 * 1024), 2),
            "plan_ms": round(eng_plan_ns / 1e6, 2),
            "submit_ms": round(eng_sub_ns / 1e6, 2),
            "wait_ms": round(eng_wait_ns / 1e6, 2),
            "complete_ms": round(eng_comp_ns / 1e6, 2),
            "wait_share_pct": round(eng_wait_ns / eng_total_ns * 100.0, 1) if eng_total_ns > 0 else None,
            "cache_mb": round(float(eng_cache_bytes) / (1024 * 1024), 1) if eng_cache_bytes is not None else None,
        }

    # 4. KV pool, preemptions, snapshot aliasing & checkpoint capture/skip forensics
    preemptions = _safe_int(_diff_scalar(s_map, e_map, "flare_preemptions_total"))
    cache_lookups = _safe_int(_diff_scalar(s_map, e_map, "flare_cache_lookups_total"))
    cache_hits = _safe_int(_diff_scalar(s_map, e_map, "flare_cache_hits_total"))
    cache_misses = _safe_int(_diff_scalar(s_map, e_map, "flare_cache_misses_total"))
    snap_pubs = _safe_int(_diff_scalar(s_map, e_map, "flare_snapshot_publications_total"))
    snap_evicts = _safe_int(_diff_scalar(s_map, e_map, "flare_snapshot_evictions_total"))
    snap_cap = _end_scalar(e_map, "flare_snapshot_capacity")
    free_snaps = _end_scalar(e_map, "flare_free_snapshots")
    snap_back_pages = _end_scalar(e_map, "flare_snapshot_backing_pages")
    retiring_slots = _end_scalar(e_map, "flare_retiring_request_slots")
    cp_captures_raw = _diff_by_single_label(s_map, e_map, "flare_checkpoint_captures_total", "role")
    cp_skips_raw = _diff_by_single_label(s_map, e_map, "flare_checkpoint_skips_total", "reason")
    cp_extra_ns = float(_diff_scalar(s_map, e_map, "flare_checkpoint_extra_work_nanoseconds_total") or 0.0)
    cp_anchors = _end_scalar(e_map, "flare_checkpoint_anchor_reservations")

    cp_captures = {k: _safe_int(v) for k, v in cp_captures_raw.items() if _safe_int(v) > 0}
    cp_skips = {k: _safe_int(v) for k, v in cp_skips_raw.items() if _safe_int(v) > 0}

    snap_back_pct = (
        round(float(snap_back_pages) / float(total_kv_pages) * 100.0, 1)
        if (snap_back_pages is not None and total_kv_pages > 0)
        else None
    )
    snap_slots_used_pct = (
        round(max(0.0, float(snap_cap) - float(free_snaps)) / float(snap_cap) * 100.0, 1)
        if (snap_cap is not None and free_snaps is not None and float(snap_cap) > 0)
        else None
    )
    kv_cache: dict[str, Any] = {}
    if any(
        x is not None and x > 0
        for x in (
            preemptions,
            cache_lookups,
            snap_pubs,
            snap_evicts,
            snap_cap,
            snap_back_pages,
            retiring_slots,
            cp_extra_ns,
            sum(cp_captures.values()),
            sum(cp_skips.values()),
        )
    ):
        kv_cache = {
            "preemptions": preemptions,
            "cache_lookups": cache_lookups,
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "gpu_hit_rate_pct": round(cache_hits / cache_lookups * 100.0, 1) if cache_lookups > 0 else None,
            "snapshot_publications": snap_pubs,
            "snapshot_evictions": snap_evicts,
            "eviction_churn_ratio": round(snap_evicts / snap_pubs, 2) if snap_pubs > 0 else None,
            "snapshot_capacity": _safe_int(snap_cap) if snap_cap is not None else None,
            "free_snapshots": _safe_int(free_snaps) if free_snaps is not None else None,
            "snapshot_slots_used_pct": snap_slots_used_pct,
            "snapshot_backing_pages": _safe_int(snap_back_pages) if snap_back_pages is not None else None,
            "snapshot_backing_pct": snap_back_pct,
            "retiring_request_slots": _safe_int(retiring_slots) if retiring_slots is not None else None,
            "checkpoint_captures": cp_captures,
            "checkpoint_skips": cp_skips,
            "checkpoint_extra_ms": round(cp_extra_ns / 1e6, 2),
            "checkpoint_anchor_reservations": _safe_int(cp_anchors) if cp_anchors is not None else None,
        }

    # 5. Selene tiered host cache (GPU -> DRAM -> NVMe) + lossless KV codec
    restores_raw = _diff_by_single_label(s_map, e_map, "flare_host_cache_restores_total", "tier")
    lookup_out_raw = _diff_by_single_label(s_map, e_map, "flare_host_cache_lookup_outcomes_total", "reason")
    store_reasons_raw = _diff_by_single_label(s_map, e_map, "flare_host_cache_store_reasons_total", "reason")
    retry_aband_raw = _diff_by_single_label(s_map, e_map, "flare_host_cache_retry_abandoned_total", "reason")
    dropped_diffs = _diff_by_labels(s_map, e_map, "flare_host_cache_dropped_total")

    restores_by_tier = {k: _safe_int(v) for k, v in restores_raw.items() if _safe_int(v) > 0}
    lookup_outcomes = {k: _safe_int(v) for k, v in lookup_out_raw.items() if _safe_int(v) > 0}
    store_reasons = {k: _safe_int(v) for k, v in store_reasons_raw.items() if _safe_int(v) > 0}
    retry_abandoned = {k: _safe_int(v) for k, v in retry_aband_raw.items() if _safe_int(v) > 0}
    dropped = {
        f"{dict(lt).get('tier', '?')}:{dict(lt).get('reason', '?')}": _safe_int(v)
        for lt, v in dropped_diffs.items()
        if _safe_int(v) > 0
    }

    copyout_deferrals = _safe_int(_diff_scalar(s_map, e_map, "flare_host_cache_copyout_headroom_deferrals_total"))
    abandoned_stores = _safe_int(_diff_scalar(s_map, e_map, "flare_host_cache_abandoned_stores_total"))
    store_failed = _safe_int(_diff_scalar(s_map, e_map, "flare_host_cache_store_failed_total"))
    fetch_failed = _safe_int(_diff_scalar(s_map, e_map, "flare_host_cache_fetch_failed_total"))
    host_stored = _safe_int(_diff_scalar(s_map, e_map, "flare_host_cache_stored_total"))
    host_fetched = _safe_int(_diff_scalar(s_map, e_map, "flare_host_cache_fetched_total"))
    host_lookups = _safe_int(_diff_scalar(s_map, e_map, "flare_host_cache_lookups_total"))

    est_tx_sum = float(_diff_scalar(s_map, e_map, "flare_host_cache_estimated_transfer_ns_sum") or 0.0)
    est_tx_cnt = _safe_int(_diff_scalar(s_map, e_map, "flare_host_cache_estimated_transfer_ns_count"))
    est_pf_sum = float(_diff_scalar(s_map, e_map, "flare_host_cache_estimated_prefill_ns_sum") or 0.0)
    est_pf_cnt = _safe_int(_diff_scalar(s_map, e_map, "flare_host_cache_estimated_prefill_ns_count"))

    parked_recs = _end_scalar(e_map, "flare_host_cache_parked_records")
    inbound_wait = _end_scalar(e_map, "flare_host_cache_inbound_waiting")
    slots_used = _end_scalar(e_map, "flare_host_cache_slots_in_use")
    slots_total = _end_scalar(e_map, "flare_host_cache_slots_total")
    mem_bytes = _end_scalar(e_map, "flare_host_cache_memory_bytes")
    disk_bytes = _end_scalar(e_map, "flare_host_cache_disk_bytes")
    out_bps = _end_scalar(e_map, "flare_host_cache_outbound_bytes_per_second")
    in_bps = _end_scalar(e_map, "flare_host_cache_inbound_bytes_per_second")
    ret_paths = _safe_int(_diff_scalar(s_map, e_map, "flare_host_cache_retirement_paths_total"))
    ret_ns = float(_diff_scalar(s_map, e_map, "flare_host_cache_retirement_nanoseconds_total") or 0.0)
    ret_max_ns = _end_scalar(e_map, "flare_host_cache_retirement_max_nanoseconds")

    # Lossless KV codec metrics (only emitted when KvCompression != Off)
    codec: dict[str, Any] = {}
    codec_active_map = _diff_by_labels({}, e_map, "flare_kv_codec_active")
    if codec_active_map:
        first_lt = next(iter(codec_active_map))
        placement = dict(first_lt).get("placement", "active")
        orig_b = sum(_diff_by_labels(s_map, e_map, "flare_kv_codec_original_bytes_total").values())
        stor_b = sum(_diff_by_labels(s_map, e_map, "flare_kv_codec_stored_bytes_total").values())
        tx_ns = sum(_diff_by_labels(s_map, e_map, "flare_kv_codec_transform_nanoseconds_total").values())
        fail_win = _safe_int(sum(_diff_by_labels(s_map, e_map, "flare_kv_codec_failed_windows_total").values()))
        crc_fail = _safe_int(
            sum(_diff_by_labels(s_map, e_map, "flare_kv_codec_verification_failures_total").values())
        )
        codec = {
            "placement": placement,
            "original_mb": round(orig_b / (1024 * 1024), 2),
            "stored_mb": round(stor_b / (1024 * 1024), 2),
            "compression_ratio": round(orig_b / stor_b, 2) if stor_b > 0 else None,
            "throughput_gbs": round((orig_b / 1e9) / (tx_ns / 1e9), 2) if tx_ns > 0 else None,
            "failed_windows": fail_win,
            "crc_failures": crc_fail,
        }

    host_cache: dict[str, Any] = {}
    has_host_signal = bool(
        restores_by_tier
        or lookup_outcomes
        or store_reasons
        or retry_abandoned
        or dropped
        or codec
        or any(
            x > 0
            for x in (
                copyout_deferrals,
                abandoned_stores,
                store_failed,
                fetch_failed,
                host_stored,
                host_fetched,
                host_lookups,
                ret_paths,
                _safe_int(parked_recs),
                _safe_int(inbound_wait),
                _safe_int(mem_bytes),
                _safe_int(disk_bytes),
            )
        )
    )
    if has_host_signal:
        host_cache = {
            "lookups": host_lookups,
            "stored": host_stored,
            "fetched": host_fetched,
            "restores_by_tier": restores_by_tier,
            "lookup_outcomes": lookup_outcomes,
            "est_transfer_avg_ms": round((est_tx_sum / est_tx_cnt) / 1e6, 2) if est_tx_cnt > 0 else None,
            "est_prefill_avg_ms": round((est_pf_sum / est_pf_cnt) / 1e6, 2) if est_pf_cnt > 0 else None,
            "store_reasons": store_reasons,
            "copyout_headroom_deferrals": copyout_deferrals,
            "retry_abandoned": retry_abandoned,
            "dropped": dropped,
            "abandoned_stores": abandoned_stores,
            "store_failed": store_failed,
            "fetch_failed": fetch_failed,
            "parked_records": _safe_int(parked_recs),
            "inbound_waiting": _safe_int(inbound_wait),
            "slots_in_use": _safe_int(slots_used) if slots_used is not None else None,
            "slots_total": _safe_int(slots_total) if slots_total is not None else None,
            "memory_mb": round(float(mem_bytes) / (1024 * 1024), 1) if mem_bytes is not None else None,
            "disk_mb": round(float(disk_bytes) / (1024 * 1024), 1) if disk_bytes is not None else None,
            "outbound_gbs": round(float(out_bps) / 1e9, 2) if (out_bps is not None and float(out_bps) > 0) else None,
            "inbound_gbs": round(float(in_bps) / 1e9, 2) if (in_bps is not None and float(in_bps) > 0) else None,
            "retirement_paths": ret_paths,
            "retirement_avg_ms": round((ret_ns / ret_paths) / 1e6, 2) if ret_paths > 0 else None,
            "retirement_max_ms": round(float(ret_max_ns) / 1e6, 2) if (ret_max_ns is not None and float(ret_max_ns) > 0) else None,
            "codec": codec or None,
        }

    # 6. Grammar / constrained-decode pipelining check
    c_max_inf = _end_scalar(e_map, "flare_constrained_max_inflight")
    mix_gram = _safe_int(_diff_scalar(s_map, e_map, "flare_mixed_grammar_decode_steps_total"))
    grammar: dict[str, Any] = {}
    if (c_max_inf is not None and float(c_max_inf) > 0) or mix_gram > 0:
        grammar = {
            "constrained_max_inflight": _safe_int(c_max_inf),
            "mixed_grammar_decode_steps": mix_gram,
        }

    # 7. Exact 100% Wall-Time Budget decomposition (non-overlapping top-level slices)
    gpu_busy_ns = min(wall_ns, float(max(0, replay_gpu_ns)))
    ple_ns = min(gpu_busy_ns, float(max(0, replay_readiness_wait_ns)))
    active_compute_ns = max(0.0, gpu_busy_ns - ple_ns)
    spec_capped_ns = min(active_compute_ns, total_spec_gpu_ns)
    prefill_other_ns = max(0.0, active_compute_ns - spec_capped_ns)
    host_bubble_ns = max(0.0, wall_ns - gpu_busy_ns)

    wall_budget: dict[str, Any] = {
        "window_seconds": round(win_s, 3),
        "decode_spec_gpu_pct": round(spec_capped_ns / wall_ns * 100.0, 1),
        "prefill_other_gpu_pct": round(prefill_other_ns / wall_ns * 100.0, 1),
        "ple_readiness_wait_pct": round(ple_ns / wall_ns * 100.0, 1),
        "host_bubble_pct": round(host_bubble_ns / wall_ns * 100.0, 1),
        "has_spec_gpu_split": bool(total_spec_gpu_ns > 0.0),
        "scheduler_probe_pct_of_sched": (
            round(sched_probe_ns / sched_total_ns * 100.0, 2) if sched_total_ns > 0 else None
        ),
        "scheduler_probe_pct_of_wall": (
            round(min(wall_ns, sched_probe_ns) / wall_ns * 100.0, 2) if sched_probe_ns > 0 else 0.0
        ),
        "scheduler_by_reason": sched_by_reason,
        "checkpoint_extra_ms": round(cp_extra_ns / 1e6, 2),
        "checkpoint_pct_of_wall": round(min(wall_ns, cp_extra_ns) / wall_ns * 100.0, 2) if cp_extra_ns > 0 else 0.0,
    }

    profile: dict[str, Any] = {"wall_budget": wall_budget}
    if speculative:
        profile["speculative"] = speculative
    if kv_cache:
        profile["kv_cache"] = kv_cache
    if host_cache:
        profile["host_cache"] = host_cache
    if engram:
        profile["engram"] = engram
    if grammar:
        profile["grammar"] = grammar
    return profile


def build_flare_triage(
    summary: dict[str, Any],
    prom_profile: dict[str, Any] | None = None,
    *,
    target_concurrency: int = 1,
    open_loop: bool = False,
) -> list[dict[str, Any]]:
    """Generate ranked actionable bottleneck findings (`P0` / `P1` / `P2` / `OK`) for Flare Helios.

    Preserves backward-compatible `severity` (`high` / `medium` / `info`) and `area` keys
    while enriching findings with `priority`, `subsystem`, `impact_score`, and `hint`.
    """
    prof = prom_profile if isinstance(prom_profile, dict) else {}
    findings: list[dict[str, Any]] = []

    def _add(
        *,
        priority: str,
        severity: str,
        area: str,
        subsystem: str,
        impact: float,
        message: str,
        hint: str = "",
    ) -> None:
        item: dict[str, Any] = {
            "priority": priority,
            "severity": severity,
            "area": area,
            "subsystem": subsystem,
            "impact_score": round(float(impact), 1),
            "message": message,
        }
        if hint:
            item["hint"] = hint
        findings.append(item)

    avg_active = float(summary.get("avg_active_slots") or 0.0)
    avg_pending = float(summary.get("avg_pending_queue") or 0.0)
    gpu_busy = float(summary.get("gpu_busy_pct") or 0.0)
    ple_pct = float(summary.get("ple_readiness_wait_pct_of_gpu") or 0.0)
    peak_alloc = summary.get("peak_kv_allocated_pct")
    avg_cached_tail = float(summary.get("avg_kv_cached_tail_pct") or 0.0)
    acc = summary.get("draft_acceptance_rate")
    learned = bool(summary.get("learned_drafter", False))

    wb = prof.get("wall_budget") if isinstance(prof.get("wall_budget"), dict) else {}
    spec = prof.get("speculative") if isinstance(prof.get("speculative"), dict) else {}
    kv = prof.get("kv_cache") if isinstance(prof.get("kv_cache"), dict) else {}
    hc = prof.get("host_cache") if isinstance(prof.get("host_cache"), dict) else {}
    eng = prof.get("engram") if isinstance(prof.get("engram"), dict) else {}
    gram = prof.get("grammar") if isinstance(prof.get("grammar"), dict) else {}

    # 1. Data-integrity / Codec CRC failures (immediate P0!)
    codec = hc.get("codec") if isinstance(hc.get("codec"), dict) else None
    if codec and (int(codec.get("crc_failures") or 0) > 0 or int(codec.get("failed_windows") or 0) > 0):
        crc_n = int(codec.get("crc_failures") or 0)
        fw_n = int(codec.get("failed_windows") or 0)
        _add(
            priority="P0",
            severity="high",
            area="kv_codec_integrity",
            subsystem="selene/codec_copy",
            impact=100.0,
            message=(
                f"Lossless KV codec ({codec.get('placement')}) reported {crc_n} CRC-32 verification failures "
                f"and {fw_n} failed windows."
            ),
            hint="Inspect Selene KV compression buffers / DMA fences immediately.",
        )

    # 2. KV Preemptions (P0!)
    preempts = int(kv.get("preemptions") or 0)
    if preempts > 0:
        _add(
            priority="P0",
            severity="high",
            area="kv_preemptions",
            subsystem="helios/scheduler",
            impact=min(95.0, 55.0 + preempts * 3.0),
            message=(
                f"Helios preempted {preempts} active request(s) under KV pressure, discarding KV pages and forcing re-prefill."
            ),
            hint="Check KV pool sizing, max batch concurrency, or snapshot alias page retention.",
        )

    # 3. Admission cap / pending queue
    if open_loop and avg_pending >= 1.0:
        _add(
            priority="P0",
            severity="high",
            area="admission_cap",
            subsystem="helios/scheduler",
            impact=min(90.0, 45.0 + avg_pending * 6.0),
            message=(
                f"Helios queued pending requests under open-loop load "
                f"(active avg {avg_active:.1f}, max {summary.get('max_active_slots', 0)}; "
                f"pending avg {avg_pending:.1f}, max {summary.get('max_pending_queue', 0)}). "
                "Arrivals exceeded server KV pool or prepared max batch capacity."
            ),
            hint="Increase prepared batch capacity or reduce arrival RPS below saturation knee.",
        )
    elif not open_loop and target_concurrency >= 4 and avg_active < target_concurrency * 0.75 and avg_pending >= 1.0:
        _add(
            priority="P0",
            severity="high",
            area="admission_cap",
            subsystem="helios/scheduler",
            impact=min(88.0, 40.0 + (target_concurrency - avg_active) * 2.0),
            message=(
                f"Helios averaged only {avg_active:.1f} active slots vs C={target_concurrency} "
                f"(avg pending={avg_pending:.1f}, max pending={summary.get('max_pending_queue', 0)}). "
                "Concurrency is being throttled by KV pool size or prepared max batch capacity."
            ),
            hint="Check prepared request-slot capacity and free KV pages at peak concurrency.",
        )

    # 4. RAM PLE / Engram readiness wait (with disk-phase attribution!)
    if ple_pct >= 5.0:
        eng_note = ""
        if eng and eng.get("disk_reads", 0) > 0:
            ws = eng.get("wait_share_pct")
            ws_txt = f" ({ws:.0f}% in NVMe/io_uring wait)" if ws is not None else ""
            eng_note = (
                f" Engram issued {eng['disk_reads']:,} disk reads ({eng['disk_mb']:.1f} MB): "
                f"plan {eng['plan_ms']:.0f}ms · wait {eng['wait_ms']:.0f}ms · copy {eng['complete_ms']:.0f}ms{ws_txt}."
            )
        _add(
            priority="P0" if ple_pct >= 12.0 else "P1",
            severity="high" if ple_pct >= 12.0 else "medium",
            area="ram_ple_readiness",
            subsystem="helios/engram",
            impact=min(92.0, ple_pct * 3.5),
            message=(
                f"Exposed embedding readiness wait consumed {ple_pct:.1f}% of GPU replay time "
                f"({summary.get('ple_readiness_wait_pct_of_wall', 0):.1f}% of wall time). "
                f"RAM PLE delivery is directly stalling CUDA graph execution.{eng_note}"
            ),
            hint="Check RAM PLE / Engram prefetch overlap, disk cache size, and NVMe backing.",
        )

    # 5. Host / submission bubbles
    if gpu_busy > 0 and gpu_busy < 75.0:
        bubble_pct = round(100.0 - gpu_busy, 1)
        _add(
            priority="P0" if gpu_busy < 60.0 else "P1",
            severity="high" if gpu_busy < 60.0 else "medium",
            area="host_bubble",
            subsystem="helios/execution",
            impact=min(90.0, bubble_pct * 1.8),
            message=(
                f"GPU replay busy time was only {gpu_busy:.1f}% of the measurement window "
                f"({bubble_pct:.1f}% host scheduling, submission, HTTP, or stall bubbles)."
            ),
            hint="Inspect CPU scheduler loop, HTTP/tokenizer prep, or synchronous GPU fences between graphs.",
        )

    # 6. Speculative width over-drafting (wider width slower than narrower width at same batch!)
    for ow in (spec.get("overdraft_warnings") or [])[:2]:
        _add(
            priority="P0" if float(ow["loss_pct"]) >= 15.0 else "P1",
            severity="high" if float(ow["loss_pct"]) >= 15.0 else "medium",
            area="spec_overdrafting",
            subsystem="helios/speculation",
            impact=min(82.0, 35.0 + float(ow["loss_pct"]) * 1.5),
            message=(
                f"At batch={ow['batch']}, width={ow['wide_width']} delivered {ow['wide_tok_s']:,.1f} tok/s "
                f"({ow['wide_ms']:.1f}ms/step) vs width={ow['narrow_width']} at {ow['narrow_tok_s']:,.1f} tok/s "
                f"({ow['narrow_ms']:.1f}ms/step) — a -{ow['loss_pct']:.1f}% over-drafting loss."
            ),
            hint="Cap or re-tune adaptive speculative verification width at higher batch sizes.",
        )

    # 7. Snapshot-alias KV starvation / snapshot slot exhaustion
    snap_back_pct = kv.get("snapshot_backing_pct")
    snap_cap = kv.get("snapshot_capacity")
    free_snaps = kv.get("free_snapshots")
    if (
        snap_back_pct is not None
        and float(snap_back_pct) >= 35.0
        and peak_alloc is not None
        and float(peak_alloc) >= 94.0
    ):
        _add(
            priority="P0" if avg_pending >= 1.0 else "P1",
            severity="high" if avg_pending >= 1.0 else "medium",
            area="snapshot_alias_starvation",
            subsystem="helios/cache",
            impact=min(85.0, float(snap_back_pct) * 1.4),
            message=(
                f"Snapshot-alias backing pages pinned {float(snap_back_pct):.1f}% of the KV pool "
                f"({kv.get('snapshot_backing_pages', 0):,} pages) while KV allocation peaked at {float(peak_alloc):.1f}%."
            ),
            hint="Check snapshot retirement/eviction policy and probationary vs reused checkpoint retention.",
        )
    elif snap_cap and free_snaps is not None and int(free_snaps) == 0:
        _add(
            priority="P1",
            severity="medium",
            area="snapshot_slots_exhausted",
            subsystem="helios/cache",
            impact=45.0,
            message=f"All {int(snap_cap):,} prepared snapshot slots are occupied (0 free snapshots).",
            hint="Increase prepared snapshot capacity or audit checkpoint eviction pressure.",
        )

    # 8. General KV pressure
    if peak_alloc is not None and float(peak_alloc) >= 96.0 and (avg_pending >= 0.5 or avg_cached_tail < 15.0):
        _add(
            priority="P0" if avg_pending >= 1.0 else "P1",
            severity="high" if avg_pending >= 1.0 else "medium",
            area="kv_pressure",
            subsystem="helios/cache",
            impact=min(80.0, 40.0 + avg_pending * 5.0),
            message=(
                f"Allocated KV pool peaked at {float(peak_alloc):.1f}% with only {avg_cached_tail:.1f}% evictable "
                f"cache tails (avg pending={avg_pending:.1f}, cap={summary.get('total_kv_token_capacity', 0):,} tok)."
            ),
            hint="Reduce active context/concurrency or enable tiered Selene host KV offload.",
        )

    # 9. Scheduler adaptive probing tax
    probe_pct = wb.get("scheduler_probe_pct_of_sched")
    if probe_pct is not None and float(probe_pct) >= 5.0:
        by_r = wb.get("scheduler_by_reason") or {}
        r_bits = [
            f"{r}={by_r[r]['pct']:.1f}% ({by_r[r]['executions']}x)"
            for r in ("discovery", "timing_refresh", "acceptance_learning")
            if r in by_r and by_r[r].get("pct", 0) > 0
        ]
        _add(
            priority="P1" if float(probe_pct) >= 10.0 else "P2",
            severity="medium",
            area="scheduler_probe_tax",
            subsystem="helios/scheduler",
            impact=min(70.0, float(probe_pct) * 3.0),
            message=(
                f"Adaptive scheduler probing consumed {float(probe_pct):.1f}% of physical execution time "
                f"({', '.join(r_bits)})."
            ),
            hint="Check why timing_refresh / discovery episodes are re-triggering during steady-state load.",
        )

    # 10. Checkpoint skips & cache churn
    cp_skips = kv.get("checkpoint_skips") or {}
    cp_caps = kv.get("checkpoint_captures") or {}
    tot_skips = sum(cp_skips.values())
    tot_caps = sum(cp_caps.values())
    if tot_skips >= 5 and tot_skips > tot_caps:
        skip_desc = ", ".join(f"{k}={v}" for k, v in sorted(cp_skips.items()))
        _add(
            priority="P1",
            severity="medium",
            area="checkpoint_skips",
            subsystem="helios/checkpoints",
            impact=min(60.0, 25.0 + tot_skips * 0.5),
            message=(
                f"Checkpoint capture skipped {tot_skips:,} times vs {tot_caps:,} captures ({skip_desc})."
            ),
            hint="Check checkpoint storage headroom and work-budget gating in checkpoints.rs.",
        )
    churn = kv.get("eviction_churn_ratio")
    if churn is not None and float(churn) >= 0.85 and int(kv.get("snapshot_publications") or 0) >= 8:
        _add(
            priority="P2",
            severity="medium",
            area="kv_cache_churn",
            subsystem="helios/cache",
            impact=35.0,
            message=(
                f"High checkpoint eviction churn: {kv.get('snapshot_evictions', 0):,} evictions vs "
                f"{kv.get('snapshot_publications', 0):,} publications (ratio {float(churn):.2f}x)."
            ),
            hint="KV pool may be too small to hold working-set prefixes before reuse.",
        )

    # 11. Selene host cache cost-rejection, backpressure, inbound stalls, rank divergence
    if hc:
        lo = hc.get("lookup_outcomes") or {}
        tot_lo = sum(lo.values())
        cost_rej = int(lo.get("cost_rejected") or 0)
        cap_rej = int(lo.get("capacity_rejected") or 0) + int(lo.get("enqueue_rejected") or 0)
        if tot_lo >= 4 and cost_rej / tot_lo >= 0.25:
            tx_ms = hc.get("est_transfer_avg_ms")
            pf_ms = hc.get("est_prefill_avg_ms")
            cost_note = (
                f" (avg est transfer {tx_ms:.1f}ms vs prefill {pf_ms:.1f}ms)"
                if (tx_ms is not None and pf_ms is not None)
                else ""
            )
            _add(
                priority="P1",
                severity="medium",
                area="host_cache_cost_rejected",
                subsystem="selene/offload",
                impact=min(65.0, 30.0 + (cost_rej / tot_lo) * 35.0),
                message=(
                    f"Selene rejected {cost_rej}/{tot_lo} ({cost_rej / tot_lo * 100.0:.0f}%) host-cache hits "
                    f"as slower than recomputing prefill{cost_note}."
                ),
                hint="Inspect host DMA bandwidth, NVMe read throughput, or KV codec overhead.",
            )
        if cap_rej >= 3:
            _add(
                priority="P1",
                severity="medium",
                area="host_cache_restore_rejected",
                subsystem="selene/offload",
                impact=45.0,
                message=f"Selene rejected {cap_rej} host-cache restores due to GPU capacity or queue saturation.",
                hint="Tune host restore intake slots or KV headroom reservation.",
            )
        sr = hc.get("store_reasons") or {}
        bp_n = sum(int(sr.get(k) or 0) for k in ("slabs", "queue", "budget", "inflight"))
        def_n = int(hc.get("copyout_headroom_deferrals") or 0)
        drop_n = sum((hc.get("dropped") or {}).values())
        aband_n = int(hc.get("abandoned_stores") or 0)
        if bp_n >= 5 or def_n >= 5 or drop_n > 0:
            bp_parts = [f"{k}={sr[k]}" for k in ("slabs", "queue", "budget", "inflight") if sr.get(k)]
            if def_n:
                bp_parts.append(f"headroom_deferrals={def_n}")
            if drop_n:
                bp_parts.append(f"dropped={drop_n}")
            _add(
                priority="P1" if (drop_n > 0 or bp_n >= 20) else "P2",
                severity="medium",
                area="host_cache_backpressure",
                subsystem="selene/store",
                impact=min(62.0, 25.0 + drop_n * 2.0 + bp_n * 0.4),
                message=f"Selene host-cache copy-out backpressure: {', '.join(bp_parts)}.",
                hint="Increase --prefix-cache-memory slab pool or check NVMe write flush throughput.",
            )
        if aband_n > 0:
            _add(
                priority="P0",
                severity="high",
                area="host_cache_rank_divergence",
                subsystem="selene/store",
                impact=75.0,
                message=(
                    f"Selene abandoned {aband_n} packed host-cache store(s) after TP ranks produced differing bytes."
                ),
                hint="Investigate cross-rank nondeterminism in KV layout or reduction order.",
            )
        if int(hc.get("fetch_failed") or 0) > 0 or int(hc.get("store_failed") or 0) > 0:
            _add(
                priority="P0",
                severity="high",
                area="host_cache_io_error",
                subsystem="selene/store",
                impact=78.0,
                message=(
                    f"Selene host-cache I/O failures: store_failed={hc.get('store_failed', 0)}, "
                    f"fetch_failed={hc.get('fetch_failed', 0)}."
                ),
                hint="Check NVMe backing health, disk space, and filesystem (never use loopback/NAS).",
            )

    # 12. Grammar / constrained-decode serialization
    if gram and int(gram.get("constrained_max_inflight") or 0) == 1:
        _add(
            priority="P1",
            severity="medium",
            area="grammar_serialized",
            subsystem="helios/grammar",
            impact=50.0,
            message=(
                "Grammar-constrained decode serialized to max_inflight=1 executor frame "
                "(host-GPU sync bubble on every constrained step)."
            ),
            hint="Verify async grammar mask staging / pipelined constrained execution.",
        )

    # 13. Low draft acceptance (enriched with depth-1 vs deep & MTP vs copy split)
    if learned and acc is not None and float(acc) < 0.45:
        depth_hint = ""
        depths = spec.get("by_depth") or []
        if depths:
            d1 = depths[0]
            dn = depths[-1]
            d1_s = f"d1={d1['total_accept_pct']:.0f}%" if d1.get("total_accept_pct") is not None else ""
            dn_s = f"d{dn['depth']}={dn['total_accept_pct']:.0f}%" if (dn["depth"] != d1["depth"] and dn.get("total_accept_pct") is not None) else ""
            depth_hint = f" ({', '.join(x for x in (d1_s, dn_s) if x)})" if (d1_s or dn_s) else ""
        _add(
            priority="P1",
            severity="medium",
            area="speculative_acceptance",
            subsystem="helios/speculation",
            impact=min(65.0, (0.50 - float(acc)) * 120.0),
            message=(
                f"Draft acceptance rate averaged {float(acc) * 100.0:.1f}%{depth_hint} "
                f"({summary.get('tokens_per_verify_round', 0):.2f} tok/verify round). "
                "Verify whether speculative draft width is net-positive at this concurrency."
            ),
            hint="Inspect per-depth MTP vs copy acceptance table and batch-width efficiency.",
        )

    if not findings:
        _add(
            priority="OK",
            severity="info",
            area="healthy",
            subsystem="helios",
            impact=0.0,
            message=(
                f"No Helios internal bottleneck flagged: GPU busy={gpu_busy:.1f}%, "
                f"PLE wait={ple_pct:.1f}% of GPU, active={avg_active:.1f}/{target_concurrency}, pending={avg_pending:.1f}."
            ),
        )
    else:
        prio_rank = {"P0": 0, "P1": 1, "P2": 2, "OK": 3}
        findings.sort(key=lambda f: (prio_rank.get(f["priority"], 9), -float(f.get("impact_score", 0.0))))

    return findings


def _merge_spec_cells(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    acc: dict[tuple[int, int], dict[str, float]] = {}
    for st in stages:
        prof = ((st.get("telemetry") or {}).get("prom_profile") or {})
        spec = prof.get("speculative") if isinstance(prof.get("speculative"), dict) else {}
        for c in spec.get("cells") or []:
            key = (int(c["batch"]), int(c["width"]))
            row = acc.setdefault(key, {"rounds": 0.0, "gpu_ms": 0.0, "emitted": 0.0, "offered": 0.0, "accepted": 0.0})
            row["rounds"] += float(c.get("rounds") or 0)
            row["gpu_ms"] += float(c.get("gpu_ms") or 0.0)
            row["emitted"] += float(c.get("emitted_tokens") or 0)
            row["offered"] += float(c.get("offered_drafts") or 0)
            row["accepted"] += float(c.get("accepted_drafts") or 0)
    out: list[dict[str, Any]] = []
    for (b, w), r in sorted(acc.items()):
        rds = int(round(r["rounds"]))
        if rds <= 0:
            continue
        gms = r["gpu_ms"]
        em = int(round(r["emitted"]))
        off = int(round(r["offered"]))
        ac = int(round(r["accepted"]))
        out.append({
            "batch": b,
            "width": w,
            "rounds": rds,
            "gpu_ms": round(gms, 2),
            "ms_per_step": round(gms / rds, 2),
            "emitted_tokens": em,
            "tok_per_step": round(em / rds, 2),
            "tok_per_s": round(em / (gms / 1000.0), 1) if gms > 0 else None,
            "offered_drafts": off,
            "accepted_drafts": ac,
            "accept_pct": round(ac / off * 100.0, 1) if off > 0 else None,
        })
    return out


def _merge_spec_depths(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    acc: dict[int, dict[str, int]] = {}
    for st in stages:
        prof = ((st.get("telemetry") or {}).get("prom_profile") or {})
        spec = prof.get("speculative") if isinstance(prof.get("speculative"), dict) else {}
        for d in spec.get("by_depth") or []:
            depth = int(d["depth"])
            row = acc.setdefault(depth, {"mtp_offered": 0, "mtp_accepted": 0, "copy_offered": 0, "copy_accepted": 0})
            row["mtp_offered"] += int(d.get("mtp_offered") or 0)
            row["mtp_accepted"] += int(d.get("mtp_accepted") or 0)
            row["copy_offered"] += int(d.get("copy_offered") or 0)
            row["copy_accepted"] += int(d.get("copy_accepted") or 0)
    out: list[dict[str, Any]] = []
    for depth in sorted(acc):
        r = acc[depth]
        m_o, m_a = r["mtp_offered"], r["mtp_accepted"]
        c_o, c_a = r["copy_offered"], r["copy_accepted"]
        t_o, t_a = m_o + c_o, m_a + c_a
        if t_o <= 0:
            continue
        out.append({
            "depth": depth,
            "mtp_offered": m_o,
            "mtp_accepted": m_a,
            "mtp_accept_pct": round(m_a / m_o * 100.0, 1) if m_o > 0 else None,
            "copy_offered": c_o,
            "copy_accepted": c_a,
            "copy_accept_pct": round(c_a / c_o * 100.0, 1) if c_o > 0 else None,
            "total_offered": t_o,
            "total_accepted": t_a,
            "total_accept_pct": round(t_a / t_o * 100.0, 1) if t_o > 0 else None,
        })
    return out


def build_flare_suite_synthesis(stages: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Synthesize cross-stage roofline, batch scaling, prefill interference, and ranked triage for Flare."""
    flare_stages = [
        st for st in stages
        if isinstance(st, dict)
        and (st.get("telemetry") or {}).get("engine_detected") == "flare"
        and isinstance((st.get("telemetry") or {}).get("summary"), dict)
    ]
    if not flare_stages:
        return None

    by_name = {str(st.get("stage_name") or ""): st for st in flare_stages}

    # 1. Roofline & batch scaling (prefer interactive-c4 -> decode-c32, else min-C -> max-C)
    lo_stage = by_name.get("interactive-c4") or min(flare_stages, key=lambda s: int(s.get("concurrency") or 1))
    hi_stage = by_name.get("decode-c32") or max(flare_stages, key=lambda s: int(s.get("concurrency") or 1))

    lo_tel = (lo_stage.get("telemetry") or {}).get("summary") or {}
    lo_tp = lo_stage.get("throughput") or {}
    hi_tp = hi_stage.get("throughput") or {}

    roofline: dict[str, Any] = {
        "base_stage": lo_stage.get("stage_name"),
        "base_concurrency": int(lo_stage.get("concurrency") or 1),
        "base_output_tok_s": lo_tp.get("in_window_output_tok_s"),
        "base_user_p50_tok_s": (lo_tp.get("user_decode_tok_s") or {}).get("p50"),
        "effective_weight_bw_gbs": lo_tel.get("effective_weight_bw_gbs"),
    }

    scaling: dict[str, Any] | None = None
    if hi_stage is not lo_stage and int(hi_stage.get("concurrency") or 1) > int(lo_stage.get("concurrency") or 1):
        c_lo = int(lo_stage.get("concurrency") or 1)
        c_hi = int(hi_stage.get("concurrency") or 1)
        out_lo = float(lo_tp.get("in_window_output_tok_s") or 0.0)
        out_hi = float(hi_tp.get("in_window_output_tok_s") or 0.0)
        usr_lo = float((lo_tp.get("user_decode_tok_s") or {}).get("p50") or 0.0)
        usr_hi = float((hi_tp.get("user_decode_tok_s") or {}).get("p50") or 0.0)
        ideal_x = c_hi / max(1, c_lo)
        actual_x = (out_hi / out_lo) if out_lo > 0 else None
        eff_pct = (actual_x / ideal_x * 100.0) if (actual_x is not None and ideal_x > 0) else None
        ret_pct = (usr_hi / usr_lo * 100.0) if (usr_lo > 0 and usr_hi > 0) else None
        scaling = {
            "from_stage": lo_stage.get("stage_name"),
            "to_stage": hi_stage.get("stage_name"),
            "from_c": c_lo,
            "to_c": c_hi,
            "throughput_gain_x": round(actual_x, 2) if actual_x is not None else None,
            "ideal_gain_x": round(ideal_x, 2),
            "scaling_efficiency_pct": round(eff_pct, 1) if eff_pct is not None else None,
            "per_user_retention_pct": round(ret_pct, 1) if ret_pct is not None else None,
        }

    # 2. Prefill-vs-Decode Interference multiplier
    interference: dict[str, Any] | None = None
    pf_stage = by_name.get("prefill-storm") or by_name.get("long-context")
    ref_dec = by_name.get("decode-c32") or by_name.get("interactive-c4")
    if pf_stage is not None and ref_dec is not None and pf_stage is not ref_dec:
        def _gap99(stage: dict[str, Any]) -> float | None:
            lat = stage.get("latency") or {}
            bg = lat.get("burst_gap_ms") or {}
            d = bg if bg.get("count") else (lat.get("itl_ms") or {})
            v = d.get("p99")
            return float(v) if v is not None else None

        g_ref = _gap99(ref_dec)
        g_pf = _gap99(pf_stage)
        st_ref = float(((ref_dec.get("latency") or {}).get("stalls") or {}).get("pct_decode_time_stalled_gt_250ms") or 0.0)
        st_pf = float(((pf_stage.get("latency") or {}).get("stalls") or {}).get("pct_decode_time_stalled_gt_250ms") or 0.0)
        mult = round(g_pf / g_ref, 2) if (g_ref and g_ref > 0 and g_pf is not None) else None
        interference = {
            "clean_stage": ref_dec.get("stage_name"),
            "storm_stage": pf_stage.get("stage_name"),
            "clean_gap_p99_ms": round(g_ref, 1) if g_ref is not None else None,
            "storm_gap_p99_ms": round(g_pf, 1) if g_pf is not None else None,
            "gap_p99_multiplier": mult,
            "stall_pct_delta": round(st_pf - st_ref, 1),
        }

    # 3. Globally ranked & deduplicated top bottlenecks across all stages
    merged_findings: dict[str, dict[str, Any]] = {}
    prio_rank = {"P0": 0, "P1": 1, "P2": 2, "OK": 3}
    for st in flare_stages:
        sname = str(st.get("stage_name") or "stage")
        for f in (st.get("telemetry") or {}).get("diagnostics") or []:
            if not isinstance(f, dict) or f.get("area") == "healthy":
                continue
            area = str(f.get("area") or "other")
            cand_prio = str(f.get("priority") or ("P0" if f.get("severity") == "high" else "P1"))
            cand_imp = float(f.get("impact_score") or (60.0 if cand_prio == "P0" else 35.0))
            existing = merged_findings.get(area)
            if existing is None:
                entry = dict(f)
                entry["priority"] = cand_prio
                entry["impact_score"] = cand_imp
                entry["stages"] = [sname]
                merged_findings[area] = entry
            else:
                if sname not in existing["stages"]:
                    existing["stages"].append(sname)
                if (
                    prio_rank.get(cand_prio, 9),
                    -cand_imp,
                ) < (
                    prio_rank.get(existing["priority"], 9),
                    -float(existing.get("impact_score", 0.0)),
                ):
                    stages_seen = existing["stages"]
                    entry = dict(f)
                    entry["priority"] = cand_prio
                    entry["impact_score"] = cand_imp
                    entry["stages"] = stages_seen
                    merged_findings[area] = entry

    top_findings = sorted(
        merged_findings.values(),
        key=lambda f: (prio_rank.get(f["priority"], 9), -float(f.get("impact_score", 0.0))),
    )

    return {
        "stage_count": len(flare_stages),
        "roofline": roofline,
        "scaling": scaling,
        "interference": interference,
        "top_findings": top_findings,
        "merged_spec_cells": _merge_spec_cells(flare_stages),
        "merged_spec_depths": _merge_spec_depths(flare_stages),
    }


def explain_flare_comparison(art_a: dict[str, Any], art_b: dict[str, Any]) -> dict[str, Any] | None:
    """Attribute performance/latency deltas between two Flare runs to internal Helios causes."""
    meta_a = art_a.get("meta") or {}
    meta_b = art_b.get("meta") or {}
    if meta_a.get("engine_detected") != "flare" or meta_b.get("engine_detected") != "flare":
        return None
    pa = art_a.get("primary") or {}
    pb = art_b.get("primary") or {}
    ta = pa.get("telemetry") or {}
    tb = pb.get("telemetry") or {}
    sa = ta.get("summary") if isinstance(ta.get("summary"), dict) else None
    sb = tb.get("summary") if isinstance(tb.get("summary"), dict) else None
    if not sa or not sb:
        return None

    profa = ta.get("prom_profile") if isinstance(ta.get("prom_profile"), dict) else {}
    profb = tb.get("prom_profile") if isinstance(tb.get("prom_profile"), dict) else {}

    out_a = float((pa.get("throughput") or {}).get("in_window_output_tok_s") or 0.0)
    out_b = float((pb.get("throughput") or {}).get("in_window_output_tok_s") or 0.0)
    out_pct = round((out_b - out_a) / out_a * 100.0, 1) if out_a > 0 else None

    t99_a = ((pa.get("latency") or {}).get("ttft_ms") or {}).get("p99")
    t99_b = ((pb.get("latency") or {}).get("ttft_ms") or {}).get("p99")
    t99_pct = round((float(t99_b) - float(t99_a)) / float(t99_a) * 100.0, 1) if (t99_a and float(t99_a) > 0 and t99_b is not None) else None

    drivers: list[dict[str, Any]] = []

    def _push(direction: str, area: str, summary_txt: str, score: float) -> None:
        drivers.append({
            "direction": direction,
            "area": area,
            "summary": summary_txt,
            "score": round(score, 1),
        })

    # 1. Cold vs Warm run-state difference
    rs_a = str((meta_a.get("run_state") or {}).get("state") or "").lower()
    rs_b = str((meta_b.get("run_state") or {}).get("state") or "").lower()
    if rs_a in ("cold", "warm") and rs_b in ("cold", "warm") and rs_a != rs_b:
        _push(
            "shift",
            "run_state",
            f"Server start state differed ({rs_a.upper()} -> {rs_b.upper()})",
            60.0,
        )

    # 2. GPU busy / host bubble shift
    gb_a = float(sa.get("gpu_busy_pct") or 0.0)
    gb_b = float(sb.get("gpu_busy_pct") or 0.0)
    d_gb = gb_b - gb_a
    if abs(d_gb) >= 2.5:
        direction = "improvement" if d_gb > 0 else "regression"
        bub_d = -d_gb * 10.0  # ms/s
        sign_g = "+" if d_gb > 0 else ""
        sign_b = "+" if bub_d > 0 else ""
        _push(
            direction,
            "gpu_busy",
            f"GPU busy {gb_a:.1f}% -> {gb_b:.1f}% ({sign_g}{d_gb:.1f}pp; host bubbles {sign_b}{bub_d:.0f}ms/s)",
            abs(d_gb) * 3.0,
        )

    # 3. PLE / Engram readiness wait shift
    ple_a = float(sa.get("ple_readiness_wait_pct_of_gpu") or 0.0)
    ple_b = float(sb.get("ple_readiness_wait_pct_of_gpu") or 0.0)
    d_ple = ple_b - ple_a
    if abs(d_ple) >= 1.5:
        direction = "regression" if d_ple > 0 else "improvement"
        sign_p = "+" if d_ple > 0 else ""
        _push(
            direction,
            "ram_ple_readiness",
            f"PLE/Engram readiness wait {ple_a:.1f}% -> {ple_b:.1f}% of GPU ({sign_p}{d_ple:.1f}pp)",
            abs(d_ple) * 3.5,
        )

    # 4. Speculative acceptance / tok-per-verify-round shift
    acc_a = sa.get("draft_acceptance_rate")
    acc_b = sb.get("draft_acceptance_rate")
    tpr_a = sa.get("tokens_per_verify_round")
    tpr_b = sb.get("tokens_per_verify_round")
    if acc_a is not None and acc_b is not None:
        d_acc_pp = (float(acc_b) - float(acc_a)) * 100.0
        if abs(d_acc_pp) >= 3.0:
            direction = "improvement" if d_acc_pp > 0 else "regression"
            sign_a = "+" if d_acc_pp > 0 else ""
            tpr_note = (
                f"; {float(tpr_a):.2f} -> {float(tpr_b):.2f} tok/rd"
                if (tpr_a is not None and tpr_b is not None)
                else ""
            )
            _push(
                direction,
                "speculative_acceptance",
                f"Draft acceptance {float(acc_a) * 100:.1f}% -> {float(acc_b) * 100:.1f}% ({sign_a}{d_acc_pp:.1f}pp{tpr_note})",
                abs(d_acc_pp) * 2.6,
            )

    # 5. Effective batch / admission queue shift
    bat_a = sa.get("avg_batch_per_verify_step")
    bat_b = sb.get("avg_batch_per_verify_step")
    if bat_a and bat_b and float(bat_a) > 0:
        d_bat_pct = (float(bat_b) - float(bat_a)) / float(bat_a) * 100.0
        if abs(d_bat_pct) >= 10.0:
            direction = "improvement" if d_bat_pct > 0 else "regression"
            sign_bt = "+" if d_bat_pct > 0 else ""
            _push(
                direction,
                "batch_utilization",
                f"Avg decode batch {float(bat_a):.1f} -> {float(bat_b):.1f} ({sign_bt}{d_bat_pct:.1f}%)",
                abs(d_bat_pct) * 0.9,
            )

    pend_a = float(sa.get("avg_pending_queue") or 0.0)
    pend_b = float(sb.get("avg_pending_queue") or 0.0)
    if abs(pend_b - pend_a) >= 1.0:
        direction = "regression" if pend_b > pend_a else "improvement"
        _push(
            direction,
            "admission_queue",
            f"Pending admission queue avg {pend_a:.1f} -> {pend_b:.1f}",
            abs(pend_b - pend_a) * 6.0,
        )

    # 6. Effective weight bandwidth / kernel step rate shift
    bw_a = sa.get("effective_weight_bw_gbs")
    bw_b = sb.get("effective_weight_bw_gbs")
    if bw_a and bw_b and float(bw_a) > 0:
        d_bw_pct = (float(bw_b) - float(bw_a)) / float(bw_a) * 100.0
        if abs(d_bw_pct) >= 5.0:
            direction = "improvement" if d_bw_pct > 0 else "regression"
            sign_bw = "+" if d_bw_pct > 0 else ""
            _push(
                direction,
                "decode_step_bw",
                f"Effective decode weight BW {float(bw_a):,.0f} -> {float(bw_b):,.0f} GB/s ({sign_bw}{d_bw_pct:.1f}%)",
                abs(d_bw_pct) * 1.4,
            )

    # 7. Prefix reuse shift
    pr_a = float(sa.get("prefix_reuse_pct") or 0.0)
    pr_b = float(sb.get("prefix_reuse_pct") or 0.0)
    if abs(pr_b - pr_a) >= 5.0:
        direction = "improvement" if pr_b > pr_a else "regression"
        sign_pr = "+" if pr_b > pr_a else ""
        _push(
            direction,
            "prefix_reuse",
            f"Prefix reuse {pr_a:.1f}% -> {pr_b:.1f}% ({sign_pr}{pr_b - pr_a:.1f}pp)",
            abs(pr_b - pr_a) * 1.3,
        )

    # 8. KV preemptions & snapshot backing pages
    kva = profa.get("kv_cache") if isinstance(profa.get("kv_cache"), dict) else {}
    kvb = profb.get("kv_cache") if isinstance(profb.get("kv_cache"), dict) else {}
    pre_a = int(kva.get("preemptions") or 0)
    pre_b = int(kvb.get("preemptions") or 0)
    if pre_a != pre_b:
        direction = "regression" if pre_b > pre_a else "improvement"
        _push(
            direction,
            "kv_preemptions",
            f"KV preemptions {pre_a} -> {pre_b}",
            min(80.0, 25.0 + abs(pre_b - pre_a) * 4.0),
        )
    sbp_a = kva.get("snapshot_backing_pct")
    sbp_b = kvb.get("snapshot_backing_pct")
    if sbp_a is not None and sbp_b is not None and abs(float(sbp_b) - float(sbp_a)) >= 10.0:
        direction = "regression" if float(sbp_b) > float(sbp_a) else "improvement"
        _push(
            direction,
            "snapshot_backing",
            f"Snapshot-alias KV pages {float(sbp_a):.1f}% -> {float(sbp_b):.1f}%",
            abs(float(sbp_b) - float(sbp_a)) * 1.1,
        )

    # 9. Scheduler probing tax shift
    wba = profa.get("wall_budget") if isinstance(profa.get("wall_budget"), dict) else {}
    wbb = profb.get("wall_budget") if isinstance(profb.get("wall_budget"), dict) else {}
    sp_a = wba.get("scheduler_probe_pct_of_sched")
    sp_b = wbb.get("scheduler_probe_pct_of_sched")
    if sp_a is not None and sp_b is not None and abs(float(sp_b) - float(sp_a)) >= 2.0:
        direction = "regression" if float(sp_b) > float(sp_a) else "improvement"
        _push(
            direction,
            "scheduler_probe_tax",
            f"Scheduler probe overhead {float(sp_a):.1f}% -> {float(sp_b):.1f}%",
            abs(float(sp_b) - float(sp_a)) * 2.5,
        )

    # 10. Selene host cache cost-rejections / backpressure
    hca = profa.get("host_cache") if isinstance(profa.get("host_cache"), dict) else {}
    hcb = profb.get("host_cache") if isinstance(profb.get("host_cache"), dict) else {}
    cr_a = int((hca.get("lookup_outcomes") or {}).get("cost_rejected") or 0)
    cr_b = int((hcb.get("lookup_outcomes") or {}).get("cost_rejected") or 0)
    if abs(cr_b - cr_a) >= 3:
        direction = "regression" if cr_b > cr_a else "improvement"
        _push(
            direction,
            "host_cache_cost_rejected",
            f"Selene cost-rejected hits {cr_a} -> {cr_b}",
            min(50.0, 15.0 + abs(cr_b - cr_a) * 1.5),
        )

    drivers.sort(key=lambda d: -float(d["score"]))
    return {
        "label_a": str(meta_a.get("label") or "A"),
        "label_b": str(meta_b.get("label") or "B"),
        "output_tok_s_pct": out_pct,
        "ttft_p99_pct": t99_pct,
        "drivers": drivers[:5],
    }


def format_maintainer_triage_markdown(artifact: dict[str, Any]) -> str:
    """Build a crisp, GitHub-ready Hyperflare Maintainer Triage Markdown report."""
    meta = artifact.get("meta") or {}
    cfg = artifact.get("config") or {}
    primary = artifact.get("primary") or {}
    tp = primary.get("throughput") or {}
    lat = primary.get("latency") or {}
    tel = primary.get("telemetry") or {}
    fs = tel.get("summary") if isinstance(tel.get("summary"), dict) else {}
    prof = tel.get("prom_profile") if isinstance(tel.get("prom_profile"), dict) else {}
    synth = artifact.get("flare_synthesis") if isinstance(artifact.get("flare_synthesis"), dict) else None
    if synth is None and isinstance(artifact.get("stages"), list):
        synth = build_flare_suite_synthesis(artifact["stages"])

    rs = meta.get("run_state") if isinstance(meta.get("run_state"), dict) else {}
    rs_tag = str(rs.get("state") or "").upper()
    rs_det = str(rs.get("detail") or "").strip()
    state_str = f"{rs_tag} ({rs_det})" if (rs_tag in ("COLD", "WARM") and rs_det) else (rs_tag or "unknown")

    lines: list[str] = [
        f"### Hyperflare Maintainer Triage — {_md_esc(meta.get('label') or meta.get('model') or 'run')}",
        "",
        (
            f"- **Model:** `{_md_esc(meta.get('model') or '-')}` · "
            f"**Scenario:** `{_md_esc(cfg.get('scenario_name') or '-')}` (`{_md_esc(cfg.get('mode') or '-')}`) · "
            f"**State:** `{_md_esc(state_str)}`"
        ),
        (
            f"- **Window:** `{_fmt_num_md(primary.get('measure_seconds'), 1, 's')}` · "
            f"**Seed:** `{cfg.get('seed', '-')}` · **Fingerprint:** `{cfg.get('workload_fingerprint', '-')}`"
        ),
        (
            f"- **Headline:** Out **{_fmt_num_md(tp.get('in_window_output_tok_s'), 1, ' tok/s')}** · "
            f"User p50 **{_fmt_num_md((tp.get('user_decode_tok_s') or {}).get('p50'), 1, ' tok/s')}** · "
            f"TTFT p50/p99 **{_fmt_num_md((lat.get('ttft_ms') or {}).get('p50'), 0, 'ms')} / "
            f"{_fmt_num_md((lat.get('ttft_ms') or {}).get('p99'), 0, 'ms')}** · "
            f"Stalls **{_fmt_num_md((lat.get('stalls') or {}).get('pct_decode_time_stalled_gt_250ms'), 1, '%')}** · "
            f"SLO **{_fmt_num_md(tp.get('slo_goodput_pct'), 1, '%')}**"
        ),
    ]

    # Cross-stage synthesis (roofline, scaling, prefill interference)
    if synth and synth.get("stage_count", 0) > 1:
        lines.append("")
        lines.append("#### Cross-Stage Synthesis")
        rf = synth.get("roofline") or {}
        if rf.get("effective_weight_bw_gbs") is not None:
            lines.append(
                f"- **Weight BW Roofline (`{_md_esc(rf.get('base_stage'))}`, C={rf.get('base_concurrency')}):** "
                f"**{_fmt_num_md(rf.get('effective_weight_bw_gbs'), 0, ' GB/s')}** "
                f"(user p50 {_fmt_num_md(rf.get('base_user_p50_tok_s'), 1, ' tok/s')})"
            )
        sc = synth.get("scaling")
        if isinstance(sc, dict) and sc.get("throughput_gain_x") is not None:
            lines.append(
                f"- **Batch Scaling (`{_md_esc(sc.get('from_stage'))}` → `{_md_esc(sc.get('to_stage'))}`):** "
                f"**{sc['throughput_gain_x']:.2f}x** vs {sc['ideal_gain_x']:.1f}x ideal "
                f"(**{_fmt_num_md(sc.get('scaling_efficiency_pct'), 1, '%')}** efficiency · "
                f"per-user retention {_fmt_num_md(sc.get('per_user_retention_pct'), 1, '%')})"
            )
        interf = synth.get("interference")
        if isinstance(interf, dict) and interf.get("gap_p99_multiplier") is not None:
            st_d = float(interf.get("stall_pct_delta") or 0.0)
            st_sign = "+" if st_d >= 0 else ""
            lines.append(
                f"- **Prefill Interference (`{_md_esc(interf.get('storm_stage'))}` vs `{_md_esc(interf.get('clean_stage'))}`):** "
                f"decode gap p99 **{_fmt_num_md(interf.get('clean_gap_p99_ms'), 1, 'ms')} → "
                f"{_fmt_num_md(interf.get('storm_gap_p99_ms'), 1, 'ms')} ({interf['gap_p99_multiplier']:.2f}x)** · "
                f"stalled {st_sign}{st_d:.1f}pp"
            )

    # Ranked Bottleneck Triage
    triage_list = (
        synth.get("top_findings")
        if (synth and synth.get("top_findings"))
        else (tel.get("diagnostics") or [])
    )
    if triage_list:
        lines.append("")
        lines.append("#### Ranked Bottleneck Triage")
        for f in triage_list:
            prio = str(f.get("priority") or ("P0" if f.get("severity") == "high" else ("P1" if f.get("severity") == "medium" else "OK")))
            sub = str(f.get("subsystem") or f.get("area") or "helios")
            st_list = f.get("stages")
            st_tag = f" *(stages: {', '.join(st_list)})*" if st_list else ""
            hint_s = f" — *Next:* {f['hint']}" if f.get("hint") else ""
            lines.append(f"- **`[{prio}]` `{_md_esc(sub)}`** (`{_md_esc(f.get('area'))}`){st_tag}: {f.get('message')}{hint_s}")

    # Wall-Time Budget table
    wb = prof.get("wall_budget") if isinstance(prof.get("wall_budget"), dict) else None
    if wb:
        lines.extend([
            "",
            "#### Wall-Time Budget (Primary Window)",
            "",
            "| Slice | Share of Wall | Notes |",
            "| --- | ---: | --- |",
        ])
        if wb.get("has_spec_gpu_split"):
            lines.append(f"| Decode / Speculative GPU | {_fmt_num_md(wb.get('decode_spec_gpu_pct'), 1, '%')} | CUDA speculative/decode rounds |")
            lines.append(f"| Prefill / Restore / Other GPU | {_fmt_num_md(wb.get('prefill_other_gpu_pct'), 1, '%')} | Non-decode CUDA graphs |")
        else:
            lines.append(f"| Active GPU Compute | {_fmt_num_md(wb.get('prefill_other_gpu_pct'), 1, '%')} | Total replay minus readiness wait |")
        lines.append(f"| PLE / Engram Readiness Wait | {_fmt_num_md(wb.get('ple_readiness_wait_pct'), 1, '%')} | Exposed GPU wait ({_fmt_num_md(fs.get('ple_readiness_wait_pct_of_gpu'), 1, '%')} of GPU) |")
        lines.append(f"| Host / Submit / Network Bubble | {_fmt_num_md(wb.get('host_bubble_pct'), 1, '%')} | Wall time outside CUDA replay |")
        if wb.get("scheduler_probe_pct_of_sched") is not None and float(wb["scheduler_probe_pct_of_sched"]) > 0:
            lines.append(f"| *(Sub-tax)* Scheduler Probing | {_fmt_num_md(wb.get('scheduler_probe_pct_of_sched'), 1, '%')} | Share of scheduler executions (discovery/refresh/learning) |")
        if float(wb.get("checkpoint_extra_ms") or 0.0) > 0:
            lines.append(f"| *(Sub-tax)* Checkpoint Capture | {_fmt_num_md(wb.get('checkpoint_pct_of_wall'), 2, '%')} | {_fmt_num_md(wb.get('checkpoint_extra_ms'), 1, 'ms')} extra capture work |")

    # Speculative (batch, width) Efficiency Matrix
    spec_cells = (
        synth.get("merged_spec_cells")
        if (synth and synth.get("merged_spec_cells"))
        else ((prof.get("speculative") or {}).get("cells") or [])
    )
    if spec_cells:
        lines.extend([
            "",
            "#### Speculative Decode `(batch, width)` Efficiency",
            "",
            "| Batch | Width | Rounds | ms/step | tok/step | Net tok/s | Accept % |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for c in spec_cells[:16]:
            lines.append(
                f"| {c['batch']} | {c['width']} | {c['rounds']:,} | "
                f"{_fmt_num_md(c.get('ms_per_step'), 2)} | {_fmt_num_md(c.get('tok_per_step'), 2)} | "
                f"{_fmt_num_md(c.get('tok_per_s'), 1)} | {_fmt_num_md(c.get('accept_pct'), 1, '%')} |"
            )

    spec_depths = (
        synth.get("merged_spec_depths")
        if (synth and synth.get("merged_spec_depths"))
        else ((prof.get("speculative") or {}).get("by_depth") or [])
    )
    if spec_depths:
        lines.extend([
            "",
            "#### Draft Acceptance by Depth (MTP vs Copy)",
            "",
            "| Depth | MTP Accept % (acc/off) | Copy Accept % (acc/off) | Combined % |",
            "| ---: | ---: | ---: | ---: |",
        ])
        for d in spec_depths[:12]:
            m_s = (
                f"{d['mtp_accept_pct']:.1f}% ({d['mtp_accepted']:,}/{d['mtp_offered']:,})"
                if d.get("mtp_accept_pct") is not None
                else "-"
            )
            c_s = (
                f"{d['copy_accept_pct']:.1f}% ({d['copy_accepted']:,}/{d['copy_offered']:,})"
                if d.get("copy_accept_pct") is not None
                else "-"
            )
            lines.append(f"| d{d['depth']} | {m_s} | {c_s} | {_fmt_num_md(d.get('total_accept_pct'), 1, '%')} |")

    # KV, Checkpoint & Selene Host Cache summary
    kv = prof.get("kv_cache") if isinstance(prof.get("kv_cache"), dict) else None
    hc = prof.get("host_cache") if isinstance(prof.get("host_cache"), dict) else None
    if kv or hc:
        lines.append("")
        lines.append("#### KV Pool, Checkpoints & Selene Host Cache")
        if kv:
            lines.append(
                f"- **KV / Preemptions:** preemptions `{kv.get('preemptions', 0)}` · "
                f"GPU prefix hits `{kv.get('cache_hits', 0):,}/{kv.get('cache_lookups', 0):,}` "
                f"(`{_fmt_num_md(kv.get('gpu_hit_rate_pct'), 1, '%')}`) · "
                f"snapshot backing `{_fmt_num_md(kv.get('snapshot_backing_pct'), 1, '%')}` · "
                f"evictions/pubs `{kv.get('snapshot_evictions', 0):,}/{kv.get('snapshot_publications', 0):,}`"
            )
            if kv.get("checkpoint_skips"):
                sk_s = ", ".join(f"{k}={v}" for k, v in sorted(kv["checkpoint_skips"].items()))
                lines.append(f"- **Checkpoint Skips:** `{sk_s}`")
        if hc:
            tiers = ", ".join(f"{k}={v}" for k, v in sorted((hc.get("restores_by_tier") or {}).items())) or "-"
            outs = ", ".join(f"{k}={v}" for k, v in sorted((hc.get("lookup_outcomes") or {}).items())) or "-"
            bw_bits = []
            if hc.get("outbound_gbs") is not None:
                bw_bits.append(f"out {hc['outbound_gbs']:.2f} GB/s")
            if hc.get("inbound_gbs") is not None:
                bw_bits.append(f"in {hc['inbound_gbs']:.2f} GB/s")
            bw_s = f" · DMA `{', '.join(bw_bits)}`" if bw_bits else ""
            lines.append(f"- **Selene Host Cache:** restores `{tiers}` · outcomes `{outs}`{bw_s}")
            if isinstance(hc.get("codec"), dict):
                cd = hc["codec"]
                lines.append(
                    f"- **KV Codec (`{_md_esc(cd.get('placement'))}`):** ratio `{_fmt_num_md(cd.get('compression_ratio'), 2, 'x')}` · "
                    f"throughput `{_fmt_num_md(cd.get('throughput_gbs'), 2, ' GB/s')}` · "
                    f"CRC failures `{cd.get('crc_failures', 0)}`"
                )

    sv = artifact.get("stress_verdict") if isinstance(artifact.get("stress_verdict"), dict) else None
    if sv is not None:
        sv_cnt = sv.get("summary_counts") or {}
        sv_lbl = str(sv.get("verdict") or "SURVIVED").replace("_", " ")
        lines.append("")
        lines.append("#### Chaos Stress Survival & Leak Audit")
        lines.append(
            f"- **Verdict:** **`[{sv_lbl}]`** "
            f"({int(sv_cnt.get('passed') or 0)}/{int(sv_cnt.get('total_checks') or 0)} checks · "
            f"{int(sv_cnt.get('total_requests_ok') or 0):,} ok · "
            f"{int(sv_cnt.get('total_client_aborts') or 0):,} aborts · "
            f"{int(sv_cnt.get('total_unexpected_errors') or 0):,} err)"
        )
        if sv.get("profile_summary"):
            lines.append(f"- **Auto-Sized Profile:** `{sv['profile_summary']}`")
        for chk in sv.get("checks") or []:
            if not isinstance(chk, dict):
                continue
            lines.append(f"- **`[{chk.get('status')}]` `{_md_esc(chk.get('name'))}`:** {chk.get('detail')}")

    return "\n".join(lines) + "\n"
