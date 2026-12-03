"""Smart endpoint-adaptive chaos stress planner, legal sampling fuzzer, and survival/leak auditor.

Automatically tailors concurrency waves, KV-thrashing prompt budgets, prefill chunk-boundary
straddling, legal sampling parameter fuzzing (respecting server-advertised `sampling_ranges`,
e.g. Hyperflare's `temperature >= 0.6` floor), and optional vision traffic to the live target
endpoint — then grades survival via pre/post canary, output sanity, and post-drain leak checks.
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

from .corpus import GeneratedRequest


def resolve_sampling_bounds(
    server_caps: dict[str, Any] | None,
    *,
    is_flare: bool = False,
) -> dict[str, Any]:
    """Resolve safe legal sampling bounds from server `/v1/models` capabilities.

    Never picks a temperature below the server's declared minimum (defaulting to
    0.6 on Hyperflare when ranges are not explicitly advertised).
    """
    caps = server_caps if isinstance(server_caps, dict) else {}
    ranges = caps.get("sampling_ranges") if isinstance(caps.get("sampling_ranges"), dict) else {}
    defaults = caps.get("sampling_defaults") if isinstance(caps.get("sampling_defaults"), dict) else {}

    def _range(name: str) -> tuple[float, float] | None:
        r = ranges.get(name)
        if isinstance(r, dict) and r.get("min") is not None and r.get("max") is not None:
            try:
                lo, hi = float(r["min"]), float(r["max"])
                if lo <= hi:
                    return lo, hi
            except (TypeError, ValueError):
                pass
        return None

    temp_r = _range("temperature")
    def_temp = defaults.get("temperature")
    if temp_r is not None:
        t_min, t_max = temp_r
    elif is_flare:
        t_def = float(def_temp) if isinstance(def_temp, (int, float)) else 0.6
        t_min = max(0.6, t_def)
        t_max = max(t_min, min(1.2, t_min + 0.5))
    else:
        t_min = 0.6
        t_max = 1.1

    canary_min_temp = temp_r[0] if temp_r is not None else (max(0.6, float(def_temp)) if (is_flare and isinstance(def_temp, (int, float))) else (0.6 if is_flare else 0.0))

    if t_max - t_min < 0.05:
        fuzz_temps = [round(t_min, 2)]
    else:
        t_hi = min(t_max, max(t_min + 0.2, min(1.2, t_max)))
        t_mid = (t_min + t_hi) * 0.5
        fuzz_temps = sorted({round(t_min, 2), round(t_mid, 2), round(t_hi, 2)})

    top_p_r = _range("top_p")
    if top_p_r is not None:
        tp_lo, tp_hi = top_p_r
        if tp_hi - tp_lo < 0.02:
            fuzz_top_p = [round(tp_hi, 2)]
        else:
            cand_tp = [max(tp_lo, min(tp_hi, v)) for v in (0.85, 0.95, 1.0)]
            fuzz_top_p = sorted({round(v, 2) for v in cand_tp})
    elif not ranges:
        fuzz_top_p = [0.85, 0.95, 1.0]
    else:
        fuzz_top_p = []

    optional_ranges: dict[str, tuple[float, float]] = {}
    for pname in ("min_p", "presence_penalty", "repetition_penalty"):
        pr = _range(pname)
        if pr is not None and (pr[1] - pr[0]) >= 0.02:
            optional_ranges[pname] = pr

    return {
        "temp_min": round(t_min, 3),
        "temp_max": round(t_max, 3),
        "canary_min_temp": round(max(0.0, canary_min_temp), 3),
        "fuzz_temps": fuzz_temps,
        "fuzz_top_p": fuzz_top_p,
        "optional_ranges": optional_ranges,
    }


class ChaosSamplingFuzzer:
    """Deterministic per-request fuzzer mixing legal sampling params, stop sequences, max_tokens=1, and stream=False."""

    def __init__(
        self,
        bounds: dict[str, Any],
        *,
        seed: int = 42,
        allow_non_stream: bool = True,
        allow_max_tokens_one: bool = True,
    ) -> None:
        self.bounds = bounds
        self.seed = int(seed)
        self.allow_non_stream = bool(allow_non_stream)
        self.allow_max_tokens_one = bool(allow_max_tokens_one)
        self._fuzz_temps: list[float] = list(bounds.get("fuzz_temps") or [0.6, 0.85, 1.1])
        self._fuzz_top_p: list[float] = list(bounds.get("fuzz_top_p") or [])
        self._opt_ranges: dict[str, tuple[float, float]] = dict(bounds.get("optional_ranges") or {})

    def mutate_request(
        self,
        req: GeneratedRequest,
        *,
        seq_index: int,
        will_abort: bool = False,
    ) -> GeneratedRequest:
        """Apply legal, deterministic chaos overrides in place and return req."""
        digest = hashlib.blake2b(
            f"chaos:{self.seed}:{req.lane_id}:{seq_index}:{req.request_id}".encode("utf-8"),
            digest_size=8,
        ).digest()
        rng = random.Random(int.from_bytes(digest, "little"))

        overrides: dict[str, Any] = dict(req.request_overrides or {})
        overrides["temperature"] = rng.choice(self._fuzz_temps)
        if self._fuzz_top_p:
            overrides["top_p"] = rng.choice(self._fuzz_top_p)
        overrides["seed"] = (self.seed + req.lane_id * 131 + seq_index * 17) & 0x7FFFFFFF

        for pname, (lo, hi) in self._opt_ranges.items():
            if rng.random() < 0.35:
                if pname == "min_p":
                    val = max(lo, min(hi, rng.choice([0.0, 0.03, 0.08])))
                elif pname == "repetition_penalty":
                    val = max(lo, min(hi, rng.choice([1.0, 1.05, 1.12])))
                else:
                    val = max(lo, min(hi, rng.choice([0.0, 0.25, 0.6])))
                overrides[pname] = round(val, 3)

        is_constrained = bool(req.response_format or req.tools or req.expected_schema or req.expected_tools)
        if not is_constrained:
            roll = rng.random()
            if self.allow_max_tokens_one and req.traffic_class == "interactive" and not will_abort and roll < 0.12:
                req.max_tokens = 1
            elif roll < 0.25 and req.traffic_class in ("interactive", "long_decode"):
                overrides["stop"] = ["\n\n---", "END_OF_REPORT"]

            if self.allow_non_stream and not will_abort and req.traffic_class in ("interactive", "heavy_prefill"):
                if rng.random() < 0.12:
                    req.stream = False

        req.request_overrides = overrides
        return req


def _fmt_k(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return str(n)


def build_auto_sized_stress_plan(
    *,
    server_caps: dict[str, Any] | None,
    flare_metrics_snap: dict[str, Any] | None,
    cal_tok_s: float | None,
    concurrency_override: int | None,
    duration_override: float | None,
    warmup_override: float | None,
    drain_override: float | None,
    seed: int,
    base_scenario: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a tailored 4-stage `stress-chaos` suite & profile sized to the target endpoint."""
    caps = server_caps if isinstance(server_caps, dict) else {}
    fl_snap = flare_metrics_snap if isinstance(flare_metrics_snap, dict) else {}
    is_flare = bool(fl_snap) or bool(caps.get("max_concurrency_source", "").startswith("flare:"))

    # 1. Detect concurrency budget
    det_max_c = caps.get("max_concurrency")
    det_max_c = int(det_max_c) if isinstance(det_max_c, int) and det_max_c > 0 else None
    if concurrency_override is not None and int(concurrency_override) > 0:
        c_base = max(2, min(128, int(concurrency_override)))
        source = "user_override"
    elif det_max_c is not None:
        c_base = max(2, min(128, det_max_c))
        source = str(caps.get("max_concurrency_source") or "server_caps")
    elif cal_tok_s is not None and cal_tok_s > 0:
        if cal_tok_s >= 60.0:
            c_base = 32
        elif cal_tok_s >= 25.0:
            c_base = 16
        else:
            c_base = 12
        source = "calibration_probe"
    else:
        c_base = max(4, int(base_scenario.get("concurrency", 24)))
        source = "default"

    wave_c = c_base
    wave_min_c = max(1, c_base // 4)
    wave_min_ratio = max(0.25, min(0.75, wave_min_c / max(1, wave_c)))
    thrash_c = min(128, c_base + max(2, c_base // 4))
    grammar_c = max(2, min(64, int(round(c_base * 0.75))))
    recovery_c = max(1, min(4, max(2, c_base // 4)))

    # 2. Detect KV pool & max_model_len & prefill chunk size
    raw_mml = caps.get("max_model_len")
    det_mml = int(raw_mml) if isinstance(raw_mml, int) and raw_mml > 0 else None
    hard_prompt_cap = max(1024, min(65536, (det_mml - 1024) if det_mml else 48000))

    total_pages = int(fl_snap.get("total_pages") or 0)
    page_tokens = int(fl_snap.get("page_tokens") or 0)
    det_kv_tokens = (total_pages * page_tokens) if (total_pages > 0 and page_tokens > 0) else None

    raw_chunk = caps.get("prefill_chunk_size")
    det_chunk = int(raw_chunk) if isinstance(raw_chunk, int) and raw_chunk >= 512 else None

    if det_kv_tokens is not None:
        # Target ~115% KV allocation at thrash_c so real evictions/preemptions trigger cleanly
        target_avg = int((det_kv_tokens * 1.15) / max(1, thrash_c))
        thrash_lo = max(1536, min(hard_prompt_cap // 2, int(target_avg * 0.65)))
        thrash_hi = max(thrash_lo + 512, min(hard_prompt_cap, int(target_avg * 1.35)))
    else:
        thrash_lo = max(1536, min(4096, hard_prompt_cap // 3))
        thrash_hi = max(thrash_lo + 512, min(20480, hard_prompt_cap))

    chunk_edges: list[int] = []
    if det_chunk is not None:
        for cand in (det_chunk - 7, det_chunk + 37, 2 * det_chunk + 113):
            if 512 <= cand <= hard_prompt_cap:
                chunk_edges.append(cand)
        heavy_lo = max(1024, min(hard_prompt_cap - 256, chunk_edges[0] if chunk_edges else thrash_lo))
        heavy_hi = max(heavy_lo + 256, min(hard_prompt_cap, chunk_edges[-1] if chunk_edges else thrash_hi))
    else:
        heavy_lo = max(2048, min(hard_prompt_cap // 3, 6144))
        heavy_hi = max(heavy_lo + 512, min(hard_prompt_cap, 24576))

    # 3. Sampling bounds (never below advertised min, >=0.6 on Flare) & vision modality check
    bounds = resolve_sampling_bounds(caps, is_flare=is_flare)
    modalities = [str(m).lower() for m in (caps.get("input_modalities") or [])]
    max_imgs = caps.get("max_images_per_prompt")
    vision_enabled = ("image" in modalities) and (max_imgs is None or int(max_imgs) > 0)

    # 4. Stage timing
    stage_dur = float(duration_override if duration_override is not None else base_scenario.get("duration_seconds", 40.0))
    stage_warm = float(warmup_override if warmup_override is not None else base_scenario.get("warmup_seconds", 8.0))
    stage_drain = float(drain_override if drain_override is not None else base_scenario.get("drain_seconds", 12.0))
    recov_dur = max(0.3, min(20.0, stage_dur * 0.45))
    recov_warm = max(0.05, min(5.0, stage_warm * 0.5))

    # Build shared class building blocks clamped safely to hard_prompt_cap
    shared_prefix_tok = min(2048, max(512, hard_prompt_cap // 8))
    agent_base_lo = min(2048, max(512, thrash_lo // 2))
    agent_base_hi = min(hard_prompt_cap // 2, max(agent_base_lo + 512, min(8192, thrash_lo)))

    wave_classes: list[dict[str, Any]] = [
        {
            "name": "interactive",
            "weight": 2,
            "kind": "cold",
            "prompt_tokens": [64, min(1536, hard_prompt_cap)],
            "length_skew": "log",
            "output_tokens": [32, 220],
            "think_time_ms": [0, 80],
            "slo_ttft_ms": 2500.0,
        },
        {
            "name": "agentic_multiturn",
            "weight": 2,
            "kind": "agentic_multiturn",
            "turns_per_session": [3, 5],
            "shared_prefix_tokens": shared_prefix_tok,
            "shared_prefix_pool": "chaos_wave_agent",
            "shared_prefix_slots": 2,
            "prompt_tokens": [agent_base_lo, agent_base_hi],
            "turn_delta_tokens": [128, 640],
            "output_tokens": [128, 384],
            "think_time_ms": [50, 250],
            "echo_assistant": True,
            "use_tools": True,
            "slo_ttft_ms": 3500.0,
        },
        {
            "name": "heavy_prefill",
            "weight": 2,
            "kind": "cold",
            "prompt_tokens": [heavy_lo, heavy_hi],
            "length_skew": "log",
            "output_tokens": [48, 160],
            "think_time_ms": [0, 150],
            "slo_ttft_ms": 12000.0,
        },
        {
            "name": "long_decode",
            "weight": 1,
            "kind": "cold",
            "prompt_tokens": [512, min(3072, hard_prompt_cap)],
            "output_tokens": [384, 960],
            "think_time_ms": [0, 80],
            "slo_ttft_ms": 3500.0,
        },
        {
            "name": "structured_json",
            "weight": 2,
            "kind": "structured_json",
            "prompt_tokens": [256, min(1536, hard_prompt_cap)],
            "output_tokens": [128, 320],
            "think_time_ms": [0, 80],
            "slo_ttft_ms": 3500.0,
        },
        {
            "name": "tool_calling",
            "weight": 2,
            "kind": "tool_calling",
            "tool_choice": "required",
            "prompt_tokens": [320, min(1536, hard_prompt_cap)],
            "output_tokens": [128, 320],
            "think_time_ms": [0, 80],
            "slo_ttft_ms": 3500.0,
        },
    ]
    if vision_enabled:
        wave_classes.append({
            "name": "vision",
            "weight": 1,
            "kind": "vision",
            "image_size": [384, 384],
            "image_count": 1,
            "prompt_tokens": [128, 512],
            "output_tokens": [96, 224],
            "think_time_ms": [0, 100],
            "slo_ttft_ms": 8000.0,
        })

    thrash_classes: list[dict[str, Any]] = [
        {
            "name": "heavy_prefill",
            "weight": 3,
            "kind": "cold",
            "prompt_tokens": [thrash_lo, thrash_hi],
            "length_skew": "log",
            "output_tokens": [64, 192],
            "think_time_ms": [0, 60],
            "slo_ttft_ms": 15000.0,
        },
        {
            "name": "agentic_multiturn",
            "weight": 3,
            "kind": "agentic_multiturn",
            "turns_per_session": [4, 6],
            "shared_prefix_tokens": shared_prefix_tok,
            "shared_prefix_pool": "chaos_thrash_agent",
            "shared_prefix_slots": 3,
            "prompt_tokens": [max(1024, thrash_lo // 2), max(1536, thrash_lo)],
            "turn_delta_tokens": [256, 1024],
            "output_tokens": [128, 320],
            "think_time_ms": [20, 120],
            "echo_assistant": True,
            "use_tools": True,
            "slo_ttft_ms": 5000.0,
        },
        {
            "name": "interactive",
            "weight": 1,
            "kind": "cold",
            "prompt_tokens": [128, 768],
            "output_tokens": [64, 192],
            "think_time_ms": [0, 40],
            "slo_ttft_ms": 3000.0,
        },
    ]

    grammar_classes: list[dict[str, Any]] = [
        {
            "name": "structured_json",
            "weight": 3,
            "kind": "structured_json",
            "prompt_tokens": [256, min(2048, hard_prompt_cap)],
            "output_tokens": [128, 320],
            "think_time_ms": [0, 60],
            "slo_ttft_ms": 3500.0,
        },
        {
            "name": "tool_calling",
            "weight": 3,
            "kind": "tool_calling",
            "tool_choice": "required",
            "prompt_tokens": [320, min(2048, hard_prompt_cap)],
            "output_tokens": [128, 320],
            "think_time_ms": [0, 60],
            "slo_ttft_ms": 3500.0,
        },
        {
            "name": "interactive",
            "weight": 2,
            "kind": "cold",
            "prompt_tokens": [128, 1024],
            "output_tokens": [64, 224],
            "think_time_ms": [0, 60],
            "slo_ttft_ms": 2500.0,
        },
        {
            "name": "heavy_prefill",
            "weight": 2,
            "kind": "cold",
            "prompt_tokens": [heavy_lo, heavy_hi],
            "length_skew": "log",
            "output_tokens": [48, 144],
            "think_time_ms": [0, 100],
            "slo_ttft_ms": 12000.0,
        },
    ]

    recovery_classes: list[dict[str, Any]] = [
        {
            "name": "interactive",
            "weight": 1,
            "kind": "cold",
            "prompt_tokens": [128, 512],
            "output_tokens": [96, 224],
            "think_time_ms": [0, 50],
            "slo_ttft_ms": 2000.0,
        },
    ]

    resolved_scenario = dict(base_scenario)
    resolved_scenario["mode"] = "suite"
    resolved_scenario["concurrency"] = thrash_c
    resolved_scenario["temperature"] = bounds["temp_min"]
    resolved_scenario["suite_stages"] = [
        {
            "name": "wave-fuzz",
            "axis": f"Chaos Wave + Sampling Fuzz (C={wave_min_c}-{wave_c}, 15% abort)",
            "concurrency": wave_c,
            "min_concurrency_ratio": round(wave_min_ratio, 4),
            "fluctuate_dwell_seconds": [3.0, 6.0],
            "random_class_per_request": True,
            "cancel_rate": 0.15,
            "fuzz_sampling": True,
            "echo_assistant": True,
            "warmup_seconds": stage_warm,
            "duration_seconds": stage_dur,
            "drain_seconds": stage_drain,
            "classes": wave_classes,
        },
        {
            "name": "kv-thrash",
            "axis": f"KV Saturation + Mid-Prefill Aborts (C={thrash_c}, 25% abort)",
            "concurrency": thrash_c,
            "cancel_rate": 0.25,
            "fuzz_sampling": False,
            "echo_assistant": True,
            "warmup_seconds": stage_warm,
            "duration_seconds": stage_dur,
            "drain_seconds": stage_drain,
            "classes": thrash_classes,
        },
        {
            "name": "grammar-storm",
            "axis": f"Mixed Grammar + Tool + Heavy Prefill (C={grammar_c}, 15% abort)",
            "concurrency": grammar_c,
            "cancel_rate": 0.15,
            "fuzz_sampling": True,
            "echo_assistant": False,
            "warmup_seconds": stage_warm,
            "duration_seconds": stage_dur,
            "drain_seconds": stage_drain,
            "classes": grammar_classes,
        },
        {
            "name": "recovery-check",
            "axis": f"Post-Storm Quiet Recovery (C={recovery_c}, 0% abort)",
            "concurrency": recovery_c,
            "cancel_rate": 0.0,
            "fuzz_sampling": False,
            "echo_assistant": False,
            "warmup_seconds": recov_warm,
            "duration_seconds": recov_dur,
            "drain_seconds": stage_drain,
            "classes": recovery_classes,
        },
    ]

    summary_bits: list[str] = [f"C={wave_min_c}-{wave_c} (thrash {thrash_c})"]
    if det_kv_tokens is not None:
        summary_bits.append(f"KV={_fmt_k(det_kv_tokens)}")
    if det_mml is not None:
        summary_bits.append(f"ctx={_fmt_k(det_mml)}")
    if det_chunk is not None:
        summary_bits.append(f"chunk={det_chunk}")
    summary_bits.append(f"thrash={_fmt_k(thrash_lo)}-{_fmt_k(thrash_hi)}")
    t_lo, t_hi = bounds["temp_min"], bounds["temp_max"]
    summary_bits.append(f"temp=[{t_lo:g},{t_hi:g}]")
    summary_bits.append(f"vision={'on' if vision_enabled else 'off'}")

    profile: dict[str, Any] = {
        "source": source,
        "detected_max_concurrency": det_max_c,
        "detected_kv_tokens": det_kv_tokens,
        "detected_max_model_len": det_mml,
        "detected_prefill_chunk_size": det_chunk,
        "detected_vision_enabled": vision_enabled,
        "min_temperature": bounds["canary_min_temp"],
        "sampling_bounds": bounds,
        "chosen": {
            "wave_min_c": wave_min_c,
            "wave_c": wave_c,
            "thrash_c": thrash_c,
            "grammar_c": grammar_c,
            "recovery_c": recovery_c,
            "thrash_prompt_range": [thrash_lo, thrash_hi],
            "heavy_prompt_range": [heavy_lo, heavy_hi],
            "chunk_edge_targets": chunk_edges,
            "vision_included": vision_enabled,
            "stage_duration_s": stage_dur,
        },
        "summary_line": " · ".join(summary_bits),
    }
    return resolved_scenario, profile


def evaluate_stress_survival(
    artifact: dict[str, Any],
    *,
    post_drain_health: dict[str, Any] | None = None,
    stress_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute hard PASS / WARN / FAIL Survival & Leak Verdict across all chaos stages."""
    stages = [s for s in (artifact.get("stages") or []) if isinstance(s, dict)]
    checks: list[dict[str, str]] = []

    tot_ok = 0
    tot_err = 0
    tot_aborts = 0
    tot_loops = 0
    tot_garbled = 0
    tot_empty = 0
    tot_json_chk = 0
    tot_json_ok = 0
    tot_tool_chk = 0
    tot_tool_ok = 0
    tot_tool_leaks = 0
    peak_kv_alloc: float | None = None
    tot_preemptions = 0

    for st in stages:
        cmp_d = st.get("comparability") or {}
        tot_ok += int(cmp_d.get("completed_ok") or 0)
        tot_err += int(cmp_d.get("errors") or 0)
        ar = st.get("abort_resilience") if isinstance(st.get("abort_resilience"), dict) else {}
        tot_aborts += int(ar.get("aborted_count") or 0)
        san = st.get("sanity") if isinstance(st.get("sanity"), dict) else {}
        tot_loops += int(san.get("loop_count") or 0)
        tot_garbled += int(san.get("garbled_count") or 0)
        tot_empty += int(san.get("empty_count") or 0)
        tot_json_chk += int(san.get("json_checked") or 0)
        tot_json_ok += int(san.get("json_valid_count") or 0)
        tot_tool_chk += int(san.get("tool_checked") or 0)
        tot_tool_ok += int(san.get("tool_valid_count") or 0)
        tot_tool_leaks += int(san.get("tool_leak_count") or 0)

        tel = st.get("telemetry") if isinstance(st.get("telemetry"), dict) else {}
        tsum = tel.get("summary") if isinstance(tel.get("summary"), dict) else {}
        pk = tsum.get("peak_kv_allocated_pct") if tsum.get("peak_kv_allocated_pct") is not None else tsum.get("peak_kv_usage_pct")
        if pk is not None:
            peak_kv_alloc = max(peak_kv_alloc or 0.0, float(pk))
        pp = tel.get("prom_profile") if isinstance(tel.get("prom_profile"), dict) else {}
        kvp = pp.get("kv_cache") if isinstance(pp.get("kv_cache"), dict) else {}
        tot_preemptions += int(kvp.get("preemptions") or 0)

    # 1. Server HTTP / Crash Reliability (excluding intentional client aborts)
    if tot_err == 0 and tot_ok > 0:
        checks.append({
            "name": "server_reliability",
            "status": "PASS",
            "detail": f"0 unexpected server errors across {tot_ok:,} ok requests ({tot_aborts:,} intentional aborts handled cleanly).",
        })
    elif tot_ok == 0:
        checks.append({
            "name": "server_reliability",
            "status": "FAIL",
            "detail": f"0 requests completed successfully ({tot_err:,} errors).",
        })
    else:
        err_rate = tot_err / max(1, tot_ok + tot_err) * 100.0
        checks.append({
            "name": "server_reliability",
            "status": "FAIL",
            "detail": f"{tot_err:,} unexpected server/HTTP errors ({err_rate:.1f}% error rate across {tot_ok:,} ok + {tot_aborts:,} aborts).",
        })

    # 2. Output Sanity (loops, garbled UTF-8, empty responses)
    bad_san = tot_loops + tot_garbled + tot_empty
    if bad_san == 0:
        checks.append({
            "name": "output_sanity",
            "status": "PASS",
            "detail": "0 repetition loops, 0 garbled UTF-8 outputs, 0 empty replies under chaos load.",
        })
    else:
        checks.append({
            "name": "output_sanity",
            "status": "FAIL",
            "detail": f"Corrupted outputs detected: loops={tot_loops}, garbled={tot_garbled}, empty={tot_empty}.",
        })

    # 3. Grammar & Tool-Call Integrity Under Fire
    if tot_json_chk > 0 or tot_tool_chk > 0 or tot_tool_leaks > 0:
        j_pct = (tot_json_ok / tot_json_chk * 100.0) if tot_json_chk > 0 else None
        t_pct = (tot_tool_ok / tot_tool_chk * 100.0) if tot_tool_chk > 0 else None
        g_parts: list[str] = []
        if j_pct is not None:
            g_parts.append(f"JSON {j_pct:.1f}% ({tot_json_ok}/{tot_json_chk})")
        if t_pct is not None:
            g_parts.append(f"Tools {t_pct:.1f}% ({tot_tool_ok}/{tot_tool_chk})")
        g_parts.append(f"{tot_tool_leaks} tag leaks")
        if tot_tool_leaks > 0 or (j_pct is not None and j_pct < 85.0) or (t_pct is not None and t_pct < 85.0):
            g_stat = "FAIL"
        elif (j_pct is not None and j_pct < 98.0) or (t_pct is not None and t_pct < 98.0):
            g_stat = "WARN"
        else:
            g_stat = "PASS"
        checks.append({
            "name": "grammar_tool_integrity",
            "status": g_stat,
            "detail": " · ".join(g_parts) + ".",
        })

    # 4. Pre- vs. Post-Canary Determinism
    canary = artifact.get("canary") if isinstance(artifact.get("canary"), dict) else None
    if canary:
        c_ok = bool(canary.get("passed"))
        c_post = int(canary.get("post_passed") or 0)
        c_tot = int(canary.get("total_probes") or 0)
        checks.append({
            "name": "canary_integrity",
            "status": "PASS" if c_ok else "FAIL",
            "detail": (
                f"All {c_post}/{c_tot} pre/post canary probes passed after torture."
                if c_ok
                else f"Canary integrity FAILED ({c_post}/{c_tot} post probes passed) — inspect server KV/state."
            ),
        })

    # 5. Post-Drain Helios Resource & Leak Audit
    pdh = post_drain_health if isinstance(post_drain_health, dict) else {}
    if pdh.get("engine_detected") == "flare":
        leaks: list[str] = []
        if int(pdh.get("active") or 0) > 0:
            leaks.append(f"active_slots={pdh['active']}")
        if int(pdh.get("pending") or 0) > 0:
            leaks.append(f"pending={pdh['pending']}")
        if pdh.get("retiring_request_slots") is not None and int(pdh["retiring_request_slots"]) > 0:
            leaks.append(f"retiring_slots={pdh['retiring_request_slots']}")
        if pdh.get("host_inbound_waiting") is not None and int(pdh["host_inbound_waiting"]) > 0:
            leaks.append(f"host_inbound_waiting={pdh['host_inbound_waiting']}")
        if int(pdh.get("host_fetch_failed_delta") or 0) > 0:
            leaks.append(f"host_fetch_failed=+{pdh['host_fetch_failed_delta']}")
        if int(pdh.get("host_store_failed_delta") or 0) > 0:
            leaks.append(f"host_store_failed=+{pdh['host_store_failed_delta']}")
        if int(pdh.get("host_abandoned_stores_delta") or 0) > 0:
            leaks.append(f"abandoned_stores=+{pdh['host_abandoned_stores_delta']}")
        if int(pdh.get("kv_codec_crc_failures_delta") or 0) > 0:
            leaks.append(f"kv_codec_crc_err=+{pdh['kv_codec_crc_failures_delta']}")
        if int(pdh.get("kv_codec_failed_windows_delta") or 0) > 0:
            leaks.append(f"kv_codec_fail_win=+{pdh['kv_codec_failed_windows_delta']}")

        if leaks:
            checks.append({
                "name": "post_drain_leak_audit",
                "status": "FAIL",
                "detail": "Post-drain Helios leaks/faults: " + ", ".join(leaks) + ".",
            })
        else:
            free_p = pdh.get("free_pages", 0)
            tot_p = pdh.get("total_pages", 0)
            checks.append({
                "name": "post_drain_leak_audit",
                "status": "PASS",
                "detail": (
                    f"Clean drain: 0 active/retiring/pending slots, 0 Selene/CRC errors "
                    f"(free KV pages {free_p:,}/{tot_p:,})."
                ),
            })

    # 6. Post-Storm Quiet Recovery Check
    recov = next((s for s in stages if s.get("stage_name") == "recovery-check"), None)
    if recov is not None:
        r_err = int((recov.get("comparability") or {}).get("errors") or 0)
        r_st = float(((recov.get("latency") or {}).get("stalls") or {}).get("pct_decode_time_stalled_gt_250ms") or 0.0)
        r_t50 = ((recov.get("latency") or {}).get("ttft_ms") or {}).get("p50")
        r_t50_s = f"{float(r_t50):.0f}ms" if r_t50 is not None else "-"
        if r_err > 0:
            r_stat = "FAIL"
            r_det = f"Recovery stage still hit {r_err} errors (TTFT p50 {r_t50_s}, stalled {r_st:.1f}%)."
        elif r_st >= 12.0:
            r_stat = "WARN"
            r_det = f"Recovery stage stayed jittery after storm (stalled {r_st:.1f}%, TTFT p50 {r_t50_s})."
        else:
            r_stat = "PASS"
            r_det = f"Clean recovery after storm (0 errors, TTFT p50 {r_t50_s}, stalled {r_st:.1f}%)."
        checks.append({"name": "post_storm_recovery", "status": r_stat, "detail": r_det})

    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    n_warn = sum(1 for c in checks if c["status"] == "WARN")
    n_pass = sum(1 for c in checks if c["status"] == "PASS")
    verdict = "BUGS_DETECTED" if n_fail > 0 else ("WARN" if n_warn > 0 else "SURVIVED")

    return {
        "verdict": verdict,
        "checks": checks,
        "summary_counts": {
            "passed": n_pass,
            "warned": n_warn,
            "failed": n_fail,
            "total_checks": len(checks),
            "total_requests_ok": tot_ok,
            "total_client_aborts": tot_aborts,
            "total_unexpected_errors": tot_err,
            "peak_kv_alloc_pct": round(peak_kv_alloc, 1) if peak_kv_alloc is not None else None,
            "total_preemptions": tot_preemptions,
        },
        "post_drain_health": pdh if pdh else None,
        "profile_summary": (stress_profile or {}).get("summary_line"),
    }
