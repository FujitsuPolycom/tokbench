"""Deterministic procedural technical corpus generator for realistic LLM workloads.

Avoids trivially repetitive filler (which inflates speculative/MTP acceptance
rates and distorts prefix compression) while requiring zero external datasets
or dependencies. Given the same seed and scenario parameters, produces byte-
identical prompts across systems so Flare, KK, vLLM, SGLang, and llama.cpp
process the exact same token streams.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import threading
from dataclasses import dataclass, field
from typing import Any

from .media import generate_synthetic_png_data_uri

# Calibrated ~3.05 chars/token for dense Rust/telemetry technical blocks on
# DeepSeek/Qwen/Llama BPE tokenizers (prevents +25-40% prompt overshoot).
CHARS_PER_TOKEN = 3.05
_MIN_CHARS_PER_TOKEN = 1.8
_MAX_CHARS_PER_TOKEN = 7.5
_MAX_TOOLS_JSON_CHARS = 65536


def _clamp_chars_per_token(val: float) -> float:
    return max(_MIN_CHARS_PER_TOKEN, min(_MAX_CHARS_PER_TOKEN, float(val)))

# Deterministic minimal coding-agent tool schema so DeepSeek-V4.1 / Qwen
# multi-turn agentic workloads preserve thinking/prefix continuity cleanly.
AGENTIC_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line range from a repository source file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Execute a targeted unit or integration test suite.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string"},
                    "filter": {"type": "string"},
                },
                "required": ["target"],
            },
        },
    },
]

# Deterministic OpenAI function-calling toolsets for `tool_calling` workloads.
# Each toolset models a realistic operations domain with strict parameter types
# so streaming `delta.tool_calls` assembly, argument JSON validity, and raw
# tool-tag leak detection can be verified deterministically.
TOOL_CALLING_TOOLSETS: list[dict[str, Any]] = [
    {
        "name": "observability_triage",
        "domain": "Observability / Metrics Triage",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "query_prometheus_metric",
                    "description": "Query a Prometheus metric time series for a service over a recent lookback window.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "metric_name": {
                                "type": "string",
                                "description": "Exact Prometheus metric name to query.",
                            },
                            "service": {
                                "type": "string",
                                "description": "Target service identifier.",
                            },
                            "window_minutes": {
                                "type": "integer",
                                "minimum": 1,
                                "description": "Lookback window in minutes.",
                            },
                        },
                        "required": ["metric_name", "service", "window_minutes"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "fetch_recent_errors",
                    "description": "Fetch recent error log entries for a target service.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "service": {
                                "type": "string",
                                "description": "Target service identifier.",
                            },
                            "limit": {
                                "type": "integer",
                                "minimum": 1,
                                "description": "Maximum number of error records to return.",
                            },
                        },
                        "required": ["service", "limit"],
                        "additionalProperties": False,
                    },
                },
            },
        ],
    },
    {
        "name": "security_incident_response",
        "domain": "Security / Incident Response",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup_ioc_reputation",
                    "description": "Look up threat intelligence reputation for an indicator of compromise.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "indicator": {
                                "type": "string",
                                "description": "Observed indicator value (IP, domain, or file hash).",
                            },
                            "indicator_type": {
                                "type": "string",
                                "description": "Indicator classification such as ipv4, domain, or sha256.",
                            },
                        },
                        "required": ["indicator", "indicator_type"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "isolate_host_endpoint",
                    "description": "Place a compromised or suspicious host into network containment.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "hostname": {
                                "type": "string",
                                "description": "Target endpoint hostname to isolate.",
                            },
                            "reason": {
                                "type": "string",
                                "description": "Short incident justification code or summary.",
                            },
                            "dry_run": {
                                "type": "boolean",
                                "description": "If true, validate containment policy without applying network isolation.",
                            },
                        },
                        "required": ["hostname", "reason", "dry_run"],
                        "additionalProperties": False,
                    },
                },
            },
        ],
    },
    {
        "name": "cluster_inference_ops",
        "domain": "Cluster / Inference Ops",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "inspect_gpu_node",
                    "description": "Inspect GPU health, scheduler slots, and optional KV cache statistics on an inference node.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "node_id": {
                                "type": "string",
                                "description": "Cluster GPU node identifier.",
                            },
                            "include_kv_stats": {
                                "type": "boolean",
                                "description": "Whether to include detailed KV page occupancy statistics.",
                            },
                        },
                        "required": ["node_id", "include_kv_stats"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "drain_worker_pool",
                    "description": "Gracefully drain active requests from an inference worker pool before maintenance.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pool_name": {
                                "type": "string",
                                "description": "Inference worker pool name.",
                            },
                            "max_wait_seconds": {
                                "type": "integer",
                                "minimum": 1,
                                "description": "Maximum seconds to wait for in-flight requests to finish draining.",
                            },
                        },
                        "required": ["pool_name", "max_wait_seconds"],
                        "additionalProperties": False,
                    },
                },
            },
        ],
    },
]

# Deterministic nested strict JSON Schemas for `structured_json` workloads.
# Every object level declares `required` + `additionalProperties: False` so
# strict constrained-decoding backends (xgrammar, llguidance, outlines, OpenAI)
# compile and enforce the grammar cleanly.
STRUCTURED_SCHEMAS: dict[str, dict[str, Any]] = {
    "incident_triage": {
        "type": "object",
        "properties": {
            "incident_id": {"type": "string"},
            "severity": {"type": "string", "enum": ["sev1", "sev2", "sev3", "sev4"]},
            "primary_subsystem": {"type": "string"},
            "root_cause": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["scheduling", "kv_memory", "transport", "kernel_stall", "config"],
                    },
                    "summary": {"type": "string"},
                    "confidence_pct": {"type": "integer", "minimum": 0, "maximum": 100},
                },
                "required": ["category", "summary", "confidence_pct"],
                "additionalProperties": False,
            },
            "metrics_snapshot": {
                "type": "object",
                "properties": {
                    "ttft_p99_ms": {"type": "number"},
                    "itl_p99_ms": {"type": "number"},
                    "gpu_busy_pct": {"type": "number"},
                },
                "required": ["ttft_p99_ms", "itl_p99_ms", "gpu_busy_pct"],
                "additionalProperties": False,
            },
            "remediation_steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "step": {"type": "string"},
                        "owner_subsystem": {"type": "string"},
                        "estimated_risk": {"type": "string", "enum": ["low", "medium", "high"]},
                    },
                    "required": ["step", "owner_subsystem", "estimated_risk"],
                    "additionalProperties": False,
                },
            },
            "requires_rollback": {"type": "boolean"},
        },
        "required": [
            "incident_id",
            "severity",
            "primary_subsystem",
            "root_cause",
            "metrics_snapshot",
            "remediation_steps",
            "requires_rollback",
        ],
        "additionalProperties": False,
    },
    "service_config_audit": {
        "type": "object",
        "properties": {
            "audit_id": {"type": "string"},
            "compliant": {"type": "boolean"},
            "risk_score": {"type": "integer", "minimum": 0, "maximum": 100},
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "module_id": {"type": "string"},
                        "severity": {"type": "string", "enum": ["info", "warn", "critical"]},
                        "parameter": {"type": "string"},
                        "recommendation": {"type": "string"},
                    },
                    "required": ["module_id", "severity", "parameter", "recommendation"],
                    "additionalProperties": False,
                },
            },
            "resource_budget": {
                "type": "object",
                "properties": {
                    "max_concurrency": {"type": "integer", "minimum": 1},
                    "kv_headroom_pct": {"type": "number"},
                    "chunk_tokens": {"type": "integer", "minimum": 64},
                },
                "required": ["max_concurrency", "kv_headroom_pct", "chunk_tokens"],
                "additionalProperties": False,
            },
            "next_review_hours": {"type": "integer", "minimum": 1},
        },
        "required": [
            "audit_id",
            "compliant",
            "risk_score",
            "findings",
            "resource_budget",
            "next_review_hours",
        ],
        "additionalProperties": False,
    },
    "perf_patch_plan": {
        "type": "object",
        "properties": {
            "plan_id": {"type": "string"},
            "target_operation": {"type": "string"},
            "expected_impact": {
                "type": "object",
                "properties": {
                    "ttft_reduction_pct": {"type": "number"},
                    "throughput_gain_pct": {"type": "number"},
                    "memory_delta_mb": {"type": "number"},
                },
                "required": ["ttft_reduction_pct", "throughput_gain_pct", "memory_delta_mb"],
                "additionalProperties": False,
            },
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "module": {"type": "string"},
                        "change_type": {
                            "type": "string",
                            "enum": ["lock_removal", "batching", "caching", "memory_layout", "admission"],
                        },
                        "description": {"type": "string"},
                    },
                    "required": ["module", "change_type", "description"],
                    "additionalProperties": False,
                },
            },
            "verification_tests": {
                "type": "array",
                "items": {"type": "string"},
            },
            "safe_for_canary": {"type": "boolean"},
        },
        "required": [
            "plan_id",
            "target_operation",
            "expected_impact",
            "edits",
            "verification_tests",
            "safe_for_canary",
        ],
        "additionalProperties": False,
    },
}

_STRUCTURED_SCHEMA_NAMES: tuple[str, ...] = tuple(STRUCTURED_SCHEMAS.keys())

_SUBSYSTEMS = (
    "scheduler", "kv-allocator", "ring-transport", "prefix-index", "page-reclaimer",
    "token-router", "batch-packer", "graph-executor", "ingress-proxy", "cache-tier",
    "raft-ledger", "metrics-sink", "chunk-planner", "stream-mux", "quota-enforcer",
    "health-probe", "checkpoint-loader", "numa-binder", "rdma-channel", "slot-table",
    "spec-verifier", "draft-sampler", "eviction-daemon", "audit-pipeline", "tensor-shard",
)

_OPERATIONS = (
    "admit_batch", "evict_lru_pages", "rebalance_lanes", "commit_prefix_node",
    "flush_completion_ring", "acquire_scratch_slice", "validate_graph_shape",
    "drain_inflight_stream", "dispatch_prefill_chunk", "rollback_rejected_drafts",
    "migrate_host_record", "compact_free_bitmap", "negotiate_rank_barrier",
    "throttle_ingress_queue", "snapshot_kv_handle", "reclaim_orphaned_slots",
    "schedule_decode_wave", "publish_latency_histogram", "resolve_shard_mapping",
    "verify_checksum_frame",
)

_SYMPTOMS = (
    "tail TTFT spikes above 2.4s whenever concurrent cold prefills overlap active decode lanes",
    "effective batch utilization drops below 60% despite 32 queued client connections",
    "inter-token gaps show periodic 350ms-700ms freezes aligned with chunked prefill launches",
    "host-memory prefix restores stall on lock contention while GPU KV pages sit fragmented",
    "speculative acceptance falls sharply above 16 active lanes without reducing draft cost",
    "asynchronous embedding row fetches expose readiness waits on the primary replay stream",
    "eviction thrashing discards hot system prefixes before multi-turn sessions reach turn 3",
    "socket backpressure causes SSE flush coalescing that masks kernel completion timing",
    "NUMA cross-socket transfers halve effective PCIe bandwidth during table lookup bursts",
    "CUDA graph bucket padding wastes compute when ragged decode counts cross bucket edges",
)

_LANGUAGES = ("Rust", "Python", "C++20", "Go", "CUDA C++")

_CONSTRAINTS = (
    "Maintain bounded O(1) memory overhead per active sequence with zero heap allocations on the hot loop.",
    "Preserve strict FIFO fairness for interactive requests while preventing long prefills from starving decode.",
    "Ensure client disconnects release all referenced KV pages only after the in-flight GPU fence completes.",
    "Avoid global mutexes across worker threads; use lock-free ring indices or sharded state tables.",
    "Keep telemetry overhead under 1% wall time while exposing p50/p99 latency and queue depth gauges.",
    "Guarantee deterministic behavior under identical seeds so A/B comparisons remain statistically reproducible.",
    "Support graceful backpressure via HTTP 429 before allocator fragmentation forces request aborts.",
    "Separate host scheduling latency from GPU execution intervals in every emitted diagnostic record.",
)

_INTERACTIVE_TASKS = (
    "Diagnose the root cause of the latency regression in the trace below, propose a concrete fix with code, and list three verification tests.",
    "Review the service module and telemetry snapshot below. Identify concurrency hazards, memory lifetime bugs, and scheduling bottlenecks, then write a corrected design.",
    "Compare two candidate scheduling policies for the mixed workload described below. Quantify TTFT vs decode throughput trade-offs and write a clear implementation plan.",
    "Explain why the observed throughput plateaus below hardware bandwidth in the excerpt below, and outline a step-by-step profiling protocol to isolate host vs GPU time.",
)

_LONG_DECODE_TASKS = (
    "Produce a comprehensive, deeply detailed technical design document and complete reference implementation for the subsystem described below. Include: (1) formal invariants and state transitions, (2) full data structures and annotated code for every method, (3) failure-mode matrix covering at least 12 edge cases, (4) lock/fence lifetime analysis, and (5) an exhaustive benchmark and regression test plan. Be thorough and do not summarize or skip sections.",
    "Write an exhaustive post-mortem and refactoring blueprint for the distributed serving architecture detailed below. Enumerate at least 15 concrete engineering steps with full code listings, memory budgets, concurrency proofs, observability schemas, and rollout guardrails. Write out every section completely without abbreviating.",
    "Create a complete production engineering manual and annotated code walkthrough addressing all issues in the incident log below. Cover admission control, prefix cache eviction, chunked prefill interleaving, GPU-host transfer pipelining, and tail-latency SLO enforcement in full detail with concrete code examples for every component.",
)

_HEAVY_PREFILL_TASKS = (
    "Analyze the entire multi-service repository dump and incident telemetry log below. Pinpoint the exact three interactions causing p99 TTFT and decode stall regressions, cite the specific module IDs and line tags, and provide a prioritized remediation checklist.",
    "Audit the full configuration snapshots, traces, and source excerpts below. Identify every configuration mismatch, resource leak, and cross-module coupling that degrades mixed-load concurrency, citing exact artifact identifiers.",
)

_AGENTIC_SYSTEM_PROMPT = (
    "You are a senior systems engineer working inside an automated multi-turn coding session. "
    "Examine the repository snapshot, build logs, and incremental diffs carefully. "
    "On each turn, provide a precise technical diagnosis, exact code edits, and concrete verification steps."
)

_AGENTIC_FOLLOWUPS = (
    "Turn {turn}: After applying that change, unit tests in `{sub}` passed, but the mixed-load soak test hit a new regression: {sym}. Here is the fresh trace diff and profiler excerpt. Diagnose what shifted and provide the exact patch.",
    "Turn {turn}: Code review flagged a lifetime hazard in `{op}` under concurrent cancellation when `{sub}` runs near capacity. Here are the updated benchmark counters and failing test output. Revise the patch while preserving the constraint: {con}",
    "Turn {turn}: We re-ran C=32 with telemetry enabled. GPU busy moved to {gpu_pct}%, while median ITL changed to {itl_ms}ms and stalls >250ms occurred {stalls} times. Inspect the new module excerpt below and recommend the next targeted optimization.",
    "Turn {turn}: Integrating `{op}` with `{sub}` exposed an edge case when prefix reuse exceeds {reuse_pct}% under memory pressure. Review the stack snapshot below and emit the corrected code and regression test.",
)

_STRUCTURED_JSON_TASKS: dict[str, str] = {
    "incident_triage": (
        "Analyze the telemetry snapshot and source excerpt below and emit ONLY a single strict JSON object "
        "matching the `incident_triage` schema (no markdown fences, no prose). Populate `incident_id`, "
        "`severity`, `primary_subsystem`, nested `root_cause`, `metrics_snapshot`, `remediation_steps`, "
        "and `requires_rollback` accurately from the evidence."
    ),
    "service_config_audit": (
        "Audit the service configuration and telemetry excerpt below and emit ONLY a single strict JSON object "
        "matching the `service_config_audit` schema (no markdown fences, no prose). Populate `audit_id`, "
        "`compliant`, `risk_score`, `findings`, nested `resource_budget`, and `next_review_hours`."
    ),
    "perf_patch_plan": (
        "Inspect the performance trace and module code below and emit ONLY a single strict JSON object "
        "matching the `perf_patch_plan` schema (no markdown fences, no prose). Populate `plan_id`, "
        "`target_operation`, nested `expected_impact`, concrete `edits`, `verification_tests`, and `safe_for_canary`."
    ),
}

_VISION_TASKS = (
    "Inspect the attached diagnostic telemetry heatmap and layout snapshot. Describe the visual grid structure, color-coded hotspot blocks, and any spatial anomalies relative to the telemetry context below.",
    "Examine the attached hardware topology and latency distribution image alongside the runtime excerpt below. Identify the dominant visual regions, grid quadrants, and concrete root-cause observations.",
    "Analyze the attached profiling capture image together with the incident context below. Summarize the key color-band gradients, highlighted rectangular regions, and recommended remediation steps.",
)

_CHATBOT_SYSTEM_PROMPT = (
    "You are a helpful, friendly, and clear everyday AI assistant chatting directly with a user. "
    "Answer conversationally in plain language, keep structure easy to scan on a screen, remember "
    "earlier turns in this conversation, ask a brief clarifying question only when genuinely needed, "
    "and give practical, grounded advice without unnecessary filler."
)

_CHATBOT_PERSONA_NOTES = (
    "Tone guideline: match the user's pacing—concise for quick questions, structured with short bullets for multi-step plans.",
    "Accuracy guideline: distinguish concrete facts from estimates, call out assumptions briefly, and suggest simple ways to verify.",
    "Formatting guideline: prefer short paragraphs, clear numbered checklists, and compact side-by-side comparisons when weighing options.",
    "Continuity guideline: build directly on what the user shared in previous turns instead of repeating background they already know.",
    "Safety & practicality guideline: favor realistic budgets, standard tools, and safe everyday steps people can follow right away.",
    "Clarity guideline: explain jargon in plain English when it comes up, and highlight the single highest-impact first step.",
)

_CHATBOT_OPENERS = (
    "I'm planning a relaxed 4-day trip to {place} next month with a moderate budget and love good local food and scenic walks. What rough itinerary would you suggest?",
    "I have about 35 minutes to cook dinner tonight using {ingredient} and pantry staples. Can you suggest two easy, flavorful ideas?",
    "Our home Wi-Fi drops video calls in the back office whenever someone streams in the living room. What are the simplest things to check before buying new gear?",
    "I want to build a realistic 3-day-a-week strength routine at home with just dumbbells and a pull-up bar. How should I structure the workouts?",
    "Can you explain how {topic} works in plain English, like you're chatting with a curious friend over coffee?",
    "I'm comparing two laptops for everyday work, light photo editing, and travel—one has longer battery life and the other has a brighter screen and more RAM. How should I weigh that trade-off?",
    "Help me draft a polite, concise message to a small vendor asking for an updated delivery timeline on an order that's three days late.",
    "I'm trying to organize a messy garage wall into a practical tool and camping-gear zone over one weekend. Where should I start?",
    "I'm picking up {skill} after work for 30 minutes a day. What's a sensible 2-week mini-project so I actually retain what I learn?",
    "Recommend three engaging {media} picks that are smart and well-paced without feeling overly bleak—and tell me in one sentence why each stands out.",
    "We want to save a bit more each month without feeling miserable. What are five practical areas where families usually find easy monthly wins?",
    "My plants on a bright east-facing windowsill keep getting yellow leaves even though I water them once a week. What are the most likely causes?",
)

_CHATBOT_DETAILS = (
    "For context, I'd rather keep things straightforward and low-stress than chase perfection.",
    "I'm mostly doing this on weekday evenings, so anything that fits into short 20-30 minute blocks helps a lot.",
    "If there are two good approaches, let me know which one is easier to start with and why.",
    "I've tried a few generic tips online already, so specific examples or numbers would be really helpful.",
    "Keep the answer easy to read on my phone—short sections or bullets are great.",
    "Feel free to point out any common gotchas beginners run into so I don't waste time.",
)

_CHATBOT_FOLLOWUPS = (
    "Thanks, that makes sense! Could you zoom in on step {step} and walk me through exactly how to do that part?",
    "What if I only have half the time and want the simplest version that still gets 80% of the benefit?",
    "Can you turn the best option from above into a quick checklist I can follow tonight?",
    "Wait—what's the biggest downside or hidden trade-off of the first idea compared to the second?",
    "Could you give me a concrete example so I can picture how that plays out in real life?",
    "Nice! Now rewrite the key takeaway as a short, friendly note I can share with my {audience}.",
    "What if we tweak the plan slightly for {constraint}? Would you change your main recommendation?",
    "Out of everything you mentioned, if I only do ONE thing this week, which one gives the biggest payoff?",
    "That's super helpful. Are there any quick red flags that would tell me it's not working as expected?",
    "Could you summarize our conversation so far in 4 crisp bullet points I can save to my notes?",
    "Actually, let's explore the alternative approach you hinted at—how would that look day to day?",
    "One last question on this: how would I know when it's time to level up or switch approaches later?",
)

_CHATBOT_PLACES = ("Kyoto", "Lisbon", "Vancouver", "Savannah", "Edinburgh", "San Diego", "Montreal", "Austin")
_CHATBOT_INGREDIENTS = ("chicken thighs and broccoli", "chickpeas and spinach", "salmon fillets and rice", "pasta, garlic, and cherry tomatoes", "tofu and bell peppers")
_CHATBOT_TOPICS = ("heat pumps", "index funds", "solid-state batteries", "noise-canceling headphones", "sourdough fermentation", "DNS and HTTPS")
_CHATBOT_SKILLS = ("Python automation", "SQL queries", "home espresso dialing-in", "basic woodworking", "digital photography")
_CHATBOT_MEDIA = ("sci-fi novels", "mystery series", "history podcasts", "co-op board games", "documentary films")
_CHATBOT_AUDIENCES = ("partner", "teammate", "neighbor", "family group chat", "study group")
_CHATBOT_CONSTRAINTS = ("a tighter budget", "bad weather", "a busy travel week", "complete beginners", "limited space")


def estimate_tokens(text: str, chars_per_token: float = CHARS_PER_TOKEN) -> int:
    cpt = _clamp_chars_per_token(chars_per_token)
    return max(1, int(round(len(text) / cpt)))


def _make_code_snippet(rng: random.Random, idx: int, sub: str, op: str) -> str:
    ident = sub.replace("-", "_")
    cap = rng.choice((16, 32, 64, 128, 256, 512))
    pages = rng.randint(1024, 16384)
    thresh_ms = rng.randint(40, 450)
    bucket = rng.choice((1, 2, 4, 8, 16, 32, 64))
    ver = f"{rng.randint(1, 5)}.{rng.randint(0, 19)}.{rng.randint(0, 9)}"
    lines = [
        f"// Module [{ident}_{idx:04d}] v{ver} :: handler={op}",
        f"struct {ident.title().replace('_', '')}State_{idx:04d} {{",
        f"    active_lanes: u32,        // target_cap={cap}, bucket={bucket}",
        f"    free_kv_pages: u64,       // pool_total={pages}",
        f"    pending_queue_len: usize, // stall_threshold_ms={thresh_ms}",
        f"    readiness_wait_ns: u64,",
        f"    epoch_fence: u64,",
        f"}}",
        f"fn {op}_{idx:04d}(state: &mut {ident.title().replace('_', '')}State_{idx:04d}, req_id: u64, chunk_tokens: u32) -> Result<u32, &'static str> {{",
        f"    let budget = state.free_kv_pages.saturating_sub({rng.randint(8, 128)});",
        f"    if state.active_lanes >= {cap} && state.pending_queue_len > {rng.randint(4, 48)} {{",
        f"        return Err(\"admission_backpressure_{ident}_{idx:04d}\");",
        f"    }}",
        f"    let admitted = chunk_tokens.min((budget as u32).saturating_mul({rng.choice((16, 32, 64))}));",
        f"    state.epoch_fence = state.epoch_fence.wrapping_add(req_id ^ {rng.randint(1000, 999999)});",
        f"    Ok(admitted)",
        f"}}",
    ]
    return "\n".join(lines)


def _make_telemetry_block(rng: random.Random, idx: int, sub: str, op: str) -> str:
    ts_s = rng.randint(10, 86000)
    ttft_p50 = round(rng.uniform(45.0, 920.0), 1)
    ttft_p99 = round(ttft_p50 * rng.uniform(1.8, 6.5), 1)
    itl_p50 = round(rng.uniform(12.0, 68.0), 1)
    itl_p99 = round(itl_p50 * rng.uniform(2.5, 14.0), 1)
    gpu_busy = round(rng.uniform(41.0, 96.5), 1)
    ple_wait = round(rng.uniform(0.4, 24.5), 1)
    kv_pct = round(rng.uniform(32.0, 98.8), 1)
    acc = round(rng.uniform(0.18, 0.89), 2)
    sym = rng.choice(_SYMPTOMS)
    con = rng.choice(_CONSTRAINTS)
    return (
        f"[Incident-{idx:04d} t+{ts_s}s subsystem={sub} op={op} lang={rng.choice(_LANGUAGES)}]\n"
        f"Observed: {sym}.\n"
        f"Metrics: ttft_p50={ttft_p50}ms ttft_p99={ttft_p99}ms itl_p50={itl_p50}ms itl_p99={itl_p99}ms "
        f"gpu_busy={gpu_busy}% ple_wait={ple_wait}% kv_used={kv_pct}% draft_accept={acc} "
        f"active={rng.randint(6, 32)} pending={rng.randint(0, 28)} host_hits={rng.randint(0, 420)}.\n"
        f"Requirement: {con}"
    )


def build_technical_body(
    rng: random.Random,
    target_tokens: int,
    *,
    tag: str = "",
    chars_per_token: float = CHARS_PER_TOKEN,
) -> str:
    """Build realistic, non-repetitive technical context close to target_tokens."""
    cpt = _clamp_chars_per_token(chars_per_token)
    if cpt == CHARS_PER_TOKEN:
        target_chars = max(120, int(target_tokens * CHARS_PER_TOKEN))
    else:
        target_chars = max(32, int(round(target_tokens * cpt)))
    parts: list[str] = [f"[ContextTag: {tag}]"]
    total_chars = len(parts[0])
    block_idx = 0

    while total_chars < target_chars:
        sub = rng.choice(_SUBSYSTEMS)
        op = rng.choice(_OPERATIONS)
        if block_idx % 2 == 0:
            chunk = _make_telemetry_block(rng, block_idx, sub, op)
        else:
            chunk = _make_code_snippet(rng, block_idx, sub, op)
        parts.append(chunk)
        total_chars += len(chunk) + 2
        block_idx += 1

    text = "\n\n".join(parts)
    if len(text) > target_chars:
        # Trim cleanly on whitespace boundary without losing the leading tag.
        cut = text.rfind(" ", 0, target_chars)
        if cut > len(parts[0]) + 40:
            text = text[:cut]
        else:
            text = text[:target_chars]
    return text


def _hash_message_content(h: Any, content: Any) -> None:
    """Hash text or multimodal list message content deterministically and fast."""
    if isinstance(content, str):
        h.update(content.encode("utf-8"))
        return
    if isinstance(content, list):
        h.update(b"\x02list\x02")
        for part in content:
            if isinstance(part, dict):
                ptype = str(part.get("type", ""))
                h.update(ptype.encode("utf-8"))
                h.update(b"\x03")
                if "text" in part:
                    h.update(str(part.get("text", "")).encode("utf-8"))
                elif "image_url" in part:
                    img_obj = part.get("image_url")
                    url = img_obj.get("url", "") if isinstance(img_obj, dict) else str(img_obj)
                    if isinstance(url, str) and len(url) > 2048:
                        # Fast O(1) deterministic digest of large base64 data URIs
                        mid = len(url) // 2
                        sample = f"len={len(url)}|{url[:256]}|{url[mid - 128 : mid + 128]}|{url[-256:]}"
                        h.update(sample.encode("utf-8"))
                    else:
                        h.update(str(url).encode("utf-8"))
                else:
                    h.update(json.dumps(part, sort_keys=True, default=str).encode("utf-8"))
            else:
                h.update(str(part).encode("utf-8"))
            h.update(b"\x04")
        return
    h.update(str(content if content is not None else "").encode("utf-8"))


@dataclass
class GeneratedRequest:
    """A single deterministic OpenAI chat-completion request ready to send."""

    request_id: str
    traffic_class: str
    lane_id: int
    turn_index: int
    session_id: str
    expected_cache_mode: str  # "cold" | "prefix_hit"
    target_prompt_tokens: int
    max_tokens: int
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    prompt_fingerprint: str = ""
    response_format: dict[str, Any] | None = None
    expected_schema: dict[str, Any] | None = None
    tool_choice: Any = None
    expected_tools: list[dict[str, Any]] | None = None
    request_overrides: dict[str, Any] | None = None
    stream: bool = True

    def __post_init__(self) -> None:
        if not self.prompt_fingerprint:
            h = hashlib.sha256()
            for msg in self.messages:
                h.update(str(msg.get("role", "")).encode("utf-8"))
                h.update(b"\x00")
                _hash_message_content(h, msg.get("content", ""))
                h.update(b"\x01")
            if self.response_format is not None:
                h.update(b"\x05rf\x05")
                h.update(json.dumps(self.response_format, sort_keys=True, default=str).encode("utf-8"))
            if self.tool_choice is not None:
                h.update(b"\x06tc\x06")
                h.update(json.dumps(self.tool_choice, sort_keys=True, default=str).encode("utf-8"))
            self.prompt_fingerprint = h.hexdigest()[:16]


def measure_request_prompt_chars(req: GeneratedRequest) -> int:
    """Return total prompt text characters for req, excluding base64 image data URIs."""
    total = 0
    for msg in req.messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") == "image_url" or ("image_url" in part and "text" not in part):
                        continue
                    text = part.get("text")
                    if isinstance(text, str):
                        total += len(text)
                elif isinstance(part, str):
                    total += len(part)
        reasoning = msg.get("reasoning_content")
        if isinstance(reasoning, str):
            total += len(reasoning)

    if req.tools:
        try:
            tools_json = json.dumps(req.tools, ensure_ascii=False, separators=(",", ":"))
            total += min(len(tools_json), _MAX_TOOLS_JSON_CHARS)
        except (TypeError, ValueError):
            pass
    return total


def make_calibration_request(run_nonce: str = "cal") -> GeneratedRequest:
    """Build a deterministic ~256-token technical probe request for tokenizer calibration."""
    h = hashlib.blake2b(f"calibration:{run_nonce}".encode("utf-8"), digest_size=8).digest()
    rng = random.Random(int.from_bytes(h, "little"))
    sys_content = (
        "You are a precise systems performance engineer. "
        "Answer thoroughly with concrete technical detail."
    )
    task = "Identify the primary latency bottleneck in the telemetry excerpt below in one concise phrase."
    target_tokens = 256
    body_budget = max(
        128,
        target_tokens
        - estimate_tokens(sys_content, CHARS_PER_TOKEN)
        - estimate_tokens(task, CHARS_PER_TOKEN),
    )
    session_id = f"{run_nonce}-cal-probe-0"
    context = build_technical_body(
        rng,
        body_budget,
        tag=f"{session_id} class=calibration",
        chars_per_token=CHARS_PER_TOKEN,
    )
    messages = [
        {"role": "system", "content": sys_content},
        {"role": "user", "content": f"{task}\n\n{context}"},
    ]
    return GeneratedRequest(
        request_id="cal-probe-0",
        traffic_class="calibration",
        lane_id=0,
        turn_index=0,
        session_id=session_id,
        expected_cache_mode="cold",
        target_prompt_tokens=target_tokens,
        max_tokens=1,
        messages=messages,
    )


@dataclass
class AgenticSessionState:
    """Tracks multi-turn conversation history for a prefix-sharing agentic lane."""

    session_id: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    turn: int = 0
    max_turns: int = 5
    base_prefix_tokens: int = 4096
    last_assistant_content: str | None = None
    last_assistant_reasoning: str | None = None


class DeterministicPromptFactory:
    """Generates deterministic, realistic mixed-load requests per lane or stream.

    Realism features:
    - Shared system/tool-definition prefixes (`shared_prefix_pool`): real coding
      agents and enterprise chat share a large system + tool schema prefix across
      many concurrent users, exercising cross-request KV prefix sharing as well
      as per-session multi-turn KV reuse.
    - Log-skewed length sampling (`skew="log"`) mirrors real production prompt
      distributions (many short/medium requests plus realistic heavy tails).
    - `run_nonce` is embedded in cold prompts and new sessions so back-to-back
      runs against a live server never leak warm KV cache across runs (unless
      `--run-nonce fixed`), while intra-run shared prefixes stay byte-identical
      across engines.
    """

    def __init__(
        self,
        *,
        seed: int,
        run_nonce: str,
        prompt_scale: float = 1.0,
        output_scale: float = 1.0,
        echo_assistant: bool = False,
        lane_classes: list[dict[str, Any]] | None = None,
        chars_per_token: float = CHARS_PER_TOKEN,
    ) -> None:
        self.seed = seed
        self.run_nonce = run_nonce
        self.prompt_scale = max(0.05, float(prompt_scale))
        self.output_scale = max(0.05, float(output_scale))
        self.echo_assistant = echo_assistant
        self._cpt_lock = threading.Lock()
        self._chars_per_token: float = _clamp_chars_per_token(chars_per_token)
        self._cpt_calibrated: bool = False
        self._sessions: dict[int, AgenticSessionState] = {}
        self._lane_counters: dict[int, int] = {}
        self._shared_prefixes: dict[tuple[str, int, int, float], str] = {}
        self._class_lane_ranks: dict[tuple[str, int], int] = {}
        if lane_classes:
            per_cls: dict[str, int] = {}
            for lid, cspec in enumerate(lane_classes):
                cname = cspec["name"]
                self._class_lane_ranks[(cname, lid)] = per_cls.get(cname, 0)
                per_cls[cname] = per_cls.get(cname, 0) + 1

    @property
    def chars_per_token(self) -> float:
        with self._cpt_lock:
            return self._chars_per_token

    def calibrate_chars_per_token(self, observed_chars: int, actual_prompt_tokens: int) -> float:
        """Update chars_per_token from observed prompt chars and server-reported prompt_tokens."""
        with self._cpt_lock:
            if observed_chars < 200 or actual_prompt_tokens < 40:
                return self._chars_per_token
            sample_cpt = _clamp_chars_per_token(observed_chars / float(actual_prompt_tokens))
            if not self._cpt_calibrated:
                self._chars_per_token = sample_cpt
                self._cpt_calibrated = True
            else:
                self._chars_per_token = 0.30 * sample_cpt + 0.70 * self._chars_per_token
            return self._chars_per_token

    def record_assistant_reply(self, lane_id: int, content: str, reasoning: str = "") -> None:
        """Store actual server reply so Turn N+1 preserves exact terminal KV snapshots."""
        sess = self._sessions.get(lane_id)
        if sess is not None and (content or reasoning):
            sess.last_assistant_content = content
            sess.last_assistant_reasoning = reasoning

    def has_open_session(self, lane_id: int) -> bool:
        """Return True when lane_id is mid-way through a multi-turn agentic session."""
        sess = self._sessions.get(lane_id)
        return sess is not None and sess.turn < sess.max_turns

    def _class_rank(self, cls_name: str, lane_id: int) -> int:
        rank = self._class_lane_ranks.get((cls_name, lane_id))
        return rank if rank is not None else lane_id

    def _lane_rng(self, lane_id: int, seq: int) -> random.Random:
        # Derive an independent deterministic RNG per (seed, lane, seq) so
        # request content never depends on thread scheduling order!
        h = hashlib.blake2b(
            f"{self.seed}:{lane_id}:{seq}".encode("utf-8"), digest_size=8
        ).digest()
        return random.Random(int.from_bytes(h, "little"))

    def _sample_range(self, rng: random.Random, lo: int, hi: int, *, skew: str = "uniform") -> int:
        lo_i = max(1, int(lo))
        hi_i = max(lo_i, int(hi))
        if lo_i >= hi_i:
            return lo_i
        if skew == "log":
            import math

            u = rng.random()
            val = math.exp(math.log(lo_i) + u * (math.log(hi_i) - math.log(lo_i)))
            return max(lo_i, min(hi_i, int(round(val))))
        return rng.randint(lo_i, hi_i)

    def _get_shared_prefix(
        self,
        pool_name: str,
        slot_idx: int,
        target_tokens: int,
        *,
        chars_per_token: float | None = None,
    ) -> str:
        cpt = self.chars_per_token if chars_per_token is None else _clamp_chars_per_token(chars_per_token)
        key = (pool_name, slot_idx, target_tokens, round(cpt, 2))
        cached = self._shared_prefixes.get(key)
        if cached is not None:
            return cached
        h = hashlib.blake2b(f"{self.seed}:shared:{pool_name}:{slot_idx}".encode("utf-8"), digest_size=8).digest()
        srng = random.Random(int.from_bytes(h, "little"))
        blob = build_technical_body(
            srng,
            max(128, target_tokens),
            tag=f"{self.run_nonce}-shared-{pool_name}-{slot_idx} tool_schema_and_policy",
            chars_per_token=cpt,
        )
        text = f"{_AGENTIC_SYSTEM_PROMPT}\n\nShared Workspace & Tool Definitions:\n{blob}"
        self._shared_prefixes[key] = text
        return text

    def _get_chatbot_shared_prefix(
        self,
        pool_name: str,
        slot_idx: int,
        target_tokens: int,
        *,
        chars_per_token: float | None = None,
    ) -> str:
        cpt = self.chars_per_token if chars_per_token is None else _clamp_chars_per_token(chars_per_token)
        key = (f"chat:{pool_name}", slot_idx, target_tokens, round(cpt, 2))
        cached = self._shared_prefixes.get(key)
        if cached is not None:
            return cached
        h = hashlib.blake2b(f"{self.seed}:chat_shared:{pool_name}:{slot_idx}".encode("utf-8"), digest_size=8).digest()
        srng = random.Random(int.from_bytes(h, "little"))
        parts: list[str] = [
            _CHATBOT_SYSTEM_PROMPT,
            f"Assistant profile: {self.run_nonce}-{pool_name}-v{slot_idx + 1}.",
        ]
        target_chars = max(160, int(round(target_tokens * cpt)))
        idx = 0
        while sum(len(p) + 1 for p in parts) < target_chars:
            note = _CHATBOT_PERSONA_NOTES[(slot_idx + idx) % len(_CHATBOT_PERSONA_NOTES)]
            if idx < len(_CHATBOT_PERSONA_NOTES):
                parts.append(note)
            else:
                parts.append(f"{note} (Ref #{srng.randint(100, 999)})")
            idx += 1
        text = "\n".join(parts)[:target_chars].rstrip()
        self._shared_prefixes[key] = text
        return text

    def _scale_prompt(self, n: int) -> int:
        return max(64, int(round(n * self.prompt_scale)))

    def _scale_chat_prompt(self, n: int) -> int:
        return max(16, int(round(n * self.prompt_scale)))

    def _scale_output(self, n: int) -> int:
        return max(16, int(round(n * self.output_scale)))

    def next_request(self, lane_id: int, class_spec: dict[str, Any]) -> GeneratedRequest:
        seq = self._lane_counters.get(lane_id, 0)
        self._lane_counters[lane_id] = seq + 1
        rng = self._lane_rng(lane_id, seq)

        cls_name = class_spec["name"]
        kind = class_spec.get("kind", "cold")
        p_min, p_max = class_spec["prompt_tokens"]
        o_min, o_max = class_spec["output_tokens"]
        skew = class_spec.get("length_skew", "log")

        max_tokens = self._scale_output(self._sample_range(rng, o_min, o_max, skew=skew))
        req_id = f"l{lane_id:02d}-s{seq:04d}"

        if kind == "agentic_multiturn":
            return self._next_agentic(lane_id, seq, rng, class_spec, max_tokens, req_id)
        if kind == "chat_multiturn":
            return self._next_chatbot(lane_id, seq, rng, class_spec, max_tokens, req_id)
        if kind == "structured_json":
            return self._next_structured_json(lane_id, seq, rng, class_spec, max_tokens, req_id)
        if kind == "tool_calling":
            return self._next_tool_calling(lane_id, seq, rng, class_spec, max_tokens, req_id)
        if kind == "vision":
            return self._next_vision(lane_id, seq, rng, class_spec, max_tokens, req_id)

        target_prompt = self._scale_prompt(self._sample_range(rng, p_min, p_max, skew=skew))
        session_id = f"{self.run_nonce}-{cls_name}-l{lane_id}-s{seq}"
        tag = f"{session_id} class={cls_name}"

        if cls_name == "heavy_prefill":
            task = rng.choice(_HEAVY_PREFILL_TASKS)
        elif cls_name == "long_decode":
            task = rng.choice(_LONG_DECODE_TASKS)
        elif cls_name in ("doc_small", "doc_medium", "doc_large"):
            task = (
                "Analyze and give me a concise, structured summary of the supplied technical artifact/report below. "
                "Cover: (1) core behavior, indicators, or rules defined, (2) key risks, triggers, or anomalies, "
                "and (3) concrete detection or remediation actions."
            )
        else:
            task = rng.choice(_INTERACTIVE_TASKS)

        cpt = self.chars_per_token
        shared_pool = class_spec.get("shared_prefix_pool")
        shared_toks = self._scale_prompt(int(class_spec.get("shared_prefix_tokens", 0))) if shared_pool else 0
        if shared_pool and shared_toks > 0:
            pool_slots = max(1, int(class_spec.get("shared_prefix_slots", 2)))
            slot_idx = self._class_rank(cls_name, lane_id) % pool_slots
            sys_content = self._get_shared_prefix(str(shared_pool), slot_idx, shared_toks, chars_per_token=cpt)
            body_budget = max(64, target_prompt - shared_toks - estimate_tokens(task, cpt) - 16)
            expected_cache = "shared_prefix"
        else:
            sys_content = (
                "You are a precise systems performance engineer. "
                "Answer thoroughly with concrete technical detail."
            )
            body_budget = max(40, target_prompt - estimate_tokens(task, cpt) - 16)
            expected_cache = "cold"

        context = build_technical_body(rng, body_budget, tag=tag, chars_per_token=cpt)
        user_content = f"{task}\n\n{context}"
        messages = [
            {"role": "system", "content": sys_content},
            {"role": "user", "content": user_content},
        ]
        return GeneratedRequest(
            request_id=req_id,
            traffic_class=cls_name,
            lane_id=lane_id,
            turn_index=0,
            session_id=session_id,
            expected_cache_mode=expected_cache,
            target_prompt_tokens=target_prompt,
            max_tokens=max_tokens,
            messages=messages,
        )

    def _next_structured_json(
        self,
        lane_id: int,
        seq: int,
        rng: random.Random,
        class_spec: dict[str, Any],
        max_tokens: int,
        req_id: str,
    ) -> GeneratedRequest:
        cls_name = class_spec["name"]
        p_min, p_max = class_spec["prompt_tokens"]
        skew = class_spec.get("length_skew", "log")
        target_prompt = self._scale_prompt(self._sample_range(rng, p_min, p_max, skew=skew))
        session_id = f"{self.run_nonce}-{cls_name}-l{lane_id}-s{seq}"
        tag = f"{session_id} class={cls_name}"

        requested_schema = class_spec.get("schema_name")
        if isinstance(requested_schema, str) and requested_schema in STRUCTURED_SCHEMAS:
            schema_name = requested_schema
        else:
            schema_name = rng.choice(_STRUCTURED_SCHEMA_NAMES)
        schema_obj = copy.deepcopy(STRUCTURED_SCHEMAS[schema_name])
        task = _STRUCTURED_JSON_TASKS[schema_name]

        cpt = self.chars_per_token
        shared_pool = class_spec.get("shared_prefix_pool")
        shared_toks = self._scale_prompt(int(class_spec.get("shared_prefix_tokens", 0))) if shared_pool else 0
        if shared_pool and shared_toks > 0:
            pool_slots = max(1, int(class_spec.get("shared_prefix_slots", 2)))
            slot_idx = self._class_rank(cls_name, lane_id) % pool_slots
            sys_content = self._get_shared_prefix(str(shared_pool), slot_idx, shared_toks, chars_per_token=cpt)
            body_budget = max(64, target_prompt - shared_toks - estimate_tokens(task, cpt) - 16)
            expected_cache = "shared_prefix"
        else:
            sys_content = (
                "You are a precise systems reliability analyzer. "
                "Respond exclusively with valid JSON conforming strictly to the requested JSON Schema."
            )
            body_budget = max(40, target_prompt - estimate_tokens(task, cpt) - 16)
            expected_cache = "cold"

        context = build_technical_body(rng, body_budget, tag=tag, chars_per_token=cpt)
        user_content = f"{task}\n\n{context}"
        messages = [
            {"role": "system", "content": sys_content},
            {"role": "user", "content": user_content},
        ]
        response_format: dict[str, Any] = {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": schema_obj,
            },
        }
        return GeneratedRequest(
            request_id=req_id,
            traffic_class=cls_name,
            lane_id=lane_id,
            turn_index=0,
            session_id=session_id,
            expected_cache_mode=expected_cache,
            target_prompt_tokens=target_prompt,
            max_tokens=max_tokens,
            messages=messages,
            response_format=response_format,
            expected_schema=schema_obj,
        )

    def _next_tool_calling(
        self,
        lane_id: int,
        seq: int,
        rng: random.Random,
        class_spec: dict[str, Any],
        max_tokens: int,
        req_id: str,
    ) -> GeneratedRequest:
        cls_name = class_spec["name"]
        p_min, p_max = class_spec["prompt_tokens"]
        skew = class_spec.get("length_skew", "log")
        target_prompt = self._scale_prompt(self._sample_range(rng, p_min, p_max, skew=skew))
        session_id = f"{self.run_nonce}-{cls_name}-l{lane_id}-s{seq}"
        tag = f"{session_id} class={cls_name}"

        toolset = rng.choice(TOOL_CALLING_TOOLSETS)
        toolset_name = toolset["name"]

        if toolset_name == "observability_triage":
            service = f"{rng.choice(_SUBSYSTEMS)}-svc-{rng.randint(1, 9)}"
            metric_name = rng.choice((
                "helios_ttft_p99_ms",
                "kv_cache_usage_ratio",
                "decode_stall_events_total",
                "ingress_queue_depth",
            ))
            window_minutes = rng.choice((5, 10, 15, 30, 60))
            limit = rng.choice((10, 20, 25, 50))
            task = (
                "Triage the observability alert below by invoking the declared Prometheus/error-log tool(s) "
                "using OpenAI function calling. Use ONLY the structured tool_calls mechanism with the exact "
                "parameters listed below; never print raw XML tool tags, markdown tool blocks, or pseudo-calls.\n"
                "Exact tool parameters:\n"
                f"- metric_name: {metric_name}\n"
                f"- service: {service}\n"
                f"- window_minutes: {window_minutes}\n"
                f"- limit: {limit}"
            )
        elif toolset_name == "security_incident_response":
            indicator_type = rng.choice(("ipv4", "domain", "sha256"))
            if indicator_type == "ipv4":
                indicator = f"198.51.100.{rng.randint(10, 240)}"
            elif indicator_type == "domain":
                indicator = f"relay-{rng.randint(100, 999)}.example.invalid"
            else:
                indicator = hashlib.sha256(f"{session_id}:ioc".encode("utf-8")).hexdigest()
            region = rng.choice(("west", "east", "core"))
            hostname = f"worker-{region}-{rng.randint(1, 48):02d}"
            reason = f"suspected_c2_beacon_{rng.randint(1000, 9999)}"
            dry_run = rng.choice((True, False))
            dry_run_str = "true" if dry_run else "false"
            task = (
                "Respond to the security incident excerpt below by invoking the declared threat-intel and/or "
                "containment tool(s) using OpenAI function calling. Use ONLY the structured tool_calls mechanism "
                "with the exact parameters listed below; never print raw XML tool tags or plain-text tool calls.\n"
                "Exact tool parameters:\n"
                f"- indicator: {indicator}\n"
                f"- indicator_type: {indicator_type}\n"
                f"- hostname: {hostname}\n"
                f"- reason: {reason}\n"
                f"- dry_run: {dry_run_str}"
            )
        else:
            node_id = f"gpu-node-{rng.randint(1, 32):02d}"
            include_kv_stats = rng.choice((True, False))
            include_kv_str = "true" if include_kv_stats else "false"
            pool_name = f"tp4-decode-pool-{rng.randint(1, 8)}"
            max_wait_seconds = rng.choice((30, 60, 120, 180))
            task = (
                "Diagnose the cluster inference telemetry below by invoking the declared GPU node inspection "
                "and/or worker-pool drain tool(s) using OpenAI function calling. Use ONLY the structured "
                "tool_calls mechanism with the exact parameters listed below; never print raw XML tool tags "
                "or plain-text tool calls.\n"
                "Exact tool parameters:\n"
                f"- node_id: {node_id}\n"
                f"- include_kv_stats: {include_kv_str}\n"
                f"- pool_name: {pool_name}\n"
                f"- max_wait_seconds: {max_wait_seconds}"
            )

        cpt = self.chars_per_token
        shared_pool = class_spec.get("shared_prefix_pool")
        shared_toks = self._scale_prompt(int(class_spec.get("shared_prefix_tokens", 0))) if shared_pool else 0
        if shared_pool and shared_toks > 0:
            pool_slots = max(1, int(class_spec.get("shared_prefix_slots", 2)))
            slot_idx = self._class_rank(cls_name, lane_id) % pool_slots
            sys_content = self._get_shared_prefix(str(shared_pool), slot_idx, shared_toks, chars_per_token=cpt)
            body_budget = max(64, target_prompt - shared_toks - estimate_tokens(task, cpt) - 16)
            expected_cache = "shared_prefix"
        else:
            sys_content = (
                "You are an automated infrastructure operations assistant with function-calling tools. "
                "Always invoke the appropriate declared tool(s) via structured function calling using the "
                "exact parameter values provided in the prompt. Never emit raw XML tags or prose instead of tool calls."
            )
            body_budget = max(40, target_prompt - estimate_tokens(task, cpt) - 16)
            expected_cache = "cold"

        context = build_technical_body(rng, body_budget, tag=tag, chars_per_token=cpt)
        user_content = f"{task}\n\n{context}"
        messages = [
            {"role": "system", "content": sys_content},
            {"role": "user", "content": user_content},
        ]
        tools_payload = copy.deepcopy(toolset["tools"])
        expected_tools = copy.deepcopy(toolset["tools"])
        tool_choice = class_spec.get("tool_choice", "required")
        return GeneratedRequest(
            request_id=req_id,
            traffic_class=cls_name,
            lane_id=lane_id,
            turn_index=0,
            session_id=session_id,
            expected_cache_mode=expected_cache,
            target_prompt_tokens=target_prompt,
            max_tokens=max_tokens,
            messages=messages,
            tools=tools_payload,
            tool_choice=tool_choice,
            expected_tools=expected_tools,
        )

    def _pick_image_size(self, rng: random.Random, class_spec: dict[str, Any]) -> tuple[int, int]:
        raw = class_spec.get("image_sizes")
        if raw is None:
            raw = class_spec.get("image_size")
        if isinstance(raw, (list, tuple)) and raw:
            if isinstance(raw[0], (list, tuple)) and len(raw[0]) >= 2:
                chosen = rng.choice(raw)
                return max(16, int(chosen[0])), max(16, int(chosen[1]))
            if len(raw) >= 2 and isinstance(raw[0], (int, float)) and isinstance(raw[1], (int, float)):
                return max(16, int(raw[0])), max(16, int(raw[1]))
        return 512, 512

    def _next_vision(
        self,
        lane_id: int,
        seq: int,
        rng: random.Random,
        class_spec: dict[str, Any],
        max_tokens: int,
        req_id: str,
    ) -> GeneratedRequest:
        cls_name = class_spec["name"]
        p_min, p_max = class_spec["prompt_tokens"]
        skew = class_spec.get("length_skew", "log")
        target_prompt = self._scale_prompt(self._sample_range(rng, p_min, p_max, skew=skew))
        session_id = f"{self.run_nonce}-{cls_name}-l{lane_id}-s{seq}"
        tag = f"{session_id} class={cls_name}"

        img_w, img_h = self._pick_image_size(rng, class_spec)
        images_per_req = max(1, int(class_spec.get("images_per_request", 1)))
        # Keep deterministic image seeds inside a bounded pool so repeated lanes
        # hit media.py's LRU cache instead of re-encoding identical PNGs.
        img_pool = max(images_per_req, int(class_spec.get("image_pool_size", 16)))
        base_slot = rng.randrange(img_pool)
        data_uris: list[str] = []
        for img_i in range(images_per_req):
            slot = (base_slot + img_i) % img_pool
            img_seed = (self.seed * 1315423911 + slot * 2654435761) & 0x7FFFFFFF
            data_uris.append(generate_synthetic_png_data_uri(img_seed, width=img_w, height=img_h))

        cpt = self.chars_per_token
        task = rng.choice(_VISION_TASKS)
        sys_content = (
            "You are a multimodal systems performance analyst. "
            "Inspect all attached diagnostic images and telemetry excerpts accurately."
        )
        body_budget = max(40, target_prompt - estimate_tokens(task, cpt) - 16)
        context = build_technical_body(rng, body_budget, tag=tag, chars_per_token=cpt)
        user_text = f"{task}\n\n[ImageSpec: count={images_per_req} size={img_w}x{img_h}]\n{context}"

        user_parts: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for uri in data_uris:
            user_parts.append({"type": "image_url", "image_url": {"url": uri}})

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_content},
            {"role": "user", "content": user_parts},
        ]
        return GeneratedRequest(
            request_id=req_id,
            traffic_class=cls_name,
            lane_id=lane_id,
            turn_index=0,
            session_id=session_id,
            expected_cache_mode="cold",
            target_prompt_tokens=target_prompt,
            max_tokens=max_tokens,
            messages=messages,
        )

    def _next_agentic(
        self,
        lane_id: int,
        seq: int,
        rng: random.Random,
        class_spec: dict[str, Any],
        max_tokens: int,
        req_id: str,
    ) -> GeneratedRequest:
        cls_name = class_spec["name"]
        p_min, p_max = class_spec["prompt_tokens"]
        turn_delta_min, turn_delta_max = class_spec.get("turn_delta_tokens", (350, 950))
        turns_min, turns_max = class_spec.get("turns_per_session", (4, 6))
        skew = class_spec.get("length_skew", "log")

        cpt = self.chars_per_token
        use_tools = bool(class_spec.get("use_tools", False))
        tools_payload = AGENTIC_TOOLS if use_tools else None

        sess = self._sessions.get(lane_id)
        if sess is None or sess.turn >= sess.max_turns:
            # Start a fresh multi-turn session with optional org-wide shared tool prefix + repo snapshot
            base_tokens = self._scale_prompt(self._sample_range(rng, p_min, p_max, skew=skew))
            max_turns = rng.randint(turns_min, turns_max)
            session_id = f"{self.run_nonce}-agent-l{lane_id}-s{seq}"

            shared_pool = class_spec.get("shared_prefix_pool")
            shared_toks = self._scale_prompt(int(class_spec.get("shared_prefix_tokens", 0))) if shared_pool else 0
            if shared_pool and shared_toks > 0:
                pool_slots = max(1, int(class_spec.get("shared_prefix_slots", 2)))
                slot_idx = self._class_rank(cls_name, lane_id) % pool_slots
                shared_header = self._get_shared_prefix(str(shared_pool), slot_idx, shared_toks, chars_per_token=cpt)
                repo_budget = max(128, base_tokens - shared_toks - 60)
                repo_blob = build_technical_body(
                    rng,
                    repo_budget,
                    tag=f"{session_id} repo_snapshot",
                    chars_per_token=cpt,
                )
                system_msg = {"role": "system", "content": shared_header}
                first_user = {
                    "role": "user",
                    "content": (
                        f"Turn 1 [{session_id}]: Inspect the repository snapshot below. "
                        "Identify the primary throughput and tail-latency bottlenecks, and propose the first targeted patch.\n\n"
                        f"{repo_blob}"
                    ),
                }
                cache_mode = "shared_prefix"
            else:
                repo_blob = build_technical_body(
                    rng,
                    max(80, base_tokens - 60),
                    tag=f"{session_id} repo_snapshot",
                    chars_per_token=cpt,
                )
                system_msg = {
                    "role": "system",
                    "content": f"{_AGENTIC_SYSTEM_PROMPT}\n\nRepository Context:\n{repo_blob}",
                }
                first_user = {
                    "role": "user",
                    "content": (
                        f"Turn 1 [{session_id}]: Inspect the repository snapshot above. "
                        "Identify the primary throughput and tail-latency bottlenecks, and propose the first targeted patch."
                    ),
                }
                cache_mode = "cold"

            sess = AgenticSessionState(
                session_id=session_id,
                messages=[system_msg, first_user],
                turn=1,
                max_turns=max_turns,
                base_prefix_tokens=base_tokens,
            )
            self._sessions[lane_id] = sess
            return GeneratedRequest(
                request_id=req_id,
                traffic_class=cls_name,
                lane_id=lane_id,
                turn_index=0,
                session_id=session_id,
                expected_cache_mode=cache_mode,
                target_prompt_tokens=base_tokens,
                max_tokens=max_tokens,
                messages=[dict(m) for m in sess.messages],
                tools=tools_payload,
            )

        # Turn N+1: when echo_assistant is enabled (default for realistic stateful prefix reuse),
        # append the server's actual prior assistant reply so checkpoint-cached engines (like Flare)
        # hit Turn N's terminal KV snapshot cleanly; otherwise append deterministic stub.
        turn_num = sess.turn + 1
        delta_tokens = self._scale_prompt(self._sample_range(rng, turn_delta_min, turn_delta_max, skew=skew))
        use_echo = self.echo_assistant or bool(class_spec.get("echo_assistant", False))
        if use_echo and (sess.last_assistant_content or sess.last_assistant_reasoning):
            asst_msg: dict[str, Any] = {"role": "assistant", "content": sess.last_assistant_content or ""}
            if sess.last_assistant_reasoning:
                asst_msg["reasoning_content"] = sess.last_assistant_reasoning
            sess.last_assistant_content = None
            sess.last_assistant_reasoning = None
        else:
            assistant_stub = build_technical_body(
                rng,
                max(48, delta_tokens // 2),
                tag=f"{sess.session_id} assistant_turn_{sess.turn}",
                chars_per_token=cpt,
            )
            asst_msg = {"role": "assistant", "content": assistant_stub}
        sub = rng.choice(_SUBSYSTEMS)
        op = rng.choice(_OPERATIONS)
        sym = rng.choice(_SYMPTOMS)
        con = rng.choice(_CONSTRAINTS)
        tmpl = rng.choice(_AGENTIC_FOLLOWUPS)
        followup_lead = tmpl.format(
            turn=turn_num,
            sub=sub,
            op=op,
            sym=sym,
            con=con,
            gpu_pct=round(rng.uniform(48.0, 91.0), 1),
            itl_ms=round(rng.uniform(16.0, 58.0), 1),
            stalls=rng.randint(2, 34),
            reuse_pct=rng.randint(55, 92),
        )
        followup_body = build_technical_body(
            rng,
            max(48, delta_tokens // 2),
            tag=f"{sess.session_id} user_turn_{turn_num}",
            chars_per_token=cpt,
        )
        sess.messages.append(asst_msg)
        sess.messages.append({"role": "user", "content": f"{followup_lead}\n\n{followup_body}"})
        sess.turn = turn_num

        total_est = sum(estimate_tokens(str(m.get("content", "")), cpt) for m in sess.messages)
        return GeneratedRequest(
            request_id=req_id,
            traffic_class=cls_name,
            lane_id=lane_id,
            turn_index=turn_num - 1,
            session_id=sess.session_id,
            expected_cache_mode="prefix_hit",
            target_prompt_tokens=total_est,
            max_tokens=max_tokens,
            messages=[dict(m) for m in sess.messages],
            tools=tools_payload,
        )

    def _next_chatbot(
        self,
        lane_id: int,
        seq: int,
        rng: random.Random,
        class_spec: dict[str, Any],
        max_tokens: int,
        req_id: str,
    ) -> GeneratedRequest:
        """Generate natural multi-turn human chatbot sessions with shared persona prefix and assistant echo."""
        cls_name = class_spec["name"]
        p_min, p_max = class_spec["prompt_tokens"]
        turn_delta_min, turn_delta_max = class_spec.get("turn_delta_tokens", (25, 220))
        turns_min, turns_max = class_spec.get("turns_per_session", (4, 10))
        skew = class_spec.get("length_skew", "log")
        cpt = self.chars_per_token

        def _pad_chat_turn(lead: str, target_toks: int) -> str:
            target_chars = max(len(lead), int(round(target_toks * cpt)))
            if len(lead) >= target_chars:
                return lead
            chunks = [lead]
            cur_len = len(lead)
            detail_order = list(_CHATBOT_DETAILS)
            rng.shuffle(detail_order)
            idx = 0
            while cur_len < target_chars:
                sent = detail_order[idx % len(detail_order)]
                if idx >= len(detail_order):
                    sent = f"{sent} (Note {rng.randint(1, 99)}.)"
                chunks.append(sent)
                cur_len += len(sent) + 1
                idx += 1
            return " ".join(chunks)[:target_chars].rstrip()

        sess = self._sessions.get(lane_id)
        if sess is None or sess.turn >= sess.max_turns:
            user_target = self._scale_chat_prompt(self._sample_range(rng, p_min, p_max, skew=skew))
            max_turns = rng.randint(turns_min, turns_max)
            session_id = f"{self.run_nonce}-chat-l{lane_id}-s{seq}"

            shared_pool = class_spec.get("shared_prefix_pool")
            shared_toks = self._scale_chat_prompt(int(class_spec.get("shared_prefix_tokens", 0))) if shared_pool else 0
            if shared_pool and shared_toks > 0:
                pool_slots = max(1, int(class_spec.get("shared_prefix_slots", 2)))
                slot_idx = self._class_rank(cls_name, lane_id) % pool_slots
                sys_content = self._get_chatbot_shared_prefix(str(shared_pool), slot_idx, shared_toks, chars_per_token=cpt)
                cache_mode = "shared_prefix"
            else:
                sys_content = _CHATBOT_SYSTEM_PROMPT
                cache_mode = "cold"

            opener_tmpl = rng.choice(_CHATBOT_OPENERS)
            opener = opener_tmpl.format(
                place=rng.choice(_CHATBOT_PLACES),
                ingredient=rng.choice(_CHATBOT_INGREDIENTS),
                topic=rng.choice(_CHATBOT_TOPICS),
                skill=rng.choice(_CHATBOT_SKILLS),
                media=rng.choice(_CHATBOT_MEDIA),
            )
            user_text = _pad_chat_turn(f"[Chat {session_id}] {opener}", user_target)
            messages = [
                {"role": "system", "content": sys_content},
                {"role": "user", "content": user_text},
            ]
            total_est = sum(estimate_tokens(str(m.get("content", "")), cpt) for m in messages)
            sess = AgenticSessionState(
                session_id=session_id,
                messages=messages,
                turn=1,
                max_turns=max_turns,
                base_prefix_tokens=total_est,
            )
            self._sessions[lane_id] = sess
            return GeneratedRequest(
                request_id=req_id,
                traffic_class=cls_name,
                lane_id=lane_id,
                turn_index=0,
                session_id=session_id,
                expected_cache_mode=cache_mode,
                target_prompt_tokens=total_est,
                max_tokens=max_tokens,
                messages=[dict(m) for m in sess.messages],
            )

        # Follow-up turn: echo the server's actual prior assistant reply so KV prefix reuse hits real chat history
        turn_num = sess.turn + 1
        delta_tokens = self._scale_chat_prompt(self._sample_range(rng, turn_delta_min, turn_delta_max, skew=skew))
        use_echo = self.echo_assistant or bool(class_spec.get("echo_assistant", False))
        if use_echo and (sess.last_assistant_content or sess.last_assistant_reasoning):
            asst_msg: dict[str, Any] = {"role": "assistant", "content": sess.last_assistant_content or ""}
            if sess.last_assistant_reasoning:
                asst_msg["reasoning_content"] = sess.last_assistant_reasoning
            sess.last_assistant_content = None
            sess.last_assistant_reasoning = None
        else:
            asst_stub = (
                f"Here is a clear breakdown for turn {sess.turn}: start with the simplest option first, "
                "test it for a couple of days, and adjust once you see what feels natural."
            )
            asst_msg = {"role": "assistant", "content": asst_stub}

        f_tmpl = rng.choice(_CHATBOT_FOLLOWUPS)
        followup_lead = f_tmpl.format(
            step=rng.randint(1, 3),
            audience=rng.choice(_CHATBOT_AUDIENCES),
            constraint=rng.choice(_CHATBOT_CONSTRAINTS),
        )
        followup_text = _pad_chat_turn(followup_lead, delta_tokens)
        sess.messages.append(asst_msg)
        sess.messages.append({"role": "user", "content": followup_text})
        sess.turn = turn_num

        total_est = sum(estimate_tokens(str(m.get("content", "")), cpt) for m in sess.messages)
        return GeneratedRequest(
            request_id=req_id,
            traffic_class=cls_name,
            lane_id=lane_id,
            turn_index=turn_num - 1,
            session_id=sess.session_id,
            expected_cache_mode="prefix_hit",
            target_prompt_tokens=total_est,
            max_tokens=max_tokens,
            messages=[dict(m) for m in sess.messages],
        )
