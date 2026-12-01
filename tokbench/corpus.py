"""Deterministic procedural technical corpus generator for realistic LLM workloads.

Avoids trivially repetitive filler (which inflates speculative/MTP acceptance
rates and distorts prefix compression) while requiring zero external datasets
or dependencies. Given the same seed and scenario parameters, produces byte-
identical prompts across systems so Flare, KK, vLLM, SGLang, and llama.cpp
process the exact same token streams.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Any

# Calibrated ~3.05 chars/token for dense Rust/telemetry technical blocks on
# DeepSeek/Qwen/Llama BPE tokenizers (prevents +25-40% prompt overshoot).
CHARS_PER_TOKEN = 3.05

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


def estimate_tokens(text: str) -> int:
    return max(1, int(round(len(text) / CHARS_PER_TOKEN)))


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


def build_technical_body(rng: random.Random, target_tokens: int, *, tag: str) -> str:
    """Build realistic, non-repetitive technical context close to target_tokens."""
    target_chars = max(120, int(target_tokens * CHARS_PER_TOKEN))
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

    def __post_init__(self) -> None:
        if not self.prompt_fingerprint:
            h = hashlib.sha256()
            for msg in self.messages:
                h.update(str(msg.get("role", "")).encode("utf-8"))
                h.update(b"\x00")
                h.update(str(msg.get("content", "")).encode("utf-8"))
                h.update(b"\x01")
            self.prompt_fingerprint = h.hexdigest()[:16]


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
    ) -> None:
        self.seed = seed
        self.run_nonce = run_nonce
        self.prompt_scale = max(0.05, float(prompt_scale))
        self.output_scale = max(0.05, float(output_scale))
        self.echo_assistant = echo_assistant
        self._sessions: dict[int, AgenticSessionState] = {}
        self._lane_counters: dict[int, int] = {}
        self._shared_prefixes: dict[tuple[str, int, int], str] = {}
        self._class_lane_ranks: dict[tuple[str, int], int] = {}
        if lane_classes:
            per_cls: dict[str, int] = {}
            for lid, cspec in enumerate(lane_classes):
                cname = cspec["name"]
                self._class_lane_ranks[(cname, lid)] = per_cls.get(cname, 0)
                per_cls[cname] = per_cls.get(cname, 0) + 1

    def record_assistant_reply(self, lane_id: int, content: str, reasoning: str = "") -> None:
        """Store actual server reply so Turn N+1 preserves exact terminal KV snapshots."""
        sess = self._sessions.get(lane_id)
        if sess is not None and (content or reasoning):
            sess.last_assistant_content = content
            sess.last_assistant_reasoning = reasoning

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

    def _get_shared_prefix(self, pool_name: str, slot_idx: int, target_tokens: int) -> str:
        key = (pool_name, slot_idx, target_tokens)
        cached = self._shared_prefixes.get(key)
        if cached is not None:
            return cached
        h = hashlib.blake2b(f"{self.seed}:shared:{pool_name}:{slot_idx}".encode("utf-8"), digest_size=8).digest()
        srng = random.Random(int.from_bytes(h, "little"))
        blob = build_technical_body(
            srng,
            max(128, target_tokens),
            tag=f"{self.run_nonce}-shared-{pool_name}-{slot_idx} tool_schema_and_policy",
        )
        text = f"{_AGENTIC_SYSTEM_PROMPT}\n\nShared Workspace & Tool Definitions:\n{blob}"
        self._shared_prefixes[key] = text
        return text

    def _scale_prompt(self, n: int) -> int:
        return max(64, int(round(n * self.prompt_scale)))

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

        target_prompt = self._scale_prompt(self._sample_range(rng, p_min, p_max, skew=skew))
        session_id = f"{self.run_nonce}-{cls_name}-l{lane_id}-s{seq}"
        tag = f"{session_id} class={cls_name}"

        if cls_name == "heavy_prefill":
            task = rng.choice(_HEAVY_PREFILL_TASKS)
        elif cls_name == "long_decode":
            task = rng.choice(_LONG_DECODE_TASKS)
        else:
            task = rng.choice(_INTERACTIVE_TASKS)

        shared_pool = class_spec.get("shared_prefix_pool")
        shared_toks = self._scale_prompt(int(class_spec.get("shared_prefix_tokens", 0))) if shared_pool else 0
        if shared_pool and shared_toks > 0:
            pool_slots = max(1, int(class_spec.get("shared_prefix_slots", 2)))
            slot_idx = self._class_rank(cls_name, lane_id) % pool_slots
            sys_content = self._get_shared_prefix(str(shared_pool), slot_idx, shared_toks)
            body_budget = max(64, target_prompt - shared_toks - estimate_tokens(task) - 16)
            expected_cache = "shared_prefix"
        else:
            sys_content = (
                "You are a precise systems performance engineer. "
                "Answer thoroughly with concrete technical detail."
            )
            body_budget = max(40, target_prompt - estimate_tokens(task) - 16)
            expected_cache = "cold"

        context = build_technical_body(rng, body_budget, tag=tag)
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
                shared_header = self._get_shared_prefix(str(shared_pool), slot_idx, shared_toks)
                repo_budget = max(128, base_tokens - shared_toks - 60)
                repo_blob = build_technical_body(rng, repo_budget, tag=f"{session_id} repo_snapshot")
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
        )
        sess.messages.append(asst_msg)
        sess.messages.append({"role": "user", "content": f"{followup_lead}\n\n{followup_body}"})
        sess.turn = turn_num

        total_est = sum(estimate_tokens(str(m.get("content", ""))) for m in sess.messages)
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
