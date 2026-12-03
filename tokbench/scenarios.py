"""Built-in realistic mixed-load scenarios, C4/C8 ladders, and full-diagnostic gauntlet."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import re
from typing import Any


_TOKEN_COUNT_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*([kKmM]?)$")


def parse_token_count(raw: str | int) -> int:
    """Parse a token count from an int or string like '0', '8k', '16K', '2048', '1M'."""
    if isinstance(raw, bool):
        raise ValueError(f"Invalid token count {raw!r}: boolean values are not allowed")
    if isinstance(raw, int):
        if raw < 0:
            raise ValueError(f"Invalid token count {raw!r}: must be non-negative")
        return raw
    if not isinstance(raw, str):
        raise ValueError(f"Invalid token count {raw!r}: expected int or string")
    text = raw.strip()
    if not text:
        raise ValueError("Invalid token count '': empty string")
    if text.startswith("-"):
        raise ValueError(f"Invalid token count {raw!r}: must be non-negative")
    match = _TOKEN_COUNT_RE.match(text)
    if not match:
        raise ValueError(
            f"Invalid token count {raw!r}: expected non-negative integer with optional K/M suffix (e.g. '0', '8k', '1M')"
        )
    num_str, suffix = match.groups()
    if not suffix:
        if "." in num_str:
            raise ValueError(f"Invalid token count {raw!r}: fractional count requires a K or M suffix")
        return int(num_str)
    mult = 1024 if suffix in ("k", "K") else 1048576
    val = float(num_str) * mult
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Invalid token count {raw!r}: out of range")
    return int(round(val))


def format_context_label(tokens: int) -> str:
    """Format a context token count into a compact human label ('0K', '8K', '1M', ...)."""
    n = int(tokens)
    if n == 0:
        return "0K"
    if n > 0 and n % 1048576 == 0:
        return f"{n // 1048576}M"
    if n > 0 and n % 1024 == 0:
        return f"{n // 1024}K"
    if n >= 1000:
        s = f"{n / 1000.0:.1f}"
        if s.endswith(".0"):
            s = s[:-2]
        return f"{s}K"
    return str(n)


def _mixed_classes(w_int: int, w_agt: int, w_prf: int, w_dec: int, *, prod: bool = False) -> list[dict[str, Any]]:
    if prod:
        return [
            {
                "name": "interactive",
                "weight": w_int,
                "kind": "cold",
                "shared_prefix_pool": "assistant_policy",
                "shared_prefix_slots": 2,
                "shared_prefix_tokens": 768,
                "prompt_tokens": [900, 3200],
                "output_tokens": [120, 360],
                "think_time_ms": [150, 1100],
            },
            {
                "name": "agentic_multiturn",
                "weight": w_agt,
                "kind": "agentic_multiturn",
                "echo_assistant": True,
                "use_tools": True,
                "shared_prefix_pool": "ide_agent_v2",
                "shared_prefix_slots": 2,
                "shared_prefix_tokens": 2048,
                "prompt_tokens": [4000, 10000],
                "turn_delta_tokens": [350, 1200],
                "turns_per_session": [5, 8],
                "output_tokens": [140, 420],
                "think_time_ms": [250, 1400],
            },
            {
                "name": "heavy_prefill",
                "weight": w_prf,
                "kind": "cold",
                "prompt_tokens": [12000, 26000],
                "output_tokens": [80, 220],
                "think_time_ms": [400, 1800],
            },
            {
                "name": "long_decode",
                "weight": w_dec,
                "kind": "cold",
                "prompt_tokens": [1400, 4000],
                "output_tokens": [512, 960],
                "think_time_ms": [100, 500],
            },
        ]
    return [
        {
            "name": "interactive",
            "weight": w_int,
            "kind": "cold",
            "shared_prefix_pool": "chat_sys",
            "shared_prefix_slots": 2,
            "shared_prefix_tokens": 512,
            "prompt_tokens": [700, 2200],
            "output_tokens": [140, 320],
            "think_time_ms": [50, 400],
        },
        {
            "name": "agentic_multiturn",
            "weight": w_agt,
            "kind": "agentic_multiturn",
            "echo_assistant": True,
            "use_tools": True,
            "shared_prefix_pool": "coding_agent_tools",
            "shared_prefix_slots": 2,
            "shared_prefix_tokens": 2048,
            "prompt_tokens": [3500, 8000],
            "turn_delta_tokens": [350, 950],
            "turns_per_session": [4, 7],
            "output_tokens": [160, 380],
            "think_time_ms": [150, 750],
        },
        {
            "name": "heavy_prefill",
            "weight": w_prf,
            "kind": "cold",
            "prompt_tokens": [10000, 22000],
            "output_tokens": [96, 200],
            "think_time_ms": [300, 1000],
        },
        {
            "name": "long_decode",
            "weight": w_dec,
            "kind": "cold",
            "prompt_tokens": [1400, 3200],
            "output_tokens": [480, 850],
            "think_time_ms": [50, 250],
        },
    ]


def _agentic_coding_classes() -> list[dict[str, Any]]:
    return [
        {
            "name": "agentic_multiturn",
            "weight": 20,
            "kind": "agentic_multiturn",
            "echo_assistant": True,
            "use_tools": True,
            "shared_prefix_pool": "agentic_swarm",
            "shared_prefix_slots": 2,
            "shared_prefix_tokens": 2048,
            "prompt_tokens": [4500, 9000],
            "turn_delta_tokens": [400, 1000],
            "turns_per_session": [5, 7],
            "output_tokens": [160, 420],
            "think_time_ms": [50, 200],
        },
        {
            "name": "heavy_prefill",
            "weight": 4,
            "kind": "cold",
            "prompt_tokens": [12000, 22000],
            "output_tokens": [128, 256],
            "think_time_ms": [200, 500],
        },
    ]


SCENARIOS: dict[str, dict[str, Any]] = {
    "mixed-c32": {
        "name": "mixed-c32",
        "description": (
            "Realistic C=32 mixed serving environment: "
            "interactive chat + multi-turn prefix-reusing coding agents + heavy cold prefills + "
            "sustained long-decode streams."
        ),
        "mode": "closed-loop",
        "concurrency": 32,
        "warmup_seconds": 15.0,
        "duration_seconds": 90.0,
        "drain_seconds": 20.0,
        "stagger_seconds": 4.0,
        "temperature": 0.0,
        "classes": _mixed_classes(10, 12, 4, 6),
    },
    "chat-bot": {
        "name": "chat-bot",
        "description": (
            "Realistic multi-turn human chatbot (C=24, 4-10 turns/session, shared assistant persona prefix, "
            "real assistant reply echo, short 40-350 tok human prompts, 0.5-2s reading/typing pauses). "
            "Measures conversational TTFT, user reading speed, and real multi-turn KV prefix reuse."
        ),
        "mode": "closed-loop",
        "concurrency": 24,
        "warmup_seconds": 12.0,
        "duration_seconds": 90.0,
        "drain_seconds": 20.0,
        "stagger_seconds": 4.0,
        "temperature": 0.6,
        "classes": [
            {
                "name": "chat_multiturn",
                "weight": 24,
                "kind": "chat_multiturn",
                "echo_assistant": True,
                "shared_prefix_pool": "chatbot_persona_v1",
                "shared_prefix_slots": 2,
                "shared_prefix_tokens": 384,
                "prompt_tokens": [40, 350],
                "turn_delta_tokens": [25, 220],
                "turns_per_session": [4, 10],
                "output_tokens": [120, 420],
                "think_time_ms": [500, 2000],
                "slo_ttft_ms": 2000.0,
            },
        ],
    },
    "soak-5m": {
        "name": "soak-5m",
        "description": (
            "5-minute sustained all-in-one proving ground (30s warmup + 5m steady-state + 1m checkpoints): "
            "mixes Chat canaries, multi-turn prefix-reusing Code agents, Long reasoning streams, and "
            "24K-96K cold repo prefills to measure both peak ability and thermal/KV stability over time."
        ),
        "mode": "closed-loop",
        "concurrency": 24,
        "warmup_seconds": 30.0,
        "duration_seconds": 300.0,
        "drain_seconds": 25.0,
        "stagger_seconds": 5.0,
        "temperature": 0.0,
        "classes": [
            {
                "name": "interactive",
                "weight": 6,
                "kind": "cold",
                "skew": "log",
                "prompt_tokens": [300, 1500],
                "output_tokens": [128, 320],
                "think_time_ms": [150, 600],
            },
            {
                "name": "agentic_multiturn",
                "weight": 10,
                "kind": "agentic_multiturn",
                "echo_assistant": True,
                "use_tools": True,
                "shared_prefix_pool": "soak_org_tools",
                "shared_prefix_slots": 2,
                "shared_prefix_tokens": 2048,
                "prompt_tokens": [4000, 10000],
                "turn_delta_tokens": [400, 1200],
                "turns_per_session": [5, 8],
                "output_tokens": [160, 420],
                "think_time_ms": [100, 500],
            },
            {
                "name": "long_decode",
                "weight": 4,
                "kind": "cold",
                "prompt_tokens": [512, 2048],
                "output_tokens": [450, 768],
                "think_time_ms": [50, 250],
            },
            {
                "name": "heavy_prefill",
                "weight": 4,
                "kind": "cold",
                "skew": "log",
                "prompt_tokens": [24000, 96000],
                "output_tokens": [96, 192],
                "think_time_ms": [400, 1200],
                "slo_ttft_ms": 25000.0,
            },
        ],
    },
    "full-diagnostic": {
        "name": "full-diagnostic",
        "description": (
            "Comprehensive 7-stage dev-regression gauntlet (~5.5 min total, or pass -d 25s for fast mode): "
            "tests low-C responsiveness (C=4), raw decode ceiling (C=32), multi-turn prefix caching, "
            "prefill-vs-decode HoL isolation, full C=32 mixed load, KV pool pressure, and 32K-96K long context."
        ),
        "mode": "suite",
        "warmup_seconds": 10.0,
        "duration_seconds": 35.0,
        "drain_seconds": 12.0,
        "stagger_seconds": 2.0,
        "temperature": 0.0,
        # Top-level representative classes for scenario card summary
        "classes": _mixed_classes(10, 12, 4, 6),
        "suite_stages": [
            {
                "name": "interactive-c4",
                "axis": "Low-C Responsiveness",
                "concurrency": 4,
                "warmup_seconds": 8.0,
                "duration_seconds": 30.0,
                "drain_seconds": 10.0,
                "classes": _mixed_classes(2, 1, 0, 1)[:2] + [_mixed_classes(2, 1, 0, 1)[3]],
            },
            {
                "name": "decode-c32",
                "axis": "Raw Decode Scaling",
                "concurrency": 32,
                "warmup_seconds": 10.0,
                "duration_seconds": 35.0,
                "drain_seconds": 12.0,
                "classes": [
                    {
                        "name": "long_decode",
                        "weight": 32,
                        "kind": "cold",
                        "prompt_tokens": [512, 1024],
                        "output_tokens": [420, 600],
                        "think_time_ms": [0, 30],
                    }
                ],
            },
            {
                "name": "prefix-agentic",
                "axis": "Prefix Cache Reuse",
                "concurrency": 16,
                "warmup_seconds": 10.0,
                "duration_seconds": 40.0,
                "drain_seconds": 12.0,
                "classes": [
                    {
                        "name": "agentic_multiturn",
                        "weight": 16,
                        "kind": "agentic_multiturn",
                        "echo_assistant": True,
                        "use_tools": True,
                        "shared_prefix_pool": "gauntlet_agent",
                        "shared_prefix_slots": 2,
                        "shared_prefix_tokens": 2048,
                        "prompt_tokens": [4500, 8500],
                        "turn_delta_tokens": [300, 800],
                        "turns_per_session": [6, 8],
                        "output_tokens": [140, 280],
                        "think_time_ms": [50, 200],
                    }
                ],
            },
            {
                "name": "prefill-storm",
                "axis": "Prefill/Decode Isolation",
                "concurrency": 16,
                "warmup_seconds": 10.0,
                "duration_seconds": 35.0,
                "drain_seconds": 15.0,
                "classes": [
                    {
                        "name": "interactive",
                        "weight": 12,
                        "kind": "cold",
                        "prompt_tokens": [512, 1200],
                        "output_tokens": [220, 360],
                        "think_time_ms": [0, 60],
                    },
                    {
                        "name": "heavy_prefill",
                        "weight": 4,
                        "kind": "cold",
                        "prompt_tokens": [14000, 26000],
                        "output_tokens": [64, 128],
                        "think_time_ms": [100, 300],
                    },
                ],
            },
            {
                "name": "mixed-c32",
                "axis": "Full Mixed-Load C=32",
                "concurrency": 32,
                "warmup_seconds": 10.0,
                "duration_seconds": 45.0,
                "drain_seconds": 15.0,
                "classes": _mixed_classes(10, 12, 4, 6),
            },
            {
                "name": "kv-pressure",
                "axis": "KV & Memory Pressure",
                "concurrency": 32,
                "warmup_seconds": 10.0,
                "duration_seconds": 40.0,
                "drain_seconds": 15.0,
                "classes": [
                    {
                        "name": "agentic_multiturn",
                        "weight": 18,
                        "kind": "agentic_multiturn",
                        "echo_assistant": True,
                        "use_tools": True,
                        "shared_prefix_pool": "gauntlet_kv",
                        "shared_prefix_slots": 2,
                        "shared_prefix_tokens": 2048,
                        "prompt_tokens": [8000, 14000],
                        "turn_delta_tokens": [600, 1200],
                        "turns_per_session": [4, 6],
                        "output_tokens": [220, 420],
                        "think_time_ms": [0, 100],
                    },
                    {
                        "name": "heavy_prefill",
                        "weight": 14,
                        "kind": "cold",
                        "prompt_tokens": [10000, 18000],
                        "output_tokens": [200, 380],
                        "think_time_ms": [0, 150],
                    },
                ],
            },
            {
                "name": "long-context",
                "axis": "Long-Context 32K-96K",
                "concurrency": 16,
                "warmup_seconds": 10.0,
                "duration_seconds": 40.0,
                "drain_seconds": 20.0,
                "classes": [
                    {
                        "name": "interactive",
                        "weight": 6,
                        "kind": "cold",
                        "prompt_tokens": [1000, 2500],
                        "output_tokens": [128, 280],
                        "think_time_ms": [100, 300],
                    },
                    {
                        "name": "agentic_multiturn",
                        "weight": 6,
                        "kind": "agentic_multiturn",
                        "echo_assistant": True,
                        "use_tools": True,
                        "shared_prefix_pool": "gauntlet_long",
                        "shared_prefix_slots": 2,
                        "shared_prefix_tokens": 4096,
                        "prompt_tokens": [12000, 20000],
                        "turn_delta_tokens": [800, 1800],
                        "turns_per_session": [4, 6],
                        "output_tokens": [140, 320],
                        "think_time_ms": [100, 300],
                    },
                    {
                        "name": "heavy_prefill",
                        "weight": 4,
                        "kind": "cold",
                        "skew": "log",
                        "prompt_tokens": [32000, 96000],
                        "output_tokens": [96, 160],
                        "think_time_ms": [200, 600],
                        "slo_ttft_ms": 25000.0,
                    },
                ],
            },
        ],
    },
    "mixed-c8": {
        "name": "mixed-c8",
        "description": (
            "Moderate C=8 mixed workload (3 interactive, 3 multi-turn agents, 1 heavy prefill, "
            "1 long decode). Great sweet spot for small teams and TP1/TP2/Spark testing (pass -c N for other widths)."
        ),
        "mode": "closed-loop",
        "concurrency": 8,
        "warmup_seconds": 10.0,
        "duration_seconds": 75.0,
        "drain_seconds": 15.0,
        "stagger_seconds": 2.5,
        "temperature": 0.0,
        "classes": _mixed_classes(3, 3, 1, 1),
    },
    "decode-saturation": {
        "name": "decode-saturation",
        "description": (
            "Decode-heavy C=32 baseline (short prompts, sustained 512-token outputs). "
            "Run alongside mixed-c32 to separate raw decode/speculation ceiling from prefill interference."
        ),
        "mode": "closed-loop",
        "concurrency": 32,
        "warmup_seconds": 12.0,
        "duration_seconds": 60.0,
        "drain_seconds": 15.0,
        "stagger_seconds": 2.0,
        "temperature": 0.0,
        "classes": [
            {
                "name": "long_decode",
                "weight": 32,
                "kind": "cold",
                "prompt_tokens": [512, 1024],
                "output_tokens": [480, 640],
                "think_time_ms": [0, 20],
            },
        ],
    },
    "prefill-storm": {
        "name": "prefill-storm",
        "description": (
            "12 interactive decode lanes bombarded by 4 continuous 16K-28K cold prefill lanes. "
            "Exposes chunked prefill head-of-line blocking and decode stall freezes."
        ),
        "mode": "closed-loop",
        "concurrency": 16,
        "warmup_seconds": 12.0,
        "duration_seconds": 75.0,
        "drain_seconds": 18.0,
        "stagger_seconds": 3.0,
        "temperature": 0.0,
        "classes": [
            {
                "name": "interactive",
                "weight": 12,
                "kind": "cold",
                "prompt_tokens": [512, 1200],
                "output_tokens": [256, 400],
                "think_time_ms": [0, 50],
            },
            {
                "name": "heavy_prefill",
                "weight": 4,
                "kind": "cold",
                "prompt_tokens": [14000, 28000],
                "output_tokens": [64, 128],
                "think_time_ms": [100, 300],
            },
        ],
    },
    "agentic-coding": {
        "name": "agentic-coding",
        "description": (
            "C=24 multi-turn coding agent swarm with real assistant echo, shared 2K tool prefix, "
            "and periodic repo-scale context loads."
        ),
        "mode": "closed-loop",
        "concurrency": 24,
        "warmup_seconds": 15.0,
        "duration_seconds": 75.0,
        "drain_seconds": 18.0,
        "stagger_seconds": 3.0,
        "temperature": 0.0,
        "classes": _agentic_coding_classes(),
    },
    "agentic-open": {
        "name": "agentic-open",
        "description": (
            "Open-loop Poisson counterpart to agentic-coding (default 5.0 req/s, cap 96 in-flight; "
            "override via --rps). Measures external arrival queue buildup and tail TTFT collapse "
            "on fast multi-GPU servers."
        ),
        "mode": "open-loop",
        "concurrency": 96,
        "rps": 5.0,
        "warmup_seconds": 15.0,
        "duration_seconds": 75.0,
        "drain_seconds": 20.0,
        "stagger_seconds": 0.0,
        "temperature": 0.0,
        "classes": _agentic_coding_classes(),
    },
    "agentic-open-sweep": {
        "name": "agentic-open-sweep",
        "description": (
            "Open-loop arrival-rate sweep on the agentic-coding mix "
            "(default rps_stages=[2.0, 4.0, 6.0, 8.0], cap 96 in-flight; override via --rps-stages) "
            "to map throughput scaling vs external queueing collapse."
        ),
        "mode": "sweep",
        "rps_stages": [2.0, 4.0, 6.0, 8.0],
        "concurrency": 96,
        "warmup_seconds": 8.0,
        "duration_seconds": 25.0,
        "drain_seconds": 15.0,
        "stagger_seconds": 0.0,
        "temperature": 0.0,
        "classes": _agentic_coding_classes(),
    },
    "kv-pressure": {
        "name": "kv-pressure",
        "description": (
            "C=32 long-context pressure test (8K-16K prompts + long outputs) to test "
            "KV pool saturation, prefix eviction, and host-cache offload."
        ),
        "mode": "closed-loop",
        "concurrency": 32,
        "warmup_seconds": 15.0,
        "duration_seconds": 75.0,
        "drain_seconds": 20.0,
        "stagger_seconds": 5.0,
        "temperature": 0.0,
        "classes": [
            {
                "name": "agentic_multiturn",
                "weight": 18,
                "kind": "agentic_multiturn",
                "echo_assistant": True,
                "use_tools": True,
                "shared_prefix_pool": "kv_pressure_pool",
                "shared_prefix_slots": 2,
                "shared_prefix_tokens": 2048,
                "prompt_tokens": [8000, 14000],
                "turn_delta_tokens": [600, 1400],
                "turns_per_session": [4, 6],
                "output_tokens": [256, 480],
                "think_time_ms": [0, 100],
            },
            {
                "name": "heavy_prefill",
                "weight": 14,
                "kind": "cold",
                "prompt_tokens": [10000, 18000],
                "output_tokens": [256, 440],
                "think_time_ms": [0, 150],
            },
        ],
    },
    "long-context-mixed": {
        "name": "long-context-mixed",
        "description": (
            "C=20 long-context stress (32K-128K cold repo prefills + 12K-24K multi-turn coding agents + "
            "1K-3K interactive canary decoders). Stresses multi-chunk prefill (e.g. 16K chunks), "
            "chunked-prefill head-of-line blocking, and KV-pool eviction / host-RAM offload."
        ),
        "mode": "closed-loop",
        "concurrency": 20,
        "warmup_seconds": 15.0,
        "duration_seconds": 90.0,
        "drain_seconds": 30.0,
        "stagger_seconds": 5.0,
        "temperature": 0.0,
        "classes": [
            {
                "name": "interactive",
                "weight": 6,
                "kind": "cold",
                "prompt_tokens": [1000, 3000],
                "output_tokens": [128, 320],
                "think_time_ms": [100, 300],
            },
            {
                "name": "agentic_multiturn",
                "weight": 8,
                "kind": "agentic_multiturn",
                "echo_assistant": True,
                "use_tools": True,
                "shared_prefix_pool": "long_repo_swarm",
                "shared_prefix_slots": 2,
                "shared_prefix_tokens": 4096,
                "prompt_tokens": [12000, 24000],
                "turn_delta_tokens": [1000, 2500],
                "turns_per_session": [4, 6],
                "output_tokens": [160, 384],
                "think_time_ms": [100, 300],
            },
            {
                "name": "heavy_prefill",
                "weight": 6,
                "kind": "cold",
                "skew": "log",
                "prompt_tokens": [32000, 128000],
                "output_tokens": [96, 192],
                "think_time_ms": [200, 600],
                "slo_ttft_ms": 30000.0,
            },
        ],
    },
    "cold-heavy-mix": {
        "name": "cold-heavy-mix",
        "description": (
            "Synthetic cold-heavy mixed-load reproducer (C=16, exact 50/50 split): 8 lanes of 0%-cache "
            "150K-250K cold prefills + 8 lanes of standard multi-turn coding-agent sessions. Tweak "
            "concurrency (-c) or length (--prompt-scale) to match live traces."
        ),
        "mode": "closed-loop",
        "concurrency": 16,
        "warmup_seconds": 20.0,
        "duration_seconds": 120.0,
        "drain_seconds": 45.0,
        "stagger_seconds": 4.0,
        "temperature": 0.0,
        "classes": [
            {
                "name": "agentic_multiturn",
                "weight": 8,
                "kind": "agentic_multiturn",
                "echo_assistant": True,
                "use_tools": True,
                "shared_prefix_pool": "cold_heavy_agentic_v1",
                "shared_prefix_slots": 2,
                "shared_prefix_tokens": 2048,
                "prompt_tokens": [4500, 10000],
                "turn_delta_tokens": [400, 1200],
                "turns_per_session": [5, 8],
                "output_tokens": [150, 420],
                "think_time_ms": [150, 800],
            },
            {
                "name": "heavy_prefill",
                "weight": 8,
                "kind": "cold",
                "length_skew": "uniform",
                "prompt_tokens": [150000, 250000],
                "output_tokens": [128, 320],
                "think_time_ms": [200, 800],
                "slo_ttft_ms": 45000.0,
            },
        ],
    },
    "mixed-open": {
        "name": "mixed-open",
        "description": (
            "Open-loop Poisson arrival version of the realistic mixed workload "
            "(default 3.0 req/s, cap 96 in-flight; raise with --rps 6.0 for multi-GPU servers). "
            "Reveals true queueing collapse and queue wait."
        ),
        "mode": "open-loop",
        "concurrency": 96,
        "rps": 3.0,
        "warmup_seconds": 12.0,
        "duration_seconds": 75.0,
        "drain_seconds": 20.0,
        "stagger_seconds": 0.0,
        "temperature": 0.0,
        "classes": _mixed_classes(10, 12, 4, 6),
    },
    "sweep-quick": {
        "name": "sweep-quick",
        "description": (
            "Fast ~2.5-minute staircase concurrency sweep (C=1, 4, 8, 16, 32; 22s measured each) "
            "to map throughput scaling vs TTFT/TPOT degradation."
        ),
        "mode": "sweep",
        "stages": [1, 4, 8, 16, 32],
        "warmup_seconds": 6.0,
        "duration_seconds": 22.0,
        "drain_seconds": 10.0,
        "stagger_seconds": 1.0,
        "temperature": 0.0,
        "classes": _mixed_classes(10, 12, 4, 6),
    },
    "structured-json": {
        "name": "structured-json",
        "description": (
            "C=24 constrained-decoding workload (16 strict JSON Schema lanes + 8 interactive canary lanes) "
            "to expose CPU grammar-mask overhead, decode slowdown, and JSON schema validity rate."
        ),
        "mode": "closed-loop",
        "concurrency": 24,
        "warmup_seconds": 12.0,
        "duration_seconds": 75.0,
        "drain_seconds": 18.0,
        "stagger_seconds": 3.0,
        "temperature": 0.0,
        "classes": [
            {
                "name": "structured_json",
                "weight": 16,
                "kind": "structured_json",
                "prompt_tokens": [800, 3500],
                "output_tokens": [512, 1024],
                "think_time_ms": [50, 200],
                "slo_ttft_ms": 3000.0,
            },
            {
                "name": "interactive",
                "weight": 8,
                "kind": "cold",
                "prompt_tokens": [400, 1200],
                "output_tokens": [128, 256],
                "think_time_ms": [50, 250],
            },
        ],
    },
    "vision-mixed": {
        "name": "vision-mixed",
        "description": (
            "C=8 multimodal workload (4 deterministic synthetic-PNG vision lanes across 512x512, 768x512, "
            "and 1024x768 + 4 interactive text canary lanes) to expose vision encoder head-of-line decode stalls."
        ),
        "mode": "closed-loop",
        "concurrency": 8,
        "warmup_seconds": 10.0,
        "duration_seconds": 75.0,
        "drain_seconds": 20.0,
        "stagger_seconds": 2.5,
        "temperature": 0.0,
        "classes": [
            {
                "name": "vision",
                "weight": 4,
                "kind": "vision",
                "image_sizes": [[512, 512], [768, 512], [1024, 768]],
                "images_per_request": 1,
                "prompt_tokens": [256, 768],
                "output_tokens": [128, 320],
                "think_time_ms": [100, 400],
                "slo_ttft_ms": 6000.0,
            },
            {
                "name": "interactive",
                "weight": 4,
                "kind": "cold",
                "prompt_tokens": [400, 1400],
                "output_tokens": [128, 280],
                "think_time_ms": [50, 250],
            },
        ],
    },
    "doc-analysis": {
        "name": "doc-analysis",
        "description": (
            "C=16 one-shot cold document/TTP/report analysis mix (0% prefix reuse): "
            "log-skewed small 1.2K-5K rules/configs, medium 6K-20K incident reports, and "
            "large 22K-64K JSON/log bundles, each requesting a substantive 250-650 token summary."
        ),
        "mode": "closed-loop",
        "concurrency": 16,
        "warmup_seconds": 15.0,
        "duration_seconds": 90.0,
        "drain_seconds": 25.0,
        "stagger_seconds": 4.0,
        "temperature": 0.0,
        "classes": [
            {
                "name": "doc_small",
                "weight": 6,
                "kind": "cold",
                "length_skew": "log",
                "prompt_tokens": [1200, 5000],
                "output_tokens": [250, 480],
                "think_time_ms": [50, 200],
                "slo_ttft_ms": 3000.0,
            },
            {
                "name": "doc_medium",
                "weight": 6,
                "kind": "cold",
                "length_skew": "log",
                "prompt_tokens": [6000, 20000],
                "output_tokens": [300, 560],
                "think_time_ms": [100, 300],
                "slo_ttft_ms": 8000.0,
            },
            {
                "name": "doc_large",
                "weight": 4,
                "kind": "cold",
                "length_skew": "log",
                "prompt_tokens": [22000, 64000],
                "output_tokens": [350, 650],
                "think_time_ms": [150, 400],
                "slo_ttft_ms": 20000.0,
            },
        ],
    },
    "tool-calling": {
        "name": "tool-calling",
        "description": (
            "C=24 tool-calling & parser-integrity workload (16 OpenAI function-calling lanes + "
            "8 interactive canary lanes) to expose streaming delta.tool_calls parser bugs, "
            "argument JSON corruption, and raw tool-tag leaks."
        ),
        "mode": "closed-loop",
        "concurrency": 24,
        "warmup_seconds": 12.0,
        "duration_seconds": 75.0,
        "drain_seconds": 20.0,
        "stagger_seconds": 3.0,
        "temperature": 0.0,
        "classes": [
            {
                "name": "tool_calling",
                "weight": 16,
                "kind": "tool_calling",
                "tool_choice": "required",
                "prompt_tokens": [800, 3200],
                "output_tokens": [512, 1024],
                "think_time_ms": [50, 200],
                "slo_ttft_ms": 3000.0,
            },
            {
                "name": "interactive",
                "weight": 8,
                "kind": "cold",
                "prompt_tokens": [400, 1200],
                "output_tokens": [128, 256],
                "think_time_ms": [50, 250],
            },
        ],
    },
    "find-max": {
        "name": "find-max",
        "description": (
            "Adaptive max-goodput finder: ramps open-loop RPS up (or steps down on smaller/slower GPUs) "
            "to bracket target SLO (default 90%), then bisects to pinpoint max sustainable goodput."
        ),
        "mode": "find-max",
        "concurrency": 96,
        "rps": 1.0,
        "knee_start_rps": 1.0,
        "knee_min_rps": 0.1,
        "knee_max_rps": 64.0,
        "knee_target_slo_pct": 90.0,
        "knee_max_steps": 7,
        "warmup_seconds": 6.0,
        "duration_seconds": 20.0,
        "drain_seconds": 20.0,
        "stagger_seconds": 0.0,
        "temperature": 0.0,
        "classes": _mixed_classes(10, 12, 4, 6),
    },
    "abort-storm": {
        "name": "abort-storm",
        "description": (
            "C=24 client disconnect resilience stress (20% intentional mid-prefill & mid-decode TCP aborts "
            "mixed with Chat/Code/Docs traffic) — exposes KV page leaks, orphaned active slots, and collateral stalls."
        ),
        "mode": "closed-loop",
        "concurrency": 24,
        "warmup_seconds": 10.0,
        "duration_seconds": 60.0,
        "drain_seconds": 15.0,
        "stagger_seconds": 2.0,
        "temperature": 0.0,
        "cancel_rate": 0.20,
        "classes": _mixed_classes(8, 8, 4, 4),
    },
    "matrix-quick": {
        "name": "matrix-quick",
        "description": (
            "Pure isolated prefill + decode throughput matrix (C=1,4,8 × 0K,8K,32K contexts, 12s/cell) — "
            "fast raw speed check across single-GPU and clusters."
        ),
        "mode": "matrix",
        "concurrency": 8,
        "matrix_concurrencies": [1, 4, 8],
        "matrix_contexts": [0, 8192, 32768],
        "matrix_max_tokens": 512,
        "warmup_seconds": 3.0,
        "duration_seconds": 12.0,
        "drain_seconds": 15.0,
        "stagger_seconds": 0.5,
        "temperature": 0.0,
        "classes": [
            {
                "name": "interactive",
                "weight": 1,
                "kind": "cold",
                "prompt_tokens": [256, 256],
                "output_tokens": [512, 512],
                "think_time_ms": [0, 0],
            },
        ],
    },
    "matrix-standard": {
        "name": "matrix-standard",
        "description": (
            "Full pure prefill + decode throughput matrix (C=1,4,8,16 × 0K,8K,16K,32K,64K contexts, 15s/cell) "
            "with auto KV-cap & max-concurrency cell skipping."
        ),
        "mode": "matrix",
        "concurrency": 16,
        "matrix_concurrencies": [1, 4, 8, 16],
        "matrix_contexts": [0, 8192, 16384, 32768, 65536],
        "matrix_max_tokens": 512,
        "warmup_seconds": 4.0,
        "duration_seconds": 15.0,
        "drain_seconds": 18.0,
        "stagger_seconds": 0.5,
        "temperature": 0.0,
        "classes": [
            {
                "name": "interactive",
                "weight": 1,
                "kind": "cold",
                "prompt_tokens": [256, 256],
                "output_tokens": [512, 512],
                "think_time_ms": [0, 0],
            },
        ],
    },
    "random-mix": {
        "name": "random-mix",
        "description": (
            "Seeded variable-concurrency random assortment (takes any -c N; fluctuates active streams "
            "between C/2 and C, e.g. 4-8 at C=8): every lane rolls a fresh random workload per request "
            "(Chat, multi-turn Code, heavy cold Docs, Long decode, strict JSON, Tool calls) — repeatable with --seed."
        ),
        "mode": "closed-loop",
        "concurrency": 8,
        "min_concurrency_ratio": 0.5,
        "fluctuate_dwell_seconds": [4.0, 9.0],
        "random_class_per_request": True,
        "warmup_seconds": 12.0,
        "duration_seconds": 90.0,
        "drain_seconds": 20.0,
        "stagger_seconds": 2.0,
        "temperature": 0.0,
        "classes": [
            {
                "name": "interactive",
                "weight": 5,
                "kind": "cold",
                "length_skew": "log",
                "prompt_tokens": [300, 2200],
                "output_tokens": [96, 320],
                "think_time_ms": [80, 450],
            },
            {
                "name": "agentic_multiturn",
                "weight": 5,
                "kind": "agentic_multiturn",
                "echo_assistant": True,
                "use_tools": True,
                "shared_prefix_pool": "random_mix_agent",
                "shared_prefix_slots": 2,
                "shared_prefix_tokens": 1536,
                "prompt_tokens": [3000, 9000],
                "turn_delta_tokens": [300, 900],
                "turns_per_session": [2, 4],
                "output_tokens": [140, 380],
                "think_time_ms": [120, 600],
            },
            {
                "name": "heavy_prefill",
                "weight": 3,
                "kind": "cold",
                "length_skew": "log",
                "prompt_tokens": [12000, 48000],
                "output_tokens": [96, 256],
                "think_time_ms": [150, 600],
                "slo_ttft_ms": 15000.0,
            },
            {
                "name": "long_decode",
                "weight": 3,
                "kind": "cold",
                "length_skew": "log",
                "prompt_tokens": [800, 3000],
                "output_tokens": [420, 880],
                "think_time_ms": [80, 400],
            },
            {
                "name": "structured_json",
                "weight": 2,
                "kind": "structured_json",
                "prompt_tokens": [600, 2800],
                "output_tokens": [256, 640],
                "think_time_ms": [80, 400],
                "slo_ttft_ms": 3000.0,
            },
            {
                "name": "tool_calling",
                "weight": 2,
                "kind": "tool_calling",
                "tool_choice": "required",
                "prompt_tokens": [600, 2800],
                "output_tokens": [256, 640],
                "think_time_ms": [80, 400],
                "slo_ttft_ms": 3000.0,
            },
        ],
    },
    "stress-chaos": {
        "name": "stress-chaos",
        "description": (
            "Smart endpoint-adaptive 4-stage bug-hunter stress gauntlet (~3.5m default, auto-sizes "
            "concurrency, KV-thrash prompts, chunk boundaries, legal sampling fuzz, and vision to the server): "
            "wave-fuzz -> kv-thrash (25% aborts) -> grammar-storm -> quiet recovery + post-drain leak & canary audit."
        ),
        "mode": "suite",
        "auto_size_stress": True,
        "auto_canary": True,
        "concurrency": 24,
        "warmup_seconds": 8.0,
        "duration_seconds": 40.0,
        "drain_seconds": 12.0,
        "stagger_seconds": 1.5,
        "temperature": 0.6,
        "suite_stages": [
            {
                "name": "wave-fuzz",
                "axis": "Chaos Wave + Sampling Fuzz (auto-sized, 15% abort)",
                "concurrency": 24,
                "min_concurrency_ratio": 0.25,
                "fluctuate_dwell_seconds": [3.0, 6.0],
                "random_class_per_request": True,
                "cancel_rate": 0.15,
                "fuzz_sampling": True,
                "echo_assistant": True,
                "classes": [
                    {"name": "interactive", "weight": 2, "kind": "cold", "prompt_tokens": [64, 1536], "output_tokens": [32, 220], "think_time_ms": [0, 80]},
                    {"name": "agentic_multiturn", "weight": 2, "kind": "agentic_multiturn", "echo_assistant": True, "use_tools": True, "shared_prefix_pool": "chaos_wave_agent", "shared_prefix_slots": 2, "shared_prefix_tokens": 1536, "prompt_tokens": [2048, 6144], "turn_delta_tokens": [128, 640], "turns_per_session": [3, 5], "output_tokens": [128, 384], "think_time_ms": [50, 250]},
                    {"name": "heavy_prefill", "weight": 2, "kind": "cold", "length_skew": "log", "prompt_tokens": [6144, 24576], "output_tokens": [48, 160], "think_time_ms": [0, 150], "slo_ttft_ms": 12000.0},
                    {"name": "long_decode", "weight": 1, "kind": "cold", "prompt_tokens": [512, 3072], "output_tokens": [384, 960], "think_time_ms": [0, 80]},
                    {"name": "structured_json", "weight": 2, "kind": "structured_json", "prompt_tokens": [256, 1536], "output_tokens": [128, 320], "think_time_ms": [0, 80]},
                    {"name": "tool_calling", "weight": 2, "kind": "tool_calling", "tool_choice": "required", "prompt_tokens": [320, 1536], "output_tokens": [128, 320], "think_time_ms": [0, 80]},
                ],
            },
            {
                "name": "kv-thrash",
                "axis": "KV Saturation + Mid-Prefill Aborts (auto-sized, 25% abort)",
                "concurrency": 30,
                "cancel_rate": 0.25,
                "echo_assistant": True,
                "classes": [
                    {"name": "heavy_prefill", "weight": 3, "kind": "cold", "length_skew": "log", "prompt_tokens": [4096, 20480], "output_tokens": [64, 192], "think_time_ms": [0, 60], "slo_ttft_ms": 15000.0},
                    {"name": "agentic_multiturn", "weight": 3, "kind": "agentic_multiturn", "echo_assistant": True, "use_tools": True, "shared_prefix_pool": "chaos_thrash_agent", "shared_prefix_slots": 3, "shared_prefix_tokens": 1536, "prompt_tokens": [2048, 8192], "turn_delta_tokens": [256, 1024], "turns_per_session": [4, 6], "output_tokens": [128, 320], "think_time_ms": [20, 120]},
                    {"name": "interactive", "weight": 1, "kind": "cold", "prompt_tokens": [128, 768], "output_tokens": [64, 192], "think_time_ms": [0, 40]},
                ],
            },
            {
                "name": "grammar-storm",
                "axis": "Mixed Grammar + Tool + Heavy Prefill (auto-sized, 15% abort)",
                "concurrency": 18,
                "cancel_rate": 0.15,
                "fuzz_sampling": True,
                "classes": [
                    {"name": "structured_json", "weight": 3, "kind": "structured_json", "prompt_tokens": [256, 2048], "output_tokens": [128, 320], "think_time_ms": [0, 60]},
                    {"name": "tool_calling", "weight": 3, "kind": "tool_calling", "tool_choice": "required", "prompt_tokens": [320, 2048], "output_tokens": [128, 320], "think_time_ms": [0, 60]},
                    {"name": "interactive", "weight": 2, "kind": "cold", "prompt_tokens": [128, 1024], "output_tokens": [64, 224], "think_time_ms": [0, 60]},
                    {"name": "heavy_prefill", "weight": 2, "kind": "cold", "length_skew": "log", "prompt_tokens": [6144, 24576], "output_tokens": [48, 144], "think_time_ms": [0, 100], "slo_ttft_ms": 12000.0},
                ],
            },
            {
                "name": "recovery-check",
                "axis": "Post-Storm Quiet Recovery + Leak Audit (0% abort)",
                "concurrency": 4,
                "cancel_rate": 0.0,
                "duration_seconds": 18.0,
                "warmup_seconds": 4.0,
                "classes": [
                    {"name": "interactive", "weight": 1, "kind": "cold", "prompt_tokens": [128, 512], "output_tokens": [96, 224], "think_time_ms": [0, 50]},
                ],
            },
        ],
    },
}


SCENARIO_ALIASES: dict[str, str] = {
    "find-knee": "find-max",
    "chatbot": "chat-bot",
}

# Hidden backward-compatible CLI aliases for trimmed duplicate mixed-c* presets so
# existing scripts and commands (`--scenario mixed-c4`, `mixed-c64`, `realistic-prod`, etc.)
# continue to load with their exact concurrency & mix without cluttering the menu.
_RETIRED_MIXED_ALIASES: dict[str, dict[str, Any]] = {
    "mixed-c4": {
        "base": "mixed-c8",
        "overrides": {
            "name": "mixed-c4",
            "concurrency": 4,
            "stagger_seconds": 2.0,
            "classes": _mixed_classes(1, 1, 1, 1),
        },
    },
    "mixed-c16": {
        "base": "mixed-c32",
        "overrides": {
            "name": "mixed-c16",
            "concurrency": 16,
            "warmup_seconds": 12.0,
            "duration_seconds": 75.0,
            "drain_seconds": 18.0,
            "stagger_seconds": 3.0,
            "classes": _mixed_classes(5, 6, 2, 3),
        },
    },
    "mixed-c64": {
        "base": "mixed-c32",
        "overrides": {
            "name": "mixed-c64",
            "concurrency": 64,
            "duration_seconds": 75.0,
            "drain_seconds": 25.0,
            "stagger_seconds": 5.0,
            "classes": _mixed_classes(20, 24, 8, 12),
        },
    },
    "high-c128": {
        "base": "mixed-c32",
        "overrides": {
            "name": "high-c128",
            "concurrency": 128,
            "duration_seconds": 75.0,
            "drain_seconds": 25.0,
            "stagger_seconds": 6.0,
            "classes": _mixed_classes(40, 48, 12, 28),
        },
    },
    "realistic-prod": {
        "base": "mixed-c32",
        "overrides": {
            "name": "realistic-prod",
            "duration_seconds": 120.0,
            "drain_seconds": 25.0,
            "stagger_seconds": 5.0,
            "classes": _mixed_classes(9, 14, 4, 5, prod=True),
        },
    },
}


VALID_CLASS_KINDS: tuple[str, ...] = (
    "cold",
    "agentic_multiturn",
    "chat_multiturn",
    "vision",
    "structured_json",
    "tool_calling",
    "replay",
)


def load_scenario(name_or_path: str) -> dict[str, Any]:
    """Load a built-in scenario by name or a custom scenario JSON file."""
    resolved = SCENARIO_ALIASES.get(name_or_path, name_or_path)
    if resolved in SCENARIOS:
        return copy.deepcopy(SCENARIOS[resolved])
    if resolved in _RETIRED_MIXED_ALIASES:
        entry = _RETIRED_MIXED_ALIASES[resolved]
        spec = copy.deepcopy(SCENARIOS[entry["base"]])
        spec.update(copy.deepcopy(entry["overrides"]))
        return spec
    path = Path(name_or_path)
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        validate_scenario(data)
        return data
    known = ", ".join(sorted(SCENARIOS))
    raise ValueError(f"Unknown scenario '{name_or_path}'. Built-in scenarios: {known}")


def _validate_classes(classes: Any, ctx: str) -> None:
    if not isinstance(classes, list) or not classes:
        raise ValueError(f"{ctx} must define a non-empty 'classes' list")
    for cls in classes:
        for req_key in ("name", "weight", "prompt_tokens", "output_tokens"):
            if req_key not in cls:
                raise ValueError(f"{ctx} traffic class missing required key '{req_key}': {cls}")
        if cls["weight"] <= 0:
            raise ValueError(f"{ctx} traffic class weight must be positive: {cls['name']}")
        kind = cls.get("kind", "cold")
        if kind not in VALID_CLASS_KINDS:
            raise ValueError(
                f"{ctx} invalid kind '{kind}' for {cls['name']} (expected one of {VALID_CLASS_KINDS})"
            )
        for rng_key in ("prompt_tokens", "output_tokens"):
            bounds = cls[rng_key]
            if (
                not isinstance(bounds, (list, tuple))
                or len(bounds) != 2
                or bounds[0] <= 0
                or bounds[1] < bounds[0]
            ):
                raise ValueError(f"{ctx} invalid {rng_key} bounds for {cls['name']}: {bounds}")
        for img_key in ("image_size", "image_sizes"):
            if img_key in cls and cls[img_key] is not None:
                raw_sz = cls[img_key]
                if not isinstance(raw_sz, (list, tuple)) or not raw_sz:
                    raise ValueError(f"{ctx} invalid {img_key} for {cls['name']}: {raw_sz}")
                pairs = raw_sz if isinstance(raw_sz[0], (list, tuple)) else [raw_sz]
                for pair in pairs:
                    if (
                        not isinstance(pair, (list, tuple))
                        or len(pair) != 2
                        or int(pair[0]) <= 0
                        or int(pair[1]) <= 0
                    ):
                        raise ValueError(f"{ctx} invalid {img_key} entry for {cls['name']}: {pair}")


def validate_scenario(spec: dict[str, Any]) -> None:
    if not isinstance(spec, dict):
        raise ValueError("Scenario must be a JSON object")
    mode = spec.get("mode")
    if mode not in ("closed-loop", "open-loop", "sweep", "suite", "find-max", "find-knee", "matrix"):
        raise ValueError("Scenario 'mode' must be 'closed-loop', 'open-loop', 'sweep', 'suite', 'find-max', or 'matrix'")
    if mode == "suite":
        sstages = spec.get("suite_stages")
        if not isinstance(sstages, list) or not sstages:
            raise ValueError("Suite scenario must define non-empty 'suite_stages'")
        for st in sstages:
            if not isinstance(st, dict) or not st.get("name"):
                raise ValueError("Each suite stage must define a 'name'")
            if int(st.get("concurrency", 0)) <= 0:
                raise ValueError(f"Suite stage {st['name']} concurrency must be > 0")
            _validate_classes(st.get("classes"), f"Suite stage {st['name']}")
    else:
        _validate_classes(spec.get("classes"), "Scenario")
    if mode == "sweep":
        stages = spec.get("stages")
        rps_stages = spec.get("rps_stages")
        if rps_stages is not None:
            if not isinstance(rps_stages, list) or not rps_stages or any(float(r) <= 0 for r in rps_stages):
                raise ValueError("Open-loop sweep scenario must define non-empty positive 'rps_stages'")
            if "concurrency" in spec and int(spec["concurrency"]) <= 0:
                raise ValueError("Open-loop sweep scenario 'concurrency' must be > 0")
        elif not isinstance(stages, list) or not stages or any(int(c) <= 0 for c in stages):
            raise ValueError("Sweep scenario must define non-empty positive integer 'stages' or positive 'rps_stages'")
    if mode in ("closed-loop", "open-loop", "find-max", "find-knee") and int(spec.get("concurrency", 0)) <= 0:
        raise ValueError("Scenario 'concurrency' must be > 0")
    if mode == "open-loop" and float(spec.get("rps", 0)) <= 0:
        raise ValueError("Open-loop scenario 'rps' must be > 0")
    if mode in ("find-max", "find-knee"):
        start_rps = float(spec.get("knee_start_rps", spec.get("rps", 1.0)))
        max_rps = float(spec.get("knee_max_rps", 64.0))
        target_slo = float(spec.get("knee_target_slo_pct", 90.0))
        max_steps = int(spec.get("knee_max_steps", 7))
        if start_rps <= 0:
            raise ValueError("find-max scenario 'knee_start_rps'/'rps' must be > 0")
        if max_rps < start_rps:
            raise ValueError("find-max scenario 'knee_max_rps' must be >= 'knee_start_rps'")
        if not (0.0 < target_slo <= 100.0):
            raise ValueError("find-max scenario 'knee_target_slo_pct' must be in (0, 100]")
        if max_steps <= 0:
            raise ValueError("find-max scenario 'knee_max_steps' must be > 0")
    if mode == "matrix":
        m_concs = spec.get("matrix_concurrencies")
        if (
            not isinstance(m_concs, list)
            or not m_concs
            or any(isinstance(c, bool) or not isinstance(c, int) or c <= 0 for c in m_concs)
        ):
            raise ValueError("Matrix scenario must define non-empty positive integer 'matrix_concurrencies'")
        m_ctxs = spec.get("matrix_contexts")
        if (
            not isinstance(m_ctxs, list)
            or not m_ctxs
            or any(isinstance(ctx, bool) or not isinstance(ctx, int) or ctx < 0 for ctx in m_ctxs)
        ):
            raise ValueError("Matrix scenario must define non-empty non-negative integer 'matrix_contexts'")
        m_max_tok = spec.get("matrix_max_tokens", 512)
        if isinstance(m_max_tok, bool) or not isinstance(m_max_tok, int) or m_max_tok <= 0:
            raise ValueError("Matrix scenario 'matrix_max_tokens' must be a positive integer")
    if "cancel_rate" in spec and spec["cancel_rate"] is not None:
        try:
            cancel_rate = float(spec["cancel_rate"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Scenario 'cancel_rate' must be a number in [0.0, 0.9): {spec['cancel_rate']!r}") from exc
        if not (0.0 <= cancel_rate < 0.9):
            raise ValueError(f"Scenario 'cancel_rate' must be in [0.0, 0.9), got {cancel_rate}")
    if "min_concurrency_ratio" in spec and spec["min_concurrency_ratio"] is not None:
        try:
            ratio = float(spec["min_concurrency_ratio"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Scenario 'min_concurrency_ratio' must be in (0.0, 1.0]: {spec['min_concurrency_ratio']!r}") from exc
        if not (0.0 < ratio <= 1.0):
            raise ValueError(f"Scenario 'min_concurrency_ratio' must be in (0.0, 1.0], got {ratio}")
    if "fluctuate_dwell_seconds" in spec and spec["fluctuate_dwell_seconds"] is not None:
        dwell = spec["fluctuate_dwell_seconds"]
        if (
            not isinstance(dwell, (list, tuple))
            or len(dwell) != 2
            or float(dwell[0]) <= 0.0
            or float(dwell[1]) < float(dwell[0])
        ):
            raise ValueError(f"Scenario 'fluctuate_dwell_seconds' must be [lo, hi] with 0 < lo <= hi, got {dwell!r}")


CORE_SCENARIOS: tuple[str, ...] = (
    "mixed-c32",
    "mixed-c8",
    "chat-bot",
    "random-mix",
    "agentic-coding",
    "cold-heavy-mix",
    "find-max",
    "matrix-quick",
    "matrix-standard",
    "soak-5m",
    "doc-analysis",
)

CAPABILITY_SCENARIOS: tuple[str, ...] = (
    "stress-chaos",
    "full-diagnostic",
    "abort-storm",
    "tool-calling",
    "structured-json",
    "vision-mixed",
    "decode-saturation",
)


def get_scenario_groups() -> list[tuple[str, str, list[str]]]:
    """Return ordered (group_id, title, scenario_names) covering every built-in scenario."""
    core = [name for name in CORE_SCENARIOS if name in SCENARIOS]
    caps = [name for name in CAPABILITY_SCENARIOS if name in SCENARIOS and name not in core]
    used = set(core) | set(caps)
    more = [name for name in SCENARIOS if name not in used]
    groups: list[tuple[str, str, list[str]]] = [
        ("core", "Core Everyday", core),
        ("capabilities", "Capabilities & Resilience", caps),
    ]
    if more:
        groups.append(("more", "Sizing & Specialty Sweeps", more))
    return groups


def get_scenario_tab_names(tab: str = "core") -> list[str]:
    """Return ordered scenario names for a launcher tab ('core', 'capabilities', or 'all')."""
    groups = {gid: names for gid, _title, names in get_scenario_groups()}
    if tab == "core":
        return list(groups.get("core", []))
    if tab == "capabilities":
        return list(groups.get("capabilities", []))
    # 'all' puts Core first, then Capabilities, then Sizing & Specialty Sweeps
    ordered: list[str] = []
    for _gid, _title, names in get_scenario_groups():
        ordered.extend(names)
    return ordered


def list_scenarios_summary() -> str:
    """Return a formatted plain-text summary of all built-in scenarios grouped by category."""
    lines: list[str] = ["Built-in scenarios:\n"]
    for _gid, title, names in get_scenario_groups():
        lines.append(f"=== {title} ({len(names)}) ===\n")
        for name in names:
            spec = SCENARIOS[name]
            mode = spec["mode"]
            if mode == "suite":
                n_st = len(spec["suite_stages"])
                shape = f"{n_st}-stage diagnostic gauntlet (~{spec['duration_seconds']:.0f}s/stage)"
                classes = " → ".join(f"{s['name']}(C={s['concurrency']})" for s in spec["suite_stages"])
            elif mode in ("find-max", "find-knee"):
                lo_r = f"{float(spec.get('knee_start_rps', spec.get('rps', 1.0))):g}"
                hi_r = f"{float(spec.get('knee_max_rps', 64.0)):g}"
                slo_t = f"{float(spec.get('knee_target_slo_pct', 90.0)):g}"
                shape = f"find-max {lo_r}-{hi_r}rps, target>={slo_t}% SLO, cap={spec['concurrency']}, {spec['duration_seconds']:.0f}s/step"
                classes = ", ".join(f"{c['name']}(w={c['weight']})" for c in spec["classes"])
            elif mode == "sweep":
                if spec.get("rps_stages"):
                    cap = spec.get("concurrency", 96)
                    shape = f"open-sweep rps={spec['rps_stages']}, cap={cap}, {spec['duration_seconds']:.0f}s/stage"
                else:
                    shape = f"stages={spec['stages']}, {spec['duration_seconds']:.0f}s/stage"
                classes = ", ".join(f"{c['name']}(w={c['weight']})" for c in spec["classes"])
            elif mode == "open-loop":
                shape = f"open-loop rps={spec['rps']}, cap={spec['concurrency']}, {spec['duration_seconds']:.0f}s"
                classes = ", ".join(f"{c['name']}(w={c['weight']})" for c in spec["classes"])
            elif mode == "matrix":
                cs_str = ",".join(str(c) for c in (spec.get("matrix_concurrencies") or []))
                ctx_str = ",".join(format_context_label(int(ctx)) for ctx in (spec.get("matrix_contexts") or []))
                shape = f"matrix C={cs_str} × {ctx_str}, {spec['duration_seconds']:.0f}s/cell"
                classes = ", ".join(f"{c['name']}(w={c['weight']})" for c in spec["classes"])
            else:
                c_val = int(spec["concurrency"])
                min_r = spec.get("min_concurrency_ratio")
                if min_r is not None and float(min_r) < 1.0 and c_val > 1:
                    min_c = max(1, int(c_val * float(min_r)))
                    c_lbl = f"C={min_c}-{c_val} rand" if spec.get("random_class_per_request") else f"C={min_c}-{c_val}"
                else:
                    c_lbl = f"C={c_val} rand" if spec.get("random_class_per_request") else f"C={c_val}"
                shape = f"{c_lbl}, warmup={spec['warmup_seconds']:.0f}s + measure={spec['duration_seconds']:.0f}s"
                classes = ", ".join(f"{c['name']}(w={c['weight']})" for c in spec["classes"])
            cr = float(spec.get("cancel_rate") or 0.0)
            if cr > 0.0:
                shape = f"{shape}, abort={cr * 100:.0f}%"
            lines.append(f"  {name:<18} [{shape}]")
            lines.append(f"    {spec['description']}")
            lines.append(f"    {'Stages' if mode == 'suite' else 'Mix'}: {classes}\n")
    return "\n".join(lines)


def assign_lanes(classes: list[dict[str, Any]], concurrency: int) -> list[dict[str, Any]]:
    """Deterministically map `concurrency` lanes onto traffic classes by weight.

    Uses largest-remainder apportionment so every class with weight gets an exact
    proportional share, then interleaves classes across lane IDs so stagger ramp
    starts a balanced mix immediately.
    """
    if concurrency <= 0:
        raise ValueError("concurrency must be >= 1")
    total_w = sum(c["weight"] for c in classes)
    exact = [(c["weight"] * concurrency) / total_w for c in classes]
    counts = [int(x) for x in exact]
    remainder = concurrency - sum(counts)
    order = sorted(range(len(classes)), key=lambda i: (exact[i] - counts[i], classes[i]["weight"]), reverse=True)
    for i in order[:remainder]:
        counts[i] += 1

    # Round-robin interleave so early lanes get a representative mix even at small C.
    assigned: list[dict[str, Any]] = []
    remaining = list(counts)
    while len(assigned) < concurrency:
        for idx, cls in enumerate(classes):
            if remaining[idx] > 0:
                assigned.append(cls)
                remaining[idx] -= 1
                if len(assigned) == concurrency:
                    break
    return assigned


_MIXED_CONCURRENCY_LADDER: tuple[tuple[int, str], ...] = (
    (8, "mixed-c8"),
    (32, "mixed-c32"),
)


def select_default_mixed_scenario(max_concurrency: int | None) -> tuple[str, int | None]:
    """Pick the built-in mixed-load scenario matching a server's advertised max concurrency.

    Returns ``(scenario_name, concurrency_override)``:
    - Unknown / invalid ``max_concurrency`` -> ``("mixed-c32", None)``.
    - Caps auto-selection at ``64`` (``mixed-c32`` with ``concurrency_override=64``) so huge
      server limits (e.g. 256/1024) don't spawn hundreds of client threads on a zero-flag run.
    - ``max_concurrency <= 8`` -> ``mixed-c8`` (override only when ``< 8``).
    - ``max_concurrency > 8`` -> ``mixed-c32`` (override when ``!= 32``).
    """
    if max_concurrency is None or max_concurrency <= 0:
        return "mixed-c32", None
    capped = min(int(max_concurrency), 64)
    if capped <= 8:
        return "mixed-c8", (None if capped == 8 else capped)
    return "mixed-c32", (None if capped == 32 else capped)
