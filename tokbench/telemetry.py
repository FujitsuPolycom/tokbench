"""Auto-detected server telemetry sidecar (Flare Helios, vLLM, SGLang, llama.cpp).

Always optional and non-fatal: if a target server (such as KK or an external
proxy) does not expose `/metrics`, telemetry cleanly records `engine="generic"`
and never interferes with the benchmark.
"""

from __future__ import annotations

import math
import re
import threading
import time
from typing import Any

from .client import OpenAISSEClient
from .flare_diag import build_flare_triage, extract_flare_prometheus_profile

_FLARE_SENTINEL_KEYS = ("prefill_tokens", "generated_tokens", "replay_gpu_ns", "total_pages")
_PROM_LINE_RE = re.compile(
    r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?Inf|NaN)(?:\s+\d+)?$'
)
_PROM_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def flare_kv_stats(snap: dict[str, Any]) -> dict[str, float | None]:
    """Single canonical Flare KV pool calculation used across telemetry, TUI, checkpoints, and HTML.

    Helios deducts active pages, cached tail pages, AND snapshot-alias backing
    pages of cached checkpoints from `free_pages`, while `cached_pages` reports
    prefix-cache tail pages only. Therefore:
    - `allocated_pct = (total - free) / total * 100` (active + cache + snapshot aliases)
    - `cached_tail_pct = cached / total * 100` (evictable prefix-cache tail pages)
    - `free_pct = free / total * 100`
    """
    tot = int(snap.get("total_pages", 0) or 0)
    if tot <= 0:
        return {"allocated_pct": None, "cached_tail_pct": None, "free_pct": None}
    free = max(0, int(snap.get("free_pages", 0) or 0))
    cached = max(0, int(snap.get("cached_pages", 0) or 0))
    allocated = max(0, tot - free)
    return {
        "allocated_pct": round(allocated / tot * 100.0, 1),
        "cached_tail_pct": round(min(tot, cached) / tot * 100.0, 1),
        "free_pct": round(min(tot, free) / tot * 100.0, 1),
    }


def parse_prometheus_text(text: str) -> list[tuple[str, dict[str, str], float]]:
    """Zero-dep Prometheus exposition parser supporting quoted labels, timestamps, and NaN/Inf."""
    out: list[tuple[str, dict[str, str], float]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name, raw_labels, raw_val = m.group(1), m.group(2), m.group(3)
        labels: dict[str, str] = {}
        if raw_labels:
            for lm in _PROM_LABEL_RE.finditer(raw_labels):
                labels[lm.group(1)] = lm.group(2)
        try:
            val = float(raw_val)
            if math.isnan(val) or math.isinf(val):
                continue
        except ValueError:
            continue
        out.append((name, labels, val))
    return out


def _fmt_compact_count(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return f"{n:,}"


def capture_pre_run_state(client: OpenAISSEClient) -> dict[str, Any]:
    """Snapshot server activity/cache counters BEFORE any benchmark or calibration request.

    Returns a JSON-serializable dict describing whether the server started COLD
    (fresh boot, 0 prior requests/tokens, empty KV cache) or WARM (prior traffic
    or cached KV pages). Always read-only and non-fatal.
    """
    try:
        status, payload = client.get_json(f"{client.metrics_path}?format=json", timeout=2.0)
        if status == 200 and isinstance(payload, dict) and all(k in payload for k in _FLARE_SENTINEL_KEYS):
            completed = max(0, int(payload.get("completed") or 0))
            prefill_tok = max(0, int(payload.get("prefill_tokens") or 0))
            gen_tok = max(0, int(payload.get("generated_tokens") or 0))
            reused_tok = max(0, int(payload.get("reused_tokens") or 0))
            host_reused = max(0, int(payload.get("host_reused_tokens") or 0))
            host_mem_rec = max(0, int(payload.get("host_memory_records") or 0))
            host_disk_rec = max(0, int(payload.get("host_disk_records") or 0))
            total_tok = prefill_tok + gen_tok + reused_tok + host_reused
            kv = flare_kv_stats(payload)
            kv_alloc = kv.get("allocated_pct")
            kv_cached = kv.get("cached_tail_pct")
            is_cold = (
                completed == 0
                and total_tok == 0
                and (kv_cached is None or kv_cached < 1.0)
                and (kv_alloc is None or kv_alloc < 2.0)
                and host_mem_rec == 0
                and host_disk_rec == 0
            )
            if is_cold:
                state = "cold"
                detail = "fresh boot · 0 prior reqs"
            else:
                state = "warm"
                parts: list[str] = []
                if kv_cached is not None and kv_cached >= 1.0:
                    parts.append(f"{kv_cached:.0f}% KV cached")
                elif kv_alloc is not None and kv_alloc >= 2.0:
                    parts.append(f"{kv_alloc:.0f}% KV alloc")
                if total_tok > 0:
                    parts.append(f"{_fmt_compact_count(total_tok)} prior tok")
                elif completed > 0:
                    req_w = "req" if completed == 1 else "reqs"
                    parts.append(f"{completed:,} prior {req_w}")
                elif host_mem_rec > 0 or host_disk_rec > 0:
                    parts.append(f"{host_mem_rec + host_disk_rec:,} host cache recs")
                detail = " · ".join(parts) if parts else "prior server activity"
            return {
                "state": state,
                "source": "flare_metrics",
                "detail": detail,
                "prior_completed": completed,
                "prior_tokens": total_tok,
                "prior_kv_alloc_pct": kv_alloc,
                "prior_kv_cached_pct": kv_cached,
            }
    except Exception:
        pass

    try:
        status, text = client.get_text(client.metrics_path, timeout=2.0)
        if status == 200 and text:
            rows = parse_prometheus_text(text)
            if rows:
                snap = TelemetrySidecar._extract_generic_prom(rows)
                has_signal = any(
                    k in snap
                    for k in ("total_requests", "total_tokens", "prefix_cache_queries", "kv_cache_usage_ratio")
                )
                if has_signal:
                    req_n = max(0, int(round(float(snap.get("total_requests") or 0.0))))
                    tok_n = max(0, int(round(float(snap.get("total_tokens") or 0.0))))
                    pq_n = max(0, int(round(float(snap.get("prefix_cache_queries") or 0.0))))
                    kv_ratio = snap.get("kv_cache_usage_ratio")
                    kv_pct = round(float(kv_ratio) * 100.0, 1) if kv_ratio is not None else None
                    is_cold = (
                        req_n == 0
                        and tok_n == 0
                        and pq_n == 0
                        and (kv_pct is None or kv_pct < 2.0)
                    )
                    if is_cold:
                        state = "cold"
                        detail = "fresh boot · 0 prior reqs"
                    else:
                        state = "warm"
                        parts = []
                        if kv_pct is not None and kv_pct >= 2.0:
                            parts.append(f"{kv_pct:.0f}% KV used")
                        if tok_n > 0:
                            parts.append(f"{_fmt_compact_count(tok_n)} prior tok")
                        elif req_n > 0:
                            req_w = "req" if req_n == 1 else "reqs"
                            parts.append(f"{req_n:,} prior {req_w}")
                        elif pq_n > 0:
                            parts.append(f"{_fmt_compact_count(pq_n)} cache queries")
                        detail = " · ".join(parts) if parts else "prior server activity"
                    return {
                        "state": state,
                        "source": "prom_metrics",
                        "detail": detail,
                        "prior_completed": req_n if "total_requests" in snap else None,
                        "prior_tokens": tok_n if "total_tokens" in snap else None,
                        "prior_kv_alloc_pct": kv_pct,
                        "prior_kv_cached_pct": None,
                    }
    except Exception:
        pass

    return {
        "state": "unknown",
        "source": "none",
        "detail": "",
        "prior_completed": None,
        "prior_tokens": None,
        "prior_kv_alloc_pct": None,
        "prior_kv_cached_pct": None,
    }


def fetch_flare_prom_snapshot(client: OpenAISSEClient, *, timeout: float = 2.0) -> list[tuple[str, dict[str, str], float]]:
    """Fetch and parse Helios Prometheus exposition text (non-fatal)."""
    for path in (f"{client.metrics_path}?format=prometheus", client.metrics_path):
        try:
            st, txt = client.get_text(path, timeout=timeout)
            if st == 200 and txt and "flare_" in txt:
                return parse_prometheus_text(txt)
        except Exception:
            continue
    return []


def capture_post_drain_health(
    client: OpenAISSEClient,
    *,
    pre_prom: list[tuple[str, dict[str, str], float]] | None = None,
    max_wait_s: float = 2.5,
) -> dict[str, Any]:
    """Wait briefly for in-flight GPU slots to settle, then audit post-drain Helios health & leaks."""
    deadline = time.perf_counter() + max(0.0, float(max_wait_s))
    json_snap: dict[str, Any] | None = None
    while True:
        try:
            st, data = client.get_json(f"{client.metrics_path}?format=json", timeout=2.0)
            if st == 200 and isinstance(data, dict) and all(k in data for k in _FLARE_SENTINEL_KEYS):
                json_snap = data
                if int(data.get("active") or 0) == 0 and int(data.get("pending") or 0) == 0:
                    break
            else:
                break
        except Exception:
            break
        if time.perf_counter() >= deadline:
            break
        time.sleep(0.15)

    if json_snap is None:
        return {"engine_detected": "generic"}

    post_prom = fetch_flare_prom_snapshot(client, timeout=2.0)
    pre_map: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
    for name, labels, val in (pre_prom or []):
        pre_map[(name, tuple(sorted(labels.items())))] = val
    post_map: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
    for name, labels, val in post_prom:
        post_map[(name, tuple(sorted(labels.items())))] = val

    def _end_g(name: str) -> int | None:
        v = post_map.get((name, ()))
        return max(0, int(round(v))) if v is not None else None

    def _sum_delta(name: str) -> int:
        tot = 0.0
        for (mn, lt), ev in post_map.items():
            if mn != name:
                continue
            sv = pre_map.get((mn, lt), 0.0) if pre_map else 0.0
            tot += max(0.0, ev - sv)
        return max(0, int(round(tot)))

    kv = flare_kv_stats(json_snap)
    return {
        "engine_detected": "flare",
        "active": max(0, int(json_snap.get("active") or 0)),
        "pending": max(0, int(json_snap.get("pending") or 0)),
        "retiring_request_slots": _end_g("flare_retiring_request_slots"),
        "free_pages": max(0, int(json_snap.get("free_pages") or 0)),
        "cached_pages": max(0, int(json_snap.get("cached_pages") or 0)),
        "total_pages": max(0, int(json_snap.get("total_pages") or 0)),
        "page_tokens": max(0, int(json_snap.get("page_tokens") or 0)),
        "kv_allocated_pct": kv.get("allocated_pct"),
        "kv_cached_tail_pct": kv.get("cached_tail_pct"),
        "snapshot_backing_pages": _end_g("flare_snapshot_backing_pages"),
        "free_snapshots": _end_g("flare_free_snapshots"),
        "snapshot_capacity": _end_g("flare_snapshot_capacity"),
        "host_inbound_waiting": _end_g("flare_host_cache_inbound_waiting"),
        "host_fetch_failed_delta": _sum_delta("flare_host_cache_fetch_failed_total"),
        "host_store_failed_delta": _sum_delta("flare_host_cache_store_failed_total"),
        "host_abandoned_stores_delta": _sum_delta("flare_host_cache_abandoned_stores_total"),
        "kv_codec_crc_failures_delta": _sum_delta("flare_kv_codec_verification_failures_total"),
        "kv_codec_failed_windows_delta": _sum_delta("flare_kv_codec_failed_windows_total"),
        "preemptions_delta": _sum_delta("flare_preemptions_total"),
    }


def _server_root_prefix(metrics_path: str) -> str:
    if metrics_path.endswith("/metrics"):
        return metrics_path[: -len("/metrics")]
    return ""


def discover_model(client: OpenAISSEClient) -> tuple[str | None, list[str], dict[str, Any]]:
    """Query GET /v1/models (and optional server capability endpoints) for model IDs & max concurrency."""
    try:
        status, data = client.get_json(client.models_path, timeout=5.0)
        if status == 200 and isinstance(data, dict) and isinstance(data.get("data"), list):
            ids = [item.get("id") for item in data["data"] if isinstance(item, dict) and isinstance(item.get("id"), str)]
            extra: dict[str, Any] = {}
            if data["data"] and isinstance(data["data"][0], dict):
                first = data["data"][0]
                if isinstance(first.get("max_model_len"), int) and first["max_model_len"] > 0:
                    extra["max_model_len"] = first["max_model_len"]
                if isinstance(first.get("flare"), dict):
                    fl = first["flare"]
                    max_c = fl.get("max_concurrency")
                    extra.update({
                        "max_concurrency": int(max_c) if isinstance(max_c, int) and max_c > 0 else None,
                        "prefill_chunk_size": fl.get("prefill_chunk_size"),
                        "vocab_size": fl.get("vocab_size"),
                        "default_max_tokens": fl.get("default_max_tokens"),
                        "thinking_token_budget": fl.get("thinking_token_budget"),
                    })
                    if isinstance(fl.get("sampling_defaults"), dict):
                        extra["sampling_defaults"] = dict(fl["sampling_defaults"])
                    if isinstance(fl.get("sampling_ranges"), dict):
                        extra["sampling_ranges"] = dict(fl["sampling_ranges"])
                    if isinstance(fl.get("input_modalities"), list):
                        extra["input_modalities"] = [str(m) for m in fl["input_modalities"]]
                    if isinstance(fl.get("max_images_per_prompt"), int):
                        extra["max_images_per_prompt"] = int(fl["max_images_per_prompt"])
                    if extra.get("max_concurrency"):
                        extra["max_concurrency_source"] = "flare:/v1/models"

            # If server is online and didn't advertise max_concurrency in /v1/models,
            # probe llama.cpp (/props) and SGLang (/get_server_info) quickly.
            if not extra.get("max_concurrency"):
                prefix = _server_root_prefix(client.metrics_path)
                for path, key, src in (
                    (f"{prefix}/props", "total_slots", "llamacpp:/props"),
                    (f"{prefix}/get_server_info", "max_running_requests", "sglang:/get_server_info"),
                ):
                    try:
                        st_p, p_data = client.get_json(path, timeout=1.5)
                        if st_p == 200 and isinstance(p_data, dict):
                            val = p_data.get(key)
                            if isinstance(val, int) and val > 0:
                                extra["max_concurrency"] = val
                                extra["max_concurrency_source"] = src
                                break
                    except Exception:
                        continue

            return (ids[0] if ids else None), ids, extra
    except Exception:
        pass
    return None, [], {}


class TelemetrySidecar:
    """Polls server telemetry passively during warmup + steady-state window."""

    def __init__(self, client: OpenAISSEClient, *, poll_interval_s: float = 1.0, on_sample: Any = None) -> None:
        self.client = client
        self.poll_interval_s = max(0.25, poll_interval_s)
        self.on_sample = on_sample
        self.engine_detected: str = "generic"
        self.samples: list[dict[str, Any]] = []
        self.window_start_snap: dict[str, Any] | None = None
        self.window_end_snap: dict[str, Any] | None = None
        self.window_start_snap_perf: float | None = None
        self.window_end_snap_perf: float | None = None
        self.prom_start: list[tuple[str, dict[str, str], float]] = []
        self.prom_end: list[tuple[str, dict[str, str], float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0_perf: float = 0.0
        self._lock = threading.Lock()

    def probe(self) -> str:
        """Detect Flare JSON metrics or generic Prometheus metrics."""
        try:
            status, payload = self.client.get_json(f"{self.client.metrics_path}?format=json", timeout=3.0)
            if status == 200 and isinstance(payload, dict) and all(k in payload for k in _FLARE_SENTINEL_KEYS):
                self.engine_detected = "flare"
                return self.engine_detected
        except Exception:
            pass

        try:
            status, text = self.client.get_text(self.client.metrics_path, timeout=3.0)
            if status == 200 and text:
                if "flare_" in text:
                    self.engine_detected = "flare-prom"
                elif "vllm:" in text:
                    self.engine_detected = "vllm"
                elif "sglang:" in text:
                    self.engine_detected = "sglang"
                elif "llamacpp:" in text:
                    self.engine_detected = "llamacpp"
                else:
                    self.engine_detected = "prometheus"
        except Exception:
            self.engine_detected = "generic"

        return self.engine_detected

    def _fetch_one(self) -> dict[str, Any] | None:
        if self.engine_detected == "flare":
            try:
                status, data = self.client.get_json(f"{self.client.metrics_path}?format=json", timeout=1.5)
                if status == 200 and isinstance(data, dict):
                    return data
            except Exception:
                return None
        elif self.engine_detected in ("vllm", "sglang", "llamacpp", "flare-prom", "prometheus"):
            try:
                status, text = self.client.get_text(self.client.metrics_path, timeout=1.5)
                if status == 200:
                    return self._extract_generic_prom(parse_prometheus_text(text))
            except Exception:
                return None
        return None

    @staticmethod
    def _extract_generic_prom(rows: list[tuple[str, dict[str, str], float]]) -> dict[str, Any]:
        snap: dict[str, Any] = {}
        ratio_vals: list[float] = []
        cache_hit_vals: list[float] = []
        sum_wanted = {
            "vllm:num_requests_running": "running",
            "vllm:num_requests_waiting": "waiting",
            "sglang:num_running_reqs": "running",
            "sglang:num_queue_reqs": "waiting",
            "llamacpp:requests_processing": "running",
            "llamacpp:requests_deferred": "waiting",
            "vllm:gpu_prefix_cache_hits_total": "prefix_cache_hits",
            "vllm:prefix_cache_hits_total": "prefix_cache_hits",
            "vllm:gpu_prefix_cache_hits": "prefix_cache_hits",
            "vllm:gpu_prefix_cache_queries_total": "prefix_cache_queries",
            "vllm:prefix_cache_queries_total": "prefix_cache_queries",
            "vllm:gpu_prefix_cache_queries": "prefix_cache_queries",
            "vllm:prompt_tokens_total": "total_tokens",
            "vllm:generation_tokens_total": "total_tokens",
            "sglang:prompt_tokens_total": "total_tokens",
            "sglang:generation_tokens_total": "total_tokens",
            "llamacpp:prompt_tokens_total": "total_tokens",
            "llamacpp:tokens_predicted_total": "total_tokens",
            "vllm:request_success_total": "total_requests",
            "sglang:num_requests_total": "total_requests",
            "flare_completed_requests_total": "total_requests",
            "flare_prefill_tokens_total": "total_tokens",
            "flare_generated_tokens_total": "total_tokens",
        }
        ratio_wanted = {
            "vllm:gpu_cache_usage_perc",
            "vllm:kv_cache_usage_perc",
            "sglang:token_usage",
            "llamacpp:kv_cache_usage_ratio",
        }
        cache_hit_gauge_wanted = {
            "sglang:cache_hit_rate",
        }
        for name, _labels, val in rows:
            if name in sum_wanted:
                k = sum_wanted[name]
                snap[k] = snap.get(k, 0.0) + val
            elif name in ratio_wanted:
                # Normalize if exported as 0..100 vs 0..1
                ratio_vals.append(val / 100.0 if val > 1.5 else val)
            elif name in cache_hit_gauge_wanted:
                pct = val * 100.0 if val <= 1.0 else val
                cache_hit_vals.append(max(0.0, min(100.0, pct)))
        if ratio_vals:
            snap["kv_cache_usage_ratio"] = sum(ratio_vals) / len(ratio_vals)
        if cache_hit_vals:
            snap["cache_hit_pct"] = sum(cache_hit_vals) / len(cache_hit_vals)
        return snap

    def start(self, t0_perf: float) -> None:
        self._t0_perf = t0_perf
        if self.engine_detected == "generic":
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="telemetry-poller", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            snap = self._fetch_one()
            if snap is not None:
                with self._lock:
                    self.samples.append({"t_s": round(time.perf_counter() - self._t0_perf, 3), "data": snap})
                if self.on_sample is not None:
                    self.on_sample(self.engine_detected, snap)
            self._stop.wait(self.poll_interval_s)

    def mark_window_start(self) -> None:
        if self.engine_detected == "generic":
            return
        snap = self._fetch_one()
        if snap is not None:
            self.window_start_snap = snap
            self.window_start_snap_perf = time.perf_counter()
        if self.engine_detected == "flare":
            try:
                st, txt = self.client.get_text(f"{self.client.metrics_path}?format=prometheus", timeout=1.5)
                if st != 200:
                    st, txt = self.client.get_text(self.client.metrics_path, timeout=1.5)
                if st == 200:
                    self.prom_start = parse_prometheus_text(txt)
            except Exception:
                pass

    def mark_window_end(self) -> None:
        if self.engine_detected == "generic":
            return
        snap = self._fetch_one()
        if snap is not None:
            self.window_end_snap = snap
            self.window_end_snap_perf = time.perf_counter()
        if self.engine_detected == "flare":
            try:
                st, txt = self.client.get_text(f"{self.client.metrics_path}?format=prometheus", timeout=1.5)
                if st != 200:
                    st, txt = self.client.get_text(self.client.metrics_path, timeout=1.5)
                if st == 200:
                    self.prom_end = parse_prometheus_text(txt)
            except Exception:
                pass

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def summarize(
        self,
        *,
        window_seconds: float,
        target_concurrency: int,
        open_loop: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            samples = list(self.samples)

        result: dict[str, Any] = {
            "engine_detected": self.engine_detected,
            "sample_count": len(samples),
            "samples": samples,
        }
        if self.engine_detected != "flare":
            in_win = [s["data"] for s in samples if 0.0 <= s["t_s"] <= window_seconds]
            snap_pool = in_win if in_win else [d for d in (self.window_start_snap, self.window_end_snap) if d]
            if snap_pool:
                running = [d["running"] for d in snap_pool if "running" in d]
                waiting = [d["waiting"] for d in snap_pool if "waiting" in d]
                kv = [d["kv_cache_usage_ratio"] for d in snap_pool if "kv_cache_usage_ratio" in d]

                prefix_cache_hit_pct: float | None = None
                start_s = self.window_start_snap
                end_s = self.window_end_snap
                has_window_counters = (
                    start_s is not None
                    and end_s is not None
                    and "prefix_cache_hits" in start_s
                    and "prefix_cache_queries" in start_s
                    and "prefix_cache_hits" in end_s
                    and "prefix_cache_queries" in end_s
                )
                if has_window_counters:
                    d_hits = float(end_s["prefix_cache_hits"]) - float(start_s["prefix_cache_hits"])
                    d_queries = float(end_s["prefix_cache_queries"]) - float(start_s["prefix_cache_queries"])
                    if d_queries > 0 and d_hits >= 0:
                        prefix_cache_hit_pct = round(max(0.0, min(100.0, (d_hits / d_queries) * 100.0)), 1)

                if prefix_cache_hit_pct is None:
                    cache_gauges = [d["cache_hit_pct"] for d in snap_pool if "cache_hit_pct" in d]
                    if cache_gauges:
                        prefix_cache_hit_pct = round(sum(cache_gauges) / len(cache_gauges), 1)
                    elif not has_window_counters:
                        counter_snaps = [
                            d for d in snap_pool
                            if "prefix_cache_hits" in d and "prefix_cache_queries" in d
                        ]
                        if len(counter_snaps) >= 2:
                            d_hits = float(counter_snaps[-1]["prefix_cache_hits"]) - float(counter_snaps[0]["prefix_cache_hits"])
                            d_queries = float(counter_snaps[-1]["prefix_cache_queries"]) - float(counter_snaps[0]["prefix_cache_queries"])
                            if d_queries > 0 and d_hits >= 0:
                                prefix_cache_hit_pct = round(max(0.0, min(100.0, (d_hits / d_queries) * 100.0)), 1)
                        elif len(counter_snaps) == 1:
                            c_hits = float(counter_snaps[0]["prefix_cache_hits"])
                            c_queries = float(counter_snaps[0]["prefix_cache_queries"])
                            if c_queries > 0 and c_hits >= 0:
                                prefix_cache_hit_pct = round(max(0.0, min(100.0, (c_hits / c_queries) * 100.0)), 1)

                result["summary"] = {
                    "avg_running": round(sum(running) / len(running), 2) if running else None,
                    "max_running": int(round(max(running))) if running else None,
                    "avg_waiting": round(sum(waiting) / len(waiting), 2) if waiting else None,
                    "max_waiting": int(round(max(waiting))) if waiting else None,
                    "avg_kv_usage_pct": round((sum(kv) / len(kv)) * 100.0, 1) if kv else None,
                    "peak_kv_usage_pct": round(max(kv) * 100.0, 1) if kv else None,
                    "prefix_cache_hit_pct": prefix_cache_hit_pct,
                }
            return result

        start = self.window_start_snap
        end = self.window_end_snap
        if not start or not end:
            return result

        def delta(key: str) -> int:
            return max(0, int(end.get(key, 0)) - int(start.get(key, 0)))

        d_prefill = delta("prefill_tokens")
        d_gen = delta("generated_tokens")
        d_draft_steps = delta("draft_steps")
        d_verify_steps = delta("verify_steps")
        d_verif_drafts = delta("verification_drafts")
        d_verif_rounds = delta("verification_rounds")
        d_accepted = delta("accepted_drafts")
        d_completed = delta("completed")
        d_failed = delta("failed")
        d_gpu_ns = delta("replay_gpu_ns")
        d_ple_wait_ns = delta("replay_readiness_wait_ns")
        d_reused = delta("reused_tokens")
        d_host_hits = delta("host_hits")
        d_host_reused = delta("host_reused_tokens")
        d_host_in = delta("host_bytes_in")
        d_host_out = delta("host_bytes_out")

        in_win = [s["data"] for s in samples if 0.0 <= s["t_s"] <= window_seconds]
        avg_active = sum(d.get("active", 0) for d in in_win) / len(in_win) if in_win else float(end.get("active", 0))
        max_active = max((d.get("active", 0) for d in in_win), default=int(end.get("active", 0)))
        avg_pending = sum(d.get("pending", 0) for d in in_win) / len(in_win) if in_win else float(end.get("pending", 0))
        max_pending = max((d.get("pending", 0) for d in in_win), default=int(end.get("pending", 0)))

        total_pages = int(end.get("total_pages", 0))
        page_tokens = int(end.get("page_tokens", 0))
        kv_rows = [flare_kv_stats(d) for d in in_win]
        alloc_vals = [k["allocated_pct"] for k in kv_rows if k["allocated_pct"] is not None]
        cache_vals = [k["cached_tail_pct"] for k in kv_rows if k["cached_tail_pct"] is not None]
        avg_alloc_pct = sum(alloc_vals) / len(alloc_vals) if alloc_vals else flare_kv_stats(end)["allocated_pct"]
        peak_alloc_pct = max(alloc_vals) if alloc_vals else flare_kv_stats(end)["allocated_pct"]
        avg_cached_tail_pct = sum(cache_vals) / len(cache_vals) if cache_vals else flare_kv_stats(end)["cached_tail_pct"]

        actual_snap_s = (
            max(0.1, self.window_end_snap_perf - self.window_start_snap_perf)
            if (self.window_start_snap_perf is not None and self.window_end_snap_perf is not None)
            else max(0.1, window_seconds)
        )
        window_ns = actual_snap_s * 1e9
        gpu_busy_pct = min(100.0, (d_gpu_ns / window_ns) * 100.0)
        ple_wait_pct_of_gpu = (d_ple_wait_ns / d_gpu_ns) * 100.0 if d_gpu_ns > 0 else 0.0
        ple_wait_pct_of_wall = min(100.0, (d_ple_wait_ns / window_ns) * 100.0)
        draft_accept_rate = (d_accepted / d_verif_drafts) if d_verif_drafts > 0 else None
        tok_per_verif_round = (d_gen / d_verif_rounds) if d_verif_rounds > 0 else None
        avg_batch_per_step = (d_verif_rounds / d_verify_steps) if d_verify_steps > 0 else None
        total_prompt_handled = d_prefill + d_reused + d_host_reused
        prefix_reuse_pct = ((d_reused + d_host_reused) / total_prompt_handled * 100.0) if total_prompt_handled > 0 else 0.0

        decode_weight_bytes = int(end.get("decode_weight_bytes", 0))
        effective_bw_gbs = (
            (decode_weight_bytes * d_verify_steps) / (actual_snap_s * 1e9)
            if decode_weight_bytes > 0
            else None
        )

        graph_launches = _diff_prom_by_label(self.prom_start, self.prom_end, "flare_graph_launches_total")
        prom_profile = extract_flare_prometheus_profile(
            self.prom_start,
            self.prom_end,
            window_seconds=actual_snap_s,
            replay_gpu_ns=d_gpu_ns,
            replay_readiness_wait_ns=d_ple_wait_ns,
            total_kv_pages=total_pages,
            page_tokens=page_tokens,
        )

        summary = {
            "learned_drafter": bool(end.get("learned_drafter", False)),
            "snap_window_seconds": round(actual_snap_s, 3),
            "server_generated_tok_s": round(d_gen / actual_snap_s, 2),
            "server_prefill_tok_s": round(d_prefill / actual_snap_s, 2),
            "generated_tokens": d_gen,
            "prefill_tokens": d_prefill,
            "reused_tokens": d_reused,
            "host_reused_tokens": d_host_reused,
            "prefix_reuse_pct": round(prefix_reuse_pct, 1),
            "completed_requests": d_completed,
            "failed_requests": d_failed,
            "avg_active_slots": round(avg_active, 2),
            "max_active_slots": max_active,
            "avg_pending_queue": round(avg_pending, 2),
            "max_pending_queue": max_pending,
            "gpu_busy_pct": round(gpu_busy_pct, 1),
            "ple_readiness_wait_pct_of_gpu": round(ple_wait_pct_of_gpu, 2),
            "ple_readiness_wait_pct_of_wall": round(ple_wait_pct_of_wall, 2),
            "verify_steps": d_verify_steps,
            "draft_steps": d_draft_steps,
            "avg_batch_per_verify_step": round(avg_batch_per_step, 2) if avg_batch_per_step is not None else None,
            "draft_acceptance_rate": round(draft_accept_rate, 3) if draft_accept_rate is not None else None,
            "tokens_per_verify_round": round(tok_per_verif_round, 2) if tok_per_verif_round is not None else None,
            "total_kv_pages": total_pages,
            "page_tokens": page_tokens,
            "total_kv_token_capacity": total_pages * page_tokens,
            # Honest canonical KV metrics (legacy keys kept as aliases for backward compat)
            "avg_kv_allocated_pct": round(avg_alloc_pct, 1) if avg_alloc_pct is not None else None,
            "peak_kv_allocated_pct": round(peak_alloc_pct, 1) if peak_alloc_pct is not None else None,
            "avg_kv_cached_tail_pct": round(avg_cached_tail_pct, 1) if avg_cached_tail_pct is not None else None,
            "avg_kv_occupancy_pct": round(avg_alloc_pct, 1) if avg_alloc_pct is not None else None,
            "peak_kv_occupancy_pct": round(peak_alloc_pct, 1) if peak_alloc_pct is not None else None,
            "avg_cached_kv_pct": round(avg_cached_tail_pct, 1) if avg_cached_tail_pct is not None else None,
            "host_hits": d_host_hits,
            "host_mb_in": round(d_host_in / (1024 * 1024), 2),
            "host_mb_out": round(d_host_out / (1024 * 1024), 2),
            "effective_weight_bw_gbs": round(effective_bw_gbs, 1) if effective_bw_gbs is not None else None,
            "graph_launches": graph_launches,
        }
        result["summary"] = summary
        if prom_profile:
            result["prom_profile"] = prom_profile
        result["diagnostics"] = build_flare_diagnostics(
            summary,
            target_concurrency=target_concurrency,
            open_loop=open_loop,
            prom_profile=prom_profile,
        )
        return result


def _diff_prom_by_label(
    start: list[tuple[str, dict[str, str], float]],
    end: list[tuple[str, dict[str, str], float]],
    metric_name: str,
) -> dict[str, int]:
    if not start or not end:
        return {}

    def collect(rows: list[tuple[str, dict[str, str], float]]) -> dict[str, float]:
        acc: dict[str, float] = {}
        for name, labels, val in rows:
            if name != metric_name:
                continue
            key = ",".join(f"{k}={v}" for k, v in sorted(labels.items())) or "total"
            acc[key] = acc.get(key, 0.0) + val
        return acc

    s_map = collect(start)
    e_map = collect(end)
    out: dict[str, int] = {}
    for k, ev in e_map.items():
        diff = int(round(ev - s_map.get(k, 0.0)))
        if diff > 0:
            out[k] = diff
    return out


def build_flare_diagnostics(
    summary: dict[str, Any],
    *,
    target_concurrency: int,
    open_loop: bool = False,
    prom_profile: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Generate ranked actionable bottleneck findings from Flare telemetry + Prometheus profile."""
    return build_flare_triage(
        summary,
        prom_profile,
        target_concurrency=target_concurrency,
        open_loop=open_loop,
    )
