"""End-to-end tests for tokbench (zero external dependencies)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tokbench.client import normalize_endpoints
from tokbench.compare import audit_comparability, format_comparison, format_single_summary
from tokbench.corpus import DeterministicPromptFactory
from tokbench.engine import parse_duration_seconds, run_benchmark
from tokbench.report import render_html_report
from tokbench.scenarios import SCENARIOS, assign_lanes, load_scenario
from tokbench.tui import LiveMonitor, ansi_visible_len
from tokbench.tui_launcher import LaunchConfig, render_launcher_frame


class _MockServerState:
    def __init__(
        self,
        *,
        is_flare: bool,
        model_id: str,
        ttft_s: float,
        itl_s: float,
        inject_stall_s: float = 0.0,
        reject_stream_options: bool = False,
        use_reasoning_first: bool = True,
        fresh_boot: bool = False,
        flare_caps: dict[str, Any] | None = None,
        enforce_min_temperature: float | None = None,
        smart_chaos_responses: bool = False,
    ) -> None:
        self.is_flare = is_flare
        self.model_id = model_id
        self.ttft_s = ttft_s
        self.itl_s = itl_s
        self.inject_stall_s = inject_stall_s
        self.reject_stream_options = reject_stream_options
        self.use_reasoning_first = use_reasoning_first
        self.fresh_boot = fresh_boot
        self.flare_caps = flare_caps
        self.enforce_min_temperature = enforce_min_temperature
        self.smart_chaos_responses = smart_chaos_responses
        self.lock = threading.Lock()
        self.seen_temperatures: list[float] = []
        self.seen_non_stream: int = 0
        self.seen_stream: int = 0
        self.prefill_tokens = 0
        self.generated_tokens = 0
        self.completed = 0
        self.verify_steps = 0
        self.verification_rounds = 0
        self.verification_drafts = 0
        self.accepted_drafts = 0
        self.replay_gpu_ns = 0
        self.replay_readiness_wait_ns = 0
        self.reused_tokens = 0
        self.seen_prefixes: set[str] = set()
        self.active = 0


def _start_mock_server(state: _MockServerState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, _format: str, *_args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                card: dict[str, Any] = {"id": state.model_id}
                if isinstance(state.flare_caps, dict):
                    card.update(state.flare_caps)
                body = json.dumps({"object": "list", "data": [card]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if state.is_flare and self.path == "/metrics?format=json":
                with state.lock:
                    if state.fresh_boot:
                        c_pages = 0 if state.completed == 0 else min(640, max(20, state.completed * 25))
                        f_pages = max(0, 1000 - c_pages)
                        h_hits = 0 if state.completed == 0 else 2
                        h_reused = 0 if state.completed == 0 else 512
                        h_mem = 0 if state.completed == 0 else 4
                    else:
                        c_pages = 640
                        f_pages = 40
                        h_hits = 2
                        h_reused = 512
                        h_mem = 4
                    snap = {
                        "prefill_tokens": state.prefill_tokens,
                        "generated_tokens": state.generated_tokens,
                        "draft_steps": state.verify_steps * 3,
                        "verify_steps": state.verify_steps,
                        "verification_drafts": state.verification_drafts,
                        "verification_rounds": state.verification_rounds,
                        "accepted_drafts": state.accepted_drafts,
                        "draft_rounds": state.verification_rounds,
                        "active": min(state.active, 2),  # simulate admission cap below C=4
                        "pending": max(0, state.active - 2),
                        "completed": state.completed,
                        "reasoning_budget_cuts": 0,
                        "failed": 0,
                        "replay_gpu_ns": state.replay_gpu_ns,
                        "replay_readiness_wait_ns": state.replay_readiness_wait_ns,
                        "replay_readiness_samples": state.verify_steps,
                        "reused_tokens": state.reused_tokens,
                        "cached_pages": c_pages,
                        "free_pages": f_pages,
                        "total_pages": 1000,
                        "page_tokens": 64,
                        "host_hits": h_hits,
                        "host_reused_tokens": h_reused,
                        "host_memory_records": h_mem,
                        "host_disk_records": 0,
                        "host_bytes_out": 1024 * 1024 if h_mem else 0,
                        "host_bytes_in": 512 * 1024 if h_mem else 0,
                        "decode_weight_bytes": 12_000_000_000,
                        "learned_drafter": True,
                    }
                body = json.dumps(snap).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if state.is_flare and (self.path == "/metrics?format=prometheus" or self.path == "/metrics"):
                accept = (self.headers.get("Accept") or "").lower()
                if "format=prometheus" not in self.path and "text/plain" not in accept and "application/json" in accept:
                    # Mirror real Helios Accept negotiation!
                    body = json.dumps({"prefill_tokens": state.prefill_tokens}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                with state.lock:
                    txt = (
                        f'flare_graph_launches_total{{kind="decode"}} {state.verify_steps}\n'
                        f'flare_graph_launches_total{{kind="prefill"}} {state.completed}\n'
                    ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(txt)))
                self.end_headers()
                self.wfile.write(txt)
                return

            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))

            if state.reject_stream_options and "stream_options" in req:
                err = json.dumps({"error": "Unsupported field: stream_options"}).encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            req_temp = req.get("temperature")
            if req_temp is not None:
                with state.lock:
                    state.seen_temperatures.append(float(req_temp))
                if state.enforce_min_temperature is not None and float(req_temp) < state.enforce_min_temperature:
                    err = json.dumps(
                        {"error": f"temperature {req_temp} < min {state.enforce_min_temperature}"}
                    ).encode()
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

            messages = req.get("messages") or []
            total_chars = sum(len(str(m.get("content", ""))) for m in messages)
            prompt_tokens = max(32, total_chars // 4)
            prefix_key = str(messages[0].get("content", ""))[:120] if messages else ""
            with state.lock:
                cached = int(prompt_tokens * 0.65) if prefix_key in state.seen_prefixes and len(messages) > 2 else 0
                state.seen_prefixes.add(prefix_key)
                state.active += 1

            max_tokens = min(int(req.get("max_tokens", 16)), 12)
            want_stream = req.get("stream", True) is not False

            def _mock_val_for_type(t_spec: Any) -> Any:
                t_name = t_spec[0] if isinstance(t_spec, list) and t_spec else t_spec
                if t_name == "integer":
                    return 42
                if t_name == "number":
                    return 1.5
                if t_name == "boolean":
                    return True
                if t_name == "array":
                    return ["item"]
                if t_name == "object":
                    return {"k": "v"}
                return "ok"

            custom_content: str | None = None
            custom_tool_calls: list[dict[str, Any]] | None = None
            if state.smart_chaos_responses:
                last_txt = str(messages[-1].get("content", "")) if messages else ""
                if "347 * 29 + 18" in last_txt:
                    custom_content = "10081"
                elif "'sum' set to 42" in last_txt:
                    custom_content = '{"status": "ok", "sum": 42}'
                elif "len('hyperflare'[2:7])" in last_txt:
                    custom_content = "5"
                elif isinstance(req.get("response_format"), dict):
                    rf = req["response_format"]
                    sch = (rf.get("json_schema") or {}).get("schema") if isinstance(rf.get("json_schema"), dict) else None
                    if isinstance(sch, dict):
                        props = sch.get("properties") if isinstance(sch.get("properties"), dict) else {}
                        obj: dict[str, Any] = {}
                        for k in sch.get("required") or list(props.keys()):
                            ps = props.get(k) if isinstance(props.get(k), dict) else {}
                            if isinstance(ps.get("enum"), list) and ps["enum"]:
                                obj[k] = ps["enum"][0]
                            else:
                                obj[k] = _mock_val_for_type(ps.get("type"))
                        custom_content = json.dumps(obj)
                elif isinstance(req.get("tools"), list) and req["tools"]:
                    fn = (req["tools"][0] or {}).get("function") or {}
                    fname = str(fn.get("name") or "tool_fn")
                    params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
                    p_props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
                    args_obj: dict[str, Any] = {}
                    for k in params.get("required") or list(p_props.keys()):
                        ps = p_props.get(k) if isinstance(p_props.get(k), dict) else {}
                        if isinstance(ps.get("enum"), list) and ps["enum"]:
                            args_obj[k] = ps["enum"][0]
                        else:
                            args_obj[k] = _mock_val_for_type(ps.get("type"))
                    custom_tool_calls = [{
                        "index": 0,
                        "id": "call_mock_1",
                        "type": "function",
                        "function": {"name": fname, "arguments": json.dumps(args_obj)},
                    }]

            try:
                if not want_stream:
                    time.sleep(state.ttft_s)
                    msg_obj: dict[str, Any] = {"role": "assistant", "content": custom_content or "nonstream ok"}
                    if custom_tool_calls:
                        msg_obj["content"] = ""
                        msg_obj["tool_calls"] = custom_tool_calls
                    payload_ns = {
                        "id": "cmpl-test-ns",
                        "choices": [{"index": 0, "message": msg_obj, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": max(1, max_tokens),
                            "total_tokens": prompt_tokens + max(1, max_tokens),
                            "prompt_tokens_details": {"cached_tokens": cached},
                        },
                    }
                    body_ns = json.dumps(payload_ns).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body_ns)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body_ns)
                    self.wfile.flush()
                    with state.lock:
                        state.seen_non_stream += 1
                        state.prefill_tokens += max(0, prompt_tokens - cached)
                        state.reused_tokens += cached
                        state.generated_tokens += max(1, max_tokens)
                        state.completed += 1
                        state.verify_steps += max(1, max_tokens // 2)
                        state.verification_rounds += max(1, max_tokens)
                        state.verification_drafts += max(1, max_tokens) * 3
                        state.accepted_drafts += int(max(1, max_tokens) * 1.1)
                        state.replay_gpu_ns += int(45_000_000)
                        state.replay_readiness_wait_ns += int(9_000_000)
                    return

                with state.lock:
                    state.seen_stream += 1
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()

                time.sleep(state.ttft_s)
                if custom_tool_calls is not None:
                    chunk = {
                        "id": "cmpl-test",
                        "choices": [{"index": 0, "delta": {"tool_calls": custom_tool_calls}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                    fin_reason = "tool_calls"
                elif custom_content is not None:
                    chunk = {
                        "id": "cmpl-test",
                        "choices": [{"index": 0, "delta": {"content": custom_content}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                    fin_reason = "stop"
                else:
                    for idx in range(max_tokens):
                        if idx > 0:
                            if idx == 4 and state.inject_stall_s > 0:
                                time.sleep(state.inject_stall_s)
                            else:
                                time.sleep(state.itl_s)
                        if state.use_reasoning_first and idx < 2:
                            delta = {"reasoning_content": f"think{idx} "}
                        else:
                            delta = {"content": f"tok{idx} "}
                        chunk = {"id": "cmpl-test", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                        self.wfile.flush()
                    fin_reason = "length"

                final = {
                    "id": "cmpl-test",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": fin_reason}],
                }
                if req.get("stream_options", {}).get("include_usage"):
                    final["usage"] = {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": max_tokens,
                        "total_tokens": prompt_tokens + max_tokens,
                        "prompt_tokens_details": {"cached_tokens": cached},
                    }
                self.wfile.write(f"data: {json.dumps(final)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

                with state.lock:
                    state.prefill_tokens += max(0, prompt_tokens - cached)
                    state.reused_tokens += cached
                    state.generated_tokens += max_tokens
                    state.completed += 1
                    state.verify_steps += max_tokens // 2
                    state.verification_rounds += max_tokens
                    state.verification_drafts += max_tokens * 3
                    state.accepted_drafts += int(max_tokens * 1.1)  # ~36.7% acceptance
                    state.replay_gpu_ns += int(45_000_000)
                    state.replay_readiness_wait_ns += int(9_000_000)  # 20% PLE wait
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                with state.lock:
                    state.active = max(0, state.active - 1)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, f"http://127.0.0.1:{port}"


class TestTokbench(unittest.TestCase):
    def test_endpoint_normalization(self) -> None:
        self.assertEqual(
            normalize_endpoints("http://127.0.0.1:8000"),
            ("http://127.0.0.1:8000", "/v1/chat/completions", "/v1/models", "/metrics"),
        )
        self.assertEqual(
            normalize_endpoints("http://127.0.0.1:8000/v1/"),
            ("http://127.0.0.1:8000", "/v1/chat/completions", "/v1/models", "/metrics"),
        )
        self.assertEqual(
            normalize_endpoints("https://gpu.local:8443/api/v1/chat/completions"),
            ("https://gpu.local:8443", "/api/v1/chat/completions", "/api/v1/models", "/api/metrics"),
        )

    def test_deterministic_corpus_and_multiturn_prefix_preservation(self) -> None:
        scen = load_scenario("mixed-c32")
        lanes = assign_lanes(scen["classes"], 32)
        self.assertEqual(len(lanes), 32)

        f1 = DeterministicPromptFactory(seed=42, run_nonce="runA")
        f2 = DeterministicPromptFactory(seed=42, run_nonce="runA")
        f3 = DeterministicPromptFactory(seed=42, run_nonce="runB")

        agent_spec = [c for c in scen["classes"] if c["kind"] == "agentic_multiturn"][0]
        r1_t0 = f1.next_request(3, agent_spec)
        r1_t1 = f1.next_request(3, agent_spec)
        r2_t0 = f2.next_request(3, agent_spec)
        r2_t1 = f2.next_request(3, agent_spec)
        r3_t0 = f3.next_request(3, agent_spec)

        # Identical (seed, nonce) -> byte-identical messages
        self.assertEqual(r1_t0.messages, r2_t0.messages)
        self.assertEqual(r1_t1.messages, r2_t1.messages)
        # Verify shared org-wide prefix across distinct lanes in mixed-c32
        r_l0 = f1.next_request(0, agent_spec)
        r_l2 = f1.next_request(2, agent_spec)
        self.assertEqual(r_l0.messages[0]["content"], r_l2.messages[0]["content"])
        self.assertEqual(r_l0.expected_cache_mode, "shared_prefix")
        # Turn 2 strictly extends Turn 1 exact message prefix for KV prefix cache reuse
        self.assertEqual(r1_t1.messages[:2], r1_t0.messages)
        self.assertEqual(r1_t1.expected_cache_mode, "prefix_hit")
        # Different run_nonce -> cold prompt differs (prevents cross-run cache leakage)
        self.assertNotEqual(r1_t0.prompt_fingerprint, r3_t0.prompt_fingerprint)

    def test_end_to_end_flare_vs_kk_and_html_report(self) -> None:
        flare_state = _MockServerState(
            is_flare=True,
            model_id="DeepSeek-V4.1-Flash",
            ttft_s=0.06,
            itl_s=0.015,
            inject_stall_s=0.28,  # triggers >250ms stall detection
            reject_stream_options=False,
        )
        kk_state = _MockServerState(
            is_flare=False,
            model_id="DeepSeek-V4.1-Flash",
            ttft_s=0.025,
            itl_s=0.008,
            inject_stall_s=0.0,
            reject_stream_options=True,  # tests graceful fallback without stream_options
        )
        flare_srv, flare_url = _start_mock_server(flare_state)
        kk_srv, kk_url = _start_mock_server(kk_state)
        try:
            scen = load_scenario("mixed-c32")
            flare_art = run_benchmark(
                base_url=flare_url,
                scenario=scen,
                label="Flare TP4 RAM-PLE",
                hardware="4x RTX 6000 Pro",
                concurrency_override=4,
                warmup_override=0.6,
                duration_override=2.5,
                drain_override=2.0,
                prompt_scale=0.1,
                output_scale=0.1,
                seed=42,
            )
            kk_art = run_benchmark(
                base_url=kk_url,
                scenario=scen,
                label="KK TP4",
                hardware="4x RTX 6000 Pro",
                concurrency_override=4,
                warmup_override=0.6,
                duration_override=2.5,
                drain_override=2.0,
                prompt_scale=0.1,
                output_scale=0.1,
                seed=42,
            )

            # Flare assertions
            self.assertEqual(flare_art["meta"]["engine_detected"], "flare")
            self.assertEqual(flare_art["meta"]["model"], "DeepSeek-V4.1-Flash")
            fp = flare_art["primary"]
            self.assertGreater(fp["throughput"]["in_window_output_tok_s"], 10.0)
            self.assertGreater(fp["latency"]["stalls"]["gt_250ms"], 0)
            self.assertIsNotNone(fp["latency"]["ttft_ms"]["p50"])
            self.assertEqual(fp["comparability"]["errors"], 0)
            diag_areas = {d["area"] for d in fp["telemetry"]["diagnostics"]}
            self.assertIn("ram_ple_readiness", diag_areas)

            # KK assertions (generic engine + auto fallback on stream_options)
            self.assertEqual(kk_art["meta"]["engine_detected"], "generic")
            kp = kk_art["primary"]
            self.assertGreater(kp["throughput"]["in_window_output_tok_s"], fp["throughput"]["in_window_output_tok_s"])
            self.assertEqual(kp["comparability"]["errors"], 0)
            self.assertIn("estimated_chunks", kp["comparability"]["token_count_sources"])

            # Comparability audit flags estimated_tokens warning on KK
            audit = audit_comparability([flare_art, kk_art])
            self.assertTrue(any(c["check"] == "estimated_tokens" for c in audit))

            # Verify time-weighted active_requests NEVER exceeds C=4
            for pt in fp["timeline"]:
                self.assertLessEqual(pt["active_requests"], 4.1)
            # Verify Prometheus Accept fix populates graph_launches on Flare
            self.assertTrue(bool(fp["telemetry"]["summary"].get("graph_launches")))
            # Verify real assistant echo + tools worked on agentic_multiturn
            self.assertIn("Burst Gap", format_single_summary(flare_art))
            txt = format_single_summary(flare_art)
            self.assertIn("Flare Helios Internals", txt)
            cmp_md = format_comparison([flare_art, kk_art], markdown=True)
            self.assertIn("Flare TP4 RAM-PLE", cmp_md)
            self.assertIn("KK TP4", cmp_md)

            # Self-contained HTML report (zero external CDN URLs)
            html_out = render_html_report([flare_art, kk_art])
            self.assertIn("<svg", html_out)
            self.assertIn("Flare Helios Internal Diagnostics", html_out)
            self.assertNotIn("https://cdn", html_out)
            self.assertNotIn("http://cdn", html_out)

            # Verify CLI end-to-end (`compare` + `inspect` + `scenarios`)
            with tempfile.TemporaryDirectory() as td:
                p1 = Path(td) / "flare.json"
                p2 = Path(td) / "kk.json"
                ph = Path(td) / "cmp.html"
                p1.write_text(json.dumps(flare_art), encoding="utf-8")
                p2.write_text(json.dumps(kk_art), encoding="utf-8")
                proc = subprocess.run(
                    [sys.executable, str(ROOT / "tokbench.py"), "compare", str(p1), str(p2), "--html", str(ph)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=True,
                )
                self.assertIn("TOKBENCH SIDE-BY-SIDE COMPARISON", proc.stdout)
                self.assertTrue(ph.is_file() and ph.stat().st_size > 4000)
        finally:
            flare_srv.shutdown()
            kk_srv.shutdown()
            flare_srv.server_close()
            kk_srv.server_close()

    def test_open_loop_and_sweep_modes(self) -> None:
        state = _MockServerState(
            is_flare=False,
            model_id="TestModel",
            ttft_s=0.015,
            itl_s=0.005,
        )
        srv, url = _start_mock_server(state)
        try:
            open_art = run_benchmark(
                base_url=url,
                scenario=load_scenario("mixed-open"),
                concurrency_override=8,
                rps_override=6.0,
                warmup_override=0.4,
                duration_override=1.5,
                drain_override=1.5,
                prompt_scale=0.1,
                output_scale=0.1,
            )
            self.assertEqual(open_art["config"]["mode"], "open-loop")
            self.assertGreater(open_art["primary"]["comparability"]["completed_ok"], 0)
            self.assertEqual(open_art["primary"]["comparability"]["errors"], 0)

            sweep_scen = load_scenario("sweep-quick")
            sweep_scen["stages"] = [1, 3]
            sweep_art = run_benchmark(
                base_url=url,
                scenario=sweep_scen,
                warmup_override=0.3,
                duration_override=1.0,
                drain_override=1.0,
                prompt_scale=0.1,
                output_scale=0.1,
            )
            self.assertEqual(len(sweep_art["stages"]), 2)
            self.assertEqual(sweep_art["stages"][0]["stage_name"], "C=1")
            self.assertEqual(sweep_art["stages"][1]["stage_name"], "C=3")
            self.assertIn("Sweep Stages", format_single_summary(sweep_art))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_tui_live_monitor_rendering(self) -> None:
        import re

        mon = LiveMonitor(
            title="Flare DSv4 TP4",
            scenario_name="mixed-c32",
            model="DeepSeek-V4.1-Flash",
            concurrency=8,
            mode="closed-loop",
            enable_render=False,
        )
        mon.set_engine("flare")
        mon.set_phase("measure", 24.5, 75.0)
        mon.on_request_start(0, "interactive", 200, 0)
        mon.on_token(0, 45, False)
        mon.on_request_start(1, "agentic_multiturn", 300, 2)
        mon.on_token(1, 80, True)
        mon.on_request_start(2, "heavy_prefill", 128, 0)
        # Simulate a stalled lane (>250ms since last token)
        mon.on_request_start(3, "long_decode", 600, 0)
        mon.on_token(3, 120, False)
        mon.lanes[3].last_tok_perf = time.perf_counter() - 0.65
        # Simulate Helios telemetry snapshots
        mon.on_telemetry("flare", {"active": 24, "pending": 8, "total_pages": 1000, "free_pages": 120, "replay_gpu_ns": 1_000_000_000, "replay_readiness_wait_ns": 100_000_000})
        mon.telemetry_curr_t -= 1.0
        mon.on_telemetry("flare", {"active": 26, "pending": 6, "total_pages": 1000, "free_pages": 80, "replay_gpu_ns": 1_820_000_000, "replay_readiness_wait_ns": 210_000_000})

        frame = mon.render_frame(width=110, height=28)
        plain = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", frame)
        self.assertIn("TOKBENCH", plain)
        self.assertIn("MEASURE", plain)
        self.assertIn("Helios", plain)
        self.assertIn("FILL", plain)
        self.assertIn("STAL", plain)
        self.assertIn("Chat", plain)
        self.assertIn("Code", plain)
        self.assertIn("Docs", plain)
        self.assertIn("Long", plain)
        self.assertIn("FILL=prefill STAL=>250ms", plain)

        # Verify checkpoints render cleanly in the TUI
        mon.record_checkpoint({
            "index": 1,
            "label": "0s-1m",
            "at_label": "1m",
            "interval_output_tok_s": 890.5,
            "cumulative_output_tok_s": 890.5,
            "interval_ttft_p50_ms": 310.0,
            "interval_ttft_p99_ms": 1420.0,
            "interval_itl_p50_ms": 28.4,
            "interval_stalls_gt_250ms": 4,
            "kv_pct": 88.0,
        })
        frame_cp = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", mon.render_frame(width=110, height=32))
        self.assertIn("Checkpoints", frame_cp)
        self.assertIn("0s-1m", frame_cp)
        self.assertIn("890.5", frame_cp)

        # Verify strict width & height clamping down to narrow 48-col terminals
        for test_w, test_h in ((48, 22), (76, 26), (112, 32)):
            f_resp = mon.render_frame(width=test_w, height=test_h)
            f_lines = f_resp.splitlines()
            self.assertLessEqual(len(f_lines), test_h - 1)
            for ln in f_lines:
                self.assertLessEqual(ansi_visible_len(ln), test_w)

        # Verify dynamic legend for doc-analysis (DocS/DocM/DocL) and [D] Live Details drawer
        doc_sc = load_scenario("doc-analysis")
        doc_lanes = assign_lanes(doc_sc["classes"], doc_sc["concurrency"])
        mon_doc = LiveMonitor(
            title="DeepSeek-V4.1-Flash",
            scenario_name="doc-analysis",
            model="DeepSeek-V4.1-Flash",
            concurrency=doc_sc["concurrency"],
            mode=doc_sc["mode"],
            endpoint="http://192.168.0.213:8002/v1",
            enable_render=False,
            scenario_description=doc_sc["description"],
            class_specs=doc_sc["classes"],
        )
        mon_doc.set_engine("flare")
        mon_doc.set_lane_classes([c["name"] for c in doc_lanes])
        mon_doc.set_phase("measure", 45.0, 90.0)

        collapsed = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", mon_doc.render_frame(width=90, height=28))
        self.assertIn("DocS=sm-doc", collapsed)
        self.assertIn("DocM=med-doc", collapsed)
        self.assertIn("DocL=lg-doc", collapsed)
        self.assertIn("[D] Details", collapsed)
        self.assertNotIn("Live Details", collapsed)

        self.assertTrue(mon_doc.toggle_details())
        for dw, dh in ((52, 26), (90, 28)):
            expanded_raw = mon_doc.render_frame(width=dw, height=dh)
            exp_lines = expanded_raw.splitlines()
            self.assertLessEqual(len(exp_lines), dh - 1)
            for ln in exp_lines:
                self.assertLessEqual(ansi_visible_len(ln), dw)
            expanded = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", expanded_raw)
            self.assertIn("Live Details", expanded)
            self.assertIn("DocS", expanded)
            self.assertIn("DocM", expanded)
            self.assertIn("DocL", expanded)
            self.assertIn("64/297", expanded)
        self.assertFalse(mon_doc.toggle_details())

    def test_launcher_menu_and_colored_narrow_summary(self) -> None:
        cfg = LaunchConfig(action="run", base_url="http://127.0.0.1:8000", scenario="chat-bot")
        probe = {"status": "online", "engine": "flare", "model": "DeepSeek-V4.1-Flash"}
        names = list(SCENARIOS.keys())
        for test_w, test_h in ((54, 28), (104, 36)):
            frame = render_launcher_frame(
                scenario_names=names,
                selected_idx=names.index("chat-bot"),
                cfg=cfg,
                probe_state=probe,
                recent_runs=[],
                width=test_w,
                height=test_h,
            )
            f_lines = frame.splitlines()
            self.assertLessEqual(len(f_lines), test_h - 1)
            for ln in f_lines:
                self.assertLessEqual(ansi_visible_len(ln), test_w)
            plain = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", frame)
            self.assertIn("chat-bot", plain)
            self.assertIn("How it runs:", plain)
            self.assertIn("ONLINE", plain)

        # Verify colored & narrow summary formatting
        state = _MockServerState(is_flare=True, model_id="TestModel", ttft_s=0.015, itl_s=0.006)
        srv, url = _start_mock_server(state)
        try:
            art = run_benchmark(
                base_url=url,
                scenario=load_scenario("mixed-c32"),
                concurrency_override=2,
                warmup_override=0.2,
                duration_override=1.0,
                drain_override=1.0,
                prompt_scale=0.1,
                output_scale=0.1,
            )
            colored = format_single_summary(art, color=True, width=72)
            self.assertIn("\x1b[", colored)
            self.assertIn("Per-User Speed", colored)
            self.assertIn("Workload Diagnostics", colored)
            plain_sum = format_single_summary(art, color=False, width=100)
            self.assertNotIn("\x1b[", plain_sum)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_duration_parsing_and_live_checkpoints(self) -> None:
        self.assertEqual(parse_duration_seconds("90"), 90.0)
        self.assertEqual(parse_duration_seconds("45s"), 45.0)
        self.assertEqual(parse_duration_seconds("2m"), 120.0)
        self.assertEqual(parse_duration_seconds("1m30s"), 90.0)
        self.assertEqual(parse_duration_seconds("1h"), 3600.0)
        with self.assertRaises(ValueError):
            parse_duration_seconds("abc")

        state = _MockServerState(is_flare=True, model_id="TestModel", ttft_s=0.02, itl_s=0.008)
        srv, url = _start_mock_server(state)
        live_cps: list[dict[str, Any]] = []
        try:
            art = run_benchmark(
                base_url=url,
                scenario=load_scenario("mixed-c32"),
                concurrency_override=4,
                warmup_override=0.3,
                duration_override=2.4,
                drain_override=1.5,
                prompt_scale=0.1,
                output_scale=0.1,
                checkpoint_seconds=1.0,
                checkpoint_cb=live_cps.append,
            )
            self.assertGreaterEqual(len(live_cps), 2)
            cps = art["primary"]["checkpoints"]
            self.assertGreaterEqual(len(cps), 2)
            self.assertEqual(cps[0]["label"], "0s-1s")
            self.assertEqual(cps[1]["label"], "1s-2s")
            self.assertGreater(cps[0]["interval_output_tok_s"], 0)
            self.assertGreater(cps[1]["cumulative_output_tok_s"], 0)
            self.assertIn("Rolling Checkpoints", format_single_summary(art))
            self.assertIn("Rolling Checkpoints", render_html_report([art]))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_zero_flag_positional_url_cli_and_autosave(self) -> None:
        state = _MockServerState(is_flare=True, model_id="TestModel", ttft_s=0.015, itl_s=0.006)
        srv, url = _start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as td:
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "tokbench.py"),
                        url,
                        "-c", "2",
                        "--warmup", "0.2s",
                        "-d", "1.0s",
                        "--drain", "1s",
                        "--prompt-scale", "0.1",
                        "--output-scale", "0.1",
                        "--no-tui",
                    ],
                    cwd=td,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=True,
                )
                self.assertIn("TOKBENCH", proc.stdout)
                self.assertIn("Saved JSON", proc.stdout)
                runs_dir = Path(td) / "tokbench-runs"
                self.assertEqual(len(list(runs_dir.glob("*.json"))), 1)
                self.assertEqual(len(list(runs_dir.glob("*.html"))), 1)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_full_diagnostic_suite_and_c4_c8_and_audit(self) -> None:
        # Verify mixed-c4 and mixed-c8 exist with exact concurrency
        self.assertEqual(load_scenario("mixed-c4")["concurrency"], 4)
        self.assertEqual(load_scenario("mixed-c8")["concurrency"], 8)

        state = _MockServerState(is_flare=True, model_id="TestModel", ttft_s=0.015, itl_s=0.006)
        srv, url = _start_mock_server(state)
        try:
            suite_scen = load_scenario("full-diagnostic")
            # Shrink to 2 quick stages for fast unit testing
            suite_scen["suite_stages"] = suite_scen["suite_stages"][:2]
            for st in suite_scen["suite_stages"]:
                st["concurrency"] = min(st["concurrency"], 4)
            art1 = run_benchmark(
                base_url=url,
                scenario=suite_scen,
                label="main",
                warmup_override=0.2,
                duration_override=0.8,
                drain_override=1.0,
                prompt_scale=0.1,
                output_scale=0.1,
            )
            art2 = run_benchmark(
                base_url=url,
                scenario=suite_scen,
                label="dev-pr",
                warmup_override=0.2,
                duration_override=0.8,
                drain_override=1.0,
                prompt_scale=0.1,
                output_scale=0.1,
                extra_body={"top_p": 0.9},
            )
            self.assertEqual(len(art1["stages"]), 2)
            self.assertIsNotNone(art1["suite_scorecard"])
            self.assertEqual(len(art1["suite_scorecard"]), 2)
            txt = format_single_summary(art1, color=False)
            self.assertIn("Full-Diagnostic Engine Scorecard", txt)
            cmp_txt = format_comparison([art1, art2], color=False)
            self.assertIn("Stage-by-Stage Comparison", cmp_txt)
            # Audit must catch extra_body_mismatch!
            audit = audit_comparability([art1, art2])
            self.assertTrue(any(c["check"] == "extra_body_mismatch" for c in audit))
            html_out = render_html_report([art1, art2])
            self.assertIn("Full-Diagnostic Engine Scorecard", html_out)
            self.assertIn("Workload Diagnostics", html_out)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_launcher_saved_prefs_and_multi_engine_telemetry(self) -> None:
        import os
        from tokbench.client import OpenAISSEClient
        from tokbench.telemetry import TelemetrySidecar, parse_prometheus_text
        from tokbench.tui import LiveMonitor
        from tokbench.tui_launcher import load_saved_prefs, save_saved_prefs

        # 1. Saved prefs round-trip via TOKBENCH_CONFIG (and never leaks api_key)
        with tempfile.TemporaryDirectory() as td:
            cfg_file = Path(td) / "prefs.json"
            prev_env = os.environ.get("TOKBENCH_CONFIG")
            os.environ["TOKBENCH_CONFIG"] = str(cfg_file)
            try:
                self.assertEqual(load_saved_prefs(), {})
                save_saved_prefs({"last_url": "http://127.0.0.1:9001", "api_key": "secret-do-not-save"})
                loaded = load_saved_prefs()
                self.assertEqual(loaded.get("last_url"), "http://127.0.0.1:9001")
                self.assertNotIn("api_key", loaded)
            finally:
                if prev_env is None:
                    os.environ.pop("TOKBENCH_CONFIG", None)
                else:
                    os.environ["TOKBENCH_CONFIG"] = prev_env

        # 2. vLLM v0/v1 + SGLang + llama.cpp Prometheus parsing & summaries
        vllm_start = "\n".join([
            "vllm:num_requests_running{model=\"m\"} 16",
            "vllm:num_requests_waiting{model=\"m\"} 2",
            "vllm:kv_cache_usage_perc{model=\"m\"} 0.72",
            "vllm:prefix_cache_hits_total{model=\"m\"} 100",
            "vllm:prefix_cache_queries_total{model=\"m\"} 200",
        ])
        vllm_end = "\n".join([
            "vllm:num_requests_running{model=\"m\"} 24",
            "vllm:num_requests_waiting{model=\"m\"} 0",
            "vllm:kv_cache_usage_perc{model=\"m\"} 0.84",
            "vllm:prefix_cache_hits_total{model=\"m\"} 250",
            "vllm:prefix_cache_queries_total{model=\"m\"} 400",
        ])
        s0 = TelemetrySidecar._extract_generic_prom(parse_prometheus_text(vllm_start))
        s1 = TelemetrySidecar._extract_generic_prom(parse_prometheus_text(vllm_end))
        side = TelemetrySidecar(OpenAISSEClient("http://127.0.0.1:8000"))
        side.engine_detected = "vllm"
        side.window_start_snap = s0
        side.window_end_snap = s1
        side.samples = [{"t_s": 1.0, "data": s0}, {"t_s": 2.0, "data": s1}]
        v_sum = side.summarize(window_seconds=5.0, target_concurrency=24)["summary"]
        self.assertEqual(v_sum["max_running"], 24)
        self.assertEqual(v_sum["max_waiting"], 2)
        self.assertAlmostEqual(v_sum["peak_kv_usage_pct"], 84.0, places=1)
        # Window delta: (250-100)/(400-200) = 75.0%
        self.assertAlmostEqual(v_sum["prefix_cache_hit_pct"], 75.0, places=1)

        # SGLang gauge cache_hit_rate + llama.cpp kv_cache_usage_ratio
        sg_snap = TelemetrySidecar._extract_generic_prom(parse_prometheus_text(
            "sglang:num_running_reqs 12\nsglang:num_queue_reqs 1\nsglang:token_usage 0.65\nsglang:cache_hit_rate 0.55\n"
        ))
        self.assertAlmostEqual(sg_snap["cache_hit_pct"], 55.0, places=1)
        lc_snap = TelemetrySidecar._extract_generic_prom(parse_prometheus_text(
            "llamacpp:requests_processing 4\nllamacpp:requests_deferred 0\nllamacpp:kv_cache_usage_ratio 0.48\n"
        ))
        self.assertAlmostEqual(lc_snap["kv_cache_usage_ratio"], 0.48, places=2)

        # 3. LiveMonitor renders vLLM/SGLang strip cleanly at 48, 72, and 110 cols
        mon = LiveMonitor(title="vLLM", model="m", scenario_name="mixed-c16", mode="closed-loop", concurrency=16)
        mon.on_telemetry("vllm", s0)
        mon.on_telemetry("vllm", s1)
        for w in (48, 72, 110):
            frame = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", mon.render_frame(width=w, height=24))
            self.assertIn("vLLM", frame)
            for ln in frame.splitlines():
                self.assertLessEqual(len(ln), w)

    def test_baseline_and_fail_on_regression_gate(self) -> None:
        from tokbench.compare import (
            evaluate_regression,
            format_baseline_delta,
            parse_regression_threshold,
        )

        self.assertAlmostEqual(parse_regression_threshold("5%"), 5.0)
        self.assertAlmostEqual(parse_regression_threshold("7.5"), 7.5)
        with self.assertRaises(ValueError):
            parse_regression_threshold("0%")
        with self.assertRaises(ValueError):
            parse_regression_threshold("-2")

        state = _MockServerState(is_flare=True, model_id="TestModel", ttft_s=0.015, itl_s=0.006)
        srv, url = _start_mock_server(state)
        try:
            art_base = run_benchmark(
                base_url=url,
                scenario=load_scenario("mixed-c4"),
                label="main",
                warmup_override=0.2,
                duration_override=0.8,
                drain_override=1.0,
                prompt_scale=0.1,
                output_scale=0.1,
            )
            # Construct a clean copy (passes) and a regressed copy (-20% decode, +40% TTFT p99)
            art_ok = json.loads(json.dumps(art_base))
            art_ok["meta"]["label"] = "cand-ok"
            art_bad = json.loads(json.dumps(art_base))
            art_bad["meta"]["label"] = "cand-regressed"
            art_bad["primary"]["throughput"]["in_window_output_tok_s"] *= 0.80
            if art_bad["primary"]["latency"]["ttft_ms"]["p99"] is not None:
                art_bad["primary"]["latency"]["ttft_ms"]["p99"] *= 1.40

            res_ok = evaluate_regression(art_base, art_ok, max_regression_pct=5.0)
            self.assertTrue(res_ok["passed"])
            res_bad = evaluate_regression(art_base, art_bad, max_regression_pct=5.0)
            self.assertFalse(res_bad["passed"])
            self.assertTrue(len(res_bad["failures"]) >= 1)

            delta_txt, passed_bad = format_baseline_delta(art_base, art_bad, max_regression_pct=5.0, color=False)
            self.assertFalse(passed_bad)
            self.assertIn("FAIL", delta_txt)

            # Verify non-Flare vLLM Internals rendering in format_single_summary
            art_vllm = json.loads(json.dumps(art_base))
            art_vllm["meta"]["engine_detected"] = "vllm"
            art_vllm["primary"]["telemetry"] = {
                "engine_detected": "vllm",
                "sample_count": 4,
                "summary": {
                    "avg_running": 15.5,
                    "max_running": 16,
                    "avg_waiting": 0.5,
                    "max_waiting": 2,
                    "avg_kv_usage_pct": 74.2,
                    "peak_kv_usage_pct": 81.0,
                    "prefix_cache_hit_pct": 62.5,
                },
            }
            v_txt = format_single_summary(art_vllm, color=False)
            self.assertIn("vLLM Internals", v_txt)
            self.assertIn("62.5%", v_txt)

            # CLI compare --fail-on-regression returns 0 on pass and 1 on failure
            with tempfile.TemporaryDirectory() as td:
                p_base = Path(td) / "base.json"
                p_ok = Path(td) / "ok.json"
                p_bad = Path(td) / "bad.json"
                p_base.write_text(json.dumps(art_base), encoding="utf-8")
                p_ok.write_text(json.dumps(art_ok), encoding="utf-8")
                p_bad.write_text(json.dumps(art_bad), encoding="utf-8")

                proc_ok = subprocess.run(
                    [sys.executable, str(ROOT / "tokbench.py"), "compare", str(p_base), str(p_ok), "--fail-on-regression", "5%", "--no-color"],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
                )
                self.assertEqual(proc_ok.returncode, 0, proc_ok.stdout + proc_ok.stderr)
                self.assertIn("PASS", proc_ok.stdout)

                proc_bad = subprocess.run(
                    [sys.executable, str(ROOT / "tokbench.py"), "compare", str(p_base), str(p_bad), "--fail-on-regression", "5%", "--no-color"],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
                )
                self.assertEqual(proc_bad.returncode, 1, proc_bad.stdout + proc_bad.stderr)
                self.assertIn("FAIL", proc_bad.stdout)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_http_keep_alive_reuse_and_stale_reconnect(self) -> None:
        from tokbench.client import OpenAISSEClient
        from tokbench.corpus import GeneratedRequest

        ports_seen: list[int] = []
        drop_next = [False]

        class KeepAliveChunkedHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                ports_seen.append(self.client_address[1])
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if drop_next[0]:
                    drop_next[0] = False
                    self.close_connection = True
                    return  # forcibly drop connection before status line
                chunks = [
                    b'data: {"choices":[{"index":0,"delta":{"content":"hello "}}]}\n\n',
                    b'data: {"choices":[{"index":0,"delta":{"content":"world"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2}}\n\n',
                    b"data: [DONE]\n\n",
                ]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                for c in chunks:
                    self.wfile.write(f"{len(c):x}\r\n".encode("ascii") + c + b"\r\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), KeepAliveChunkedHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        client = OpenAISSEClient(f"http://127.0.0.1:{srv.server_port}", keep_alive=True, timeout_seconds=5.0)
        try:
            cancel = threading.Event()
            req = GeneratedRequest(
                request_id="r1",
                traffic_class="interactive",
                lane_id=0,
                turn_index=0,
                session_id="s0",
                expected_cache_mode="cold",
                target_prompt_tokens=10,
                max_tokens=8,
                messages=[{"role": "user", "content": "hi"}],
            )
            r1 = client.send_streaming("m", req, cancel_event=cancel)
            r2 = client.send_streaming("m", req, cancel_event=cancel)
            self.assertEqual(r1.status, "ok", r1.error_message)
            self.assertEqual(r2.status, "ok", r2.error_message)
            # Same TCP client port proves HTTP/1.1 keep-alive connection was reused!
            self.assertEqual(ports_seen[0], ports_seen[1])

            # Server drops idle connection on next request -> transparent reconnect & retry succeeds
            drop_next[0] = True
            r3 = client.send_streaming("m", req, cancel_event=cancel)
            self.assertEqual(r3.status, "ok", r3.error_message)
            self.assertNotEqual(ports_seen[-1], ports_seen[0])
        finally:
            client.close()
            srv.shutdown()
            srv.server_close()

    def test_slo_policy_repeats_discard_first_and_drift(self) -> None:
        from tokbench.engine import aggregate_stage, build_client_diagnostics

        state = _MockServerState(is_flare=True, model_id="TestModel", ttft_s=0.015, itl_s=0.006)
        srv, url = _start_mock_server(state)
        try:
            art = run_benchmark(
                base_url=url,
                scenario=load_scenario("mixed-c4"),
                label="warm-ab",
                hardware="4x RTX 6000 Pro",
                notes="flare run --ple-ram-gb 64",
                warmup_override=0.2,
                duration_override=0.7,
                drain_override=1.0,
                prompt_scale=0.1,
                output_scale=0.1,
                repeats=2,
                discard_first=True,
            )
            # 1. Active SLO policy present in JSON config & primary stage
            slo_pol = art["config"].get("slo_policy")
            self.assertIsNotNone(slo_pol)
            self.assertIn("usr>=15/s", slo_pol["summary"])
            self.assertEqual(art["primary"]["slo_policy"]["summary"], slo_pol["summary"])

            # 2. Multi-repeat metadata with discarded Run 1 + median/min/max aggregate
            rep = art.get("repeats")
            self.assertIsNotNone(rep)
            self.assertEqual(rep["count"], 2)
            self.assertTrue(rep["discarded_first"])
            self.assertIsNotNone(rep["discarded_summary"])
            self.assertEqual(len(rep["trials"]), 2)
            self.assertIn("median", rep["aggregate"]["output_tok_s"])

            # 3. Terminal summary card & Markdown compare include SLO rule, notes/hardware, and repeats
            summary_txt = format_single_summary(art, color=False, width=100)
            self.assertIn("SLO:", summary_txt)
            self.assertIn("4x RTX 6000 Pro", summary_txt)
            self.assertIn("flare run --ple-ram-gb 64", summary_txt)
            self.assertIn("Multi-Repeat", summary_txt)
            self.assertIn("Discarded Run 1", summary_txt)

            cmp_md = format_comparison([art, art], markdown=True)
            self.assertIn("SLO:", cmp_md)
            self.assertIn("Repeats", cmp_md)

            # 4. HTML report renders SLO rule, notes/hardware, and Multi-Repeat Summary
            html_out = render_html_report([art])
            self.assertIn("usr&gt;=15/s", html_out)
            self.assertIn("4x RTX 6000 Pro", html_out)
            self.assertIn("Multi-Repeat Summary", html_out)
            self.assertIn("Discarded cold Run 1", html_out)

            # 5. Cold-cache drift diagnostic triggers on PLE wait or throughput shift
            diags = build_client_diagnostics(
                by_class={},
                stalls={"gt_250ms": 0, "gt_1000ms": 0, "pct_decode_time_stalled_gt_250ms": 0.0},
                comparability={
                    "completed_ok": 20,
                    "errors": 0,
                    "error_rate_pct": 0.0,
                    "cancelled_at_shutdown": 0,
                    "early_eos_pct": 0.0,
                    "half_window_drift": {
                        "first_half_output_tok_s": 1000.0,
                        "second_half_output_tok_s": 1220.0,
                        "throughput_shift_pct": 22.0,
                        "first_half_ple_wait_pct": 5.7,
                        "second_half_ple_wait_pct": 3.1,
                        "ple_wait_shift_pp": -2.6,
                    },
                },
                user_tok_s={"p10": 35.0, "p50": 45.0},
                slo_goodput_pct=100.0,
                window_seconds=60.0,
            )
            self.assertTrue(any(d["area"] == "cold_cache_drift" for d in diags))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_agentic_open_sweep_and_long_context_mixed(self) -> None:
        # 1. Verify scenarios CLI runs cleanly across all 16 built-in scenarios (incl. rps_stages)
        proc = subprocess.run(
            [sys.executable, str(ROOT / "tokbench.py"), "scenarios"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("agentic-open", proc.stdout)
        self.assertIn("agentic-open-sweep", proc.stdout)
        self.assertIn("long-context-mixed", proc.stdout)
        self.assertIn("cold-heavy-mix", proc.stdout)

        # 2. Verify long-context-mixed covers 32K-128K prompts and custom 30s heavy_prefill SLO
        lc = load_scenario("long-context-mixed")
        hp = next(c for c in lc["classes"] if c["name"] == "heavy_prefill")
        self.assertEqual(hp["prompt_tokens"], [32000, 128000])
        self.assertEqual(hp["slo_ttft_ms"], 30000.0)

        # 2b. Verify cold-heavy-mix exact 50/50 C=16 split and cold 150K-250K prompt generation
        ch = load_scenario("cold-heavy-mix")
        self.assertEqual(ch["concurrency"], 16)
        ch_lanes = assign_lanes(ch["classes"], ch["concurrency"])
        self.assertEqual(sum(1 for c in ch_lanes if c["name"] == "agentic_multiturn"), 8)
        self.assertEqual(sum(1 for c in ch_lanes if c["name"] == "heavy_prefill"), 8)
        ch_hp = next(c for c in ch["classes"] if c["name"] == "heavy_prefill")
        self.assertEqual(ch_hp["prompt_tokens"], [150000, 250000])
        self.assertEqual(ch_hp["slo_ttft_ms"], 45000.0)
        factory = DeterministicPromptFactory(seed=42, run_nonce="coldheavytest", prompt_scale=0.05)
        r0 = factory.next_request(0, ch_hp)
        r1 = factory.next_request(0, ch_hp)
        self.assertEqual(r0.expected_cache_mode, "cold")
        self.assertEqual(r1.expected_cache_mode, "cold")
        self.assertNotEqual(r0.prompt_fingerprint, r1.prompt_fingerprint)
        self.assertIn("coldheavytest-heavy_prefill-l0-s0", r0.messages[1]["content"])
        self.assertIn("coldheavytest-heavy_prefill-l0-s1", r1.messages[1]["content"])

        # 3. Run agentic-open-sweep with custom rps_stages against mock server
        state = _MockServerState(is_flare=False, model_id="TestModel", ttft_s=0.01, itl_s=0.005)
        srv, url = _start_mock_server(state)
        try:
            art = run_benchmark(
                base_url=url,
                scenario=load_scenario("agentic-open-sweep"),
                label="open-sweep",
                rps_stages_override=[6.0, 10.0],
                concurrency_override=8,
                warmup_override=0.15,
                duration_override=0.7,
                drain_override=1.0,
                prompt_scale=0.05,
                output_scale=0.1,
            )
            self.assertEqual([s["stage_name"] for s in art["stages"]], ["6rps", "10rps"])
            self.assertIsNotNone(art["primary"].get("open_loop"))
            txt = format_single_summary(art, color=False)
            self.assertIn("Open-Loop", txt)
            html_out = render_html_report([art])
            self.assertIn("Queue wait p50", html_out)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_auto_select_mixed_scenario_from_server_capabilities(self) -> None:
        from tokbench.client import OpenAISSEClient
        from tokbench.scenarios import select_default_mixed_scenario
        from tokbench.telemetry import discover_model

        # 1. Pure ladder mapping checks (2-tier mixed-c8 / mixed-c32 ladder)
        self.assertEqual(select_default_mixed_scenario(None), ("mixed-c32", None))
        self.assertEqual(select_default_mixed_scenario(4), ("mixed-c8", 4))
        self.assertEqual(select_default_mixed_scenario(8), ("mixed-c8", None))
        self.assertEqual(select_default_mixed_scenario(16), ("mixed-c32", 16))
        self.assertEqual(select_default_mixed_scenario(24), ("mixed-c32", 24))
        self.assertEqual(select_default_mixed_scenario(32), ("mixed-c32", None))
        self.assertEqual(select_default_mixed_scenario(64), ("mixed-c32", 64))
        self.assertEqual(select_default_mixed_scenario(512), ("mixed-c32", 64))

        # 2. Probe Flare (/v1/models), llama.cpp (/props), and SGLang (/get_server_info)
        for kind, expected_mc in (("flare", 8), ("llamacpp", 16), ("sglang", 256)):
            class CapHandler(BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args: Any) -> None:
                    pass

                def do_GET(self) -> None:
                    if self.path == "/v1/models":
                        item: dict[str, Any] = {"id": "CapModel"}
                        if kind == "flare":
                            item["flare"] = {"max_concurrency": 8, "prefill_chunk_size": 16384}
                        body = json.dumps({"object": "list", "data": [item]}).encode()
                    elif kind == "llamacpp" and self.path == "/props":
                        body = json.dumps({"total_slots": 16}).encode()
                    elif kind == "sglang" and self.path == "/get_server_info":
                        body = json.dumps({"max_running_requests": 256}).encode()
                    else:
                        self.send_response(404)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def do_POST(self) -> None:
                    length = int(self.headers.get("Content-Length", "0"))
                    _ = self.rfile.read(length)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(
                        b'data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}],'
                        b'"usage":{"prompt_tokens":16,"completion_tokens":4}}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    self.wfile.flush()

            srv = ThreadingHTTPServer(("127.0.0.1", 0), CapHandler)
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            client = OpenAISSEClient(f"http://127.0.0.1:{srv.server_port}", keep_alive=False)
            try:
                mdl, _, caps = discover_model(client)
                self.assertEqual(mdl, "CapModel")
                self.assertEqual(caps.get("max_concurrency"), expected_mc)
                if kind == "flare":
                    # End-to-end zero-scenario CLI run auto-selects mixed-c8!
                    with tempfile.TemporaryDirectory() as td:
                        out_json = Path(td) / "auto.json"
                        proc = subprocess.run(
                            [
                                sys.executable, str(ROOT / "tokbench.py"),
                                f"http://127.0.0.1:{srv.server_port}",
                                "--warmup", "0.1", "-d", "0.5", "--drain", "0.5",
                                "--prompt-scale", "0.05", "--output-scale", "0.1",
                                "--no-tui", "--no-color", "-o", str(out_json),
                            ],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
                        )
                        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                        self.assertIn("Auto-selected mixed-c8", proc.stderr)
                        saved = json.loads(out_json.read_text(encoding="utf-8"))
                        self.assertEqual(saved["config"]["scenario_name"], "mixed-c8")
                        self.assertEqual(saved["primary"]["concurrency"], 8)
            finally:
                client.close()
                srv.shutdown()
                srv.server_close()

    def test_early_stop_q_produces_partial_summary(self) -> None:
        from tokbench.tui import LiveMonitor

        # 1. TUI shows Q hint and flips to STOPPING EARLY when stop_event is set
        ev = threading.Event()
        mon = LiveMonitor(title="Test", model="m", scenario_name="mixed-c4", mode="closed-loop", concurrency=4, stop_event=ev)
        f1 = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", mon.render_frame(width=110, height=28))
        self.assertIn("[Q] Stop", f1)
        self.assertIn("[D] Details", f1)
        ev.set()
        f2 = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", mon.render_frame(width=110, height=28))
        self.assertIn("STOPPING EARLY", f2)

        # 2. Mid-run early stop finishes well before planned 10s window and returns valid partial artifact
        state = _MockServerState(is_flare=True, model_id="TestModel", ttft_s=0.01, itl_s=0.004)
        srv, url = _start_mock_server(state)
        try:
            stop_ev = threading.Event()
            timer = threading.Timer(0.65, stop_ev.set)
            timer.start()
            t0 = time.perf_counter()
            try:
                art = run_benchmark(
                    base_url=url,
                    scenario=load_scenario("mixed-c4"),
                    label="early-stop",
                    warmup_override=0.15,
                    duration_override=10.0,
                    drain_override=5.0,
                    prompt_scale=0.05,
                    output_scale=0.05,
                    stop_early=stop_ev,
                )
            finally:
                timer.cancel()
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 4.0)
            self.assertTrue(art.get("stopped_early"))
            self.assertTrue(art["primary"].get("stopped_early"))
            self.assertEqual(art["primary"].get("planned_measure_seconds"), 10.0)
            self.assertLess(art["primary"]["measure_seconds"], 4.0)
            self.assertGreater(art["primary"]["throughput"]["in_window_output_tok_s"], 0.0)

            txt = format_single_summary(art, color=False, width=100)
            self.assertIn("[PARTIAL]", txt)
            self.assertIn("PARTIAL", txt[txt.rfind("╭─"):])  # bottom summary card
            self.assertTrue(any(d["area"] == "stopped_early" for d in art["primary"]["client_diagnostics"]))

            html_out = render_html_report([art])
            self.assertIn("PARTIAL", html_out)

            # Comparability audit warns on partial run
            audit = audit_comparability([art, art])
            self.assertTrue(any(c["check"] == "stopped_early" for c in audit))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_soak_5m_stability_and_7stage_diagnostic(self) -> None:
        from tokbench.engine import compute_checkpoint_stability

        # 1. soak-5m & 7-stage full-diagnostic definitions
        soak = load_scenario("soak-5m")
        self.assertEqual(soak["concurrency"], 24)
        self.assertEqual(soak["duration_seconds"], 300.0)
        self.assertEqual(soak["warmup_seconds"], 30.0)
        hp = next(c for c in soak["classes"] if c["name"] == "heavy_prefill")
        self.assertEqual(hp["prompt_tokens"], [24000, 96000])

        diag = load_scenario("full-diagnostic")
        self.assertEqual(len(diag["suite_stages"]), 7)
        self.assertEqual(diag["suite_stages"][-1]["name"], "long-context")

        # 2. Stability grading (STEADY vs DRIFT vs UNSTABLE)
        steady_cps = [
            {"start_s": i * 60.0, "end_s": (i + 1) * 60.0, "interval_output_tok_s": v, "interval_stalls_gt_250ms": 2, "interval_errors": 0}
            for i, v in enumerate((1200.0, 1215.0, 1195.0, 1210.0, 1205.0))
        ]
        s_ok = compute_checkpoint_stability(steady_cps, checkpoint_seconds=60.0, error_rate_pct=0.0)
        self.assertEqual(s_ok["grade"], "STEADY")
        self.assertEqual(s_ok["checkpoint_count"], 5)

        droop_cps = [
            {"start_s": i * 60.0, "end_s": (i + 1) * 60.0, "interval_output_tok_s": v, "interval_stalls_gt_250ms": 10, "interval_errors": 0}
            for i, v in enumerate((1200.0, 1140.0, 1080.0, 1020.0, 960.0))
        ]
        s_bad = compute_checkpoint_stability(droop_cps, checkpoint_seconds=60.0, error_rate_pct=0.0)
        self.assertEqual(s_bad["grade"], "UNSTABLE")
        self.assertAlmostEqual(s_bad["first_to_last_pct"], -20.0, places=1)

        # 3. End-to-end mini-soak with checkpoints renders Stability in summary, share card, compare & HTML
        state = _MockServerState(is_flare=True, model_id="TestModel", ttft_s=0.01, itl_s=0.004)
        srv, url = _start_mock_server(state)
        try:
            art = run_benchmark(
                base_url=url,
                scenario=soak,
                label="soak-test",
                concurrency_override=4,
                warmup_override=0.15,
                duration_override=1.6,
                drain_override=1.0,
                checkpoint_seconds=0.5,
                prompt_scale=0.01,
                output_scale=0.05,
            )
            stab = art["primary"].get("stability")
            self.assertIsNotNone(stab)
            self.assertIn(stab["grade"], ("STEADY", "DRIFT", "UNSTABLE"))
            txt = format_single_summary(art, color=False, width=100)
            self.assertIn("Stability", txt)
            cmp_md = format_comparison([art, art], markdown=True)
            self.assertIn("Stability", cmp_md)
            html_out = render_html_report([art])
            self.assertIn("Soak Stability", html_out)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_live_prefill_smoothing_and_flare_telemetry_prefill(self) -> None:
        from tokbench.tui import LiveMonitor

        # 1. Generic engine: 150K prompt taking 30s spreads smoothly at ~5,000 tok/s (not 150K lump-sum!)
        mon = LiveMonitor(title="vLLM", model="m", scenario_name="long-context-mixed", mode="closed-loop", concurrency=4)
        mon.set_phase("measure", 10.0, 90.0)
        mon.on_request_start(0, "heavy_prefill", 128, 0, target_prompt_tokens=150000)
        mon.lanes[0].sent_perf = time.perf_counter() - 30.0
        mon.on_token(0, 1, False)
        frame = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", mon.render_frame(width=110, height=26))
        pf_line = next(l for l in frame.splitlines() if "Prefill/s" in l)
        # Peak/live must stay near ~5,000 tok/s, nowhere near 150,000!
        self.assertLess(mon._peak_prefill_tok_s, 10000.0)
        self.assertGreater(mon._peak_prefill_tok_s, 3000.0)
        self.assertIn("Prefill/s", pf_line)

        # Uncached fraction calibration reduces estimate when server reports prefix cache hits
        mon.observe_prompt_tokens(20000, 20000, cached_tokens=16000)
        self.assertAlmostEqual(mon._uncached_frac, 0.2, places=2)

        # 2. Flare Helios: uses real 1-second GPU prefill_tokens telemetry deltas directly
        mon_f = LiveMonitor(title="Flare", model="m", scenario_name="soak-5m", mode="closed-loop", concurrency=4)
        mon_f.on_telemetry("flare", {"prefill_tokens": 100_000, "active": 4, "pending": 0, "total_pages": 1000, "free_pages": 500})
        mon_f.set_phase("measure", 0.0, 60.0)
        mon_f._flare_pf_last_t -= 1.0
        mon_f._flare_pf_measure_start_t -= 1.0
        mon_f.on_telemetry("flare", {"prefill_tokens": 124_000, "active": 4, "pending": 0, "total_pages": 1000, "free_pages": 480})
        # Even if a huge cached prompt finishes in 0.1s, Flare live prefill stays on real GPU delta (~24,000 tok/s)!
        mon_f.on_request_start(0, "agentic_multiturn", 128, 1, target_prompt_tokens=200000)
        mon_f.on_token(0, 1, False)
        frame_f = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", mon_f.render_frame(width=110, height=26))
        pf_line_f = next(l for l in frame_f.splitlines() if "Prefill/s" in l)
        self.assertLess(mon_f._peak_prefill_tok_s, 35000.0)
        self.assertIn("24,", pf_line_f)

    def test_tb2_trace_replay_and_replay_timing(self) -> None:
        from tokbench.replay import load_prompt_trace

        with tempfile.TemporaryDirectory() as td:
            trace_path = Path(td) / "mix_trace.jsonl"
            trace_lines = [
                json.dumps({"messages": [{"role": "user", "content": "Explain KV paging."}], "max_tokens": 16, "timestamp_s": 0.0}),
                json.dumps({"conversations": [{"from": "human", "value": "First Q"}, {"from": "gpt", "value": "First A"}, {"from": "human", "value": "Follow-up Q"}], "timestamp_s": 0.1}),
                json.dumps({"prompt": "Summarize CUDA graphs.", "max_tokens": 16, "timestamp_s": 0.2}),
            ]
            trace_path.write_text("\n".join(trace_lines) + "\n", encoding="utf-8")
            entries = load_prompt_trace(trace_path)
            self.assertEqual(len(entries), 3)
            self.assertEqual(entries[1]["messages"][-1]["role"], "user")

            state = _MockServerState(is_flare=False, model_id="ReplayModel", ttft_s=0.01, itl_s=0.004)
            srv, url = _start_mock_server(state)
            try:
                art = run_benchmark(
                    base_url=url,
                    scenario=load_scenario("mixed-c4"),
                    label="trace-replay",
                    prompts_file=str(trace_path),
                    replay_timing=True,
                    concurrency_override=4,
                    warmup_override=0.1,
                    duration_override=0.7,
                    drain_override=1.0,
                )
                self.assertEqual(art["config"]["mode"], "open-loop")
                self.assertEqual(art["config"]["prompts_file"], str(trace_path))
                self.assertTrue(art["config"]["replay_timing"])
                self.assertGreater(art["primary"]["comparability"]["completed_ok"], 0)
                txt = format_single_summary(art, color=False, width=100)
                self.assertIn("mix_trace.jsonl", txt)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_tb2_vision_and_structured_json_schema_validation(self) -> None:
        seen_image_urls: list[str] = []
        seen_response_formats: list[dict[str, Any]] = []
        emit_invalid_json = [False]

        class MultimodalJsonHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    body = json.dumps({"object": "list", "data": [{"id": "VLMModel"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                for m in req.get("messages") or []:
                    c = m.get("content")
                    if isinstance(c, list):
                        for part in c:
                            if isinstance(part, dict) and part.get("type") == "image_url":
                                seen_image_urls.append(part["image_url"]["url"])
                rf = req.get("response_format")
                if rf:
                    seen_response_formats.append(rf)
                    schema = (rf.get("json_schema") or {}).get("schema") or {}
                    if emit_invalid_json[0]:
                        reply = "{not valid json!!!"
                    else:
                        props = schema.get("properties") or {}
                        obj: dict[str, Any] = {}
                        for k, spec in props.items():
                            t = spec.get("type")
                            if t == "string":
                                obj[k] = "ok"
                            elif t == "integer":
                                obj[k] = 1
                            elif t == "number":
                                obj[k] = 1.5
                            elif t == "boolean":
                                obj[k] = True
                            elif t == "array":
                                obj[k] = ["item"]
                            elif t == "object":
                                obj[k] = {}
                            else:
                                obj[k] = "ok"
                        reply = json.dumps(obj)
                else:
                    reply = "Image analyzed cleanly with no defects."

                payload = (
                    f'data: {json.dumps({"choices": [{"index": 0, "delta": {"content": reply}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 64, "completion_tokens": 12}})}\n\n'
                    "data: [DONE]\n\n"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), MultimodalJsonHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        url = f"http://127.0.0.1:{srv.server_port}"
        try:
            # 1. vision-mixed sends real PNG data URIs
            art_vis = run_benchmark(
                base_url=url,
                scenario=load_scenario("vision-mixed"),
                label="vlm",
                concurrency_override=4,
                warmup_override=0.1,
                duration_override=0.6,
                drain_override=1.0,
                output_scale=0.1,
            )
            self.assertGreater(len(seen_image_urls), 0)
            self.assertTrue(all(u.startswith("data:image/png;base64,") for u in seen_image_urls))
            self.assertEqual(art_vis["primary"]["sanity"]["clean_pct"], 100.0)

            # 2. structured-json sends response_format and validates 100% JSON schema compliance
            art_json = run_benchmark(
                base_url=url,
                scenario=load_scenario("structured-json"),
                label="json-ok",
                concurrency_override=4,
                warmup_override=0.1,
                duration_override=0.6,
                drain_override=1.0,
                output_scale=0.1,
            )
            self.assertGreater(len(seen_response_formats), 0)
            san_ok = art_json["primary"]["sanity"]
            self.assertGreater(san_ok["json_checked"], 0)
            self.assertEqual(san_ok["json_valid_pct"], 100.0)
            txt_ok = format_single_summary(art_json, color=False, width=100)
            self.assertIn("JSON", txt_ok)

            # 3. Corrupted JSON drops json_valid_pct and triggers output_corruption diagnostic
            emit_invalid_json[0] = True
            art_bad = run_benchmark(
                base_url=url,
                scenario=load_scenario("structured-json"),
                label="json-bad",
                concurrency_override=4,
                warmup_override=0.1,
                duration_override=0.6,
                drain_override=1.0,
                output_scale=0.1,
            )
            san_bad = art_bad["primary"]["sanity"]
            self.assertLess(san_bad["json_valid_pct"], 50.0)
            self.assertTrue(any(d["area"] == "output_corruption" for d in art_bad["primary"]["client_diagnostics"]))

            # 4. Reasoning-only / mid-JSON max_tokens truncation is NOT flagged as output_corruption
            from tokbench.sanity import check_response_sanity
            test_schema = {"type": "object", "required": ["status"], "properties": {"status": {"type": "string"}}}
            r_think_trunc = check_response_sanity(
                "",
                "We need answer only JSON matching schema. Analyzing snapshot...",
                finish_reason="length",
                expected_schema=test_schema,
            )
            self.assertTrue(r_think_trunc["clean"])
            self.assertTrue(r_think_trunc["json_truncated"])
            self.assertIsNone(r_think_trunc["json_valid"])

            r_mid_json = check_response_sanity(
                '{"status": "ok", "details": "cut off mid',
                "",
                finish_reason="length",
                expected_schema=test_schema,
            )
            self.assertTrue(r_mid_json["clean"])
            self.assertTrue(r_mid_json["json_truncated"])
            self.assertIsNone(r_mid_json["json_valid"])

            # Non-JSON prose STILL fails invalid_json even if finish_reason == "length"
            r_prose = check_response_sanity(
                "Sure! Here is my plain English summary instead of JSON.",
                "",
                finish_reason="length",
                expected_schema=test_schema,
            )
            self.assertFalse(r_prose["clean"])
            self.assertFalse(r_prose["json_truncated"])
            self.assertFalse(r_prose["json_valid"])
            self.assertIn("invalid_json", r_prose["issues"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_tb2_async_transport_canary_and_corruption_gate(self) -> None:
        from tokbench.compare import evaluate_regression

        corrupt_after_load = [False]
        emit_loop = [False]

        class AsyncCanaryHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    body = json.dumps({"object": "list", "data": [{"id": "AsyncModel"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                user_msg = str((req.get("messages") or [{}])[-1].get("content") or "")
                if "347 * 29 + 18" in user_msg:
                    reply = "99999" if corrupt_after_load[0] else "10081"
                elif "'status'" in user_msg and "42" in user_msg:
                    reply = '{"status": "ok", "sum": 42}'
                elif "hyperflare" in user_msg:
                    reply = "5"
                elif emit_loop[0]:
                    reply = "scheduler stall detected in batch loop " * 8
                else:
                    reply = "Healthy response with normal token output."

                chunk1 = f'data: {json.dumps({"choices": [{"index": 0, "delta": {"content": reply}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 32, "completion_tokens": 10}})}\n\n'.encode("utf-8")
                chunk2 = b"data: [DONE]\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                for c in (chunk1, chunk2):
                    self.wfile.write(f"{len(c):x}\r\n".encode("ascii") + c + b"\r\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), AsyncCanaryHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        url = f"http://127.0.0.1:{srv.server_port}"
        try:
            # 1. Async transport + passing pre/post canary
            art_clean = run_benchmark(
                base_url=url,
                scenario=load_scenario("mixed-c4"),
                label="async-clean",
                concurrency_override=12,
                warmup_override=0.1,
                duration_override=0.6,
                drain_override=1.0,
                prompt_scale=0.05,
                output_scale=0.1,
                transport="async",
                run_canary=True,
            )
            self.assertEqual(art_clean["config"]["transport"], "async")
            self.assertEqual(art_clean["primary"]["comparability"]["errors"], 0)
            self.assertEqual(art_clean["primary"]["sanity"]["clean_pct"], 100.0)
            self.assertTrue(art_clean["canary"]["passed"])
            self.assertEqual(art_clean["canary"]["drift_count"], 0)
            txt = format_single_summary(art_clean, color=False, width=100)
            self.assertIn("transport async", txt)
            self.assertIn("Canary", txt)
            html_out = render_html_report([art_clean])
            self.assertIn("Canary", html_out)

            # 2. Loop corruption + failing canary trips --fail-on-regression gate!
            emit_loop[0] = True
            corrupt_after_load[0] = True
            art_corrupt = run_benchmark(
                base_url=url,
                scenario=load_scenario("mixed-c4"),
                label="async-corrupt",
                concurrency_override=8,
                warmup_override=0.1,
                duration_override=0.6,
                drain_override=1.0,
                prompt_scale=0.05,
                output_scale=0.1,
                transport="async",
                run_canary=True,
            )
            self.assertGreater(art_corrupt["primary"]["sanity"]["loop_count"], 0)
            self.assertFalse(art_corrupt["canary"]["passed"])
            reg = evaluate_regression(art_clean, art_corrupt, max_regression_pct=50.0)
            self.assertFalse(reg["passed"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_tb2_corpus_dir_and_doc_analysis(self) -> None:
        from tokbench.cli import main as cli_main
        from tokbench.replay import load_corpus_dir

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "ttp_reports"
            (root / "yara").mkdir(parents=True)
            (root / "reports").mkdir(parents=True)
            (root / ".git").mkdir(parents=True)

            # Small (~120 tok), medium (~5.5K tok), large (~18K tok)
            (root / "yara" / "rule1.yar").write_text(
                "rule suspicious_loader {\n  strings:\n    $a = \"beacon_init_v4\"\n"
                "  condition:\n    $a and filesize < 500KB\n}\n" + ("// indicator note\n" * 12),
                encoding="utf-8",
            )
            (root / "reports" / "incident_med.md").write_text(
                "# Incident Report\n" + ("Observed lateral movement via SMB named pipe and token impersonation. " * 320),
                encoding="utf-8",
            )
            (root / "reports" / "bundle_large.json").write_text(
                '{"type":"bundle","objects":[' + ",".join(
                    f'{{"id":"indicator--{i}","pattern":"[ipv4-addr:value = \'10.0.{i % 255}.{(i * 7) % 255}\']"}}'
                    for i in range(950)
                ) + "]}",
                encoding="utf-8",
            )
            # Files that must be skipped
            (root / ".git" / "config").write_text("[core]\n\trepositoryformatversion = 0\n" * 10, encoding="utf-8")
            (root / ".hidden.md").write_text("hidden secret file " * 20, encoding="utf-8")
            (root / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 200)
            (root / "blob.dat").write_bytes(b"header\x00binary payload " * 30)
            (root / "tiny.txt").write_text("too short", encoding="utf-8")

            tmpl = "analyze and give me a summary of {{this}} supplied ttp/report (file={{filename}})"
            entries, h1 = load_corpus_dir(root, template=tmpl)
            self.assertEqual(len(entries), 3)
            classes_seen = {e["traffic_class"] for e in entries}
            self.assertEqual(classes_seen, {"doc_small", "doc_medium", "doc_large"})
            user_texts = [e["messages"][-1]["content"] for e in entries]
            self.assertTrue(any("rule suspicious_loader" in t and "file=yara/rule1.yar" in t for t in user_texts))
            self.assertTrue(all("supplied ttp/report" in t for t in user_texts))

            # Different template changes corpus hash; fallback without placeholder appends doc
            entries_fb, h2 = load_corpus_dir(root, template="Summarize this artifact:")
            self.assertNotEqual(h1, h2)
            self.assertTrue(any("rule suspicious_loader" in e["messages"][-1]["content"] for e in entries_fb))

            # End-to-end mock server run with --corpus-dir and --template
            seen_prompts: list[str] = []
            seen_lock = threading.Lock()

            class CorpusHandler(BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args: object) -> None:
                    return

                def do_GET(self) -> None:
                    if self.path == "/v1/models":
                        body = json.dumps({"object": "list", "data": [{"id": "mock-doc-model"}]}).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()

                def do_POST(self) -> None:
                    length = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(length).decode("utf-8"))
                    u = str((req.get("messages") or [{}])[-1].get("content") or "")
                    with seen_lock:
                        seen_prompts.append(u)
                    reply = "Summary: identified loader indicator, lateral SMB pipe, and IPv4 IOCs."
                    c1 = f'data: {json.dumps({"choices": [{"index": 0, "delta": {"content": reply}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 120, "completion_tokens": 16}})}\n\n'.encode("utf-8")
                    c2 = b"data: [DONE]\n\n"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(c1) + len(c2)))
                    self.end_headers()
                    self.wfile.write(c1 + c2)
                    self.wfile.flush()

            srv = ThreadingHTTPServer(("127.0.0.1", 0), CorpusHandler)
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            url = f"http://127.0.0.1:{srv.server_port}"
            try:
                # 1. Corpus-dir run
                art_corpus = run_benchmark(
                    base_url=url,
                    scenario=load_scenario("doc-analysis"),
                    label="corpus-test",
                    concurrency_override=4,
                    warmup_override=0.1,
                    duration_override=0.5,
                    drain_override=1.0,
                    corpus_dir=str(root),
                    prompt_template=tmpl,
                )
                self.assertEqual(art_corpus["primary"]["comparability"]["errors"], 0)
                self.assertGreater(art_corpus["primary"]["comparability"]["completed_ok"], 0)
                self.assertEqual(art_corpus["config"]["corpus_dir"], str(root))
                self.assertEqual(art_corpus["config"]["prompt_template"], tmpl)
                self.assertTrue(any("supplied ttp/report" in p for p in seen_prompts))
                by_cls = art_corpus["primary"]["by_class"]
                self.assertTrue(set(by_cls.keys()).issubset({"doc_small", "doc_medium", "doc_large"}))
                self.assertIn("DocS", art_corpus["config"]["slo_policy"]["summary"])
                txt = format_single_summary(art_corpus, color=False, width=100)
                self.assertIn("corpus ttp_reports", txt)
                html_out = render_html_report([art_corpus])
                self.assertIn("Corpus: ttp_reports", html_out)

                # 2. Built-in synthetic doc-analysis scenario run
                seen_prompts.clear()
                art_doc = run_benchmark(
                    base_url=url,
                    scenario=load_scenario("doc-analysis"),
                    label="doc-analysis-test",
                    concurrency_override=4,
                    warmup_override=0.1,
                    duration_override=0.5,
                    drain_override=1.0,
                    prompt_scale=0.05,
                    output_scale=0.1,
                )
                self.assertEqual(art_doc["primary"]["comparability"]["errors"], 0)
                self.assertGreater(art_doc["primary"]["comparability"]["completed_ok"], 0)
                self.assertTrue(any("supplied technical artifact/report" in p for p in seen_prompts))

                # 3. CLI default scenario auto-selects doc-analysis when --corpus-dir is set
                out_json = Path(td) / "cli_corpus.json"
                rc = cli_main([
                    "run", url,
                    "--corpus-dir", str(root),
                    "--template", "Summarize {{this}}",
                    "-c", "2", "--warmup", "0.1", "-d", "0.4", "--drain", "1.0",
                    "-o", str(out_json), "--no-tui", "--no-color", "-q",
                ])
                self.assertEqual(rc, 0)
                cli_art = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(cli_art["config"]["scenario_name"], "doc-analysis")
                self.assertEqual(cli_art["config"]["corpus_dir"], str(root))

                # 4. CLI fail-fast validation checks
                dummy_trace = Path(td) / "trace.jsonl"
                dummy_trace.write_text('{"prompt": "hi"}\n', encoding="utf-8")
                with self.assertRaises(SystemExit):
                    cli_main(["run", url, "--corpus-dir", str(root), "--prompts", str(dummy_trace), "--no-tui", "--no-save"])
                with self.assertRaises(SystemExit):
                    cli_main(["run", url, "--template", "Summarize {{this}}", "--no-tui", "--no-save"])
                with self.assertRaises(SystemExit):
                    cli_main(["run", url, "--corpus-dir", str(Path(td) / "does-not-exist"), "--no-tui", "--no-save"])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_tb2_ttfa_thinking_metrics(self) -> None:
        think_mode = [True]

        class ThinkingHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    body = json.dumps({"object": "list", "data": [{"id": "mock-reasoner"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    time.sleep(0.015)
                    if think_mode[0]:
                        # 4 reasoning chunks (40 chars total) with ~25ms gaps -> TTFA > TTFT by ~90ms
                        for i in range(4):
                            c = {
                                "id": "cmpl-r",
                                "choices": [{"index": 0, "delta": {"reasoning_content": f"step{i:02d}...."}, "finish_reason": None}],
                            }
                            self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                            time.sleep(0.025)
                        # 2 answer chunks (20 chars total) -> think_pct = 40 / 60 = 66.7%
                        for i in range(2):
                            c = {
                                "id": "cmpl-r",
                                "choices": [{"index": 0, "delta": {"content": f"ans{i:02d}....."}, "finish_reason": None}],
                            }
                            self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                            time.sleep(0.005)
                        comp_toks = 6
                    else:
                        for i in range(4):
                            c = {
                                "id": "cmpl-p",
                                "choices": [{"index": 0, "delta": {"content": f"plain{i:02d}.. "}, "finish_reason": None}],
                            }
                            self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                            time.sleep(0.005)
                        comp_toks = 4
                    final = {
                        "id": "cmpl-end",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 64, "completion_tokens": comp_toks, "total_tokens": 64 + comp_toks},
                    }
                    self.wfile.write(f"data: {json.dumps(final)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), ThinkingHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        url = f"http://127.0.0.1:{srv.server_port}"
        try:
            # 1. Thinking model run
            think_mode[0] = True
            art_think = run_benchmark(
                base_url=url,
                scenario=load_scenario("mixed-c4"),
                label="reasoner-model",
                concurrency_override=2,
                warmup_override=0.1,
                duration_override=0.6,
                drain_override=1.0,
                prompt_scale=0.05,
                output_scale=0.1,
            )
            reas = art_think["primary"].get("reasoning")
            self.assertIsInstance(reas, dict)
            self.assertGreater(reas["reasoning_request_count"], 0)
            self.assertEqual(reas["reasoning_request_pct"], 100.0)
            ttft_p50 = art_think["primary"]["latency"]["ttft_ms"]["p50"]
            ttfa_p50 = reas["ttfa_ms"]["p50"]
            self.assertIsNotNone(ttfa_p50)
            self.assertGreater(ttfa_p50, ttft_p50 + 50.0)
            think_p50 = reas["think_pct"]["p50"]
            self.assertIsNotNone(think_p50)
            self.assertAlmostEqual(think_p50, 66.7, delta=1.5)

            txt_think = format_single_summary(art_think, color=False, width=100)
            self.assertIn("TTFA", txt_think)
            self.assertIn("Think", txt_think)
            html_think = render_html_report([art_think])
            self.assertIn("TTFA p50", html_think)
            self.assertIn("Think Share", html_think)

            # 2. Non-thinking model run
            think_mode[0] = False
            art_plain = run_benchmark(
                base_url=url,
                scenario=load_scenario("mixed-c4"),
                label="plain-model",
                concurrency_override=2,
                warmup_override=0.1,
                duration_override=0.5,
                drain_override=1.0,
                prompt_scale=0.05,
                output_scale=0.1,
            )
            self.assertIsNone(art_plain["primary"].get("reasoning"))
            txt_plain = format_single_summary(art_plain, color=False, width=100)
            self.assertNotIn("TTFA", txt_plain)
            self.assertNotIn("Think ", txt_plain)
            html_plain = render_html_report([art_plain])
            self.assertNotIn("TTFA p50", html_plain)
            self.assertNotIn("Think Share", html_plain)

            # 3. Comparison includes TTFA/Think% when at least one run has reasoning
            cmp_txt = format_comparison([art_think, art_plain], color=False, width=100)
            self.assertIn("TTFA p50 (ms)", cmp_txt)
            self.assertIn("Think% (p50)", cmp_txt)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_tb2_tool_calling_validation_and_leaks(self) -> None:
        from tokbench.compare import evaluate_regression

        mode_box = ["valid"]  # "valid" | "leak" | "truncated"
        seen_tool_choices: list[Any] = []
        seen_lock = threading.Lock()

        def _synth_valid_args(params_schema: dict[str, Any]) -> dict[str, Any]:
            props = params_schema.get("properties") or {}
            out: dict[str, Any] = {}
            for k, spec in props.items():
                t = spec.get("type") if isinstance(spec, dict) else "string"
                if t == "integer":
                    out[k] = 15
                elif t == "number":
                    out[k] = 1.5
                elif t == "boolean":
                    out[k] = True
                elif t == "array":
                    out[k] = ["item1"]
                elif t == "object":
                    out[k] = {"k": "v"}
                else:
                    enum_vals = spec.get("enum") if isinstance(spec, dict) else None
                    out[k] = enum_vals[0] if isinstance(enum_vals, list) and enum_vals else f"val_{k}"
            return out

        class ToolHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    body = json.dumps({"object": "list", "data": [{"id": "mock-tool-model"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                tools = req.get("tools")
                if tools:
                    with seen_lock:
                        seen_tool_choices.append(req.get("tool_choice"))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    chunks: list[dict[str, Any]] = []
                    finish_r = "stop"
                    if tools:
                        m = mode_box[0]
                        if m == "valid":
                            fn_def = tools[0]["function"]
                            fname = fn_def["name"]
                            args_json = json.dumps(_synth_valid_args(fn_def.get("parameters") or {}))
                            mid = max(1, len(args_json) // 2)
                            chunks = [
                                {
                                    "id": "cmpl-tc",
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [{
                                                "index": 0,
                                                "id": "call_001",
                                                "type": "function",
                                                "function": {"name": fname, "arguments": ""},
                                            }]
                                        },
                                        "finish_reason": None,
                                    }],
                                },
                                {
                                    "id": "cmpl-tc",
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [{
                                                "index": 0,
                                                "function": {"arguments": args_json[:mid]},
                                            }]
                                        },
                                        "finish_reason": None,
                                    }],
                                },
                                {
                                    "id": "cmpl-tc",
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [{
                                                "index": 0,
                                                "function": {"arguments": args_json[mid:]},
                                            }]
                                        },
                                        "finish_reason": None,
                                    }],
                                },
                            ]
                            finish_r = "tool_calls"
                        elif m == "leak":
                            chunks = [{
                                "id": "cmpl-leak",
                                "choices": [{
                                    "index": 0,
                                    "delta": {"content": '<tool_call>{"name":"query_metrics","arguments":{}}</tool_call>'},
                                    "finish_reason": None,
                                }],
                            }]
                            finish_r = "stop"
                        else:
                            chunks = [
                                {
                                    "id": "cmpl-trunc",
                                    "choices": [{
                                        "index": 0,
                                        "delta": {"reasoning_content": "Analyzing the incident parameters step by step... "},
                                        "finish_reason": None,
                                    }],
                                },
                                {
                                    "id": "cmpl-trunc",
                                    "choices": [{
                                        "index": 0,
                                        "delta": {"reasoning_content": "Still verifying fields before emitting call."},
                                        "finish_reason": None,
                                    }],
                                },
                            ]
                            finish_r = "length"
                    else:
                        chunks = [
                            {"id": "cmpl-i", "choices": [{"index": 0, "delta": {"content": "Normal "}, "finish_reason": None}]},
                            {"id": "cmpl-i", "choices": [{"index": 0, "delta": {"content": "interactive reply."}, "finish_reason": None}]},
                        ]
                        finish_r = "stop"

                    for ch in chunks:
                        self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(0.005)
                    final = {
                        "id": "cmpl-end",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_r}],
                        "usage": {"prompt_tokens": 96, "completion_tokens": max(4, len(chunks) * 4), "total_tokens": 112},
                    }
                    self.wfile.write(f"data: {json.dumps(final)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), ToolHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        url = f"http://127.0.0.1:{srv.server_port}"
        try:
            # (a) 100% valid streamed delta.tool_calls (content == "", NOT empty!)
            mode_box[0] = "valid"
            art_valid = run_benchmark(
                base_url=url,
                scenario=load_scenario("tool-calling"),
                label="tools-valid",
                concurrency_override=6,
                warmup_override=0.1,
                duration_override=0.6,
                drain_override=1.0,
                prompt_scale=0.05,
                output_scale=0.1,
                transport="threads",
            )
            san_v = art_valid["primary"]["sanity"]
            self.assertGreater(san_v["tool_checked"], 0)
            self.assertEqual(san_v["tool_valid_pct"], 100.0)
            self.assertEqual(san_v["empty_count"], 0)
            self.assertEqual(san_v["tool_leak_count"], 0)
            self.assertEqual(san_v["clean_pct"], 100.0)
            self.assertIn("required", seen_tool_choices)
            txt_v = format_single_summary(art_valid, color=False, width=100)
            self.assertIn("Tools 100.0%", txt_v)
            html_v = render_html_report([art_valid])
            self.assertIn("Tool Calls Valid %", html_v)

            # Also verify async transport tracks expected_tools identically
            art_async = run_benchmark(
                base_url=url,
                scenario=load_scenario("tool-calling"),
                label="tools-valid-async",
                concurrency_override=6,
                warmup_override=0.1,
                duration_override=0.5,
                drain_override=1.0,
                prompt_scale=0.05,
                output_scale=0.1,
                transport="async",
            )
            self.assertGreater(art_async["primary"]["sanity"]["tool_checked"], 0)
            self.assertEqual(art_async["primary"]["sanity"]["tool_valid_pct"], 100.0)

            # (b) Raw <tool_call> tag leak -> output_corruption + regression gate failure
            mode_box[0] = "leak"
            art_leak = run_benchmark(
                base_url=url,
                scenario=load_scenario("tool-calling"),
                label="tools-leak",
                concurrency_override=6,
                warmup_override=0.1,
                duration_override=0.6,
                drain_override=1.0,
                prompt_scale=0.05,
                output_scale=0.1,
                transport="threads",
            )
            san_l = art_leak["primary"]["sanity"]
            self.assertGreater(san_l["tool_leak_count"], 0)
            diag_areas_l = {d["area"] for d in art_leak["primary"]["client_diagnostics"]}
            self.assertIn("output_corruption", diag_areas_l)
            txt_l = format_single_summary(art_leak, color=False, width=100)
            self.assertIn("tag leak", txt_l)
            reg = evaluate_regression(art_valid, art_leak, max_regression_pct=50.0)
            self.assertFalse(reg["passed"])

            # (c) Reasoning-only finish_reason="length" truncation -> tool_truncated INFO, NOT corruption
            mode_box[0] = "truncated"
            art_trunc = run_benchmark(
                base_url=url,
                scenario=load_scenario("tool-calling"),
                label="tools-trunc",
                concurrency_override=6,
                warmup_override=0.1,
                duration_override=0.6,
                drain_override=1.0,
                prompt_scale=0.05,
                output_scale=0.1,
                transport="threads",
            )
            san_t = art_trunc["primary"]["sanity"]
            self.assertGreater(san_t["tool_truncated_count"], 0)
            self.assertEqual(san_t["tool_leak_count"], 0)
            diags_t = art_trunc["primary"]["client_diagnostics"]
            diag_areas_t = {d["area"] for d in diags_t}
            self.assertNotIn("output_corruption", diag_areas_t)
            self.assertIn("tool_truncated", diag_areas_t)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_tb2_find_knee_goodput_search(self) -> None:
        from tokbench.cli import main as cli_main

        load_state: dict[str, Any] = {"stage_start": 0.0, "last_arrival": 0.0, "count": 0}
        arr_lock = threading.Lock()

        class KneeLoadHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    body = json.dumps({"object": "list", "data": [{"id": "mock-knee-model"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                now = time.perf_counter()
                with arr_lock:
                    if load_state["last_arrival"] == 0.0 or (now - load_state["last_arrival"]) > 1.0:
                        load_state["stage_start"] = now
                        load_state["count"] = 0
                    load_state["last_arrival"] = now
                    load_state["count"] += 1
                    elapsed = max(1.6, now - load_state["stage_start"])
                    est_rps = load_state["count"] / elapsed

                # Below ~3.5 RPS: fast TTFT (15ms << 250ms SLO). Above ~3.5 RPS: overloaded TTFT (350ms > 250ms SLO).
                ttft_s = 0.35 if est_rps > 3.5 else 0.015
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    time.sleep(ttft_s)
                    for i in range(6):
                        if i > 0:
                            time.sleep(0.004)
                        ch = {"id": "cmpl-k", "choices": [{"index": 0, "delta": {"content": f"k{i} "}, "finish_reason": None}]}
                        self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    final = {
                        "id": "cmpl-k",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 64, "completion_tokens": 6, "total_tokens": 70},
                    }
                    self.wfile.write(f"data: {json.dumps(final)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), KneeLoadHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        url = f"http://127.0.0.1:{srv.server_port}"
        try:
            # Verify backwards-compatible alias `find-knee` resolves to `find-max`
            self.assertEqual(load_scenario("find-knee")["name"], "find-max")
            scen = load_scenario("find-max")
            for cspec in scen["classes"]:
                cspec["slo_ttft_ms"] = 250.0
            art = run_benchmark(
                base_url=url,
                scenario=scen,
                label="knee-test",
                concurrency_override=24,
                rps_override=1.0,
                knee_max_rps=16.0,
                target_slo_pct=90.0,
                knee_max_steps=6,
                seed=7,
                warmup_override=0.2,
                duration_override=2.0,
                drain_override=1.5,
                prompt_scale=0.05,
                output_scale=0.1,
                transport="threads",
            )
            ks = art.get("knee_summary")
            self.assertIsInstance(ks, dict)
            self.assertIsNotNone(ks["max_goodput_rps"])
            self.assertGreaterEqual(ks["max_goodput_rps"], 2.0)
            self.assertLessEqual(ks["max_goodput_rps"], 4.0)
            self.assertIsNotNone(ks["failed_at_rps"])
            self.assertGreater(ks["failed_at_rps"], ks["max_goodput_rps"])
            self.assertEqual(ks["stages_tested"], len(art["stages"]))
            # Stages must be sorted ascending by target_rps
            rps_order = [s["target_rps"] for s in art["stages"]]
            self.assertEqual(rps_order, sorted(rps_order))
            # Primary must point to the winning knee stage
            self.assertAlmostEqual(art["primary"]["target_rps"], ks["max_goodput_rps"], delta=0.02)

            txt = format_single_summary(art, color=False, width=100)
            self.assertIn(f"127.0.0.1:{srv.server_port}", txt)
            self.assertIn("Goodput Knee Summary", txt)
            self.assertIn("Goodput Knee Search Stages", txt)
            self.assertIn("Max Sustainable Goodput:", txt)
            self.assertIn("Knee    ", txt)
            html_out = render_html_report([art])
            self.assertIn(f"Endpoint: 127.0.0.1:{srv.server_port}", html_out)
            self.assertIn("Goodput Knee Summary", html_out)
            self.assertIn("<svg", html_out)
            mon = LiveMonitor(
                title="DeepSeek",
                scenario_name="find-max",
                model="DeepSeek",
                concurrency=16,
                mode="find-max",
                endpoint=f"http://192.168.0.158:8021/v1",
                enable_render=False,
            )
            self.assertIn("192.168.0.158:8021", mon.render_frame(width=108, height=30))
            self.assertIn("192.168.0.158:8021", mon.render_frame(width=64, height=24))

            # Verify CLI `find-max` subcommand routes cleanly end-to-end
            with tempfile.TemporaryDirectory() as td:
                out_json = Path(td) / "find_max.json"
                with arr_lock:
                    load_state["stage_start"] = 0.0
                    load_state["last_arrival"] = 0.0
                    load_state["count"] = 0
                rc = cli_main([
                    "find-max", url,
                    "--target-slo", "90",
                    "--rps", "1.5",
                    "--max-rps", "3.0",
                    "--max-steps", "2",
                    "--seed", "7",
                    "-c", "16",
                    "--transport", "async",
                    "--warmup", "0.1",
                    "-d", "1.5",
                    "--drain", "1.0",
                    "--prompt-scale", "0.05",
                    "--output-scale", "0.1",
                    "--transport", "threads",
                    "-o", str(out_json),
                    "--no-tui", "--no-color", "-q",
                ])
                self.assertEqual(rc, 0)
                cli_art = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(cli_art["config"]["mode"], "find-max")
                self.assertEqual(cli_art["config"]["scenario_name"], "find-max")
                self.assertIn("knee_summary", cli_art)
                self.assertTrue(cli_art["knee_summary"]["ceiling_hit"])

            # Verify downward step-down when starting RPS already exceeds server capacity
            with arr_lock:
                load_state["stage_start"] = 0.0
                load_state["last_arrival"] = 0.0
                load_state["count"] = 0
            art_down = run_benchmark(
                base_url=url,
                scenario=scen,
                label="knee-step-down",
                concurrency_override=24,
                rps_override=8.0,
                knee_max_rps=16.0,
                target_slo_pct=90.0,
                knee_max_steps=5,
                seed=7,
                warmup_override=0.2,
                duration_override=1.8,
                drain_override=1.5,
                prompt_scale=0.05,
                output_scale=0.1,
                transport="threads",
            )
            ks_down = art_down["knee_summary"]
            self.assertIsNotNone(ks_down["max_goodput_rps"])
            self.assertLess(ks_down["max_goodput_rps"], 8.0)
            self.assertGreaterEqual(ks_down["stages_tested"], 3)
            self.assertIsNotNone(ks_down["failed_at_rps"])
            self.assertGreater(ks_down["failed_at_rps"], ks_down["max_goodput_rps"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_tb2_pareto_svg_report(self) -> None:
        def _make_stage(name: str, c: int, out_s: float, usr_p50: float, slo_pct: float) -> dict[str, Any]:
            return {
                "stage_name": name,
                "concurrency": c,
                "warmup_seconds": 5.0,
                "measure_seconds": 30.0,
                "throughput": {
                    "in_window_output_tok_s": out_s,
                    "in_window_prefill_tok_s": out_s * 3.0,
                    "in_window_uncached_prefill_tok_s": out_s * 2.0,
                    "completed_requests_per_min": c * 6.0,
                    "user_decode_tok_s": {"p10": usr_p50 * 0.85, "p50": usr_p50, "mean": usr_p50},
                    "slo_goodput_pct": slo_pct,
                },
                "latency": {
                    "ttft_ms": {"p50": 180.0, "p90": 420.0, "p99": 780.0, "max": 1200.0},
                    "median_tpot_ms": round(1000.0 / usr_p50, 2),
                    "avg_tpot_ms": round(1000.0 / usr_p50, 2),
                    "itl_ms": {"p50": 12.0, "p90": 24.0, "p99": 60.0, "max": 140.0, "count": 50},
                    "burst_gap_ms": {"p50": 18.0, "p90": 32.0, "p99": 75.0, "max": 150.0, "count": 50},
                    "stalls": {"gt_100ms": 2, "gt_250ms": 0, "gt_500ms": 0, "gt_1000ms": 0, "pct_decode_time_stalled_gt_250ms": 0.0},
                    "itl_histogram": {"lt_20ms": 40, "20_50ms": 8, "50_100ms": 2, "100_250ms": 0, "250_500ms": 0, "500_1000ms": 0, "gt_1000ms": 0},
                    "burst_gap_histogram": {"lt_20ms": 30, "20_50ms": 15, "50_100ms": 5, "100_250ms": 0, "250_500ms": 0, "500_1000ms": 0, "gt_1000ms": 0},
                },
                "comparability": {
                    "dispatched_in_window": 40,
                    "completed_ok": 40,
                    "errors": 0,
                    "cancelled_at_shutdown": 0,
                    "error_rate_pct": 0.0,
                    "avg_prompt_tokens": 1200.0,
                    "avg_completion_tokens": 256.0,
                    "reported_cache_hit_pct": 35.0,
                    "early_eos_pct": 5.0,
                },
                "by_class": {
                    "interactive": {
                        "completed": 40,
                        "ttft_ms": {"p50": 180.0, "p99": 780.0},
                        "user_tok_s": {"p50": usr_p50},
                        "itl_ms": {"p50": 12.0, "p99": 60.0},
                        "burst_gap_ms": {"p50": 18.0, "p99": 75.0, "count": 50},
                    }
                },
                "timeline": [
                    {"t_s": 0, "output_tok_s": out_s * 0.95, "active_requests": float(c)},
                    {"t_s": 1, "output_tok_s": out_s * 1.05, "active_requests": float(c)},
                ],
                "telemetry": {"engine_detected": "generic"},
                "client_diagnostics": [],
            }

        stages_a = [
            _make_stage("C=1", 1, 95.0, 95.0, 100.0),
            _make_stage("C=4", 4, 340.0, 85.0, 98.0),
            _make_stage("C=16", 16, 1120.0, 70.0, 94.0),
            _make_stage("C=32", 32, 1480.0, 46.0, 72.0),
        ]
        stages_b = [
            _make_stage("C=1", 1, 110.0, 110.0, 100.0),
            _make_stage("C=4", 4, 410.0, 102.0, 99.0),
            _make_stage("C=16", 16, 1380.0, 86.0, 96.0),
            _make_stage("C=32", 32, 1850.0, 58.0, 91.0),
        ]
        art_a = {
            "schema": "tokbench.v1",
            "meta": {"label": "Baseline-A", "engine_detected": "vllm", "model": "mock-70b"},
            "config": {"scenario_name": "sweep-quick", "mode": "sweep", "seed": 42, "workload_fingerprint": "fp_a"},
            "stages": stages_a,
            "primary": stages_a[-1],
        }
        art_b = {
            "schema": "tokbench.v1",
            "meta": {"label": 'Engine <B> & "Fast"', "engine_detected": "flare", "model": "mock-70b"},
            "config": {"scenario_name": "sweep-quick", "mode": "sweep", "seed": 42, "workload_fingerprint": "fp_a"},
            "stages": stages_b,
            "primary": stages_b[-1],
        }

        html_single = render_html_report([art_a])
        self.assertIn("<svg", html_single)
        self.assertIn("Interactivity vs. Throughput Pareto Curve", html_single)
        self.assertIn("Per-User Decode Speed (tok/s, Interactivity)", html_single)
        self.assertIn("Total Output Throughput (tok/s)", html_single)
        self.assertIn('stroke="#facc15"', html_single)

        html_cmp = render_html_report([art_a, art_b])
        self.assertIn("Interactivity vs. Throughput Pareto Curve", html_cmp)
        self.assertIn('stroke="#facc15"', html_cmp)
        self.assertIn("Engine &lt;B&gt; &amp; &quot;Fast&quot;", html_cmp)
        self.assertNotIn('Engine <B> & "Fast"', html_cmp)
        self.assertNotRegex(html_cmp, r"""(?:src|href)\s*=\s*["']https?://""")
        self.assertNotIn("cdn.", html_cmp.lower())

    def test_tb2_interactive_graphs_and_open_cli(self) -> None:
        from tokbench.cli import _osc8_link, main as cli_main

        def _make_art(label: str, host: str, out_s: float) -> dict[str, Any]:
            st = {
                "stage_name": "C=16",
                "concurrency": 16,
                "warmup_seconds": 5.0,
                "measure_seconds": 20.0,
                "throughput": {
                    "in_window_output_tok_s": out_s,
                    "in_window_prefill_tok_s": out_s * 5.0,
                    "in_window_uncached_prefill_tok_s": out_s * 4.0,
                    "completed_requests_per_min": 60.0,
                    "user_decode_tok_s": {
                        "count": 20, "min": 40.0, "p10": 48.0, "p50": 65.0, "p90": 80.0, "p95": 84.0, "p99": 88.0, "max": 92.0,
                    },
                    "slo_goodput_pct": 96.0,
                },
                "latency": {
                    "ttft_ms": {"count": 20, "min": 60.0, "p10": 90.0, "p50": 160.0, "p90": 420.0, "p95": 540.0, "p99": 720.0, "max": 900.0},
                    "tpot_ms": {"count": 20, "mean": 15.0, "p50": 15.0, "p90": 18.0, "p99": 21.0},
                    "itl_ms": {"count": 200, "p10": 8.0, "p50": 14.0, "p90": 26.0, "p95": 35.0, "p99": 55.0, "max": 120.0},
                    "burst_gap_ms": {"count": 150, "p10": 10.0, "p50": 16.0, "p90": 32.0, "p95": 45.0, "p99": 70.0, "max": 280.0},
                    "stalls": {"gt_100ms": 6, "gt_250ms": 2, "gt_500ms": 0, "gt_1000ms": 0, "pct_decode_time_stalled_gt_250ms": 1.2},
                    "itl_histogram": {"lt_20ms": 140, "20_50ms": 40, "50_100ms": 14, "100_250ms": 4, "250_500ms": 2, "500_1000ms": 0, "gt_1000ms": 0},
                    "burst_gap_histogram": {"lt_20ms": 100, "20_50ms": 34, "50_100ms": 10, "100_250ms": 4, "250_500ms": 2, "500_1000ms": 0, "gt_1000ms": 0},
                },
                "comparability": {
                    "completed_ok": 20, "errors": 0, "cancelled_at_shutdown": 0, "error_rate_pct": 0.0,
                    "avg_prompt_tokens": 2048.0, "avg_completion_tokens": 256.0,
                    "reported_cache_hit_pct": 22.5, "early_eos_pct": 10.0,
                },
                "reasoning": {
                    "reasoning_request_count": 20,
                    "reasoning_request_pct": 100.0,
                    "ttfa_ms": {"count": 20, "min": 400.0, "p10": 600.0, "p50": 1200.0, "p90": 2200.0, "p95": 2600.0, "p99": 3100.0, "max": 3500.0},
                    "think_pct": {"count": 20, "p50": 48.0, "mean": 47.5},
                },
                "by_class": {
                    "interactive": {"completed": 20, "ttft_ms": {"p50": 160.0, "p99": 720.0}, "user_tok_s": {"p50": 65.0}, "burst_gap_ms": {"p50": 16.0, "p99": 70.0, "count": 150}},
                },
                "timeline": [
                    {"t_s": 0, "output_tok_s": out_s * 0.9, "prefill_tok_s": 4200, "active_requests": 14.0, "ttft_p50_ms": 140.0, "stalls_gt_250ms": 0},
                    {"t_s": 1, "output_tok_s": out_s * 1.1, "prefill_tok_s": 11500, "active_requests": 16.0, "ttft_p50_ms": 380.0, "stalls_gt_250ms": 2},
                    {"t_s": 2, "output_tok_s": out_s * 1.0, "prefill_tok_s": 3100, "active_requests": 15.0, "ttft_p50_ms": 150.0, "stalls_gt_250ms": 0},
                ],
                "telemetry": {"engine_detected": "flare"},
                "client_diagnostics": [],
            }
            return {
                "schema": "tokbench-v1",
                "tool_version": "0.3.0",
                "wall_elapsed_seconds": 25.0,
                "meta": {"label": label, "engine_detected": "flare", "model": "DeepSeek-V4.1-Flash", "base_url": f"http://{host}/v1"},
                "config": {"scenario_name": "mixed-c16", "mode": "closed-loop", "seed": 42, "workload_fingerprint": "fp_graph_1"},
                "stages": [st],
                "primary": st,
            }

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            p1 = td_path / "run_a.json"
            p2 = td_path / "run_b.json"
            p1.write_text(json.dumps(_make_art("Run-A", "192.168.0.158:8021", 900.0)), encoding="utf-8")
            p2.write_text(json.dumps(_make_art("Run-B", "192.168.0.213:8002", 1600.0)), encoding="utf-8")

            # 1. OSC-8 link toggles cleanly
            link_on = _osc8_link(p1, "run_a.html", enabled=True)
            self.assertIn("\x1b]8;;file://", link_on)
            self.assertIn("run_a.html", link_on)
            self.assertEqual(_osc8_link(p1, "run_a.html", enabled=False), "run_a.html")

            # 2. `tokbench open <single.json> --no-browser -o <out.html>` produces interactive dashboard
            out_single = td_path / "single_graphs.html"
            rc1 = cli_main(["open", str(p1), "--no-browser", "-o", str(out_single)])
            self.assertEqual(rc1, 0)
            html_s = out_single.read_text(encoding="utf-8")
            self.assertIn('id="tb-tip"', html_s)
            self.assertIn("data-tip=", html_s)
            self.assertIn("Copy Markdown", html_s)
            self.assertIn("window.print()", html_s)
            self.assertIn("Prefill", html_s)
            self.assertIn("192.168.0.158:8021", html_s)
            self.assertIn("TTFA", html_s)
            self.assertNotRegex(html_s, r"""(?:src|href)\s*=\s*["']https?://""")

            # 3. `tokbench open <a.json> <b.json> --no-browser -o <cmp.html>` builds comparison + Pareto SVG
            out_cmp = td_path / "cmp_graphs.html"
            rc2 = cli_main(["open", str(p1), str(p2), "--no-browser", "-o", str(out_cmp)])
            self.assertEqual(rc2, 0)
            html_c = out_cmp.read_text(encoding="utf-8")
            self.assertIn("Interactivity vs. Throughput Pareto Curve", html_c)
            self.assertIn("Run-A", html_c)
            self.assertIn("Run-B", html_c)
            self.assertNotRegex(html_c, r"""(?:src|href)\s*=\s*["']https?://""")

    def test_tb2_ab_head_to_head_and_regression(self) -> None:
        import os
        from tokbench.cli import main as cli_main

        fast_state = _MockServerState(
            is_flare=True,
            model_id="ABModel",
            ttft_s=0.012,
            itl_s=0.005,
        )
        slow_state = _MockServerState(
            is_flare=True,
            model_id="ABModel",
            ttft_s=0.095,
            itl_s=0.032,
        )
        fast_srv, fast_url = _start_mock_server(fast_state)
        slow_srv, slow_url = _start_mock_server(slow_state)
        prev_cwd = os.getcwd()
        try:
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                os.chdir(td_path)
                try:
                    # Fast-A vs Slow-B -> regression gate must FAIL (exit 1) and auto-save A/B JSONs + compare HTML
                    rc_fail = cli_main([
                        "ab", fast_url, slow_url,
                        "--label-a", "Fast-A",
                        "--label-b", "Slow-B",
                        "--scenario", "mixed-c4",
                        "-c", "2",
                        "--warmup", "0.3",
                        "-d", "1.2",
                        "--drain", "1.0",
                        "--prompt-scale", "0.08",
                        "--output-scale", "0.08",
                        "--no-tui",
                        "--no-color",
                        "-q",
                        "--fail-on-regression", "5%",
                    ])
                    self.assertEqual(rc_fail, 1)

                    runs_dir = td_path / "tokbench-runs"
                    self.assertTrue(runs_dir.is_dir())
                    a_jsons = list(runs_dir.glob("*_ab_A_Fast-A.json"))
                    b_jsons = list(runs_dir.glob("*_ab_B_Slow-B.json"))
                    cmp_htmls = list(runs_dir.glob("*_ab_compare.html"))
                    self.assertEqual(len(a_jsons), 1)
                    self.assertEqual(len(b_jsons), 1)
                    self.assertEqual(len(cmp_htmls), 1)
                    html_txt = cmp_htmls[0].read_text(encoding="utf-8")
                    self.assertIn("Fast-A", html_txt)
                    self.assertIn("Slow-B", html_txt)
                    self.assertIn("<svg", html_txt)
                    self.assertIn("Interactivity vs. Throughput Pareto Curve", html_txt)
                    self.assertNotRegex(html_txt, r"""(?:src|href)\s*=\s*["']https?://""")

                    # Slow-A vs Fast-B -> regression gate must PASS (exit 0)
                    custom_html = td_path / "pass_ab.html"
                    rc_pass = cli_main([
                        "ab", slow_url, fast_url,
                        "--label-a", "Slow-A",
                        "--label-b", "Fast-B",
                        "--scenario", "mixed-c4",
                        "-c", "2",
                        "--warmup", "0.3",
                        "-d", "1.2",
                        "--drain", "1.0",
                        "--prompt-scale", "0.08",
                        "--output-scale", "0.08",
                        "--no-tui",
                        "--no-color",
                        "--no-save",
                        "--html", str(custom_html),
                        "-q",
                        "--fail-on-regression", "5%",
                    ])
                    self.assertEqual(rc_pass, 0)
                    self.assertTrue(custom_html.is_file() and "<svg" in custom_html.read_text(encoding="utf-8"))
                finally:
                    os.chdir(prev_cwd)
        finally:
            os.chdir(prev_cwd)
            fast_srv.shutdown()
            slow_srv.shutdown()
            fast_srv.server_close()
            slow_srv.server_close()

    def test_tb2_abort_storm_and_kv_leak_detection(self) -> None:
        from tokbench.compare import evaluate_regression

        lock = threading.Lock()
        srv_state: dict[str, Any] = {
            "active": 0,
            "completed": 0,
            "prefill_tokens": 0,
            "generated_tokens": 0,
            "leaked_active_floor": 0,
        }

        class AbortHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _format: str, *_args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    body = json.dumps({"object": "list", "data": [{"id": "AbortModel"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/metrics?format=json":
                    with lock:
                        act = max(int(srv_state["active"]), int(srv_state["leaked_active_floor"]))
                        snap = {
                            "prefill_tokens": srv_state["prefill_tokens"],
                            "generated_tokens": srv_state["generated_tokens"],
                            "draft_steps": 0,
                            "verify_steps": srv_state["completed"],
                            "verification_drafts": 0,
                            "verification_rounds": srv_state["completed"],
                            "accepted_drafts": 0,
                            "draft_rounds": srv_state["completed"],
                            "active": act,
                            "pending": 0,
                            "completed": srv_state["completed"],
                            "reasoning_budget_cuts": 0,
                            "failed": 0,
                            "replay_gpu_ns": 10_000_000,
                            "replay_readiness_wait_ns": 100_000,
                            "replay_readiness_samples": max(1, srv_state["completed"]),
                            "reused_tokens": 0,
                            "cached_pages": 100,
                            "free_pages": 800,
                            "total_pages": 1000,
                            "page_tokens": 64,
                            "host_hits": 0,
                        }
                    body = json.dumps(snap).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                messages = req.get("messages") or []
                total_chars = sum(len(str(m.get("content", ""))) for m in messages)
                prompt_tokens = max(40, total_chars // 3)
                max_tok = min(int(req.get("max_tokens", 24)), 24)
                with lock:
                    srv_state["active"] += 1
                try:
                    # Sleep 280ms before first byte so every mid-prefill abort (40-260ms) triggers reliably
                    time.sleep(0.28 if max_tok > 1 else 0.005)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for idx in range(max_tok):
                        if idx > 0:
                            time.sleep(0.012)
                        chunk = {
                            "id": "cmpl-ab",
                            "choices": [{"index": 0, "delta": {"content": f"w{idx} "}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                        self.wfile.flush()
                    final = {
                        "id": "cmpl-ab",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": max_tok,
                            "total_tokens": prompt_tokens + max_tok,
                        },
                    }
                    self.wfile.write(f"data: {json.dumps(final)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    with lock:
                        srv_state["prefill_tokens"] += prompt_tokens
                        srv_state["generated_tokens"] += max_tok
                        srv_state["completed"] += 1
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with lock:
                        srv_state["active"] = max(0, srv_state["active"] - 1)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), AbortHandler)
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            scen = load_scenario("abort-storm")
            clean_arts: dict[str, dict[str, Any]] = {}
            for trans in ("threads", "async"):
                art = run_benchmark(
                    base_url=url,
                    scenario=scen,
                    concurrency_override=6,
                    warmup_override=0.25,
                    duration_override=2.2,
                    drain_override=1.5,
                    prompt_scale=0.05,
                    output_scale=0.2,
                    seed=7,
                    transport=trans,
                    cancel_rate=0.45,
                )
                clean_arts[trans] = art
                ar = art["primary"].get("abort_resilience")
                self.assertIsInstance(ar, dict, f"missing abort_resilience for transport={trans}")
                self.assertGreater(ar["aborted_count"], 0, f"expected aborts for transport={trans}")
                self.assertGreater(ar["prefill_aborts"], 0, f"expected prefill aborts for transport={trans}")
                self.assertGreater(ar["decode_aborts"], 0, f"expected decode aborts for transport={trans}")
                self.assertGreater(ar["surviving_completed_ok"], 0)
                self.assertEqual(ar["surviving_errors"], 0)
                self.assertEqual(ar["surviving_error_rate_pct"], 0.0)
                self.assertEqual(art["primary"]["comparability"]["error_rate_pct"], 0.0)
                self.assertEqual(ar["post_drain_active_slots"], 0)
                self.assertFalse(ar["leak_suspected"])

                txt = format_single_summary(art, color=False)
                self.assertIn("Aborts", txt)
                self.assertIn("[NO LEAK]", txt)
                html_out = render_html_report([art])
                self.assertIn("Disconnect / Abort Resilience", html_out)
                self.assertIn("NO LEAK", html_out)

            # Now simulate leaked active slots persisting after drain
            with lock:
                srv_state["leaked_active_floor"] = 3
            leak_art = run_benchmark(
                base_url=url,
                scenario=scen,
                concurrency_override=6,
                warmup_override=0.25,
                duration_override=1.8,
                drain_override=1.5,
                prompt_scale=0.05,
                output_scale=0.2,
                seed=7,
                transport="threads",
                cancel_rate=0.45,
            )
            ar_leak = leak_art["primary"]["abort_resilience"]
            self.assertEqual(ar_leak["post_drain_active_slots"], 3)
            self.assertTrue(ar_leak["leak_suspected"])
            diags = leak_art["primary"]["client_diagnostics"]
            self.assertTrue(
                any(d.get("severity") == "high" and d.get("area") == "kv_slot_leak" for d in diags),
                f"expected high kv_slot_leak diagnostic, got {diags}",
            )
            leak_txt = format_single_summary(leak_art, color=False)
            self.assertIn("[LEAK SUSPECTED]", leak_txt)

            reg = evaluate_regression(clean_arts["threads"], leak_art, max_regression_pct=90.0)
            self.assertFalse(reg["passed"])
            self.assertTrue(any("leak" in f.lower() for f in reg["failures"]))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_tb2_strict_vs_approx_token_sizing(self) -> None:
        lock = threading.Lock()
        observed_chars: list[int] = []

        class DenseTokHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _format: str, *_args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    body = json.dumps({"object": "list", "data": [{"id": "DenseTokModel"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                messages = req.get("messages") or []
                total_chars = sum(len(str(m.get("content", ""))) for m in messages)
                if req.get("tools"):
                    total_chars += len(json.dumps(req["tools"], ensure_ascii=False, separators=(",", ":")))
                max_tok = int(req.get("max_tokens", 8))
                if max_tok > 1:
                    with lock:
                        observed_chars.append(total_chars)
                # Dense tokenizer reporting ~2.0 chars/token
                prompt_tokens = max(40, total_chars // 2)
                out_toks = min(max_tok, 6)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for idx in range(out_toks):
                    chunk = {
                        "id": "cmpl-tok",
                        "choices": [{"index": 0, "delta": {"content": f"t{idx} "}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                final = {
                    "id": "cmpl-tok",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": out_toks,
                        "total_tokens": prompt_tokens + out_toks,
                    },
                }
                self.wfile.write(f"data: {json.dumps(final)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), DenseTokHandler)
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            scen = load_scenario("mixed-c4")
            art_strict = run_benchmark(
                base_url=url,
                scenario=scen,
                concurrency_override=2,
                warmup_override=0.35,
                duration_override=1.2,
                drain_override=1.0,
                prompt_scale=0.15,
                output_scale=0.08,
                seed=42,
                token_sizing="strict",
            )
            with lock:
                strict_chars = list(observed_chars)
                observed_chars.clear()

            art_approx = run_benchmark(
                base_url=url,
                scenario=scen,
                concurrency_override=2,
                warmup_override=0.35,
                duration_override=1.2,
                drain_override=1.0,
                prompt_scale=0.15,
                output_scale=0.08,
                seed=42,
                token_sizing="approx",
            )
            with lock:
                approx_chars = list(observed_chars)

            self.assertEqual(art_strict["config"]["token_sizing"], "strict")
            cal_cpt = art_strict["config"]["calibrated_chars_per_token"]
            self.assertIsNotNone(cal_cpt)
            self.assertGreaterEqual(float(cal_cpt), 1.8)
            self.assertLessEqual(float(cal_cpt), 2.3)

            self.assertEqual(art_approx["config"]["token_sizing"], "approx")
            self.assertIsNone(art_approx["config"]["calibrated_chars_per_token"])
            self.assertNotEqual(
                art_strict["config"]["workload_fingerprint"],
                art_approx["config"]["workload_fingerprint"],
            )

            self.assertGreater(len(strict_chars), 0)
            self.assertGreater(len(approx_chars), 0)
            avg_strict = sum(strict_chars) / len(strict_chars)
            avg_approx = sum(approx_chars) / len(approx_chars)
            self.assertLess(avg_strict, avg_approx * 0.82)

            txt_strict = format_single_summary(art_strict, color=False)
            self.assertIn("ch/tok", txt_strict)
            txt_approx = format_single_summary(art_approx, color=False)
            self.assertIn("approx sizing", txt_approx)
            html_strict = render_html_report([art_strict])
            self.assertIn("Sizing: strict (", html_strict)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_tb2_no_thinking_and_reasoning_effort_payload(self) -> None:
        from tokbench.cli import main as cli_main
        from tokbench.compare import load_artifact

        lock = threading.Lock()
        captured_bodies: list[dict[str, Any]] = []

        class CaptureHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _format: str, *_args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    body = json.dumps({"object": "list", "data": [{"id": "ThinkModel"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                with lock:
                    captured_bodies.append(req)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for idx in range(4):
                    chunk = {
                        "id": "cmpl-th",
                        "choices": [{"index": 0, "delta": {"content": f"ok{idx} "}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                final = {
                    "id": "cmpl-th",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 64, "completion_tokens": 4, "total_tokens": 68},
                }
                self.wfile.write(f"data: {json.dumps(final)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), CaptureHandler)
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                out1 = td_path / "no_think.json"
                rc1 = cli_main([
                    "run", url,
                    "--scenario", "mixed-c4",
                    "-c", "2",
                    "--warmup", "0.2",
                    "-d", "0.8",
                    "--drain", "1.0",
                    "--prompt-scale", "0.08",
                    "--output-scale", "0.08",
                    "--no-thinking",
                    "--extra-body", '{"top_p": 0.9, "chat_template_kwargs": {"custom_flag": true}}',
                    "--no-tui",
                    "--no-color",
                    "--no-save",
                    "-o", str(out1),
                    "-q",
                ])
                self.assertEqual(rc1, 0)
                with lock:
                    bodies1 = list(captured_bodies)
                    captured_bodies.clear()
                self.assertGreater(len(bodies1), 0)
                for b in bodies1:
                    self.assertEqual(b.get("top_p"), 0.9)
                    ctk = b.get("chat_template_kwargs") or {}
                    self.assertIs(ctk.get("custom_flag"), True)
                    self.assertIs(ctk.get("enable_thinking"), False)
                art1 = load_artifact(out1)
                self.assertTrue(art1["config"]["no_thinking"])
                self.assertIn("no-think", format_single_summary(art1, color=False))
                self.assertIn("Thinking: OFF", render_html_report([art1]))

                out2 = td_path / "effort_low.json"
                rc2 = cli_main([
                    "run", url,
                    "--scenario", "mixed-c4",
                    "-c", "2",
                    "--warmup", "0.2",
                    "-d", "0.8",
                    "--drain", "1.0",
                    "--prompt-scale", "0.08",
                    "--output-scale", "0.08",
                    "--reasoning-effort", "low",
                    "--extra-body", '{"top_k": 40}',
                    "--no-tui",
                    "--no-color",
                    "--no-save",
                    "-o", str(out2),
                    "-q",
                ])
                self.assertEqual(rc2, 0)
                with lock:
                    bodies2 = list(captured_bodies)
                self.assertGreater(len(bodies2), 0)
                for b in bodies2:
                    self.assertEqual(b.get("top_k"), 40)
                    self.assertEqual(b.get("reasoning_effort"), "low")
                    ctk = b.get("chat_template_kwargs") or {}
                    self.assertEqual(ctk.get("reasoning_effort"), "low")
                art2 = load_artifact(out2)
                self.assertEqual(art2["config"]["reasoning_effort"], "low")
                self.assertIn("effort low", format_single_summary(art2, color=False))
                self.assertIn("Effort: low", render_html_report([art2]))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_tb2_open_trend_dashboard(self) -> None:
        import os
        from tokbench.cli import main as cli_main

        def _make_trend_art(label: str, created_utc: str, out_s: float, ttft_p50: float, scen: str = "mixed-c32") -> dict[str, Any]:
            st = {
                "stage_name": "C=32",
                "concurrency": 32,
                "warmup_seconds": 5.0,
                "measure_seconds": 30.0,
                "throughput": {
                    "in_window_output_tok_s": out_s,
                    "in_window_prefill_tok_s": out_s * 4.0,
                    "completed_requests_per_min": 90.0,
                    "user_decode_tok_s": {"count": 30, "p10": 35.0, "p50": 52.0 + (out_s - 800.0) * 0.02, "p90": 68.0},
                    "slo_goodput_pct": 94.5,
                },
                "latency": {
                    "ttft_ms": {"count": 30, "p50": ttft_p50, "p90": ttft_p50 * 2.0, "p99": ttft_p50 * 3.1, "max": ttft_p50 * 3.8},
                    "itl_ms": {"count": 300, "p50": 15.0, "p90": 25.0, "p99": 48.0, "max": 95.0},
                    "burst_gap_ms": {"count": 250, "p50": 16.0, "p90": 28.0, "p99": 55.0, "max": 110.0},
                    "stalls": {"gt_100ms": 3, "gt_250ms": 1, "gt_500ms": 0, "gt_1000ms": 0, "pct_decode_time_stalled_gt_250ms": 0.9},
                    "itl_histogram": {"lt_20ms": 200, "20_50ms": 80, "50_100ms": 19, "100_250ms": 0, "250_500ms": 1, "500_1000ms": 0, "gt_1000ms": 0},
                },
                "comparability": {
                    "completed_ok": 30, "errors": 0, "cancelled_at_shutdown": 0, "error_rate_pct": 0.0,
                    "avg_prompt_tokens": 2048.0, "avg_completion_tokens": 256.0,
                    "reported_cache_hit_pct": 30.0, "early_eos_pct": 5.0,
                },
                "sanity": {"checked_count": 30, "clean_pct": 100.0, "loop_count": 0, "garbled_count": 0, "empty_count": 0},
                "by_class": {
                    "interactive": {"completed": 30, "ttft_ms": {"p50": ttft_p50, "p99": ttft_p50 * 3.0}, "user_tok_s": {"p50": 52.0}},
                },
                "timeline": [{"t_s": 0, "output_tok_s": out_s, "prefill_tok_s": 3200, "active_requests": 30.0, "ttft_p50_ms": ttft_p50, "stalls_gt_250ms": 0}],
                "telemetry": {"engine_detected": "flare"},
                "client_diagnostics": [],
            }
            return {
                "schema": "tokbench-v1",
                "tool_version": "0.3.0",
                "created_utc": created_utc,
                "wall_elapsed_seconds": 35.0,
                "meta": {"label": label, "engine_detected": "flare", "model": "TrendModel", "base_url": "http://127.0.0.1:8000/v1"},
                "config": {"scenario_name": scen, "mode": "closed-loop", "seed": 42, "workload_fingerprint": f"fp_{label}"},
                "stages": [st],
                "primary": st,
            }

        prev_cwd = os.getcwd()
        try:
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                runs_dir = td_path / "tokbench-runs"
                runs_dir.mkdir(parents=True, exist_ok=True)
                p1 = runs_dir / "20261201-010000_run1.json"
                p2 = runs_dir / "20261201-020000_run2.json"
                p3 = runs_dir / "20261201-030000_run3.json"
                p_other = runs_dir / "20261201-040000_soak.json"
                p1.write_text(json.dumps(_make_trend_art("Nightly-1", "2026-12-01T01:00:00+00:00", 850.0, 240.0)), encoding="utf-8")
                p2.write_text(json.dumps(_make_trend_art("Nightly-2", "2026-12-01T02:00:00+00:00", 1020.0, 195.0)), encoding="utf-8")
                p3.write_text(json.dumps(_make_trend_art("Nightly-3", "2026-12-01T03:00:00+00:00", 1180.0, 160.0)), encoding="utf-8")
                p_other.write_text(json.dumps(_make_trend_art("Soak-Other", "2026-12-01T04:00:00+00:00", 900.0, 210.0, scen="soak-5m")), encoding="utf-8")

                out_trend = td_path / "trend_explicit.html"
                rc = cli_main(["open", "--trend", str(p3), str(p1), str(p2), "--no-browser", "-o", str(out_trend)])
                self.assertEqual(rc, 0)
                html_t = out_trend.read_text(encoding="utf-8")
                self.assertGreaterEqual(html_t.count("<svg"), 4)
                self.assertIn("Chronological Run Ledger", html_t)
                self.assertIn("Nightly-1", html_t)
                self.assertIn("Nightly-2", html_t)
                self.assertIn("Nightly-3", html_t)
                self.assertIn("data-tip=", html_t)
                self.assertIn("Copy Markdown", html_t)
                self.assertIn("window.print()", html_t)
                self.assertNotRegex(html_t, r"""(?:src|href)\s*=\s*["']https?://""")
                self.assertNotIn("cdn.", html_t.lower())

                # Verify auto-discovery with --scenario-filter excludes unrelated scenario
                os.chdir(td_path)
                try:
                    out_filtered = td_path / "trend_filtered.html"
                    rc2 = cli_main([
                        "open", "--trend",
                        "--scenario-filter", "mixed-c32",
                        "--no-browser",
                        "-o", str(out_filtered),
                    ])
                    self.assertEqual(rc2, 0)
                    html_f = out_filtered.read_text(encoding="utf-8")
                    self.assertIn("Nightly-1", html_f)
                    self.assertIn("Nightly-3", html_f)
                    self.assertNotIn("Soak-Other", html_f)
                finally:
                    os.chdir(prev_cwd)
        finally:
            os.chdir(prev_cwd)

    def test_tb2_matrix_prefill_decode_and_kv_skip(self) -> None:
        from tokbench.cli import main as cli_main
        from tokbench.compare import load_artifact

        lock = threading.Lock()
        mstate: dict[str, int] = {
            "prefill_tokens": 0,
            "generated_tokens": 0,
            "completed": 0,
            "replay_gpu_ns": 0,
            "active": 0,
        }

        class MatrixHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _format: str, *_args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    body = json.dumps({
                        "object": "list",
                        "data": [{
                            "id": "MatrixTestModel",
                            "max_model_len": 8192,
                            "flare": {"max_concurrency": 4},
                        }],
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/metrics?format=json":
                    with lock:
                        snap = {
                            "prefill_tokens": mstate["prefill_tokens"],
                            "generated_tokens": mstate["generated_tokens"],
                            "draft_steps": 0,
                            "verify_steps": mstate["completed"],
                            "verification_drafts": 0,
                            "verification_rounds": mstate["completed"],
                            "accepted_drafts": 0,
                            "draft_rounds": mstate["completed"],
                            "active": mstate["active"],
                            "pending": 0,
                            "completed": mstate["completed"],
                            "failed": 0,
                            "replay_gpu_ns": mstate["replay_gpu_ns"],
                            "replay_readiness_wait_ns": 0,
                            "reused_tokens": 0,
                            "cached_pages": 120,
                            "free_pages": 680,
                            "total_pages": 1000,
                            "page_tokens": 64,
                            "host_hits": 0,
                        }
                    body = json.dumps(snap).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                messages = req.get("messages") or []
                total_chars = sum(len(str(m.get("content", ""))) for m in messages)
                prompt_tokens = max(64, total_chars // 3)
                out_toks = min(int(req.get("max_tokens", 16)), 10)
                with lock:
                    mstate["active"] += 1
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    time.sleep(0.012)
                    for idx in range(out_toks):
                        if idx > 0:
                            time.sleep(0.002)
                        ch = {
                            "id": "cmpl-mat",
                            "choices": [{"index": 0, "delta": {"content": f"m{idx} "}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    final = {
                        "id": "cmpl-mat",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": out_toks,
                            "total_tokens": prompt_tokens + out_toks,
                        },
                    }
                    self.wfile.write(f"data: {json.dumps(final)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    with lock:
                        mstate["prefill_tokens"] += prompt_tokens
                        mstate["generated_tokens"] += out_toks
                        mstate["completed"] += 1
                        mstate["replay_gpu_ns"] += 18_000_000
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with lock:
                        mstate["active"] = max(0, mstate["active"] - 1)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), MatrixHandler)
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)

                # 1. Full 2-phase matrix with max_model_len + max_concurrency auto-skipping
                full_json = td_path / "matrix_full.json"
                rc = cli_main([
                    "matrix", url,
                    "-c", "1,2,8",
                    "--contexts", "0k,1k,16k",
                    "--max-tokens", "64",
                    "--kv-budget", "12000",
                    "--warmup", "0.1",
                    "-d", "0.5",
                    "--drain", "1.0",
                    "--no-tui", "--no-color", "--no-save",
                    "-o", str(full_json),
                    "-q",
                ])
                self.assertEqual(rc, 0)
                art = load_artifact(full_json)
                mat = art.get("matrix")
                self.assertIsInstance(mat, dict)
                self.assertEqual(mat["concurrencies"], [1, 2, 8])
                self.assertEqual(mat["contexts"], [0, 1024, 16384])
                self.assertEqual(mat["context_labels"], ["0K", "1K", "16K"])
                self.assertEqual(mat["max_tokens"], 64)
                self.assertEqual(mat["kv_budget_tokens"], 12000)
                self.assertEqual(mat["max_model_len"], 8192)
                self.assertFalse(mat["prefill_only"])
                self.assertFalse(mat["decode_only"])

                pf_by_lbl = {r["context_label"]: r for r in mat["prefill_rows"]}
                self.assertEqual(pf_by_lbl["0K"]["status"], "ok")
                self.assertGreater(pf_by_lbl["0K"]["prefill_tok_s"], 0.0)
                self.assertIsNotNone(pf_by_lbl["0K"]["server_prefill_tok_s"])
                self.assertEqual(pf_by_lbl["1K"]["status"], "ok")
                self.assertGreater(pf_by_lbl["1K"]["prefill_tok_s"], 0.0)
                self.assertEqual(pf_by_lbl["16K"]["status"], "skipped")
                self.assertEqual(pf_by_lbl["16K"]["skip_reason"], "max_model_len")

                dec_by_key = {(c["context_label"], c["concurrency"]): c for c in mat["decode_cells"]}
                for ok_key in (("0K", 1), ("0K", 2), ("1K", 1), ("1K", 2)):
                    self.assertEqual(dec_by_key[ok_key]["status"], "ok", f"expected ok for {ok_key}")
                    self.assertGreater(dec_by_key[ok_key]["output_tok_s"], 0.0)
                self.assertEqual(dec_by_key[("0K", 8)]["status"], "skipped")
                self.assertEqual(dec_by_key[("0K", 8)]["skip_reason"], "max_concurrency")
                self.assertEqual(dec_by_key[("1K", 8)]["status"], "skipped")
                self.assertEqual(dec_by_key[("1K", 8)]["skip_reason"], "max_concurrency")
                for c_val in (1, 2, 8):
                    self.assertEqual(dec_by_key[("16K", c_val)]["status"], "skipped")
                    self.assertEqual(dec_by_key[("16K", c_val)]["skip_reason"], "max_model_len")

                peaks = mat["peaks"]
                self.assertGreater(peaks["single_user_decode_tok_s"], 0.0)
                self.assertIn(peaks["single_user_context"], ("0K", "1K"))
                self.assertGreater(peaks["aggregate_decode_tok_s"], 0.0)
                self.assertIsNotNone(peaks["aggregate_cell"])
                self.assertGreater(peaks["cold_prefill_tok_s"], 0.0)
                self.assertIn(peaks["cold_prefill_context"], ("0K", "1K"))

                summary_txt = format_single_summary(art, color=False, width=108)
                self.assertIn("Pure Cold Prefill Speed", summary_txt)
                self.assertIn("Pure Sustained Decode Matrix", summary_txt)
                self.assertIn("SKIP", summary_txt)
                self.assertIn("Peak C=1", summary_txt)
                self.assertIn("Peak Agg", summary_txt)

                html_out = render_html_report([art])
                self.assertIn('id="matrix"', html_out)
                self.assertIn("Decode Throughput Heatmap", html_out)
                self.assertIn("Pure Cold Prefill Speed", html_out)
                self.assertIn("Decode Scaling Curves", html_out)
                self.assertNotRegex(html_out, r"""(?:src|href)\s*=\s*["']https?://""")
                self.assertNotIn("cdn.", html_out.lower())

                # 2. --decode-only + tight --kv-budget triggering kv_cap skip on 1K@C=2
                kv_json = td_path / "matrix_kv_cap.json"
                rc_kv = cli_main([
                    "matrix", url,
                    "-c", "1,2",
                    "--contexts", "0k,1k",
                    "--max-tokens", "64",
                    "--kv-budget", "1800",
                    "--decode-only",
                    "--warmup", "0.08",
                    "-d", "0.35",
                    "--drain", "0.8",
                    "--no-tui", "--no-color", "--no-save",
                    "-o", str(kv_json),
                    "-q",
                ])
                self.assertEqual(rc_kv, 0)
                kv_art = load_artifact(kv_json)
                kv_mat = kv_art["matrix"]
                self.assertTrue(kv_mat["decode_only"])
                self.assertEqual(kv_mat["prefill_rows"], [])
                kv_cells = {(c["context_label"], c["concurrency"]): c for c in kv_mat["decode_cells"]}
                self.assertEqual(kv_cells[("0K", 1)]["status"], "ok")
                self.assertEqual(kv_cells[("0K", 2)]["status"], "ok")
                self.assertEqual(kv_cells[("1K", 1)]["status"], "ok")
                self.assertEqual(kv_cells[("1K", 2)]["status"], "skipped")
                self.assertEqual(kv_cells[("1K", 2)]["skip_reason"], "kv_cap")

                # 3. --prefill-only with 0 decode cells must render summary + HTML cleanly without KeyError
                pf_json = td_path / "matrix_prefill_only.json"
                rc_pf = cli_main([
                    "matrix", url,
                    "-c", "1,2",
                    "--contexts", "0k,1k,16k",
                    "--prefill-only",
                    "--no-tui", "--no-color", "--no-save",
                    "-o", str(pf_json),
                    "-q",
                ])
                self.assertEqual(rc_pf, 0)
                pf_art = load_artifact(pf_json)
                pf_mat = pf_art["matrix"]
                self.assertTrue(pf_mat["prefill_only"])
                self.assertEqual(pf_mat["decode_cells"], [])
                self.assertEqual(pf_art["stages"], [])
                pf_summary = format_single_summary(pf_art, color=False, width=100)
                self.assertIn("Pure Cold Prefill Speed", pf_summary)
                self.assertIn("SKIP (max_model_len)", pf_summary)
                pf_html = render_html_report([pf_art])
                self.assertIn('id="matrix"', pf_html)
                self.assertIn("Pure Cold Prefill Speed", pf_html)
                self.assertNotRegex(pf_html, r"""(?:src|href)\s*=\s*["']https?://""")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_tb2_matrix_ab_comparison(self) -> None:
        from tokbench.compare import load_artifact

        fast_state = _MockServerState(
            is_flare=True,
            model_id="MatrixABModel",
            ttft_s=0.010,
            itl_s=0.002,
        )
        slow_state = _MockServerState(
            is_flare=True,
            model_id="MatrixABModel",
            ttft_s=0.030,
            itl_s=0.006,
        )
        fast_srv, fast_url = _start_mock_server(fast_state)
        slow_srv, slow_url = _start_mock_server(slow_state)
        try:
            scen = load_scenario("matrix-quick")
            art_a = run_benchmark(
                base_url=slow_url,
                scenario=scen,
                label="Matrix-Base",
                matrix_concurrencies=[1, 2],
                matrix_contexts=[0, 1024],
                matrix_max_tokens=32,
                warmup_override=0.08,
                duration_override=0.4,
                drain_override=0.8,
                seed=11,
            )
            art_b = run_benchmark(
                base_url=fast_url,
                scenario=scen,
                label="Matrix-Fast",
                matrix_concurrencies=[1, 2],
                matrix_contexts=[0, 1024],
                matrix_max_tokens=32,
                warmup_override=0.08,
                duration_override=0.4,
                drain_override=0.8,
                seed=11,
            )
            with tempfile.TemporaryDirectory() as td:
                pa = Path(td) / "mat_a.json"
                pb = Path(td) / "mat_b.json"
                pa.write_text(json.dumps(art_a), encoding="utf-8")
                pb.write_text(json.dumps(art_b), encoding="utf-8")
                la = load_artifact(pa)
                lb = load_artifact(pb)

                cmp_txt = format_comparison([la, lb], color=False, width=108)
                self.assertIn("Peak C=1 Decode (tok/s)", cmp_txt)
                self.assertIn("Peak Aggregate Decode (tok/s)", cmp_txt)
                self.assertIn("Peak Cold Prefill (tok/s)", cmp_txt)
                self.assertIn("Matrix Cell-by-Cell Comparison", cmp_txt)
                self.assertIn("[Matrix 0K@C=1] Out tok/s", cmp_txt)
                self.assertIn("[Matrix 1K@C=2] Out tok/s", cmp_txt)
                self.assertIn("%", cmp_txt)

                cmp_md = format_comparison([la, lb], markdown=True)
                self.assertIn("| Peak C=1 Decode (tok/s) |", cmp_md)
                self.assertIn("| Peak Aggregate Decode (tok/s) |", cmp_md)
                self.assertIn("| Peak Cold Prefill (tok/s) |", cmp_md)
                self.assertIn("| [Matrix 0K@C=1] Out tok/s |", cmp_md)

                html_cmp = render_html_report([la, lb])
                self.assertIn('id="matrix"', html_cmp)
                self.assertIn("Pure Prefill &amp; Decode Matrix Comparison", html_cmp)
                self.assertIn("Cell-by-Cell Decode Matrix Delta", html_cmp)
                self.assertIn("Decode Throughput Heatmap", html_cmp)
                self.assertIn("Pure Cold Prefill Speed", html_cmp)
                self.assertIn("Decode Scaling Curves", html_cmp)
                self.assertNotRegex(html_cmp, r"""(?:src|href)\s*=\s*["']https?://""")
                self.assertNotIn("cdn.", html_cmp.lower())
        finally:
            fast_srv.shutdown()
            slow_srv.shutdown()
            fast_srv.server_close()
            slow_srv.server_close()

    def test_tb2_launcher_tabs_and_grouped_scenarios(self) -> None:
        from tokbench.scenarios import (
            CAPABILITY_SCENARIOS,
            CORE_SCENARIOS,
            SCENARIOS,
            get_scenario_groups,
            get_scenario_tab_names,
            list_scenarios_summary,
        )
        from tokbench.tui import ansi_visible_len
        from tokbench.tui_launcher import LaunchConfig, render_launcher_frame

        # 1. Complete, non-overlapping partition of all built-in scenarios
        groups = get_scenario_groups()
        self.assertEqual([gid for gid, _title, _names in groups], ["core", "capabilities", "more"])
        flat_names = [n for _gid, _title, names in groups for n in names]
        self.assertEqual(len(flat_names), len(set(flat_names)))
        self.assertEqual(set(flat_names), set(SCENARIOS.keys()))
        self.assertEqual(len(CORE_SCENARIOS), 11)
        self.assertEqual(len(CAPABILITY_SCENARIOS), 7)
        self.assertIn("stress-chaos", CAPABILITY_SCENARIOS)

        core_tab = get_scenario_tab_names("core")
        caps_tab = get_scenario_tab_names("capabilities")
        all_tab = get_scenario_tab_names("all")
        self.assertEqual(core_tab, list(CORE_SCENARIOS))
        self.assertEqual(caps_tab, list(CAPABILITY_SCENARIOS))
        self.assertEqual(len(all_tab), len(SCENARIOS))
        self.assertEqual(all_tab[: len(core_tab)], core_tab)
        self.assertEqual(all_tab[len(core_tab) : len(core_tab) + len(caps_tab)], caps_tab)

        # 2. Launcher renders all 3 tabs cleanly at narrow, medium, and wide widths
        probe = {"status": "online", "engine": "flare", "model": "TestModel", "max_concurrency": 32}
        n_core = len(core_tab)
        n_caps = len(caps_tab)
        n_all = len(all_tab)
        for tab_id, names, expected_wide, expected_narrow in (
            ("core", core_tab, f"[Core ({n_core})]", f"[Core({n_core})]"),
            ("capabilities", caps_tab, f"[Capabilities ({n_caps})]", f"[Caps({n_caps})]"),
            ("all", all_tab, f"[All ({n_all})]", f"[All({n_all})]"),
        ):
            cfg = LaunchConfig(action="run", base_url="http://127.0.0.1:8000", scenario=names[0])
            for w, h in ((54, 28), (60, 30), (78, 34), (108, 38)):
                frame = render_launcher_frame(
                    scenario_names=names,
                    selected_idx=0,
                    cfg=cfg,
                    probe_state=probe,
                    recent_runs=[],
                    width=w,
                    height=h,
                    active_tab=tab_id,
                )
                f_lines = frame.splitlines()
                self.assertLessEqual(len(f_lines), h - 1)
                for ln in f_lines:
                    self.assertLessEqual(ansi_visible_len(ln), w)
                plain = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", frame)
                self.assertIn(expected_narrow if w < 78 else expected_wide, plain)
                self.assertIn(names[0], plain)

        # 3. Grouped summary text & CLI `scenarios` output cover all 3 headings and all built-in names
        n_more = len(SCENARIOS) - n_core - n_caps
        summary = list_scenarios_summary()
        for heading in (
            f"=== Core Everyday ({n_core}) ===",
            f"=== Capabilities & Resilience ({n_caps}) ===",
            f"=== Sizing & Specialty Sweeps ({n_more}) ===",
        ):
            self.assertIn(heading, summary)

        import os

        cp1252_env = dict(os.environ)
        cp1252_env["PYTHONIOENCODING"] = "cp1252"
        cp1252_env["PYTHONUTF8"] = "0"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "tokbench.py"), "scenarios"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=cp1252_env,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        for heading in (
            f"=== Core Everyday ({n_core}) ===",
            f"=== Capabilities & Resilience ({n_caps}) ===",
            f"=== Sizing & Specialty Sweeps ({n_more}) ===",
        ):
            self.assertIn(heading, proc.stdout)
        for name in SCENARIOS:
            self.assertIn(name, proc.stdout)

    def test_tb2_summary_and_compare_phone_terminal_widths(self) -> None:
        from tokbench.compare import format_baseline_delta, format_comparison, format_single_summary
        from tokbench.tui import ansi_visible_len

        art = {
            "schema": "tokbench.run.v1",
            "wall_elapsed_seconds": 91.73,
            "meta": {
                "label": "flare:DeepSeek-V4.1-Flash",
                "model": "DeepSeek-V4.1-Flash",
                "engine_detected": "flare",
                "base_url": "http://192.168.0.213:8002/v1",
            },
            "config": {
                "scenario_name": "tool-calling",
                "mode": "closed-loop",
                "seed": 42,
                "workload_fingerprint": "fb8f13adc533bcbc",
                "duration_seconds": 75.0,
            },
            "stages": [],
            "primary": {
                "stage_name": "C=24",
                "concurrency": 24,
                "measure_seconds": 75.0,
                "throughput": {
                    "in_window_output_tok_s": 1193.0,
                    "in_window_prefill_tok_s": 9028.0,
                    "in_window_uncached_prefill_tok_s": 8160.0,
                    "completed_requests_per_min": 320.0,
                    "slo_goodput_pct": 93.2,
                    "user_decode_tok_s": {"p10": 60.4, "p50": 103.7},
                },
                "latency": {
                    "avg_tpot_ms": 11.0,
                    "ttft_ms": {"p50": 1810.8, "p90": 2557.9, "p99": 4591.2, "max": 5954.8},
                    "itl_ms": {"p50": 23.2, "p90": 85.6, "p99": 150.9, "max": 366.1},
                    "burst_gap_ms": {"count": 400, "p50": 23.2, "p90": 85.6, "p99": 150.9, "max": 366.1},
                    "stalls": {
                        "gt_100ms": 1143,
                        "gt_250ms": 23,
                        "gt_500ms": 0,
                        "gt_1000ms": 0,
                        "pct_decode_time_stalled_gt_250ms": 0.7,
                    },
                },
                "reasoning": {
                    "reasoning_request_count": 400,
                    "ttfa_ms": {"count": 268, "p50": 3205.1, "p99": 7287.8},
                    "think_pct": {"p50": 69.5},
                },
                "comparability": {
                    "completed_ok": 400,
                    "errors": 0,
                    "error_rate_pct": 0.0,
                    "cancelled_at_shutdown": 0,
                    "dispatched_in_window": 400,
                    "avg_prompt_tokens": 1700.0,
                    "avg_completion_tokens": 223.0,
                    "reported_cache_hit_pct": 9.9,
                    "early_eos_pct": 66.8,
                },
                "sanity": {
                    "checked_count": 400,
                    "clean_pct": 100.0,
                    "loop_count": 0,
                    "garbled_count": 0,
                    "empty_count": 0,
                    "tool_checked": 268,
                    "tool_valid_pct": 100.0,
                },
                "by_class": {
                    "interactive": {
                        "completed": 132,
                        "avg_prompt_tokens": 719,
                        "avg_completion_tokens": 187,
                        "cache_hit_pct": 5.8,
                        "user_tok_s": {"p50": 64.8},
                        "ttft_ms": {"p50": 1517.8, "p99": 2364.1},
                        "itl_ms": {"p50": 22.4, "p99": 136.7},
                        "burst_gap_ms": {"count": 132, "p50": 22.4, "p99": 136.7},
                    },
                    "tool_calling": {
                        "completed": 268,
                        "avg_prompt_tokens": 2183,
                        "avg_completion_tokens": 240,
                        "cache_hit_pct": 10.6,
                        "user_tok_s": {"p50": 115.8},
                        "ttft_ms": {"p50": 1956.5, "p99": 4860.6},
                        "itl_ms": {"p50": 23.8, "p99": 164.3},
                        "burst_gap_ms": {"count": 268, "p50": 23.8, "p99": 164.3},
                    },
                },
                "telemetry": {
                    "engine_detected": "flare",
                    "summary": {
                        "avg_active_slots": 23.3,
                        "max_active_slots": 24,
                        "avg_pending_queue": 0.0,
                        "max_pending_queue": 0,
                        "gpu_busy_pct": 93.9,
                        "ple_readiness_wait_pct_of_gpu": 2.7,
                        "ple_readiness_wait_pct_of_wall": 2.49,
                        "server_generated_tok_s": 1192.5,
                        "avg_batch_per_verify_step": 12.8,
                        "draft_acceptance_rate": 0.777,
                        "tokens_per_verify_round": 3.7,
                        "avg_kv_allocated_pct": 98.2,
                        "peak_kv_allocated_pct": 99.5,
                        "avg_kv_cached_tail_pct": 16.1,
                        "total_kv_token_capacity": 17_020_000,
                        "prefix_reuse_pct": 9.9,
                        "host_hits": 0,
                    },
                    "diagnostics": [
                        {
                            "severity": "info",
                            "area": "healthy",
                            "message": "No Helios internal bottleneck flagged: GPU busy=93.9%, PLE wait=2.7% of GPU.",
                        }
                    ],
                },
                "client_diagnostics": [
                    {
                        "severity": "info",
                        "area": "early_eos",
                        "message": "66.8% of requests stopped before max_tokens. Verify matching avg output tokens.",
                    }
                ],
            },
        }
        art["stages"] = [art["primary"]]

        for w in (48, 60, 76, 140):
            cap = min(w, 76)
            for use_col in (False, True):
                out = format_single_summary(art, color=use_col, width=w)
                for ln in out.splitlines():
                    self.assertLessEqual(ansi_visible_len(ln), cap, f"single w={w} overflow: {ln!r}")
                delta_out, passed = format_baseline_delta(art, art, max_regression_pct=5.0, color=use_col, width=w)
                self.assertTrue(passed)
                for ln in delta_out.splitlines():
                    self.assertLessEqual(ansi_visible_len(ln), cap, f"delta w={w} overflow: {ln!r}")

            cmp_cap = min(w, 86)
            cmp_out = format_comparison([art, art], color=False, width=w)
            for ln in cmp_out.splitlines():
                self.assertLessEqual(ansi_visible_len(ln), cmp_cap, f"compare w={w} overflow: {ln!r}")

    def test_tb2_random_mix_fluctuating_concurrency_and_seed_repeatability(self) -> None:
        from tokbench.engine import ConcurrencyWave

        # 1. ConcurrencyWave stays strictly within [C/2, C], fluctuates, and is 100% deterministic by seed
        w1 = ConcurrencyWave(min_c=4, max_c=8, seed=42, dwell_seconds=(0.3, 0.6))
        w2 = ConcurrencyWave(min_c=4, max_c=8, seed=42, dwell_seconds=(0.3, 0.6))
        w_other = ConcurrencyWave(min_c=4, max_c=8, seed=99, dwell_seconds=(0.3, 0.6))
        ts = [i * 0.25 for i in range(40)]
        seq1 = [w1.target_at(t) for t in ts]
        seq2 = [w2.target_at(t) for t in ts]
        seq_other = [w_other.target_at(t) for t in ts]
        self.assertEqual(seq1, seq2)
        self.assertNotEqual(seq1, seq_other)
        self.assertTrue(all(4 <= c <= 8 for c in seq1))
        self.assertGreaterEqual(len(set(seq1)), 3)

        # 2. End-to-end random-mix across both threads & async transports with -c 8 and fast dwell
        sc = load_scenario("random-mix")
        sc["fluctuate_dwell_seconds"] = [0.25, 0.45]
        sc["stagger_seconds"] = 0.0
        state = _MockServerState(is_flare=True, model_id="RandomModel", ttft_s=0.01, itl_s=0.003)
        srv, url = _start_mock_server(state)
        try:
            art_t1 = run_benchmark(
                base_url=url,
                scenario=sc,
                label="rand-threads-1",
                concurrency_override=8,
                warmup_override=0.15,
                duration_override=1.2,
                drain_override=1.0,
                prompt_scale=0.05,
                output_scale=0.08,
                seed=42,
                transport="threads",
            )
            art_t2 = run_benchmark(
                base_url=url,
                scenario=sc,
                label="rand-threads-2",
                concurrency_override=8,
                warmup_override=0.15,
                duration_override=1.2,
                drain_override=1.0,
                prompt_scale=0.05,
                output_scale=0.08,
                seed=42,
                transport="threads",
            )
            art_a = run_benchmark(
                base_url=url,
                scenario=sc,
                label="rand-async",
                concurrency_override=8,
                warmup_override=0.15,
                duration_override=1.2,
                drain_override=1.0,
                prompt_scale=0.05,
                output_scale=0.08,
                seed=42,
                transport="async",
            )
            # Identical seed + C yields identical workload_fingerprint and C=4-8 stage label
            self.assertEqual(art_t1["config"]["workload_fingerprint"], art_t2["config"]["workload_fingerprint"])
            self.assertEqual(art_t1["config"]["min_concurrency"], 4)
            self.assertTrue(art_t1["config"]["random_class_per_request"])
            self.assertEqual(art_t1["primary"]["stage_name"], "C=4-8")
            self.assertEqual(art_a["primary"]["stage_name"], "C=4-8")

            for art in (art_t1, art_a):
                self.assertEqual(art["primary"]["comparability"]["errors"], 0)
                self.assertGreater(art["primary"]["comparability"]["completed_ok"], 0)
                # Random class rolling produces a genuine mix of distinct traffic classes
                self.assertGreaterEqual(len(art["primary"]["by_class"]), 3)
                # Active streams never exceed C=8
                for pt in art["primary"].get("timeline") or []:
                    self.assertLessEqual(pt["active_requests"], 8.1)
                txt = format_single_summary(art, color=False, width=76)
                self.assertIn("random-mix", txt)
                self.assertIn("C=4-8", txt)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_tb2_cold_vs_warm_run_state_detection_and_audit(self) -> None:
        from tokbench.client import OpenAISSEClient
        from tokbench.report import render_trend_html_report
        from tokbench.telemetry import capture_pre_run_state

        sc = load_scenario("mixed-c4")
        sc["stagger_seconds"] = 0.0

        # 1. Fresh-boot Flare server: Run 1 must record COLD (even with strict calibration probe!),
        #    and Run 2 immediately afterward on the same server must record WARM.
        flare_state = _MockServerState(
            is_flare=True,
            model_id="ColdWarmModel",
            ttft_s=0.01,
            itl_s=0.002,
            fresh_boot=True,
        )
        srv_f, url_f = _start_mock_server(flare_state)
        try:
            art_cold = run_benchmark(
                base_url=url_f,
                scenario=sc,
                label="run-cold",
                concurrency_override=2,
                warmup_override=0.1,
                duration_override=0.6,
                drain_override=0.8,
                prompt_scale=0.04,
                output_scale=0.06,
                token_sizing="strict",
            )
            art_warm = run_benchmark(
                base_url=url_f,
                scenario=sc,
                label="run-warm",
                concurrency_override=2,
                warmup_override=0.1,
                duration_override=0.6,
                drain_override=0.8,
                prompt_scale=0.04,
                output_scale=0.06,
                token_sizing="strict",
            )
        finally:
            srv_f.shutdown()
            srv_f.server_close()

        rs_cold = art_cold["meta"].get("run_state") or {}
        rs_warm = art_warm["meta"].get("run_state") or {}
        self.assertEqual(rs_cold.get("state"), "cold")
        self.assertEqual(rs_cold.get("source"), "flare_metrics")
        self.assertEqual(rs_cold.get("prior_completed"), 0)
        self.assertEqual(rs_warm.get("state"), "warm")
        self.assertEqual(rs_warm.get("source"), "flare_metrics")
        self.assertGreater(int(rs_warm.get("prior_completed") or 0), 0)
        self.assertGreater(int(rs_warm.get("prior_tokens") or 0), 0)

        # 2. Generic server (no /metrics): plain run -> unknown; --discard-first -> warm (Run 1 discarded)
        gen_state = _MockServerState(is_flare=False, model_id="ColdWarmModel", ttft_s=0.01, itl_s=0.002)
        srv_g, url_g = _start_mock_server(gen_state)
        try:
            art_gen = run_benchmark(
                base_url=url_g,
                scenario=sc,
                label="run-generic",
                concurrency_override=2,
                warmup_override=0.05,
                duration_override=0.4,
                drain_override=0.6,
                prompt_scale=0.04,
                output_scale=0.06,
            )
            art_disc = run_benchmark(
                base_url=url_g,
                scenario=sc,
                label="run-discard-first",
                concurrency_override=2,
                warmup_override=0.05,
                duration_override=0.4,
                drain_override=0.6,
                prompt_scale=0.04,
                output_scale=0.06,
                discard_first=True,
            )
        finally:
            srv_g.shutdown()
            srv_g.server_close()

        self.assertEqual((art_gen["meta"].get("run_state") or {}).get("state"), "unknown")
        rs_disc = art_disc["meta"].get("run_state") or {}
        self.assertEqual(rs_disc.get("state"), "warm")
        self.assertEqual(rs_disc.get("source"), "discard_first")
        self.assertIn("Run 1 discarded", str(rs_disc.get("detail") or ""))

        # 3. Prometheus vLLM-style server: cold vs warm classification
        prom_payload = [
            "# TYPE vllm:prompt_tokens_total counter\n"
            "vllm:prompt_tokens_total 0\n"
            "vllm:generation_tokens_total 0\n"
            "vllm:request_success_total 0\n"
            "vllm:gpu_cache_usage_perc 0.0\n"
        ]

        class PromHandler(BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/metrics":
                    data = prom_payload[0].encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        prom_srv = ThreadingHTTPServer(("127.0.0.1", 0), PromHandler)
        prom_port = prom_srv.server_address[1]
        prom_t = threading.Thread(target=prom_srv.serve_forever, daemon=True)
        prom_t.start()
        try:
            p_client = OpenAISSEClient(f"http://127.0.0.1:{prom_port}/v1")
            try:
                st_p_cold = capture_pre_run_state(p_client)
                self.assertEqual(st_p_cold["state"], "cold")
                self.assertEqual(st_p_cold["source"], "prom_metrics")
                prom_payload[0] = (
                    "vllm:prompt_tokens_total 125000\n"
                    "vllm:generation_tokens_total 45000\n"
                    "vllm:request_success_total 42\n"
                    "vllm:gpu_cache_usage_perc 0.38\n"
                )
                st_p_warm = capture_pre_run_state(p_client)
                self.assertEqual(st_p_warm["state"], "warm")
                self.assertEqual(st_p_warm["source"], "prom_metrics")
                self.assertIn("38% KV used", st_p_warm["detail"])
                self.assertIn("170.0K prior tok", st_p_warm["detail"])
            finally:
                p_client.close()
        finally:
            prom_srv.shutdown()
            prom_srv.server_close()

        # 4. Results Cube + single summary + strict width invariants (48..140 cols)
        for art, expected_tag in (
            (art_cold, "COLD"),
            (art_warm, "WARM"),
            (art_disc, "WARM"),
        ):
            txt76 = format_single_summary(art, color=False, width=76)
            box_start = txt76.rfind("╭─")
            self.assertGreater(box_start, 0)
            cube = txt76[box_start:]
            self.assertIn("State", cube)
            self.assertIn(expected_tag, cube)
            for w in (48, 60, 76, 140):
                cap = min(w, 76)
                out_w = format_single_summary(art, color=False, width=w)
                for ln in out_w.splitlines():
                    self.assertLessEqual(ansi_visible_len(ln), cap, f"state summary w={w} overflow: {ln!r}")

        # Generic unknown run should omit State row cleanly
        gen_txt = format_single_summary(art_gen, color=False, width=76)
        self.assertNotIn("State   ", gen_txt[gen_txt.rfind("╭─"):])

        # 5. Comparability audit warns on COLD vs WARM, stays quiet on COLD vs unknown
        audit_cw = audit_comparability([art_cold, art_warm])
        self.assertTrue(any(c["check"] == "run_state_mismatch" and c["level"] == "WARN" for c in audit_cw))
        audit_cg = audit_comparability([art_cold, art_gen])
        self.assertFalse(any(c["check"] == "run_state_mismatch" for c in audit_cg))

        # 6. Comparison table + HTML report + Trend dashboard surface COLD/WARM cleanly
        cmp_txt = format_comparison([art_cold, art_warm], color=False, width=84)
        self.assertIn("Server state", cmp_txt)
        self.assertIn("COLD", cmp_txt)
        self.assertIn("WARM", cmp_txt)
        self.assertIn("MISMATCH", cmp_txt)
        for w in (48, 60, 76, 100, 140):
            cmp_w = format_comparison([art_cold, art_warm], color=False, width=w)
            for ln in cmp_w.splitlines():
                self.assertLessEqual(ansi_visible_len(ln), w, f"state compare w={w} overflow: {ln!r}")

        html_cmp = render_html_report([art_cold, art_warm])
        self.assertIn("state-cold", html_cmp)
        self.assertIn("state-warm", html_cmp)
        self.assertIn("Server state", html_cmp)
        self.assertIn("run_state_mismatch", html_cmp)

        html_trend = render_trend_html_report([art_cold, art_warm])
        self.assertIn("state-cold", html_trend)
        self.assertIn("state-warm", html_trend)

    def test_tb2_hyperflare_deep_diagnostics_spec_matrix_and_rca(self) -> None:
        from tokbench.flare_diag import (
            build_flare_suite_synthesis,
            build_flare_triage,
            explain_flare_comparison,
            extract_flare_prometheus_profile,
            format_maintainer_triage_markdown,
        )
        from tokbench.telemetry import parse_prometheus_text

        prom_start_txt = """
flare_speculative_rounds_total{batch="8",width="4"} 10
flare_speculative_gpu_nanoseconds_total{batch="8",width="4"} 150000000
flare_speculative_emitted_tokens_total{batch="8",width="4"} 120
flare_speculative_offered_drafts_total{batch="8",width="4"} 240
flare_speculative_accepted_drafts_total{batch="8",width="4"} 160
flare_speculative_rounds_total{batch="8",width="8"} 10
flare_speculative_gpu_nanoseconds_total{batch="8",width="8"} 300000000
flare_speculative_emitted_tokens_total{batch="8",width="8"} 130
flare_speculative_offered_drafts_total{batch="8",width="8"} 560
flare_speculative_accepted_drafts_total{batch="8",width="8"} 140
flare_speculative_drafts_total{depth="1",source="mtp",outcome="offered"} 100
flare_speculative_drafts_total{depth="1",source="mtp",outcome="accepted"} 80
flare_speculative_drafts_total{depth="1",source="copy",outcome="offered"} 50
flare_speculative_drafts_total{depth="1",source="copy",outcome="accepted"} 45
flare_speculative_drafts_total{depth="2",source="mtp",outcome="offered"} 100
flare_speculative_drafts_total{depth="2",source="mtp",outcome="accepted"} 40
flare_speculative_drafts_total{depth="2",source="copy",outcome="offered"} 50
flare_speculative_drafts_total{depth="2",source="copy",outcome="accepted"} 25
flare_history_drafts_enabled 1
flare_scheduler_execution_nanoseconds_total{reason="ordinary"} 1000000000
flare_scheduler_execution_nanoseconds_total{reason="timing_refresh"} 100000000
flare_scheduler_executions_total{reason="ordinary"} 50
flare_scheduler_executions_total{reason="timing_refresh"} 5
flare_engram_disk_reads_total 10
flare_engram_disk_bytes_total 1048576
flare_engram_disk_plan_nanoseconds_total 10000000
flare_engram_disk_submit_nanoseconds_total 5000000
flare_engram_disk_wait_nanoseconds_total 80000000
flare_engram_disk_complete_nanoseconds_total 5000000
flare_preemptions_total 0
flare_cache_lookups_total 20
flare_cache_hits_total 10
flare_cache_misses_total 10
flare_snapshot_publications_total 10
flare_snapshot_evictions_total 2
flare_snapshot_capacity 64
flare_free_snapshots 20
flare_snapshot_backing_pages 100
flare_checkpoint_captures_total{role="message"} 5
flare_checkpoint_skips_total{reason="storage"} 1
flare_checkpoint_extra_work_nanoseconds_total 10000000
flare_host_cache_lookups_total 10
flare_host_cache_restores_total{tier="dram"} 2
flare_host_cache_restores_total{tier="nvme"} 1
flare_host_cache_lookup_outcomes_total{reason="cost_rejected"} 2
flare_host_cache_lookup_outcomes_total{reason="admitted"} 8
flare_host_cache_estimated_transfer_ns_sum 200000000
flare_host_cache_estimated_transfer_ns_count 2
flare_host_cache_estimated_prefill_ns_sum 100000000
flare_host_cache_estimated_prefill_ns_count 2
flare_host_cache_store_reasons_total{reason="slabs"} 2
flare_host_cache_copyout_headroom_deferrals_total 1
flare_host_cache_abandoned_stores_total 0
flare_host_cache_outbound_bytes_per_second 12000000000
flare_host_cache_inbound_bytes_per_second 9500000000
flare_kv_codec_active{placement="cpu"} 1
flare_kv_codec_original_bytes_total 100000000
flare_kv_codec_stored_bytes_total 50000000
flare_kv_codec_transform_nanoseconds_total 25000000
flare_kv_codec_failed_windows_total 0
flare_kv_codec_verification_failures_total{stage="stored"} 0
flare_constrained_max_inflight 1
flare_mixed_grammar_decode_steps_total 10
"""
        prom_end_txt = """
flare_speculative_rounds_total{batch="8",width="4"} 60
flare_speculative_gpu_nanoseconds_total{batch="8",width="4"} 1150000000
flare_speculative_emitted_tokens_total{batch="8",width="4"} 760
flare_speculative_offered_drafts_total{batch="8",width="4"} 1440
flare_speculative_accepted_drafts_total{batch="8",width="4"} 940
flare_speculative_rounds_total{batch="8",width="8"} 60
flare_speculative_gpu_nanoseconds_total{batch="8",width="8"} 1800000000
flare_speculative_emitted_tokens_total{batch="8",width="8"} 830
flare_speculative_offered_drafts_total{batch="8",width="8"} 3360
flare_speculative_accepted_drafts_total{batch="8",width="8"} 640
flare_speculative_drafts_total{depth="1",source="mtp",outcome="offered"} 300
flare_speculative_drafts_total{depth="1",source="mtp",outcome="accepted"} 250
flare_speculative_drafts_total{depth="1",source="copy",outcome="offered"} 150
flare_speculative_drafts_total{depth="1",source="copy",outcome="accepted"} 135
flare_speculative_drafts_total{depth="2",source="mtp",outcome="offered"} 300
flare_speculative_drafts_total{depth="2",source="mtp",outcome="accepted"} 120
flare_speculative_drafts_total{depth="2",source="copy",outcome="offered"} 150
flare_speculative_drafts_total{depth="2",source="copy",outcome="accepted"} 85
flare_history_drafts_enabled 1
flare_scheduler_execution_nanoseconds_total{reason="ordinary"} 5000000000
flare_scheduler_execution_nanoseconds_total{reason="timing_refresh"} 600000000
flare_scheduler_executions_total{reason="ordinary"} 250
flare_scheduler_executions_total{reason="timing_refresh"} 25
flare_engram_disk_reads_total 110
flare_engram_disk_bytes_total 68157440
flare_engram_disk_plan_nanoseconds_total 40000000
flare_engram_disk_submit_nanoseconds_total 25000000
flare_engram_disk_wait_nanoseconds_total 580000000
flare_engram_disk_complete_nanoseconds_total 45000000
flare_preemptions_total 4
flare_cache_lookups_total 70
flare_cache_hits_total 45
flare_cache_misses_total 25
flare_snapshot_publications_total 30
flare_snapshot_evictions_total 28
flare_snapshot_capacity 64
flare_free_snapshots 4
flare_snapshot_backing_pages 420
flare_checkpoint_captures_total{role="message"} 10
flare_checkpoint_skips_total{reason="storage"} 15
flare_checkpoint_extra_work_nanoseconds_total 45000000
flare_host_cache_lookups_total 30
flare_host_cache_restores_total{tier="dram"} 12
flare_host_cache_restores_total{tier="nvme"} 4
flare_host_cache_lookup_outcomes_total{reason="cost_rejected"} 10
flare_host_cache_lookup_outcomes_total{reason="admitted"} 20
flare_host_cache_estimated_transfer_ns_sum 1400000000
flare_host_cache_estimated_transfer_ns_count 10
flare_host_cache_estimated_prefill_ns_sum 600000000
flare_host_cache_estimated_prefill_ns_count 10
flare_host_cache_store_reasons_total{reason="slabs"} 24
flare_host_cache_copyout_headroom_deferrals_total 11
flare_host_cache_abandoned_stores_total 2
flare_host_cache_outbound_bytes_per_second 14500000000
flare_host_cache_inbound_bytes_per_second 11200000000
flare_kv_codec_active{placement="cpu"} 1
flare_kv_codec_original_bytes_total 500000000
flare_kv_codec_stored_bytes_total 200000000
flare_kv_codec_transform_nanoseconds_total 125000000
flare_kv_codec_failed_windows_total 0
flare_kv_codec_verification_failures_total{stage="stored"} 1
flare_constrained_max_inflight 1
flare_mixed_grammar_decode_steps_total 40
"""
        p_start = parse_prometheus_text(prom_start_txt)
        p_end = parse_prometheus_text(prom_end_txt)
        prof = extract_flare_prometheus_profile(
            p_start,
            p_end,
            window_seconds=5.0,
            replay_gpu_ns=3_900_000_000,
            replay_readiness_wait_ns=500_000_000,
            total_kv_pages=1000,
            page_tokens=64,
        )

        # 1. Wall budget sums cleanly to ~100%
        wb = prof["wall_budget"]
        self.assertTrue(wb["has_spec_gpu_split"])
        tot_wb = (
            wb["decode_spec_gpu_pct"]
            + wb["prefill_other_gpu_pct"]
            + wb["ple_readiness_wait_pct"]
            + wb["host_bubble_pct"]
        )
        self.assertAlmostEqual(tot_wb, 100.0, delta=0.5)
        self.assertGreater(wb["scheduler_probe_pct_of_sched"], 10.0)

        # 2. Speculative matrix detects width=8 over-drafting vs width=4 at batch=8
        spec = prof["speculative"]
        self.assertTrue(spec["history_drafts_enabled"])
        self.assertEqual(len(spec["cells"]), 2)
        self.assertEqual(len(spec["overdraft_warnings"]), 1)
        self.assertEqual(spec["overdraft_warnings"][0]["batch"], 8)
        self.assertEqual(spec["overdraft_warnings"][0]["wide_width"], 8)
        self.assertEqual(len(spec["by_depth"]), 2)
        self.assertAlmostEqual(spec["by_depth"][0]["copy_accept_pct"], 90.0, delta=0.5)

        # 3. Deep KV / Selene / Engram / Codec / Grammar extraction
        self.assertEqual(prof["kv_cache"]["preemptions"], 4)
        self.assertAlmostEqual(prof["kv_cache"]["snapshot_backing_pct"], 42.0, delta=0.1)
        self.assertAlmostEqual(prof["host_cache"]["est_transfer_avg_ms"], 150.0, delta=0.5)
        self.assertAlmostEqual(prof["host_cache"]["est_prefill_avg_ms"], 62.5, delta=0.5)
        self.assertEqual(prof["host_cache"]["codec"]["crc_failures"], 1)
        self.assertAlmostEqual(prof["host_cache"]["codec"]["compression_ratio"], 2.67, delta=0.05)
        self.assertGreater(prof["engram"]["wait_share_pct"], 80.0)
        self.assertEqual(prof["grammar"]["constrained_max_inflight"], 1)

        # 4. Ranked triage prioritizes P0 findings first and covers all subsystems
        summary_b = {
            "learned_drafter": True,
            "server_generated_tok_s": 280.0,
            "server_prefill_tok_s": 5000.0,
            "prefix_reuse_pct": 22.0,
            "avg_active_slots": 7.5,
            "max_active_slots": 8,
            "avg_pending_queue": 1.2,
            "max_pending_queue": 3,
            "gpu_busy_pct": 78.0,
            "ple_readiness_wait_pct_of_gpu": 12.8,
            "ple_readiness_wait_pct_of_wall": 10.0,
            "avg_batch_per_verify_step": 6.4,
            "draft_acceptance_rate": 0.34,
            "tokens_per_verify_round": 2.1,
            "total_kv_token_capacity": 64000,
            "avg_kv_allocated_pct": 92.0,
            "peak_kv_allocated_pct": 97.5,
            "avg_kv_cached_tail_pct": 12.0,
            "avg_kv_occupancy_pct": 92.0,
            "peak_kv_occupancy_pct": 97.5,
            "host_hits": 16,
            "effective_weight_bw_gbs": 920.0,
        }
        triage = build_flare_triage(summary_b, prof, target_concurrency=8, open_loop=False)
        areas = {f["area"] for f in triage}
        for expected_area in (
            "kv_codec_integrity",
            "kv_preemptions",
            "ram_ple_readiness",
            "spec_overdrafting",
            "snapshot_alias_starvation",
            "scheduler_probe_tax",
            "checkpoint_skips",
            "host_cache_cost_rejected",
            "host_cache_backpressure",
            "host_cache_rank_divergence",
            "grammar_serialized",
        ):
            self.assertIn(expected_area, areas)
        self.assertEqual(triage[0]["priority"], "P0")

        # 5. Build baseline & regressed artifacts, test cross-stage synthesis + RCA + Markdown + HTML + widths
        def _mk_stage(name: str, conc: int, out_s: float, usr_p50: float, gap99: float, stall_pct: float, tel_sum: dict[str, Any], pp: dict[str, Any], diags: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "stage_name": name,
                "concurrency": conc,
                "measure_seconds": 30.0,
                "throughput": {
                    "in_window_output_tok_s": out_s,
                    "in_window_prefill_tok_s": 8000.0,
                    "in_window_uncached_prefill_tok_s": 5000.0,
                    "completed_requests_per_min": 60.0,
                    "user_decode_tok_s": {"p10": usr_p50 * 0.85, "p50": usr_p50, "p90": usr_p50 * 1.1},
                    "slo_goodput_pct": 92.0,
                },
                "latency": {
                    "avg_tpot_ms": round(1000.0 / max(1.0, usr_p50), 1),
                    "median_tpot_ms": round(1000.0 / max(1.0, usr_p50), 1),
                    "ttft_ms": {"p10": 60.0, "p50": 140.0, "p90": 320.0, "p95": 440.0, "p99": 550.0, "max": 720.0},
                    "itl_ms": {"p50": 18.0, "p90": 35.0, "p95": gap99 * 0.9, "p99": gap99, "max": gap99 * 1.2},
                    "burst_gap_ms": {"count": 100, "p50": 24.0, "p90": 50.0, "p95": gap99 * 0.9, "p99": gap99, "max": gap99 * 1.2},
                    "stalls": {"gt_100ms": 8, "gt_250ms": 4, "gt_500ms": 1, "gt_1000ms": 0, "max_gap_ms": gap99, "pct_decode_time_stalled_gt_250ms": stall_pct},
                },
                "comparability": {
                    "completed_ok": 40,
                    "errors": 0,
                    "error_rate_pct": 0.0,
                    "cancelled_at_shutdown": 0,
                    "dispatched_in_window": 40,
                    "avg_prompt_tokens": 1200.0,
                    "avg_completion_tokens": 180.0,
                    "reported_cache_hit_pct": 30.0,
                    "early_eos_pct": 5.0,
                },
                "by_class": {},
                "telemetry": {
                    "engine_detected": "flare",
                    "sample_count": 2,
                    "samples": [],
                    "summary": tel_sum,
                    "prom_profile": pp,
                    "diagnostics": diags,
                },
                "client_diagnostics": [],
            }

        summary_a = dict(summary_b)
        summary_a.update({
            "gpu_busy_pct": 91.5,
            "ple_readiness_wait_pct_of_gpu": 2.1,
            "draft_acceptance_rate": 0.58,
            "tokens_per_verify_round": 3.1,
            "avg_pending_queue": 0.0,
            "effective_weight_bw_gbs": 1350.0,
            "prefix_reuse_pct": 48.0,
        })
        prof_a = {
            "wall_budget": {
                "window_seconds": 30.0,
                "decode_spec_gpu_pct": 76.0,
                "prefill_other_gpu_pct": 13.5,
                "ple_readiness_wait_pct": 2.0,
                "host_bubble_pct": 8.5,
                "has_spec_gpu_split": True,
                "scheduler_probe_pct_of_sched": 0.8,
                "scheduler_probe_pct_of_wall": 0.7,
                "checkpoint_extra_ms": 2.0,
                "checkpoint_pct_of_wall": 0.01,
            },
            "kv_cache": {"preemptions": 0, "snapshot_backing_pct": 12.0},
        }
        st_c4 = _mk_stage("interactive-c4", 4, 220.0, 58.0, 38.0, 0.5, summary_a, prof_a, build_flare_triage(summary_a, prof_a, target_concurrency=4))
        st_c32 = _mk_stage("decode-c32", 32, 1100.0, 36.0, 62.0, 1.8, summary_b, prof, triage)
        st_storm = _mk_stage("prefill-storm", 16, 480.0, 29.0, 210.0, 14.5, summary_b, prof, triage)

        synth = build_flare_suite_synthesis([st_c4, st_c32, st_storm])
        self.assertIsNotNone(synth)
        assert synth is not None
        self.assertAlmostEqual(synth["roofline"]["effective_weight_bw_gbs"], 1350.0, delta=0.1)
        self.assertAlmostEqual(synth["scaling"]["throughput_gain_x"], 5.0, delta=0.05)
        self.assertAlmostEqual(synth["scaling"]["scaling_efficiency_pct"], 62.5, delta=0.5)
        self.assertGreater(synth["interference"]["gap_p99_multiplier"], 3.0)
        self.assertGreater(len(synth["top_findings"]), 0)

        def _mk_art(lbl: str, primary_st: dict[str, Any], stages_list: list[dict[str, Any]], rs_state: str, synth_obj: dict[str, Any] | None = None) -> dict[str, Any]:
            art_d: dict[str, Any] = {
                "schema": "tokbench-v1",
                "tool_version": "0.5.0",
                "created_utc": "2026-12-03T05:00:00+00:00",
                "wall_elapsed_seconds": 40.0,
                "meta": {
                    "label": lbl,
                    "base_url": "http://127.0.0.1:8000/v1",
                    "model": "DeepSeek-Test",
                    "engine_detected": "flare",
                    "run_state": {"state": rs_state, "source": "flare_metrics", "detail": "test"},
                },
                "config": {
                    "scenario_name": "full-diagnostic",
                    "mode": "suite" if len(stages_list) > 1 else "closed-loop",
                    "concurrency": primary_st["concurrency"],
                    "duration_seconds": 30.0,
                    "seed": 42,
                    "workload_fingerprint": "abcd1234",
                },
                "stages": stages_list,
                "primary": primary_st,
            }
            if synth_obj is not None:
                art_d["flare_synthesis"] = synth_obj
            return art_d

        art_a = _mk_art("base-main", st_c4, [st_c4], "warm")
        art_b = _mk_art("pr-branch", st_c32, [st_c4, st_c32, st_storm], "warm", synth)

        # RCA between A and B must pinpoint GPU busy, PLE wait, acceptance, preemptions, BW, and probe tax
        rca = explain_flare_comparison(art_a, art_b)
        self.assertIsNotNone(rca)
        assert rca is not None
        drv_areas = {d["area"] for d in rca["drivers"]}
        self.assertTrue(drv_areas & {"gpu_busy", "ram_ple_readiness", "speculative_acceptance", "kv_preemptions"})

        # Terminal single summary width check across phone & desktop
        for w in (48, 60, 76, 140):
            txt = format_single_summary(art_b, color=False, width=w)
            self.assertIn("Budget", txt)
            self.assertIn("Speculative Decode", txt)
            self.assertIn("Hyperflare Cross-Stage Synthesis", txt)
            for ln in txt.splitlines():
                self.assertLessEqual(ansi_visible_len(ln), min(w, 76), f"flare diag w={w} overflow: {ln!r}")

        # Comparison terminal + markdown + HTML
        cmp_md = format_comparison([art_a, art_b], markdown=True)
        self.assertIn("Hyperflare Root-Cause Attribution (B vs A)", cmp_md)
        for w in (48, 60, 76, 100, 140):
            cmp_txt = format_comparison([art_a, art_b], color=False, width=w)
            self.assertIn("Hyperflare Root-Cause Attribution", cmp_txt)
            for ln in cmp_txt.splitlines():
                self.assertLessEqual(ansi_visible_len(ln), w, f"flare rca compare w={w} overflow: {ln!r}")

        html_out = render_html_report([art_a, art_b])
        self.assertIn("Hyperflare Root-Cause Attribution", html_out)
        self.assertIn("Wall-Time Budget Breakdown", html_out)
        self.assertIn("Speculative Decode (Batch", html_out)
        self.assertIn("Draft Acceptance by Depth", html_out)
        self.assertIn("Copy Triage MD", html_out)

        # Maintainer Triage Markdown + CLI `inspect --triage`
        triage_md = format_maintainer_triage_markdown(art_b)
        self.assertIn("### Hyperflare Maintainer Triage", triage_md)
        self.assertIn("#### Cross-Stage Synthesis", triage_md)
        self.assertIn("#### Ranked Bottleneck Triage", triage_md)
        self.assertIn("#### Wall-Time Budget", triage_md)
        self.assertIn("#### Speculative Decode", triage_md)
        self.assertIn("#### Draft Acceptance by Depth", triage_md)
        self.assertNotIn("||", triage_md)

        with tempfile.TemporaryDirectory() as td:
            jp = Path(td) / "diag.json"
            jp.write_text(json.dumps(art_b), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tokbench.py"), "inspect", str(jp), "--triage"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("### Hyperflare Maintainer Triage", proc.stdout)
            self.assertIn("[P0]", proc.stdout)

    def test_tb2_stress_chaos_auto_sizing_fuzz_and_survival_audit(self) -> None:
        from tokbench.corpus import GeneratedRequest
        from tokbench.flare_diag import format_maintainer_triage_markdown
        from tokbench.stress import (
            ChaosSamplingFuzzer,
            build_auto_sized_stress_plan,
            evaluate_stress_survival,
            resolve_sampling_bounds,
        )

        base_sc = load_scenario("stress-chaos")
        self.assertTrue(base_sc.get("auto_size_stress"))
        self.assertTrue(base_sc.get("auto_canary"))
        self.assertGreaterEqual(float(base_sc.get("temperature") or 0.0), 0.6)

        # 1. Auto-sizing adapts distinctly across TP4 Spark, 4x PRO 6000, and generic server
        spark_caps = {
            "max_model_len": 131072,
            "max_concurrency": 8,
            "max_concurrency_source": "flare:/v1/models",
            "prefill_chunk_size": 8192,
            "input_modalities": ["text"],
            "sampling_defaults": {"temperature": 0.6, "top_p": 0.95},
            "sampling_ranges": {
                "temperature": {"min": 0.6, "max": 1.5},
                "top_p": {"min": 0.8, "max": 1.0},
            },
        }
        spark_sc, spark_prof = build_auto_sized_stress_plan(
            server_caps=spark_caps,
            flare_metrics_snap={"total_pages": 2048, "page_tokens": 64},
            cal_tok_s=22.0,
            concurrency_override=None,
            duration_override=None,
            warmup_override=None,
            drain_override=None,
            seed=42,
            base_scenario=base_sc,
        )
        self.assertEqual(spark_prof["chosen"]["wave_c"], 8)
        self.assertEqual(spark_prof["chosen"]["thrash_c"], 10)
        self.assertEqual(spark_prof["chosen"]["grammar_c"], 6)
        self.assertFalse(spark_prof["detected_vision_enabled"])
        self.assertGreaterEqual(spark_prof["min_temperature"], 0.6)
        self.assertIn(8192 - 7, spark_prof["chosen"]["chunk_edge_targets"])
        self.assertIn(8192 + 37, spark_prof["chosen"]["chunk_edge_targets"])
        spark_wave_names = {c["name"] for c in spark_sc["suite_stages"][0]["classes"]}
        self.assertNotIn("vision", spark_wave_names)

        pro6k_caps = {
            "max_model_len": 131072,
            "max_concurrency": 64,
            "max_concurrency_source": "flare:/v1/models",
            "prefill_chunk_size": 16384,
            "input_modalities": ["text", "image"],
            "max_images_per_prompt": 4,
            "sampling_ranges": {"temperature": {"min": 0.65, "max": 1.2}},
        }
        pro6k_sc, pro6k_prof = build_auto_sized_stress_plan(
            server_caps=pro6k_caps,
            flare_metrics_snap={"total_pages": 32768, "page_tokens": 64},
            cal_tok_s=110.0,
            concurrency_override=None,
            duration_override=None,
            warmup_override=None,
            drain_override=None,
            seed=42,
            base_scenario=base_sc,
        )
        self.assertEqual(pro6k_prof["chosen"]["wave_c"], 64)
        self.assertEqual(pro6k_prof["chosen"]["thrash_c"], 80)
        self.assertTrue(pro6k_prof["detected_vision_enabled"])
        self.assertAlmostEqual(pro6k_prof["min_temperature"], 0.65, places=3)
        self.assertGreater(pro6k_prof["chosen"]["thrash_prompt_range"][1], spark_prof["chosen"]["thrash_prompt_range"][1])
        pro6k_wave_names = {c["name"] for c in pro6k_sc["suite_stages"][0]["classes"]}
        self.assertIn("vision", pro6k_wave_names)

        _gen_sc, gen_prof = build_auto_sized_stress_plan(
            server_caps={},
            flare_metrics_snap=None,
            cal_tok_s=75.0,
            concurrency_override=None,
            duration_override=None,
            warmup_override=None,
            drain_override=None,
            seed=42,
            base_scenario=base_sc,
        )
        self.assertEqual(gen_prof["source"], "calibration_probe")
        self.assertEqual(gen_prof["chosen"]["wave_c"], 32)
        self.assertGreaterEqual(gen_prof["sampling_bounds"]["temp_min"], 0.6)

        # 2. Sampling fuzzer respects floor & protects constrained JSON/tool requests
        bnds = resolve_sampling_bounds(spark_caps, is_flare=True)
        fuzzer = ChaosSamplingFuzzer(bnds, seed=99)
        saw_max1 = False
        saw_non_stream = False
        for i in range(80):
            r_int = GeneratedRequest(
                request_id=f"r-{i}",
                traffic_class="interactive",
                lane_id=i % 4,
                turn_index=0,
                session_id="s",
                expected_cache_mode="cold",
                target_prompt_tokens=128,
                max_tokens=128,
                messages=[{"role": "user", "content": "hi"}],
            )
            fuzzer.mutate_request(r_int, seq_index=i, will_abort=False)
            self.assertGreaterEqual(float((r_int.request_overrides or {})["temperature"]), 0.6)
            if r_int.max_tokens == 1:
                saw_max1 = True
            if r_int.stream is False:
                saw_non_stream = True

            r_json = GeneratedRequest(
                request_id=f"j-{i}",
                traffic_class="structured_json",
                lane_id=i % 4,
                turn_index=0,
                session_id="sj",
                expected_cache_mode="cold",
                target_prompt_tokens=128,
                max_tokens=128,
                messages=[{"role": "user", "content": "json"}],
                response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": {}}},
                expected_schema={"type": "object"},
            )
            fuzzer.mutate_request(r_json, seq_index=i, will_abort=False)
            self.assertEqual(r_json.max_tokens, 128)
            self.assertTrue(r_json.stream)
            self.assertNotIn("stop", r_json.request_overrides or {})
        self.assertTrue(saw_max1)
        self.assertTrue(saw_non_stream)

        # 3. End-to-end stress-chaos against mock Flare server strictly enforcing temp >= 0.6
        mock_state = _MockServerState(
            is_flare=True,
            model_id="DeepSeek-V4.1-Flash-Mock",
            ttft_s=0.008,
            itl_s=0.002,
            use_reasoning_first=False,
            fresh_boot=True,
            flare_caps={
                "max_model_len": 65536,
                "flare": {
                    "max_concurrency": 6,
                    "prefill_chunk_size": 8192,
                    "input_modalities": ["text"],
                    "sampling_defaults": {"temperature": 0.6, "top_p": 0.95},
                    "sampling_ranges": {
                        "temperature": {"min": 0.6, "max": 1.2},
                        "top_p": {"min": 0.85, "max": 1.0},
                    },
                },
            },
            enforce_min_temperature=0.6,
            smart_chaos_responses=True,
        )
        srv, url = _start_mock_server(mock_state)
        try:
            art = run_benchmark(
                base_url=url,
                scenario=load_scenario("stress-chaos"),
                duration_override=0.6,
                warmup_override=0.1,
                drain_override=0.6,
                prompt_scale=0.02,
                output_scale=0.05,
                transport="threads",
            )
        finally:
            srv.shutdown()
            srv.server_close()

        self.assertEqual([s["stage_name"] for s in art["stages"]], ["wave-fuzz", "kv-thrash", "grammar-storm", "recovery-check"])
        self.assertIsNotNone(art.get("stress_profile"))
        self.assertEqual(art["stress_profile"]["chosen"]["wave_c"], 6)
        self.assertEqual(art["stress_profile"]["chosen"]["thrash_c"], 8)
        self.assertTrue(mock_state.seen_temperatures)
        self.assertTrue(all(t >= 0.6 for t in mock_state.seen_temperatures), f"Found temp < 0.6: {mock_state.seen_temperatures}")
        self.assertGreater(mock_state.seen_stream, 0)
        self.assertGreater(mock_state.seen_non_stream, 0)
        self.assertTrue(art["canary"]["passed"])

        sv = art.get("stress_verdict")
        self.assertIsNotNone(sv)
        assert sv is not None
        self.assertEqual(sv["verdict"], "SURVIVED", f"Unexpected verdict: {sv}")
        self.assertEqual(sv["summary_counts"]["total_unexpected_errors"], 0)
        self.assertGreater(sv["summary_counts"]["total_requests_ok"], 0)

        # CLI formatting (width-safe across 48..140), HTML card, and Triage Markdown
        for w in (48, 60, 76, 140):
            txt = format_single_summary(art, color=False, width=w)
            self.assertIn("Chaos Stress Survival & Leak Audit", txt)
            self.assertIn("Survival", txt)
            self.assertIn("SURVIVED", txt)
            for ln in txt.splitlines():
                self.assertLessEqual(ansi_visible_len(ln), min(w, 76), f"stress w={w} overflow: {ln!r}")

        html_out = render_html_report([art])
        self.assertIn("Chaos Stress Survival &amp; Leak Audit", html_out)
        self.assertIn("SURVIVED", html_out)
        self.assertIn("Auto-sized profile:", html_out)

        triage_md = format_maintainer_triage_markdown(art)
        self.assertIn("#### Chaos Stress Survival & Leak Audit", triage_md)
        self.assertIn("[SURVIVED]", triage_md)

        # 3b. Async transport path also handles ChaosSamplingFuzzer + stream=False cleanly
        async_state = _MockServerState(
            is_flare=True,
            model_id="DeepSeek-V4.1-Flash-Async",
            ttft_s=0.006,
            itl_s=0.002,
            use_reasoning_first=False,
            fresh_boot=True,
            flare_caps=mock_state.flare_caps,
            enforce_min_temperature=0.6,
            smart_chaos_responses=True,
        )
        asrv, aurl = _start_mock_server(async_state)
        try:
            a_art = run_benchmark(
                base_url=aurl,
                scenario=load_scenario("stress-chaos"),
                duration_override=0.45,
                warmup_override=0.1,
                drain_override=0.5,
                prompt_scale=0.02,
                output_scale=0.05,
                transport="async",
            )
        finally:
            asrv.shutdown()
            asrv.server_close()

        self.assertTrue(all(t >= 0.6 for t in async_state.seen_temperatures))
        self.assertGreater(async_state.seen_non_stream, 0)
        self.assertEqual(a_art["stress_verdict"]["verdict"], "SURVIVED", f"Async verdict: {a_art['stress_verdict']}")

        # 4. Leak & CRC failure detector catches Helios post-drain bugs
        bad_verdict = evaluate_stress_survival(
            art,
            post_drain_health={
                "engine_detected": "flare",
                "active": 0,
                "pending": 0,
                "retiring_request_slots": 2,
                "kv_codec_crc_failures_delta": 1,
                "free_pages": 500,
                "total_pages": 1000,
            },
            stress_profile=art["stress_profile"],
        )
        self.assertEqual(bad_verdict["verdict"], "BUGS_DETECTED")
        leak_chk = next(c for c in bad_verdict["checks"] if c["name"] == "post_drain_leak_audit")
        self.assertEqual(leak_chk["status"], "FAIL")
        self.assertIn("retiring_slots=2", leak_chk["detail"])
        self.assertIn("kv_codec_crc_err=+1", leak_chk["detail"])

    def test_tb2_narrow_terminal_launcher_and_tui_alignment(self) -> None:
        from tokbench.scenarios import get_scenario_tab_names

        names_all = get_scenario_tab_names("all")
        idx_open = names_all.index("mixed-open")
        idx_stress = names_all.index("stress-chaos")
        probe = {
            "status": "online",
            "engine": "flare",
            "model": "DeepSeek-V4.1-Flash",
            "max_concurrency": 64,
        }
        rec = [Path(f"run_{i}.json") for i in range(53)]
        cfg = LaunchConfig(
            action="run",
            base_url="http://192.168.0.213:8002/v1",
            scenario="mixed-open",
            transport="threads",
            auto_open=True,
            no_thinking=True,
        )

        # 1. Launcher strictly respects width/height, pins Launch footer, aligns 2-col divider, and avoids truncation
        for w, h in ((48, 24), (56, 26), (62, 30), (72, 30), (78, 34), (82, 34), (90, 34), (104, 38)):
            frame = render_launcher_frame(
                scenario_names=names_all,
                selected_idx=idx_open,
                cfg=cfg,
                probe_state=probe,
                recent_runs=rec,
                width=w,
                height=h,
                active_tab="all",
            )
            f_lines = frame.splitlines()
            self.assertLessEqual(len(f_lines), h - 1, f"launcher height overflow at {w}x{h}")
            for ln in f_lines:
                self.assertLessEqual(ansi_visible_len(ln), w, f"launcher width overflow at {w}x{h}: {ln!r}")
            plain_lines = [re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", ln) for ln in f_lines]
            plain = "\n".join(plain_lines)
            self.assertIn("[Enter] Launch Benchmark", plain_lines[-1], f"Launch footer lost at {w}x{h}")
            self.assertIn("DeepSeek-V4.1-Flash", plain)
            for cls_lbl in ("Chat", "Code", "Docs", "Long"):
                self.assertIn(cls_lbl, plain, f"Missing mix class {cls_lbl} at {w}x{h}")

            if w >= 78:
                # Every 2-column scenario row must place the '│' divider at the exact same column index
                grid_lines = [ln for ln in plain_lines[4:] if "│" in ln and "TOKBENCH" not in ln]
                self.assertGreaterEqual(len(grid_lines), 10)
                bar_cols = {ln.index("│") for ln in grid_lines}
                self.assertEqual(len(bar_cols), 1, f"Jagged 2-col divider at w={w}: {bar_cols}\n" + "\n".join(grid_lines))

        # 2. Suite card shows accurate dynamic stage count for stress-chaos (4 stages, not hardcoded 6)
        cfg_stress = LaunchConfig(action="run", base_url="http://192.168.0.213:8002/v1", scenario="stress-chaos")
        f_stress = re.sub(
            r"\x1b\[[0-9;?]*[A-Za-z]",
            "",
            render_launcher_frame(
                scenario_names=names_all,
                selected_idx=idx_stress,
                cfg=cfg_stress,
                probe_state=probe,
                recent_runs=rec,
                width=82,
                height=34,
                active_tab="all",
            ),
        )
        self.assertIn("4 auto-sized chaos stages", f_stress)
        self.assertNotIn("6 sequential", f_stress)

        # 3. LiveMonitor TUI preserves [D]/[Q], Helios PLE, and all 6 lane class tags + state summary at narrow widths
        mon = LiveMonitor(
            title="DeepSeek-V4.1-Flash",
            model="DeepSeek-V4.1-Flash",
            scenario_name="stress-chaos",
            mode="suite",
            concurrency=32,
            endpoint="http://192.168.0.213:8002/v1",
        )
        mon.set_engine("flare")
        mon.set_stage("[1/4:wave-fuzz]", 32)
        mon.set_phase("measure", 22.5, 40.0)
        mon.set_lane_classes(
            ["interactive"] * 6
            + ["agentic_multiturn"] * 6
            + ["heavy_prefill"] * 6
            + ["long_decode"] * 4
            + ["structured_json"] * 5
            + ["tool_calling"] * 5
        )
        mon.on_telemetry(
            "flare",
            {
                "active": 24,
                "pending": 3,
                "total_pages": 1000,
                "free_pages": 150,
                "cached_pages": 260,
                "replay_gpu_ns": 1000,
                "replay_readiness_wait_ns": 50,
                "prefill_tokens": 10000,
            },
        )
        mon.on_telemetry(
            "flare",
            {
                "active": 24,
                "pending": 3,
                "total_pages": 1000,
                "free_pages": 150,
                "cached_pages": 260,
                "replay_gpu_ns": 950_000_000,
                "replay_readiness_wait_ns": 45_000_000,
                "prefill_tokens": 22000,
            },
        )
        for w, h in ((48, 24), (56, 26), (74, 26), (82, 26), (104, 28)):
            frame = mon.render_frame(width=w, height=h)
            f_lines = frame.splitlines()
            self.assertLessEqual(len(f_lines), h - 1, f"TUI height overflow at {w}x{h}")
            for ln in f_lines:
                self.assertLessEqual(ansi_visible_len(ln), w, f"TUI width overflow at {w}x{h}: {ln!r}")
            plain = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", frame)
            self.assertIn("[D]", plain, f"Missing [D] at {w}x{h}")
            self.assertIn("[Q]", plain, f"Missing [Q] at {w}x{h}")
            self.assertIn("PLE:", plain, f"Missing Helios PLE at {w}x{h}")
            self.assertIn("idle:32", plain, f"Missing state summary at {w}x{h}")
            for tag in ("Chat:", "Code:", "Docs:", "Long:", "JSON:", "Tool:"):
                self.assertIn(tag, plain, f"Missing lane tag {tag} at {w}x{h}")

    def test_tb2_chatbot_multiturn_and_retired_mixed_aliases(self) -> None:
        from tokbench.scenarios import CORE_SCENARIOS, get_scenario_tab_names

        # 1. Trimmed duplicate mixed-c* clones removed from menu but preserved as hidden CLI aliases
        retired_expected = {
            "mixed-c4": 4,
            "mixed-c16": 16,
            "mixed-c64": 64,
            "high-c128": 128,
            "realistic-prod": 32,
        }
        all_tabs = get_scenario_tab_names("all")
        self.assertIn("chat-bot", SCENARIOS)
        self.assertIn("chat-bot", CORE_SCENARIOS)
        self.assertEqual(len(SCENARIOS), 25)
        for old_name, exp_c in retired_expected.items():
            self.assertNotIn(old_name, SCENARIOS)
            self.assertNotIn(old_name, all_tabs)
            loaded = load_scenario(old_name)
            self.assertEqual(loaded["concurrency"], exp_c)

        # Alias `chatbot` resolves cleanly to `chat-bot`
        cb_spec = load_scenario("chatbot")
        self.assertEqual(cb_spec["name"], "chat-bot")
        self.assertEqual(cb_spec["concurrency"], 24)
        self.assertGreaterEqual(float(cb_spec["temperature"]), 0.6)

        # 2. Multi-turn conversational prompt generation: shared persona, no tool/code dumps, real echo
        cls_spec = cb_spec["classes"][0]
        self.assertEqual(cls_spec["kind"], "chat_multiturn")
        fac = DeterministicPromptFactory(
            seed=42,
            run_nonce="cbtest",
            lane_classes=[cls_spec, cls_spec],
            echo_assistant=True,
        )
        r0 = fac.next_request(0, cls_spec)
        r1_lane1 = fac.next_request(1, cls_spec)
        self.assertIsNone(r0.tools)
        self.assertEqual(r0.turn_index, 0)
        self.assertEqual(len(r0.messages), 2)
        self.assertEqual(r0.messages[0]["role"], "system")
        self.assertIn("helpful, friendly", r0.messages[0]["content"].lower())
        self.assertNotIn("Shared Workspace & Tool Definitions", r0.messages[0]["content"])
        self.assertNotIn("struct ", r0.messages[1]["content"])
        # Lane 0 and Lane 1 use slots 0 and 1 of the shared chatbot persona pool
        self.assertEqual(r1_lane1.messages[0]["role"], "system")

        fac.record_assistant_reply(0, "Here is my custom assistant answer for turn 1!", "")
        r0_t2 = fac.next_request(0, cls_spec)
        self.assertEqual(r0_t2.turn_index, 1)
        self.assertEqual(r0_t2.expected_cache_mode, "prefix_hit")
        self.assertEqual(len(r0_t2.messages), 4)
        self.assertEqual(r0_t2.messages[2]["role"], "assistant")
        self.assertEqual(r0_t2.messages[2]["content"], "Here is my custom assistant answer for turn 1!")
        self.assertEqual(r0_t2.messages[3]["role"], "user")

        # 3. End-to-end chat-bot benchmark run against mock Flare server enforcing temp >= 0.6
        fast_cb = load_scenario("chat-bot")
        fast_cb["classes"][0]["think_time_ms"] = [10, 30]
        state = _MockServerState(
            is_flare=True,
            model_id="ChatBot-Test",
            ttft_s=0.008,
            itl_s=0.002,
            use_reasoning_first=False,
            enforce_min_temperature=0.6,
        )
        srv, url = _start_mock_server(state)
        try:
            art = run_benchmark(
                base_url=url,
                scenario=fast_cb,
                concurrency_override=4,
                warmup_override=0.1,
                duration_override=0.8,
                drain_override=0.8,
                output_scale=0.1,
            )
        finally:
            srv.shutdown()
            srv.server_close()

        self.assertEqual(art["primary"]["comparability"]["errors"], 0)
        self.assertGreater(art["primary"]["comparability"]["completed_ok"], 4)
        self.assertTrue(all(t >= 0.6 for t in state.seen_temperatures))
        self.assertIn("chat_multiturn", art["primary"]["by_class"])
        # Multi-turn history grew beyond 1 turn (mock server credits cached tokens whenever len(messages) > 2)
        self.assertGreater(state.reused_tokens, 0)

        txt = format_single_summary(art, color=False, width=76)
        self.assertIn("chat-bot", txt)
        self.assertIn("Bot", txt)
        html_out = render_html_report([art])
        self.assertIn("chat-bot", html_out)


if __name__ == "__main__":
    unittest.main()
