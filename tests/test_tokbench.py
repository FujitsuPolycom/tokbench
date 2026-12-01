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
    ) -> None:
        self.is_flare = is_flare
        self.model_id = model_id
        self.ttft_s = ttft_s
        self.itl_s = itl_s
        self.inject_stall_s = inject_stall_s
        self.reject_stream_options = reject_stream_options
        self.use_reasoning_first = use_reasoning_first
        self.lock = threading.Lock()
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
                body = json.dumps({"object": "list", "data": [{"id": state.model_id}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if state.is_flare and self.path == "/metrics?format=json":
                with state.lock:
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
                        "cached_pages": 640,
                        "free_pages": 40,
                        "total_pages": 1000,
                        "page_tokens": 64,
                        "host_hits": 2,
                        "host_reused_tokens": 512,
                        "host_memory_records": 4,
                        "host_disk_records": 0,
                        "host_bytes_out": 1024 * 1024,
                        "host_bytes_in": 512 * 1024,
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

            messages = req.get("messages") or []
            total_chars = sum(len(m.get("content", "")) for m in messages)
            prompt_tokens = max(32, total_chars // 4)
            prefix_key = messages[0].get("content", "")[:120] if messages else ""
            with state.lock:
                cached = int(prompt_tokens * 0.65) if prefix_key in state.seen_prefixes and len(messages) > 2 else 0
                state.seen_prefixes.add(prefix_key)
                state.active += 1

            max_tokens = min(int(req.get("max_tokens", 16)), 12)
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()

                time.sleep(state.ttft_s)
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

                final = {
                    "id": "cmpl-test",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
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

    def test_launcher_menu_and_colored_narrow_summary(self) -> None:
        cfg = LaunchConfig(action="run", base_url="http://192.168.0.213:8002", scenario="realistic-prod")
        probe = {"status": "online", "engine": "flare", "model": "DeepSeek-V4.1-Flash"}
        names = list(SCENARIOS.keys())
        for test_w, test_h in ((54, 28), (104, 36)):
            frame = render_launcher_frame(
                scenario_names=names,
                selected_idx=names.index("realistic-prod"),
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
            self.assertIn("realistic-prod", plain)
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


if __name__ == "__main__":
    unittest.main()
