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
        cfg = LaunchConfig(action="run", base_url="http://127.0.0.1:8000", scenario="realistic-prod")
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
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(proc_ok.returncode, 0, proc_ok.stdout + proc_ok.stderr)
                self.assertIn("PASS", proc_ok.stdout)

                proc_bad = subprocess.run(
                    [sys.executable, str(ROOT / "tokbench.py"), "compare", str(p_base), str(p_bad), "--fail-on-regression", "5%", "--no-color"],
                    capture_output=True, text=True, check=False,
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
            capture_output=True, text=True, check=False,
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

        # 1. Pure ladder mapping checks
        self.assertEqual(select_default_mixed_scenario(None), ("mixed-c32", None))
        self.assertEqual(select_default_mixed_scenario(4), ("mixed-c4", None))
        self.assertEqual(select_default_mixed_scenario(8), ("mixed-c8", None))
        self.assertEqual(select_default_mixed_scenario(16), ("mixed-c16", None))
        self.assertEqual(select_default_mixed_scenario(24), ("mixed-c32", 24))
        self.assertEqual(select_default_mixed_scenario(32), ("mixed-c32", None))
        self.assertEqual(select_default_mixed_scenario(64), ("mixed-c64", None))
        self.assertEqual(select_default_mixed_scenario(512), ("mixed-c64", None))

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
                            capture_output=True, text=True, check=False,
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
        self.assertIn("Q stop & summarize", f1)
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
            self.assertIn("PARTIAL", txt.splitlines()[-7])  # bottom summary card top border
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


if __name__ == "__main__":
    unittest.main()
