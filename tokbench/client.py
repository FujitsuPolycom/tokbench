"""Zero-dependency OpenAI-compatible HTTP/SSE streaming client."""

from __future__ import annotations

import http.client
import json
import ssl
import threading
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from .corpus import GeneratedRequest


@dataclass
class StreamEvent:
    """Single non-empty output SSE arrival recorded on the client monotonic clock."""

    t_perf: float
    raw_token_count: int  # exact if token_ids provided, else 1 per non-empty SSE delta
    is_reasoning: bool = False


@dataclass
class RequestRecord:
    """Complete timing, token, and status record for one HTTP request."""

    request_id: str
    traffic_class: str
    lane_id: int
    turn_index: int
    session_id: str
    expected_cache_mode: str
    target_prompt_tokens: int
    max_tokens: int
    prompt_fingerprint: str

    sent_perf: float
    first_token_perf: float | None = None
    finished_perf: float = 0.0

    status: str = "ok"  # "ok" | "cancelled_shutdown" | "http_error" | "client_error"
    http_status: int | None = None
    error_message: str | None = None
    finish_reason: str | None = None

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    reasoning_tokens: int | None = None
    token_count_source: str = "usage"  # "usage" | "token_ids" | "estimated_chunks"

    events: list[StreamEvent] = field(default_factory=list)
    assistant_content: str = ""
    assistant_reasoning: str = ""
    scheduled_perf: float | None = None
    is_cooldown: bool = False

    @property
    def queue_wait_ms(self) -> float | None:
        if self.scheduled_perf is None:
            return None
        return max(0.0, (self.sent_perf - self.scheduled_perf) * 1000.0)

    @property
    def ttft_ms(self) -> float | None:
        if self.first_token_perf is None:
            return None
        return (self.first_token_perf - self.sent_perf) * 1000.0

    @property
    def e2e_ms(self) -> float:
        return max(0.0, (self.finished_perf - self.sent_perf) * 1000.0)

    @property
    def effective_completion_tokens(self) -> int:
        if self.completion_tokens is not None:
            return self.completion_tokens
        return sum(e.raw_token_count for e in self.events)

    @property
    def early_eos(self) -> bool:
        if self.status != "ok":
            return False
        threshold = int(self.max_tokens * 0.95)
        if self.finish_reason == "stop":
            return self.effective_completion_tokens < threshold
        if self.completion_tokens is not None and self.completion_tokens < threshold:
            return self.finish_reason not in ("length",)
        return False

    @property
    def user_decode_tok_s(self) -> float | None:
        """Per-user streaming speed (tokens/sec) from first token to last token."""
        if self.status != "ok" or self.first_token_perf is None:
            return None
        toks = self.effective_completion_tokens
        if toks <= 1:
            return None
        end_perf = self.events[-1].t_perf if len(self.events) >= 2 else self.finished_perf
        decode_s = end_perf - self.first_token_perf
        if decode_s <= 0.001:
            return None
        return (toks - 1) / decode_s

    @property
    def tpot_ms(self) -> float | None:
        spd = self.user_decode_tok_s
        return (1000.0 / spd) if spd and spd > 0 else None


def normalize_endpoints(base_url: str) -> tuple[str, str, str, str]:
    """Return (origin_base, chat_path, models_path, metrics_path) cleanly."""
    parsed = urlsplit(base_url.strip().rstrip("/"))
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid --base-url: {base_url!r}")
    origin = f"{parsed.scheme}://{parsed.netloc}"
    path = parsed.path.rstrip("/")
    if path.endswith("/v1/chat/completions"):
        prefix = path[: -len("/v1/chat/completions")]
        chat_path = path
        models_path = f"{prefix}/v1/models"
        metrics_path = f"{prefix}/metrics"
    elif path.endswith("/v1"):
        prefix = path[: -len("/v1")]
        chat_path = f"{path}/chat/completions"
        models_path = f"{path}/models"
        metrics_path = f"{prefix}/metrics"
    else:
        chat_path = f"{path}/v1/chat/completions"
        models_path = f"{path}/v1/models"
        metrics_path = f"{path}/metrics"
    return origin, chat_path, models_path, metrics_path


class OpenAISSEClient:
    """Thread-safe zero-dep HTTP/1.1 streaming client with clean force-cancel."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 180.0,
        insecure_tls: bool = False,
        include_stream_options: bool = True,
        temperature: float = 0.0,
        seed: int | None = 42,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.origin, self.chat_path, self.models_path, self.metrics_path = normalize_endpoints(base_url)
        parsed = urlsplit(self.origin)
        self.scheme = parsed.scheme
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.extra_body = dict(extra_body or {})
        self.temperature = temperature
        self.seed = seed

        self._ssl_ctx: ssl.SSLContext | None = None
        if self.scheme == "https":
            self._ssl_ctx = ssl._create_unverified_context() if insecure_tls else ssl.create_default_context()

        self._lock = threading.Lock()
        self._include_stream_options = include_stream_options
        self._active_conns: set[http.client.HTTPConnection] = set()

    def _new_connection(self, timeout: float | None = None) -> http.client.HTTPConnection:
        t = self.timeout_seconds if timeout is None else timeout
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=t, context=self._ssl_ctx)
        return http.client.HTTPConnection(self.host, self.port, timeout=t)

    def _headers(self, *, json_body: bool = True, accept: str | None = None) -> dict[str, str]:
        h: dict[str, str] = {
            "Accept": accept or ("text/event-stream, application/json" if json_body else "application/json"),
            "Connection": "close",
        }
        if json_body:
            h["Content-Type"] = "application/json"
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def get_json(self, path: str, *, timeout: float = 5.0) -> tuple[int, Any]:
        conn = self._new_connection(timeout=timeout)
        try:
            conn.request("GET", path, headers=self._headers(json_body=False, accept="application/json"))
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                return resp.status, raw.decode("utf-8", errors="replace")
            return resp.status, json.loads(raw.decode("utf-8", errors="replace"))
        finally:
            conn.close()

    def get_text(self, path: str, *, timeout: float = 5.0) -> tuple[int, str]:
        conn = self._new_connection(timeout=timeout)
        try:
            # Explicit Prometheus text Accept header so Flare /metrics does not negotiate JSON
            conn.request(
                "GET",
                path,
                headers=self._headers(json_body=False, accept="text/plain; version=0.0.4, text/plain;q=0.9, */*;q=0.1"),
            )
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, raw
        finally:
            conn.close()

    def abort_all_inflight(self) -> None:
        """Shutdown sockets for any requests blocked at drain/Ctrl+C (worker finally closes conn)."""
        with self._lock:
            conns = list(self._active_conns)
        for conn in conns:
            try:
                sock = conn.sock
                if sock is not None:
                    try:
                        sock.shutdown(2)
                    except OSError:
                        pass
            except Exception:
                pass

    def _build_payload(self, model: str, req: GeneratedRequest, *, with_stream_options: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": req.messages,
            "max_tokens": req.max_tokens,
            "stream": True,
            "temperature": self.temperature,
        }
        if self.seed is not None:
            body["seed"] = self.seed
        if with_stream_options:
            body["stream_options"] = {"include_usage": True}
        if req.tools:
            body["tools"] = req.tools
        if self.extra_body:
            for k, v in self.extra_body.items():
                if k != "stream":  # never allow extra_body to disable SSE streaming
                    body[k] = v
        return body

    def send_streaming(
        self,
        model: str,
        req: GeneratedRequest,
        *,
        cancel_event: threading.Event,
        on_token: Any = None,
        capture_text: bool = False,
        scheduled_perf: float | None = None,
        is_cooldown: bool = False,
    ) -> RequestRecord:
        with self._lock:
            use_stream_opts = self._include_stream_options

        rec = self._send_once(
            model,
            req,
            with_stream_options=use_stream_opts,
            cancel_event=cancel_event,
            on_token=on_token,
            capture_text=capture_text,
            scheduled_perf=scheduled_perf,
            is_cooldown=is_cooldown,
        )

        # Graceful automatic fallback if a server rejects `stream_options` (any 400/422 mentions or generic unknown field).
        if (
            use_stream_opts
            and rec.status == "http_error"
            and rec.http_status in (400, 422)
            and rec.error_message
            and any(k in rec.error_message.lower() for k in ("stream_options", "unknown field", "extra_forbidden", "unrecognized"))
            and not cancel_event.is_set()
        ):
            with self._lock:
                self._include_stream_options = False
            rec = self._send_once(
                model,
                req,
                with_stream_options=False,
                cancel_event=cancel_event,
                on_token=on_token,
                capture_text=capture_text,
                scheduled_perf=scheduled_perf,
                is_cooldown=is_cooldown,
            )

        return rec

    def _send_once(
        self,
        model: str,
        req: GeneratedRequest,
        *,
        with_stream_options: bool,
        cancel_event: threading.Event,
        on_token: Any = None,
        capture_text: bool = False,
        scheduled_perf: float | None = None,
        is_cooldown: bool = False,
    ) -> RequestRecord:
        payload = json.dumps(
            self._build_payload(model, req, with_stream_options=with_stream_options),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")

        conn = self._new_connection()
        with self._lock:
            self._active_conns.add(conn)

        record = RequestRecord(
            request_id=req.request_id,
            traffic_class=req.traffic_class,
            lane_id=req.lane_id,
            turn_index=req.turn_index,
            session_id=req.session_id,
            expected_cache_mode=req.expected_cache_mode,
            target_prompt_tokens=req.target_prompt_tokens,
            max_tokens=req.max_tokens,
            prompt_fingerprint=req.prompt_fingerprint,
            sent_perf=time.perf_counter(),
            scheduled_perf=scheduled_perf,
            is_cooldown=is_cooldown,
        )

        saw_token_ids = False
        saw_done = False
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        try:
            if cancel_event.is_set():
                record.status = "cancelled_shutdown"
                record.finished_perf = time.perf_counter()
                return record

            # Connect before stamping sent_perf so TCP/TLS handshake does not inflate TTFT
            conn.connect()
            record.sent_perf = time.perf_counter()
            conn.request("POST", self.chat_path, body=payload, headers=self._headers(json_body=True))
            resp = conn.getresponse()
            record.http_status = resp.status
            if resp.status != 200:
                err_body = resp.read(2048).decode("utf-8", errors="replace").strip()
                record.status = "http_error"
                record.error_message = f"HTTP {resp.status}: {err_body[:300]}"
                record.finished_perf = time.perf_counter()
                return record

            ctype = (resp.getheader("Content-Type") or "").lower()
            if "application/json" in ctype and "event-stream" not in ctype:
                raw_json = resp.read(4096).decode("utf-8", errors="replace").strip()
                record.status = "http_error"
                record.error_message = f"Non-SSE JSON response: {raw_json[:300]}"
                record.finished_perf = time.perf_counter()
                return record

            while True:
                if cancel_event.is_set():
                    record.status = "cancelled_shutdown"
                    record.finished_perf = time.perf_counter()
                    return record

                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.strip()
                if not line or line.startswith(b":"):
                    continue
                if not line.startswith(b"data:"):
                    continue

                data = line[5:].strip()
                if data == b"[DONE]":
                    saw_done = True
                    break

                now = time.perf_counter()
                try:
                    event = json.loads(data.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue

                if not isinstance(event, dict):
                    continue
                if "error" in event and event["error"]:
                    record.status = "http_error"
                    record.error_message = str(event["error"])[:300]
                    record.finished_perf = now
                    return record

                usage = event.get("usage")
                if isinstance(usage, dict):
                    if isinstance(usage.get("prompt_tokens"), int):
                        record.prompt_tokens = usage["prompt_tokens"]
                    if isinstance(usage.get("completion_tokens"), int):
                        record.completion_tokens = usage["completion_tokens"]
                    ptd = usage.get("prompt_tokens_details")
                    if isinstance(ptd, dict) and isinstance(ptd.get("cached_tokens"), int):
                        record.cached_tokens = ptd["cached_tokens"]
                    elif isinstance(usage.get("prompt_cache_hit_tokens"), int):
                        record.cached_tokens = usage["prompt_cache_hit_tokens"]
                    ctd = usage.get("completion_tokens_details")
                    if isinstance(ctd, dict) and isinstance(ctd.get("reasoning_tokens"), int):
                        record.reasoning_tokens = ctd["reasoning_tokens"]

                # llama.cpp timings.cache_n & Flare reused_prompt_tokens fallback
                if record.cached_tokens is None:
                    if isinstance(event.get("reused_prompt_tokens"), int):
                        record.cached_tokens = event["reused_prompt_tokens"]
                    else:
                        timings = event.get("timings")
                        if isinstance(timings, dict) and isinstance(timings.get("cache_n"), int):
                            record.cached_tokens = timings["cache_n"]

                choices = event.get("choices")
                if isinstance(choices, list) and choices:
                    ch = choices[0]
                    if isinstance(ch, dict):
                        fr = ch.get("finish_reason")
                        if isinstance(fr, str) and fr:
                            record.finish_reason = fr

                        delta = ch.get("delta") or {}
                        token_ids = ch.get("token_ids")
                        has_content = False
                        is_reasoning = False
                        raw_count = 0

                        if isinstance(token_ids, list) and token_ids:
                            saw_token_ids = True
                            has_content = True
                            raw_count = len(token_ids)
                            if capture_text and isinstance(delta, dict):
                                if isinstance(delta.get("content"), str) and delta["content"]:
                                    content_parts.append(delta["content"])
                                r_txt = delta.get("reasoning_content") or delta.get("reasoning")
                                if isinstance(r_txt, str) and r_txt:
                                    reasoning_parts.append(r_txt)
                        elif isinstance(delta, dict):
                            content = delta.get("content")
                            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                            tool_calls = delta.get("tool_calls")
                            if isinstance(content, str) and len(content) > 0:
                                has_content = True
                                raw_count = 1
                                if capture_text:
                                    content_parts.append(content)
                            elif isinstance(reasoning, str) and len(reasoning) > 0:
                                has_content = True
                                is_reasoning = True
                                raw_count = 1
                                if capture_text:
                                    reasoning_parts.append(reasoning)
                            elif isinstance(tool_calls, list) and len(tool_calls) > 0:
                                has_content = True
                                raw_count = 1

                        if has_content:
                            if record.first_token_perf is None:
                                record.first_token_perf = now
                            record.events.append(StreamEvent(t_perf=now, raw_token_count=raw_count, is_reasoning=is_reasoning))
                            if on_token is not None:
                                on_token(raw_count, is_reasoning)

            record.finished_perf = time.perf_counter()
            if capture_text:
                record.assistant_content = "".join(content_parts)
                record.assistant_reasoning = "".join(reasoning_parts)

            if record.completion_tokens is not None:
                record.token_count_source = "usage"
            elif saw_token_ids:
                record.completion_tokens = sum(e.raw_token_count for e in record.events)
                record.token_count_source = "token_ids"
            else:
                record.completion_tokens = sum(e.raw_token_count for e in record.events)
                record.token_count_source = "estimated_chunks"

            if not record.events and record.completion_tokens == 0:
                record.status = "http_error"
                record.error_message = "Empty SSE response (0 output tokens received)"
            elif not saw_done and record.finish_reason is None:
                # Premature TCP EOF mid-stream before [DONE] or finish_reason
                record.status = "client_error"
                record.error_message = "Truncated SSE stream (EOF before [DONE] / finish_reason)"

            return record
        except Exception as exc:
            record.finished_perf = time.perf_counter()
            if cancel_event.is_set():
                record.status = "cancelled_shutdown"
            else:
                record.status = "client_error"
                record.error_message = f"{type(exc).__name__}: {exc}"[:300]
            return record
        finally:
            with self._lock:
                self._active_conns.discard(conn)
            try:
                conn.close()
            except Exception:
                pass
