"""Zero-dependency OpenAI-compatible HTTP/SSE streaming client."""

from __future__ import annotations

import http.client
import json
import socket
import ssl
import threading
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from .corpus import GeneratedRequest

_STALE_CONN_ERRORS = (
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
    ConnectionResetError,
    BrokenPipeError,
    ConnectionAbortedError,
    ssl.SSLEOFError,
    ssl.SSLZeroReturnError,
)

MAX_CAPTURE_TEXT_CHARS = 16384


def _append_capped_text(parts: list[str], current_len: int, text: str, limit: int = MAX_CAPTURE_TEXT_CHARS) -> int:
    """Append text into parts without exceeding limit characters total."""
    if not text or current_len >= limit:
        return current_len
    rem = limit - current_len
    chunk = text if len(text) <= rem else text[:rem]
    parts.append(chunk)
    return current_len + len(chunk)


def _accumulate_tool_calls(
    tool_calls_acc: dict[int, dict[str, Any]],
    tool_calls_delta: list[Any],
) -> tuple[bool, int]:
    """Merge OpenAI streaming delta.tool_calls items into tool_calls_acc.

    Returns (has_any_valid_item, added_answer_chars).
    """
    has_any = False
    added_chars = 0
    for tc in tool_calls_delta:
        if not isinstance(tc, dict):
            continue
        has_any = True
        raw_idx = tc.get("index", 0)
        if isinstance(raw_idx, bool) or raw_idx is None:
            idx = 0
        else:
            try:
                idx = int(raw_idx)
            except (TypeError, ValueError):
                idx = 0

        entry = tool_calls_acc.get(idx)
        if entry is None:
            entry = {
                "id": "",
                "type": "function",
                "function": {"name": "", "arguments": ""},
            }
            tool_calls_acc[idx] = entry

        tc_id = tc.get("id")
        if tc_id:
            entry["id"] = str(tc_id)
        tc_type = tc.get("type")
        if tc_type:
            entry["type"] = str(tc_type)

        fn = tc.get("function")
        if isinstance(fn, dict):
            fn_name = fn.get("name")
            if fn_name:
                name_str = str(fn_name)
                if name_str and entry["function"]["name"] != name_str:
                    entry["function"]["name"] += name_str
                    added_chars += len(name_str)
            fn_args = fn.get("arguments")
            if fn_args is not None:
                args_str = str(fn_args)
                if args_str:
                    added_chars += len(args_str)
                    rem = MAX_CAPTURE_TEXT_CHARS - len(entry["function"]["arguments"])
                    if rem > 0:
                        chunk = args_str if len(args_str) <= rem else args_str[:rem]
                        entry["function"]["arguments"] += chunk
    return has_any, added_chars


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

    status: str = "ok"  # "ok" | "cancelled_shutdown" | "client_aborted" | "http_error" | "client_error"
    http_status: int | None = None
    error_message: str | None = None
    finish_reason: str | None = None
    client_aborted: bool = False
    abort_phase: str | None = None  # "prefill" | "decode" | None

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

    first_answer_perf: float | None = None
    reasoning_chunks: int = 0
    answer_chunks: int = 0
    reasoning_chars: int = 0
    answer_chars: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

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
    def ttfa_ms(self) -> float | None:
        if self.first_answer_perf is None:
            return None
        return (self.first_answer_perf - self.sent_perf) * 1000.0

    @property
    def has_reasoning(self) -> bool:
        return self.reasoning_chars > 0 or self.reasoning_chunks > 0

    @property
    def think_pct(self) -> float | None:
        total = self.reasoning_chars + self.answer_chars
        if self.reasoning_chars > 0 and total > 0:
            return round(self.reasoning_chars / total * 100.0, 1)
        return None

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
        keep_alive: bool = True,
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
        self.keep_alive = keep_alive

        self._ssl_ctx: ssl.SSLContext | None = None
        if self.scheme == "https":
            self._ssl_ctx = ssl._create_unverified_context() if insecure_tls else ssl.create_default_context()

        self._lock = threading.Lock()
        self._include_stream_options = include_stream_options
        self._active_conns: set[http.client.HTTPConnection] = set()
        self._pooled_conns: set[http.client.HTTPConnection] = set()
        self._local = threading.local()

    def _new_connection(self, timeout: float | None = None) -> http.client.HTTPConnection:
        t = self.timeout_seconds if timeout is None else timeout
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=t, context=self._ssl_ctx)
        return http.client.HTTPConnection(self.host, self.port, timeout=t)

    def _headers(
        self,
        *,
        json_body: bool = True,
        accept: str | None = None,
        keep_alive: bool | None = None,
    ) -> dict[str, str]:
        use_keep_alive = self.keep_alive if keep_alive is None else keep_alive
        h: dict[str, str] = {
            "Accept": accept or ("text/event-stream, application/json" if json_body else "application/json"),
            "Connection": "keep-alive" if use_keep_alive else "close",
        }
        if json_body:
            h["Content-Type"] = "application/json"
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def get_json(self, path: str, *, timeout: float = 5.0) -> tuple[int, Any]:
        conn = self._new_connection(timeout=timeout)
        try:
            conn.request("GET", path, headers=self._headers(json_body=False, accept="application/json", keep_alive=False))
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
                headers=self._headers(
                    json_body=False,
                    accept="text/plain; version=0.0.4, text/plain;q=0.9, */*;q=0.1",
                    keep_alive=False,
                ),
            )
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, raw
        finally:
            conn.close()

    def _open_fresh_connection(self) -> tuple[http.client.HTTPConnection, bool]:
        conn = self._new_connection()
        with self._lock:
            self._active_conns.add(conn)
            if self.keep_alive:
                self._pooled_conns.add(conn)
        return conn, False

    def _acquire_connection(self) -> tuple[http.client.HTTPConnection, bool]:
        if self.keep_alive:
            cached: http.client.HTTPConnection | None = getattr(self._local, "conn", None)
            if cached is not None:
                self._local.conn = None
                with self._lock:
                    if cached in self._pooled_conns and cached.sock is not None:
                        self._active_conns.add(cached)
                        return cached, True
                    self._pooled_conns.discard(cached)
                try:
                    cached.close()
                except Exception:
                    pass
        return self._open_fresh_connection()

    def _release_connection(self, conn: http.client.HTTPConnection, *, keep: bool) -> None:
        prev_to_close: http.client.HTTPConnection | None = None
        close_conn = False
        with self._lock:
            self._active_conns.discard(conn)
            if keep and self.keep_alive and conn in self._pooled_conns and conn.sock is not None:
                prev: http.client.HTTPConnection | None = getattr(self._local, "conn", None)
                self._local.conn = conn
                if prev is not None and prev is not conn:
                    self._pooled_conns.discard(prev)
                    prev_to_close = prev
            else:
                self._pooled_conns.discard(conn)
                close_conn = True
        if prev_to_close is not None:
            try:
                prev_to_close.close()
            except Exception:
                pass
        if close_conn:
            try:
                conn.close()
            except Exception:
                pass

    def _drain_response_for_reuse(
        self,
        conn: http.client.HTTPConnection,
        resp: http.client.HTTPResponse,
        cancel_event: threading.Event,
    ) -> bool:
        """Drain trailing framing bytes (e.g. chunked 0\\r\\n\\r\\n) after [DONE] before reusing conn."""
        if not self.keep_alive or cancel_event.is_set() or resp.will_close:
            return False
        conn_hdr = resp.getheader("Connection") or ""
        if any(tok.strip().lower() == "close" for tok in conn_hdr.split(",")):
            return False
        sock = conn.sock
        if sock is None:
            return False

        if not resp.isclosed():
            drained = 0
            timeout_changed = False
            drain_ok = True
            try:
                sock.settimeout(0.25)
                timeout_changed = True
                while not resp.isclosed() and drained < 65536:
                    if cancel_event.is_set():
                        drain_ok = False
                        break
                    extra = resp.read(4096)
                    if not extra:
                        break
                    drained += len(extra)
            except (TimeoutError, OSError, http.client.HTTPException):
                drain_ok = False
            finally:
                if timeout_changed:
                    try:
                        if conn.sock is not None:
                            conn.sock.settimeout(self.timeout_seconds)
                    except OSError:
                        drain_ok = False
            if not drain_ok:
                return False

        return (
            resp.isclosed()
            and not resp.will_close
            and conn.sock is not None
            and not cancel_event.is_set()
        )

    def abort_all_inflight(self) -> None:
        """Shutdown active sockets at drain/Ctrl+C and close idle pooled sockets."""
        with self._lock:
            active = list(self._active_conns)
            idle = list(self._pooled_conns - self._active_conns)
            self._pooled_conns.clear()
        self._local.conn = None
        for conn in active:
            try:
                sock = conn.sock
                if sock is not None:
                    try:
                        sock.shutdown(2)
                    except OSError:
                        pass
            except Exception:
                pass
        for conn in idle:
            try:
                conn.close()
            except Exception:
                pass

    def close(self) -> None:
        """Close all pooled connections cleanly."""
        with self._lock:
            active = list(self._active_conns)
            idle = list(self._pooled_conns - self._active_conns)
            self._pooled_conns.clear()
        self._local.conn = None
        for conn in idle:
            try:
                conn.close()
            except Exception:
                pass
        for conn in active:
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
        want_stream = bool(getattr(req, "stream", True))
        body: dict[str, Any] = {
            "model": model,
            "messages": req.messages,
            "max_tokens": req.max_tokens,
            "stream": want_stream,
            "temperature": self.temperature,
        }
        if self.seed is not None:
            body["seed"] = self.seed
        if want_stream and with_stream_options:
            body["stream_options"] = {"include_usage": True}
        if req.tools:
            body["tools"] = req.tools
            tool_choice = getattr(req, "tool_choice", None)
            if tool_choice is not None:
                body["tool_choice"] = tool_choice
        response_format = getattr(req, "response_format", None)
        if response_format:
            body["response_format"] = response_format
        req_overrides = getattr(req, "request_overrides", None)
        if isinstance(req_overrides, dict):
            for k, v in req_overrides.items():
                if k not in ("stream", "model", "messages"):
                    body[k] = v
        if self.extra_body:
            for k, v in self.extra_body.items():
                if k != "stream":  # never allow extra_body to override stream mode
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
        abort_after_ms: float | None = None,
        abort_after_chunks: int | None = None,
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
            abort_after_ms=abort_after_ms,
            abort_after_chunks=abort_after_chunks,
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
                abort_after_ms=abort_after_ms,
                abort_after_chunks=abort_after_chunks,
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
        abort_after_ms: float | None = None,
        abort_after_chunks: int | None = None,
    ) -> RequestRecord:
        payload = json.dumps(
            self._build_payload(model, req, with_stream_options=with_stream_options),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")

        abort_ms: float | None = (
            float(abort_after_ms)
            if (abort_after_ms is not None and float(abort_after_ms) > 0.0)
            else None
        )
        abort_chunks: int | None = (
            int(abort_after_chunks)
            if (abort_after_chunks is not None and int(abort_after_chunks) > 0)
            else None
        )
        abort_deadline: float | None = None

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

        if cancel_event.is_set():
            record.status = "cancelled_shutdown"
            record.finished_perf = time.perf_counter()
            return record

        headers = self._headers(json_body=True, keep_alive=self.keep_alive)
        conn, reused = self._acquire_connection()
        resp: http.client.HTTPResponse | None = None
        keep_conn = False
        saw_token_ids = False
        saw_done = False
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        content_len = 0
        reasoning_len = 0
        tool_calls_acc: dict[int, dict[str, Any]] = {}

        def _finish_client_abort(phase: str) -> RequestRecord:
            record.status = "client_aborted"
            record.client_aborted = True
            record.abort_phase = phase
            record.finished_perf = time.perf_counter()
            if capture_text:
                record.assistant_content = "".join(content_parts)
                record.assistant_reasoning = "".join(reasoning_parts)
            if tool_calls_acc:
                record.tool_calls = [tool_calls_acc[k] for k in sorted(tool_calls_acc)]
            if record.completion_tokens is None:
                record.completion_tokens = sum(e.raw_token_count for e in record.events)
                record.token_count_source = "token_ids" if saw_token_ids else "estimated_chunks"
            return record

        try:
            for _attempt in range(2):
                if cancel_event.is_set():
                    record.status = "cancelled_shutdown"
                    record.finished_perf = time.perf_counter()
                    return record

                try:
                    # Connect before stamping sent_perf so TCP/TLS handshake does not inflate TTFT
                    if conn.sock is None:
                        conn.connect()
                    record.sent_perf = time.perf_counter()
                    abort_deadline = (
                        (record.sent_perf + abort_ms / 1000.0)
                        if abort_ms is not None
                        else None
                    )
                    conn.request("POST", self.chat_path, body=payload, headers=headers)
                    if abort_deadline is not None and conn.sock is not None:
                        rem_s = abort_deadline - time.perf_counter()
                        if rem_s <= 0.0:
                            return _finish_client_abort("prefill")
                        conn.sock.settimeout(min(self.timeout_seconds, max(0.01, rem_s)))
                    resp = conn.getresponse()
                    break
                except _STALE_CONN_ERRORS:
                    if reused and not cancel_event.is_set():
                        # Dead keep-alive socket before any response bytes: discard and retry once transparently.
                        self._release_connection(conn, keep=False)
                        conn, reused = self._open_fresh_connection()
                        continue
                    raise

            if resp is None:
                raise RuntimeError("No HTTP response received")
            record.http_status = resp.status
            if resp.status != 200:
                err_body = resp.read(2048).decode("utf-8", errors="replace").strip()
                record.status = "http_error"
                record.error_message = f"HTTP {resp.status}: {err_body[:300]}"
                record.finished_perf = time.perf_counter()
                return record

            want_stream = bool(getattr(req, "stream", True))
            ctype = (resp.getheader("Content-Type") or "").lower()
            if "application/json" in ctype and "event-stream" not in ctype:
                if not want_stream:
                    raw_body = resp.read().decode("utf-8", errors="replace").strip()
                    now = time.perf_counter()
                    try:
                        jobj = json.loads(raw_body)
                    except json.JSONDecodeError as exc:
                        record.status = "http_error"
                        record.error_message = f"Invalid non-stream JSON: {exc}"
                        record.finished_perf = now
                        return record
                    if not isinstance(jobj, dict) or jobj.get("error"):
                        record.status = "http_error"
                        record.error_message = str((jobj or {}).get("error") if isinstance(jobj, dict) else raw_body)[:300]
                        record.finished_perf = now
                        return record
                    usage = jobj.get("usage")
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
                    choices = jobj.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        ch0 = choices[0]
                        if ch0.get("finish_reason"):
                            record.finish_reason = str(ch0["finish_reason"])
                        msg = ch0.get("message") or {}
                        if isinstance(msg, dict):
                            c_txt = msg.get("content") or ""
                            r_txt = msg.get("reasoning_content") or msg.get("reasoning") or ""
                            if isinstance(c_txt, str) and c_txt:
                                record.answer_chars = len(c_txt)
                                record.answer_chunks = 1
                                record.first_answer_perf = now
                                if capture_text:
                                    record.assistant_content = c_txt
                            if isinstance(r_txt, str) and r_txt:
                                record.reasoning_chars = len(r_txt)
                                record.reasoning_chunks = 1
                                if capture_text:
                                    record.assistant_reasoning = r_txt
                            tcs = msg.get("tool_calls")
                            if isinstance(tcs, list) and tcs:
                                record.tool_calls = [tc for tc in tcs if isinstance(tc, dict)]
                    tok_n = int(record.completion_tokens) if record.completion_tokens is not None else max(1, (record.answer_chars + record.reasoning_chars) // 4)
                    record.first_token_perf = now
                    record.events.append(StreamEvent(t_perf=now, raw_token_count=max(1, tok_n), is_reasoning=False))
                    if on_token is not None:
                        on_token(max(1, tok_n), False)
                    record.token_count_source = "usage" if record.completion_tokens is not None else "estimated_chunks"
                    if record.completion_tokens is None:
                        record.completion_tokens = max(1, tok_n)
                    record.status = "ok"
                    record.finished_perf = now
                    keep_conn = self._drain_response_for_reuse(conn, resp, cancel_event)
                    return record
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

                if abort_deadline is not None:
                    rem_s = abort_deadline - time.perf_counter()
                    if rem_s <= 0.0:
                        phase = "prefill" if record.first_token_perf is None else "decode"
                        return _finish_client_abort(phase)
                    if conn.sock is not None:
                        conn.sock.settimeout(min(self.timeout_seconds, max(0.005, rem_s)))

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

                        has_text_content = False
                        has_reasoning_text = False
                        has_tool_calls = False

                        if isinstance(delta, dict):
                            content = delta.get("content")
                            if isinstance(content, str) and len(content) > 0:
                                has_text_content = True
                                record.answer_chars += len(content)
                                if capture_text:
                                    content_len = _append_capped_text(content_parts, content_len, content)

                            reasoning = delta.get("reasoning_content")
                            if not isinstance(reasoning, str) or not reasoning:
                                reasoning = delta.get("reasoning")
                            if isinstance(reasoning, str) and len(reasoning) > 0:
                                has_reasoning_text = True
                                record.reasoning_chunks += 1
                                record.reasoning_chars += len(reasoning)
                                if capture_text:
                                    reasoning_len = _append_capped_text(reasoning_parts, reasoning_len, reasoning)

                            tc_delta = delta.get("tool_calls")
                            if isinstance(tc_delta, list) and len(tc_delta) > 0:
                                tc_valid, tc_chars = _accumulate_tool_calls(tool_calls_acc, tc_delta)
                                if tc_valid:
                                    has_tool_calls = True
                                    record.answer_chars += tc_chars

                        has_answer = has_text_content or has_tool_calls
                        if has_answer:
                            record.answer_chunks += 1
                            if record.first_answer_perf is None:
                                record.first_answer_perf = now

                        if isinstance(token_ids, list) and token_ids:
                            saw_token_ids = True
                            has_content = True
                            is_reasoning = has_reasoning_text and not has_answer
                            raw_count = len(token_ids)
                        elif has_answer or has_reasoning_text:
                            has_content = True
                            is_reasoning = has_reasoning_text and not has_answer
                            raw_count = 1

                        if has_content:
                            if record.first_token_perf is None:
                                record.first_token_perf = now
                            record.events.append(StreamEvent(t_perf=now, raw_token_count=raw_count, is_reasoning=is_reasoning))
                            if on_token is not None:
                                on_token(raw_count, is_reasoning)
                            if abort_chunks is not None and len(record.events) >= abort_chunks:
                                return _finish_client_abort("decode")
                            if abort_deadline is not None and time.perf_counter() >= abort_deadline:
                                return _finish_client_abort("decode")

            record.finished_perf = time.perf_counter()
            if capture_text:
                record.assistant_content = "".join(content_parts)
                record.assistant_reasoning = "".join(reasoning_parts)
            if tool_calls_acc:
                record.tool_calls = [tool_calls_acc[k] for k in sorted(tool_calls_acc)]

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

            if abort_deadline is not None and conn.sock is not None:
                try:
                    conn.sock.settimeout(self.timeout_seconds)
                except OSError:
                    pass

            if record.status == "ok":
                keep_conn = self._drain_response_for_reuse(conn, resp, cancel_event)

            return record
        except (socket.timeout, TimeoutError) as exc:
            if cancel_event.is_set():
                record.finished_perf = time.perf_counter()
                record.status = "cancelled_shutdown"
                return record
            if abort_deadline is not None and (
                time.perf_counter() >= abort_deadline - 0.015
                or (abort_ms is not None and (abort_ms / 1000.0) <= self.timeout_seconds)
            ):
                phase = "prefill" if record.first_token_perf is None else "decode"
                return _finish_client_abort(phase)
            record.finished_perf = time.perf_counter()
            record.status = "client_error"
            record.error_message = f"{type(exc).__name__}: {exc}"[:300]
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
            if tool_calls_acc and not record.tool_calls:
                record.tool_calls = [tool_calls_acc[k] for k in sorted(tool_calls_acc)]
            if not keep_conn and resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass
            self._release_connection(conn, keep=keep_conn)
