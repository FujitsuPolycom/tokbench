"""Zero-dependency high-concurrency asyncio HTTP/1.1 keep-alive SSE client."""

from __future__ import annotations

import asyncio
import collections
import json
import random
import socket
import ssl
import threading
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

from .client import (
    MAX_CAPTURE_TEXT_CHARS,
    RequestRecord,
    StreamEvent,
    _accumulate_tool_calls,
    _append_capped_text,
    normalize_endpoints,
)
from .corpus import GeneratedRequest

_STREAM_READER_LIMIT = 4 * 1024 * 1024  # 4 MiB line buffer for large SSE events
_MAX_SSE_LINE_BYTES = 16 * 1024 * 1024
_DRAIN_MAX_BYTES = 65536
_DRAIN_TIMEOUT_S = 0.25


class _StaleConnectionError(Exception):
    """Raised when a pooled keep-alive socket dies before response status bytes arrive."""


_ASYNC_STALE_CONN_ERRORS = (
    _StaleConnectionError,
    ConnectionResetError,
    BrokenPipeError,
    ConnectionAbortedError,
    asyncio.IncompleteReadError,
    EOFError,
    ssl.SSLError,
)


def _extract_expected_schema(req: Any) -> dict[str, Any] | None:
    """Extract optional expected JSON Schema from a GeneratedRequest for sanity validation."""
    schema = getattr(req, "expected_json_schema", None)
    if isinstance(schema, dict) and schema:
        return schema
    schema = getattr(req, "json_schema", None)
    if isinstance(schema, dict) and schema:
        return schema
    rf = getattr(req, "response_format", None)
    if isinstance(rf, dict):
        if rf.get("type") == "json_schema":
            js = rf.get("json_schema")
            if isinstance(js, dict) and isinstance(js.get("schema"), dict) and js["schema"]:
                return js["schema"]
        elif isinstance(rf.get("schema"), dict) and rf["schema"]:
            return rf["schema"]
    return None


class _AsyncChunkScaleEstimator:
    """Single-loop EMA of exact usage.completion_tokens / raw SSE chunks."""

    def __init__(self) -> None:
        self._scale: float = 1.0
        self._samples: int = 0

    def current_scale(self) -> float:
        return self._scale

    def observe(self, rec: RequestRecord) -> None:
        if rec.status != "ok" or rec.token_count_source != "usage" or not rec.completion_tokens:
            return
        raw_sum = sum(e.raw_token_count for e in rec.events)
        if raw_sum <= 0:
            return
        ratio = max(0.5, min(16.0, rec.completion_tokens / float(raw_sum)))
        if self._samples == 0:
            self._scale = ratio
        else:
            alpha = 0.25 if self._samples < 12 else 0.12
            self._scale = (1.0 - alpha) * self._scale + alpha * ratio
        self._samples += 1


async def _wait_event(ev: asyncio.Event, timeout: float) -> bool:
    """Wait up to timeout seconds for an asyncio.Event; returns True if set."""
    if ev.is_set():
        return True
    if timeout <= 0.0:
        return ev.is_set()
    try:
        await asyncio.wait_for(ev.wait(), timeout=timeout)
        return True
    except asyncio.TimeoutError:
        return ev.is_set()


class _HTTPBodyReader:
    """Incremental HTTP/1.1 body reader supporting chunked, Content-Length, and EOF framing."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        *,
        is_chunked: bool,
        content_length: int | None,
        server_will_close: bool,
        timeout: float,
    ) -> None:
        self.reader = reader
        self.is_chunked = is_chunked
        self.content_length = content_length
        self.server_will_close = server_will_close
        self.timeout = timeout

        self._buf = bytearray()
        self._chunk_remaining: int = 0
        self._need_chunk_crlf: bool = False
        self._cl_remaining: int | None = content_length
        self.eof: bool = False
        self.clean_eof: bool = False

        if not self.is_chunked and self._cl_remaining == 0:
            self.eof = True
            self.clean_eof = True

    async def _wire_readline(self, timeout: float) -> bytes:
        return await asyncio.wait_for(self.reader.readline(), timeout=timeout)

    async def _wire_read(self, n: int, timeout: float) -> bytes:
        return await asyncio.wait_for(self.reader.read(n), timeout=timeout)

    async def _fill_chunked(self, timeout: float) -> bool:
        if self.eof:
            return False

        if self._need_chunk_crlf:
            crlf = await self._wire_readline(timeout)
            if not crlf:
                self.eof = True
                self.clean_eof = False
                return False
            if crlf not in (b"\r\n", b"\n"):
                raise ValueError(f"Malformed HTTP chunk delimiter: {crlf!r}")
            self._need_chunk_crlf = False

        if self._chunk_remaining == 0:
            size_line = await self._wire_readline(timeout)
            if not size_line:
                self.eof = True
                self.clean_eof = False
                return False
            size_token = size_line.split(b";", 1)[0].strip()
            try:
                chunk_size = int(size_token, 16)
            except ValueError as exc:
                raise ValueError(f"Malformed HTTP chunk size: {size_line!r}") from exc
            if chunk_size < 0:
                raise ValueError(f"Negative HTTP chunk size: {chunk_size}")
            if chunk_size == 0:
                # Drain optional trailer lines through terminating CRLF
                while True:
                    trailer = await self._wire_readline(timeout)
                    if not trailer:
                        self.eof = True
                        self.clean_eof = False
                        return False
                    if trailer in (b"\r\n", b"\n"):
                        self.eof = True
                        self.clean_eof = True
                        return False
            self._chunk_remaining = chunk_size

        to_read = min(self._chunk_remaining, 65536)
        data = await self._wire_read(to_read, timeout)
        if not data:
            self.eof = True
            self.clean_eof = False
            return False
        self._buf.extend(data)
        self._chunk_remaining -= len(data)
        if self._chunk_remaining == 0:
            self._need_chunk_crlf = True
        return True

    async def _fill_identity(self, timeout: float) -> bool:
        if self.eof:
            return False

        if self._cl_remaining is not None:
            if self._cl_remaining <= 0:
                self.eof = True
                self.clean_eof = True
                return False
            to_read = min(self._cl_remaining, 65536)
            data = await self._wire_read(to_read, timeout)
            if not data:
                self.eof = True
                self.clean_eof = False
                return False
            self._buf.extend(data)
            self._cl_remaining -= len(data)
            if self._cl_remaining <= 0:
                self.eof = True
                self.clean_eof = True
            return True

        data = await self._wire_read(65536, timeout)
        if not data:
            self.eof = True
            self.clean_eof = True
            return False
        self._buf.extend(data)
        return True

    async def _fill(self, timeout: float) -> bool:
        if self.is_chunked:
            return await self._fill_chunked(timeout)
        return await self._fill_identity(timeout)

    async def readline(self, *, timeout: float | None = None) -> bytes:
        """Return next newline-terminated line from decoded HTTP body, or b'' at EOF."""
        deadline = (time.perf_counter() + timeout) if timeout is not None else None
        while True:
            idx = self._buf.find(b"\n")
            if idx != -1:
                line = bytes(self._buf[: idx + 1])
                del self._buf[: idx + 1]
                return line
            if len(self._buf) >= _MAX_SSE_LINE_BYTES:
                line = bytes(self._buf)
                self._buf.clear()
                return line
            if self.eof:
                if self._buf:
                    line = bytes(self._buf)
                    self._buf.clear()
                    return line
                return b""
            if deadline is not None:
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    raise asyncio.TimeoutError()
                fill_timeout = min(self.timeout, rem)
            else:
                fill_timeout = self.timeout
            got = await self._fill(fill_timeout)
            if not got:
                if self._buf:
                    line = bytes(self._buf)
                    self._buf.clear()
                    return line
                return b""

    async def read_up_to(self, max_bytes: int) -> bytes:
        """Read up to max_bytes from decoded HTTP body."""
        while len(self._buf) < max_bytes and not self.eof:
            got = await self._fill(self.timeout)
            if not got:
                break
        take = min(len(self._buf), max_bytes)
        out = bytes(self._buf[:take])
        del self._buf[:take]
        return out

    async def drain_for_reuse(self, is_cancelled: Any) -> bool:
        """Drain trailing framing bytes (e.g. chunked 0\\r\\n\\r\\n) after [DONE] for keep-alive."""
        if self.server_will_close or is_cancelled():
            return False
        if self.eof:
            return self.clean_eof and not is_cancelled()

        drained = len(self._buf)
        self._buf.clear()
        deadline = time.perf_counter() + _DRAIN_TIMEOUT_S
        while not self.eof and drained < _DRAIN_MAX_BYTES:
            if is_cancelled():
                return False
            rem_t = deadline - time.perf_counter()
            if rem_t <= 0.0:
                return False
            try:
                got = await self._fill(rem_t)
            except (asyncio.TimeoutError, OSError, ValueError, ssl.SSLError, EOFError):
                return False
            if self._buf:
                drained += len(self._buf)
                self._buf.clear()
            if not got and not self.eof:
                return False

        return self.eof and self.clean_eof and not self.server_will_close and not is_cancelled()


class AsyncOpenAISSEClient:
    """Zero-dependency asyncio HTTP/1.1 keep-alive SSE streaming client."""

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
        self.host_header = parsed.netloc
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.extra_body = dict(extra_body or {})
        self.temperature = temperature
        self.seed = seed
        self.keep_alive = keep_alive

        self._ssl_ctx: ssl.SSLContext | None = None
        if self.scheme == "https":
            self._ssl_ctx = ssl._create_unverified_context() if insecure_tls else ssl.create_default_context()

        self._include_stream_options = include_stream_options
        self._idle_pool: collections.deque[tuple[asyncio.StreamReader, asyncio.StreamWriter]] = collections.deque()
        self._active_writers: set[asyncio.StreamWriter] = set()
        self._closing_writers: set[asyncio.StreamWriter] = set()
        self._active_send_tasks: set[asyncio.Task[Any]] = set()
        self._closed = False
        self._hard_interrupt = False

    @staticmethod
    def _is_cancelled(cancel_event: threading.Event | asyncio.Event | None) -> bool:
        return cancel_event is not None and cancel_event.is_set()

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

    def _encode_request(self, payload: bytes) -> bytes:
        conn_val = "keep-alive" if self.keep_alive else "close"
        header_lines = [
            f"POST {self.chat_path} HTTP/1.1",
            f"Host: {self.host_header}",
            "Content-Type: application/json",
            f"Content-Length: {len(payload)}",
            "Accept: text/event-stream, application/json",
            f"Connection: {conn_val}",
        ]
        if self.api_key:
            header_lines.append(f"Authorization: Bearer {self.api_key}")
        head = ("\r\n".join(header_lines) + "\r\n\r\n").encode("latin-1")
        return head + payload

    def _discard_writer_sync(self, writer: asyncio.StreamWriter, *, abort: bool = False) -> None:
        self._active_writers.discard(writer)
        try:
            transport = writer.transport
            if abort and transport is not None:
                transport.abort()
            elif not writer.is_closing():
                writer.close()
        except Exception:
            pass
        self._closing_writers.add(writer)

    async def _close_writer_async(self, writer: asyncio.StreamWriter) -> None:
        self._active_writers.discard(writer)
        try:
            if not writer.is_closing():
                writer.close()
            await asyncio.wait_for(writer.wait_closed(), timeout=0.5)
        except asyncio.CancelledError:
            try:
                transport = writer.transport
                if transport is not None:
                    transport.abort()
            except Exception:
                pass
            raise
        except Exception:
            try:
                transport = writer.transport
                if transport is not None:
                    transport.abort()
            except Exception:
                pass
        self._closing_writers.discard(writer)

    async def _open_fresh_connection(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, bool]:
        kwargs: dict[str, Any] = {"limit": _STREAM_READER_LIMIT}
        if self._ssl_ctx is not None:
            kwargs["ssl"] = self._ssl_ctx
            kwargs["server_hostname"] = self.host
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(self.host, self.port, **kwargs),
            timeout=self.timeout_seconds,
        )
        try:
            sock = writer.get_extra_info("socket")
            if sock is not None:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        self._active_writers.add(writer)
        return reader, writer, False

    async def _acquire_connection(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, bool]:
        if self.keep_alive and not self._closed:
            while self._idle_pool:
                reader, writer = self._idle_pool.pop()
                transport = writer.transport
                if (
                    writer.is_closing()
                    or reader.at_eof()
                    or transport is None
                    or transport.is_closing()
                ):
                    self._discard_writer_sync(writer)
                    continue
                self._active_writers.add(writer)
                return reader, writer, True
        return await self._open_fresh_connection()

    def _release_connection_sync(
        self,
        reader: asyncio.StreamReader | None,
        writer: asyncio.StreamWriter,
        *,
        keep: bool,
    ) -> asyncio.StreamWriter | None:
        self._active_writers.discard(writer)
        transport = writer.transport
        if (
            keep
            and self.keep_alive
            and not self._closed
            and reader is not None
            and not writer.is_closing()
            and not reader.at_eof()
            and transport is not None
            and not transport.is_closing()
        ):
            self._idle_pool.append((reader, writer))
            return None
        self._discard_writer_sync(writer)
        return writer

    def _remaining_timeout(self, deadline: float | None) -> float:
        if deadline is None:
            return self.timeout_seconds
        rem = deadline - time.perf_counter()
        if rem <= 0.0:
            raise asyncio.TimeoutError()
        return min(self.timeout_seconds, rem)

    async def _read_response_head(
        self,
        reader: asyncio.StreamReader,
        *,
        deadline: float | None = None,
    ) -> tuple[str, int, dict[str, str]]:
        """Read HTTP status line and headers; distinguish pre-status stale errors from mid-header errors."""
        while True:
            raw_status = await asyncio.wait_for(
                reader.readline(),
                timeout=self._remaining_timeout(deadline),
            )
            if not raw_status:
                raise _StaleConnectionError("Remote closed connection before HTTP status line")
            decoded = raw_status.decode("latin-1").strip()
            parts = decoded.split(None, 2)
            if len(parts) < 2 or not parts[0].upper().startswith("HTTP/") or not parts[1].isdigit():
                raise _StaleConnectionError(f"Bad HTTP status line: {decoded!r}")
            http_version = parts[0].upper()
            status_code = int(parts[1])

            headers: dict[str, str] = {}
            try:
                while True:
                    hline = await asyncio.wait_for(
                        reader.readline(),
                        timeout=self._remaining_timeout(deadline),
                    )
                    if not hline:
                        raise RuntimeError(f"Unexpected EOF reading HTTP headers after status {status_code}")
                    if hline in (b"\r\n", b"\n"):
                        break
                    text = hline.decode("latin-1").strip()
                    if ":" not in text:
                        continue
                    k, v = text.split(":", 1)
                    kl = k.strip().lower()
                    vs = v.strip()
                    if kl in headers:
                        headers[kl] = f"{headers[kl]}, {vs}"
                    else:
                        headers[kl] = vs
            except _ASYNC_STALE_CONN_ERRORS as exc:
                raise RuntimeError(
                    f"Connection lost reading HTTP headers after status {status_code}: {exc}"
                ) from exc

            # Skip interim 1xx responses (e.g., 100 Continue)
            if 100 <= status_code < 200:
                continue
            return http_version, status_code, headers

    def abort_all_inflight(self, *, hard_interrupt: bool = False) -> None:
        """Immediately abort active transports, close idle pool sockets, and cancel in-flight sends."""
        if hard_interrupt:
            self._hard_interrupt = True
        while self._idle_pool:
            _r, w = self._idle_pool.popleft()
            self._discard_writer_sync(w, abort=hard_interrupt)
        for w in list(self._active_writers):
            self._discard_writer_sync(w, abort=True)
        for task in list(self._active_send_tasks):
            if not task.done():
                task.cancel()

    async def close(self) -> None:
        """Close all pooled, active, and closing writers cleanly without hanging."""
        self._closed = True
        to_close: list[asyncio.StreamWriter] = []
        while self._idle_pool:
            _r, w = self._idle_pool.popleft()
            to_close.append(w)
        to_close.extend(self._active_writers)
        self._active_writers.clear()
        to_close.extend(self._closing_writers)
        self._closing_writers.clear()

        seen: set[int] = set()
        unique_writers: list[asyncio.StreamWriter] = []
        for w in to_close:
            wid = id(w)
            if wid not in seen:
                seen.add(wid)
                unique_writers.append(w)

        for w in unique_writers:
            try:
                if not w.is_closing():
                    w.close()
            except Exception:
                pass

        if unique_writers:
            await asyncio.gather(
                *(self._close_writer_async(w) for w in unique_writers),
                return_exceptions=True,
            )

    async def send_streaming(
        self,
        model: str,
        req: GeneratedRequest,
        *,
        cancel_event: threading.Event | asyncio.Event | None = None,
        on_token: Any = None,
        capture_text: bool = False,
        scheduled_perf: float | None = None,
        is_cooldown: bool = False,
        abort_after_ms: float | None = None,
        abort_after_chunks: int | None = None,
    ) -> RequestRecord:
        use_stream_opts = self._include_stream_options
        rec = await self._send_once(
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

        # Graceful automatic fallback if server rejects stream_options with 400/422.
        if (
            use_stream_opts
            and rec.status == "http_error"
            and rec.http_status in (400, 422)
            and rec.error_message
            and any(
                k in rec.error_message.lower()
                for k in ("stream_options", "unknown field", "extra_forbidden", "unrecognized")
            )
            and not self._is_cancelled(cancel_event)
        ):
            self._include_stream_options = False
            rec = await self._send_once(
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

    async def _send_once(
        self,
        model: str,
        req: GeneratedRequest,
        *,
        with_stream_options: bool,
        cancel_event: threading.Event | asyncio.Event | None,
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
        raw_req = self._encode_request(payload)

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

        is_cancelled = lambda: self._is_cancelled(cancel_event)
        if is_cancelled():
            record.status = "cancelled_shutdown"
            record.finished_perf = time.perf_counter()
            return record

        cur_task = asyncio.current_task()
        if cur_task is not None:
            self._active_send_tasks.add(cur_task)

        reader: asyncio.StreamReader | None = None
        writer: asyncio.StreamWriter | None = None
        reused = False
        keep_conn = False
        saw_token_ids = False
        saw_done = False
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        content_len = 0
        reasoning_len = 0
        tool_calls_acc: dict[int, dict[str, Any]] = {}
        writer_to_close_async: asyncio.StreamWriter | None = None
        suppress_async_close = False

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
            reader, writer, reused = await self._acquire_connection()
            http_version = "HTTP/1.1"
            status_code = 0
            resp_headers: dict[str, str] = {}

            for _attempt in range(2):
                if is_cancelled():
                    record.status = "cancelled_shutdown"
                    record.finished_perf = time.perf_counter()
                    return record

                try:
                    # Stamp sent_perf right after TCP/TLS handshake so handshake does not inflate TTFT
                    record.sent_perf = time.perf_counter()
                    abort_deadline = (
                        (record.sent_perf + abort_ms / 1000.0)
                        if abort_ms is not None
                        else None
                    )
                    writer.write(raw_req)
                    await asyncio.wait_for(
                        writer.drain(),
                        timeout=self._remaining_timeout(abort_deadline),
                    )
                    http_version, status_code, resp_headers = await self._read_response_head(
                        reader,
                        deadline=abort_deadline,
                    )
                    break
                except _ASYNC_STALE_CONN_ERRORS:
                    if reused and not is_cancelled():
                        # Dead keep-alive socket before any response status bytes: discard & retry ONCE.
                        stale_w = self._release_connection_sync(reader, writer, keep=False)
                        reader = None
                        writer = None
                        if stale_w is not None:
                            await self._close_writer_async(stale_w)
                        reader, writer, reused = await self._open_fresh_connection()
                        continue
                    raise

            record.http_status = status_code

            te_hdr = (resp_headers.get("transfer-encoding") or "").lower()
            is_chunked = "chunked" in te_hdr
            content_length: int | None = None
            if not is_chunked and "content-length" in resp_headers:
                try:
                    content_length = max(0, int(resp_headers["content-length"].split(",")[0].strip()))
                except ValueError:
                    content_length = None

            conn_hdr = resp_headers.get("connection") or ""
            conn_tokens = {tok.strip().lower() for tok in conn_hdr.split(",") if tok.strip()}
            if "close" in conn_tokens:
                server_will_close = True
            elif http_version == "HTTP/1.0" and "keep-alive" not in conn_tokens:
                server_will_close = True
            elif not is_chunked and content_length is None:
                # EOF-delimited identity body cannot be safely reused on keep-alive
                server_will_close = True
            else:
                server_will_close = False

            body_reader = _HTTPBodyReader(
                reader,
                is_chunked=is_chunked,
                content_length=content_length,
                server_will_close=server_will_close,
                timeout=self.timeout_seconds,
            )

            if status_code != 200:
                err_body = (await body_reader.read_up_to(2048)).decode("utf-8", errors="replace").strip()
                record.status = "http_error"
                record.error_message = f"HTTP {status_code}: {err_body[:300]}"
                record.finished_perf = time.perf_counter()
                return record

            want_stream = bool(getattr(req, "stream", True))
            ctype = (resp_headers.get("content-type") or "").lower()
            if "application/json" in ctype and "event-stream" not in ctype:
                if not want_stream:
                    raw_body = (await body_reader.read_up_to(2 * 1024 * 1024)).decode("utf-8", errors="replace").strip()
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
                    keep_conn = (
                        self.keep_alive
                        and not server_will_close
                        and body_reader.clean_eof
                        and not is_cancelled()
                    )
                    return record
                raw_json = (await body_reader.read_up_to(4096)).decode("utf-8", errors="replace").strip()
                record.status = "http_error"
                record.error_message = f"Non-SSE JSON response: {raw_json[:300]}"
                record.finished_perf = time.perf_counter()
                return record

            while True:
                if is_cancelled():
                    record.status = "cancelled_shutdown"
                    record.finished_perf = time.perf_counter()
                    return record

                line_timeout: float | None = None
                if abort_deadline is not None:
                    rem_s = abort_deadline - time.perf_counter()
                    if rem_s <= 0.0:
                        phase = "prefill" if record.first_token_perf is None else "decode"
                        return _finish_client_abort(phase)
                    line_timeout = min(self.timeout_seconds, rem_s)

                raw_line = await body_reader.readline(timeout=line_timeout)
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
                                    content_len = _append_capped_text(
                                        content_parts, content_len, content
                                    )

                            reasoning = delta.get("reasoning_content")
                            if not isinstance(reasoning, str) or not reasoning:
                                reasoning = delta.get("reasoning")
                            if isinstance(reasoning, str) and len(reasoning) > 0:
                                has_reasoning_text = True
                                record.reasoning_chunks += 1
                                record.reasoning_chars += len(reasoning)
                                if capture_text:
                                    reasoning_len = _append_capped_text(
                                        reasoning_parts, reasoning_len, reasoning
                                    )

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
                            record.events.append(
                                StreamEvent(t_perf=now, raw_token_count=raw_count, is_reasoning=is_reasoning)
                            )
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
                record.status = "client_error"
                record.error_message = "Truncated SSE stream (EOF before [DONE] / finish_reason)"

            if record.status == "ok" and self.keep_alive and not server_will_close and not is_cancelled():
                keep_conn = await body_reader.drain_for_reuse(is_cancelled)

            return record
        except asyncio.CancelledError:
            suppress_async_close = True
            if is_cancelled() and not self._hard_interrupt:
                record.finished_perf = time.perf_counter()
                record.status = "cancelled_shutdown"
                if capture_text:
                    record.assistant_content = "".join(content_parts)
                    record.assistant_reasoning = "".join(reasoning_parts)
                if tool_calls_acc:
                    record.tool_calls = [tool_calls_acc[k] for k in sorted(tool_calls_acc)]
                if record.completion_tokens is None:
                    record.completion_tokens = sum(e.raw_token_count for e in record.events)
                    record.token_count_source = "token_ids" if saw_token_ids else "estimated_chunks"
                if cur_task is not None and hasattr(cur_task, "uncancel"):
                    cur_task.uncancel()
                return record
            raise
        except (asyncio.TimeoutError, TimeoutError) as exc:
            if is_cancelled():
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
            if is_cancelled():
                record.status = "cancelled_shutdown"
            else:
                record.status = "client_error"
                record.error_message = f"{type(exc).__name__}: {exc}"[:300]
            return record
        finally:
            if tool_calls_acc and not record.tool_calls:
                record.tool_calls = [tool_calls_acc[k] for k in sorted(tool_calls_acc)]
            if cur_task is not None:
                self._active_send_tasks.discard(cur_task)
            if writer is not None:
                writer_to_close_async = self._release_connection_sync(reader, writer, keep=keep_conn)
            if writer_to_close_async is not None and not suppress_async_close and not is_cancelled():
                await self._close_writer_async(writer_to_close_async)


def _run_coro_sync(coro_factory: Any) -> Any:
    """Run an async coroutine cleanly whether or not the calling thread has an active event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_factory())

    result_box: list[Any] = []
    err_box: list[BaseException] = []

    def _runner() -> None:
        try:
            result_box.append(asyncio.run(coro_factory()))
        except BaseException as exc:
            err_box.append(exc)

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    t.join()
    if err_box:
        raise err_box[0]
    return result_box[0]


def _resolve_stage_window(
    *,
    warmup_seconds: float,
    duration_seconds: float,
    telemetry: Any,
    cp_tracker: Any,
) -> tuple[float, float, float]:
    """Align stage_start/window_start/window_end with caller's cp_tracker or telemetry if initialized."""
    cp_ws = getattr(cp_tracker, "window_start_perf", None) if cp_tracker is not None else None
    tel_ws = getattr(telemetry, "_t0_perf", None) if telemetry is not None else None
    if isinstance(cp_ws, (int, float)) and cp_ws > 0.0:
        window_start_perf = float(cp_ws)
        stage_start_perf = window_start_perf - warmup_seconds
    elif isinstance(tel_ws, (int, float)) and tel_ws > 0.0:
        window_start_perf = float(tel_ws)
        stage_start_perf = window_start_perf - warmup_seconds
    else:
        stage_start_perf = time.perf_counter()
        window_start_perf = stage_start_perf + warmup_seconds
    window_end_perf = window_start_perf + duration_seconds
    return stage_start_perf, window_start_perf, window_end_perf


def run_async_closed_loop_records(
    *,
    base_url: str,
    api_key: str | None,
    timeout_seconds: float,
    insecure_tls: bool,
    include_stream_options: bool,
    temperature: float,
    seed: int,
    extra_body: dict[str, Any] | None,
    model: str,
    lane_classes: list[dict[str, Any]],
    factory: Any,
    telemetry: Any,
    cp_tracker: Any,
    concurrency: int,
    warmup_seconds: float,
    duration_seconds: float,
    drain_seconds: float,
    stagger_seconds: float,
    echo_assistant: bool = False,
    capture_text: bool = True,
    progress_cb: Any = None,
    monitor: Any = None,
    stage_prefix: str = "",
    stop_early: threading.Event | None = None,
    abort_spec_fn: Callable[[GeneratedRequest], tuple[float | None, int | None]] | None = None,
    concurrency_wave: Any = None,
    random_class_pool: list[dict[str, Any]] | None = None,
    sampling_fuzzer: Any = None,
) -> tuple[list[RequestRecord], float, float, float, bool, dict[str, dict[str, Any]]]:
    """Run a high-concurrency closed-loop stage on a single asyncio event loop."""

    async def _driver() -> tuple[list[RequestRecord], float, float, float, bool, dict[str, dict[str, Any]]]:
        eff_concurrency = max(1, int(concurrency))
        stage_start_perf, window_start_perf, window_end_perf = _resolve_stage_window(
            warmup_seconds=warmup_seconds,
            duration_seconds=duration_seconds,
            telemetry=telemetry,
            cp_tracker=cp_tracker,
        )

        client = AsyncOpenAISSEClient(
            base_url,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            insecure_tls=insecure_tls,
            include_stream_options=include_stream_options,
            temperature=temperature,
            seed=seed,
            extra_body=extra_body,
            keep_alive=True,
        )

        records: list[RequestRecord] = []
        expected_schemas_by_req_id: dict[str, dict[str, Any]] = {}
        drain_stop = asyncio.Event()
        hard_cancel = asyncio.Event()
        inflight_count = 0
        in_window_active = 0
        scale_est = _AsyncChunkScaleEstimator()
        has_cp = cp_tracker is not None and float(getattr(cp_tracker, "interval_s", 0.0) or 0.0) > 0.0

        def _emit_phase(phase: str, elapsed: float, total: float) -> None:
            label_p = f"{stage_prefix}{phase}" if stage_prefix else phase
            if monitor is not None:
                monitor.set_phase(label_p, elapsed, total)
            if progress_cb is not None:
                progress_cb(label_p, elapsed, total, inflight_count, len(records))

        def _pick_weighted_async(rng: random.Random, pool: list[dict[str, Any]]) -> dict[str, Any]:
            total_w = sum(max(1, int(c.get("weight", 1))) for c in pool)
            pick = rng.uniform(0.0, float(total_w))
            acc = 0.0
            for cspec in pool:
                acc += float(max(1, int(cspec.get("weight", 1))))
                if pick <= acc:
                    return cspec
            return pool[-1]

        async def lane_worker(lane_id: int, cls_spec: dict[str, Any]) -> None:
            nonlocal inflight_count, in_window_active

            if stagger_seconds > 0.0 and eff_concurrency > 1:
                delay = (lane_id / float(eff_concurrency)) * stagger_seconds
                if await _wait_event(drain_stop, delay):
                    return

            think_rng = random.Random(seed ^ (lane_id * 0x9E3779B1))
            cls_rng = random.Random(seed ^ (lane_id * 0x517CC1B7) ^ 0xA5A5A5A5)
            active_cls: dict[str, Any] | None = None
            seq_idx = 0

            while not drain_stop.is_set() and not hard_cancel.is_set():
                now_dispatch = time.perf_counter()
                is_cooldown = now_dispatch >= window_end_perf
                if is_cooldown and in_window_active <= 0:
                    break
                if (
                    not is_cooldown
                    and concurrency_wave is not None
                    and lane_id >= concurrency_wave.target_at(now_dispatch - stage_start_perf)
                ):
                    if await _wait_event(drain_stop, 0.05):
                        return
                    continue

                if random_class_pool:
                    if (
                        active_cls is not None
                        and active_cls.get("kind") in ("agentic_multiturn", "chat_multiturn")
                        and hasattr(factory, "has_open_session")
                        and factory.has_open_session(lane_id)
                    ):
                        cur_cls = active_cls
                    else:
                        cur_cls = _pick_weighted_async(cls_rng, random_class_pool)
                        active_cls = cur_cls
                else:
                    cur_cls = cls_spec

                think_min, think_max = cur_cls.get("think_time_ms", [0, 0])
                need_echo = cur_cls.get("kind") in ("agentic_multiturn", "chat_multiturn") and (
                    echo_assistant or bool(cur_cls.get("echo_assistant", False))
                )
                do_capture = bool(capture_text or need_echo)

                req = factory.next_request(lane_id, cur_cls)
                schema = _extract_expected_schema(req)
                if schema is not None:
                    expected_schemas_by_req_id[req.request_id] = schema

                is_in_win = (not is_cooldown) and (window_start_perf <= now_dispatch < window_end_perf)
                inflight_count += 1
                if is_in_win:
                    in_window_active += 1

                if monitor is not None:
                    monitor.on_request_start(
                        lane_id, req.traffic_class, req.max_tokens, req.turn_index, req.target_prompt_tokens
                    )
                req_sent = time.perf_counter()
                req_state: list[float | None] = [None]

                def _on_tok(
                    cnt: int,
                    is_r: bool,
                    _lid: int = lane_id,
                    _sent: float = req_sent,
                    _st: list[float | None] = req_state,
                ) -> None:
                    now_t = time.perf_counter()
                    scaled_cnt = cnt * scale_est.current_scale() if cnt == 1 else float(cnt)
                    if monitor is not None:
                        monitor.on_token(_lid, scaled_cnt, is_r)
                    if has_cp:
                        if _st[0] is None:
                            cp_tracker.on_token(scaled_cnt, first_ttft_ms=(now_t - _sent) * 1000.0)
                        else:
                            cp_tracker.on_token(scaled_cnt, gap_ms=(now_t - _st[0]) * 1000.0)
                        _st[0] = now_t

                abort_ms: float | None = None
                abort_chunks: int | None = None
                if abort_spec_fn is not None:
                    spec = abort_spec_fn(req)
                    if spec is not None:
                        abort_ms, abort_chunks = spec
                if sampling_fuzzer is not None:
                    sampling_fuzzer.mutate_request(
                        req,
                        seq_index=seq_idx,
                        will_abort=(abort_ms is not None or abort_chunks is not None),
                    )
                seq_idx += 1

                try:
                    tok_cb = _on_tok if (monitor is not None or has_cp) else None
                    rec = await client.send_streaming(
                        model,
                        req,
                        cancel_event=hard_cancel,
                        on_token=tok_cb,
                        capture_text=do_capture,
                        is_cooldown=is_cooldown,
                        abort_after_ms=abort_ms,
                        abort_after_chunks=abort_chunks,
                    )
                finally:
                    inflight_count -= 1
                    if is_in_win:
                        in_window_active = max(0, in_window_active - 1)

                scale_est.observe(rec)
                if need_echo and rec.status == "ok":
                    factory.record_assistant_reply(lane_id, rec.assistant_content, rec.assistant_reasoning)

                if monitor is not None:
                    if rec.status != "client_aborted":
                        monitor.observe_prompt_tokens(rec.prompt_tokens, req.target_prompt_tokens, rec.cached_tokens)
                    mon_status = (
                        rec.status
                        if (
                            rec.status != "client_aborted"
                            or hasattr(monitor, "aborted_total")
                            or hasattr(monitor, "client_aborted_total")
                        )
                        else "cancelled_shutdown"
                    )
                    monitor.on_request_end(lane_id, mon_status)
                if has_cp and not is_cooldown:
                    cp_tracker.on_request_end(rec.status)

                records.append(rec)

                if drain_stop.is_set() or hard_cancel.is_set():
                    break
                if think_max > 0:
                    pause_s = think_rng.uniform(think_min, think_max) / 1000.0
                    if await _wait_event(drain_stop, pause_s):
                        break

        lane_tasks = [
            asyncio.create_task(lane_worker(i, lane_classes[i % len(lane_classes)]))
            for i in range(eff_concurrency)
        ]

        stopped_early = False
        effective_start_perf = window_start_perf
        effective_end_perf = window_end_perf
        effective_warmup_s = warmup_seconds
        aborted_by_interrupt = False

        try:
            # Phase 1: Warmup
            while time.perf_counter() < window_start_perf:
                if stop_early is not None and stop_early.is_set():
                    stopped_early = True
                    break
                now = time.perf_counter()
                _emit_phase("warmup", now - stage_start_perf, warmup_seconds)
                await asyncio.sleep(min(0.10, max(0.02, window_start_perf - now)))

            if not stopped_early:
                # Phase 2: Steady-State Measurement Window
                if telemetry is not None:
                    await asyncio.to_thread(telemetry.mark_window_start)
                while time.perf_counter() < window_end_perf:
                    if stop_early is not None and stop_early.is_set():
                        stopped_early = True
                        effective_end_perf = max(window_start_perf + 0.1, time.perf_counter())
                        break
                    now = time.perf_counter()
                    el = now - window_start_perf
                    if has_cp:
                        cp_tracker.poll(el, telemetry)
                    _emit_phase("measure", el, duration_seconds)
                    await asyncio.sleep(min(0.10, max(0.02, window_end_perf - now)))

                actual_meas = max(0.1, effective_end_perf - window_start_perf)
                if has_cp:
                    cp_tracker.poll(actual_meas, telemetry)
                    cp_tracker.flush_final(actual_meas, telemetry)
                if telemetry is not None:
                    await asyncio.to_thread(telemetry.mark_window_end)

                if not stopped_early:
                    # Phase 3: Loaded Cooldown Drain (keep full C until in-window requests finish)
                    drain_deadline = time.perf_counter() + drain_seconds
                    while time.perf_counter() < drain_deadline:
                        if stop_early is not None and stop_early.is_set():
                            break
                        if in_window_active <= 0:
                            break
                        _emit_phase("drain", time.perf_counter() - window_end_perf, drain_seconds)
                        await asyncio.sleep(min(0.10, max(0.02, drain_deadline - time.perf_counter())))
            else:
                # Stopped during warmup: aggregate whatever ran so far cleanly
                effective_start_perf = stage_start_perf
                effective_end_perf = max(stage_start_perf + 0.1, time.perf_counter())
                effective_warmup_s = 0.0
                if telemetry is not None:
                    await asyncio.to_thread(telemetry.mark_window_end)
        except (KeyboardInterrupt, asyncio.CancelledError):
            aborted_by_interrupt = True
            drain_stop.set()
            hard_cancel.set()
            client.abort_all_inflight(hard_interrupt=True)
            for t in lane_tasks:
                if not t.done():
                    t.cancel()
            raise
        finally:
            drain_stop.set()
            hard_cancel.set()
            client.abort_all_inflight(hard_interrupt=aborted_by_interrupt)
            if not aborted_by_interrupt:
                # Give lanes a short grace period to append their cancelled_shutdown records
                try:
                    _done, pending = await asyncio.wait(lane_tasks, timeout=3.0)
                except asyncio.CancelledError:
                    pending = {t for t in lane_tasks if not t.done()}
                for t in pending:
                    t.cancel()
            else:
                for t in lane_tasks:
                    if not t.done():
                        t.cancel()
            await asyncio.gather(*lane_tasks, return_exceptions=True)
            await client.close()

        return (
            records,
            effective_start_perf,
            effective_end_perf,
            effective_warmup_s,
            stopped_early,
            expected_schemas_by_req_id,
        )

    return _run_coro_sync(_driver)


def run_async_open_loop_records(
    *,
    base_url: str,
    api_key: str | None,
    timeout_seconds: float,
    insecure_tls: bool,
    include_stream_options: bool,
    temperature: float,
    seed: int,
    extra_body: dict[str, Any] | None,
    model: str,
    schedule: list[tuple[float, dict[str, Any]]],
    class_to_lanes: dict[str, list[int]],
    factory: Any,
    telemetry: Any,
    cp_tracker: Any,
    max_inflight: int,
    rps: float,
    warmup_seconds: float,
    duration_seconds: float,
    drain_seconds: float,
    echo_assistant: bool = False,
    capture_text: bool = True,
    progress_cb: Any = None,
    monitor: Any = None,
    stage_prefix: str = "",
    stop_early: threading.Event | None = None,
    abort_spec_fn: Callable[[GeneratedRequest], tuple[float | None, int | None]] | None = None,
) -> tuple[list[RequestRecord], float, float, float, bool, dict[str, Any], dict[str, dict[str, Any]]]:
    """Run a high-concurrency open-loop Poisson-arrival stage on a single asyncio event loop."""

    async def _driver() -> tuple[
        list[RequestRecord],
        float,
        float,
        float,
        bool,
        dict[str, Any],
        dict[str, dict[str, Any]],
    ]:
        eff_max_inflight = max(1, int(max_inflight))
        stage_start_perf, window_start_perf, window_end_perf = _resolve_stage_window(
            warmup_seconds=warmup_seconds,
            duration_seconds=duration_seconds,
            telemetry=telemetry,
            cp_tracker=cp_tracker,
        )

        client = AsyncOpenAISSEClient(
            base_url,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            insecure_tls=insecure_tls,
            include_stream_options=include_stream_options,
            temperature=temperature,
            seed=seed,
            extra_body=extra_body,
            keep_alive=True,
        )

        records: list[RequestRecord] = []
        expected_schemas_by_req_id: dict[str, dict[str, Any]] = {}
        hard_cancel = asyncio.Event()
        slot_freed = asyncio.Event()
        inflight_count = 0
        free_slots: list[int] = list(range(eff_max_inflight - 1, -1, -1))
        busy_virtual_lanes: set[int] = set()
        max_known_lane = max((max(v) for v in class_to_lanes.values() if v), default=-1)
        next_ephemeral_lane = max_known_lane + 101
        lane_rng = random.Random(seed ^ 0x51A7BEEF)
        scale_est = _AsyncChunkScaleEstimator()
        has_cp = cp_tracker is not None and float(getattr(cp_tracker, "interval_s", 0.0) or 0.0) > 0.0

        cap_blocked_count = 0
        in_window_dispatched = 0
        last_phase_emit = 0.0

        def _emit_phase(phase: str, elapsed: float, total: float, *, force: bool = False) -> None:
            nonlocal last_phase_emit
            now_e = time.perf_counter()
            if not force and (now_e - last_phase_emit) < 0.08:
                return
            last_phase_emit = now_e
            label_p = f"{stage_prefix}{phase}" if stage_prefix else phase
            if monitor is not None:
                monitor.set_phase(label_p, elapsed, total)
            if progress_cb is not None:
                progress_cb(label_p, elapsed, total, inflight_count, len(records))

        async def run_one(
            req: GeneratedRequest,
            vis_slot: int,
            virt_lane: int,
            need_echo: bool,
            sched_perf: float,
        ) -> None:
            nonlocal inflight_count

            if monitor is not None:
                monitor.on_request_start(
                    vis_slot, req.traffic_class, req.max_tokens, req.turn_index, req.target_prompt_tokens
                )
            req_sent = time.perf_counter()
            req_state: list[float | None] = [None]

            def _on_tok(
                cnt: int,
                is_r: bool,
                _s: int = vis_slot,
                _sent: float = req_sent,
                _st: list[float | None] = req_state,
            ) -> None:
                now_t = time.perf_counter()
                scaled_cnt = cnt * scale_est.current_scale() if cnt == 1 else float(cnt)
                if monitor is not None:
                    monitor.on_token(_s, scaled_cnt, is_r)
                if has_cp:
                    if _st[0] is None:
                        cp_tracker.on_token(scaled_cnt, first_ttft_ms=(now_t - _sent) * 1000.0)
                    else:
                        cp_tracker.on_token(scaled_cnt, gap_ms=(now_t - _st[0]) * 1000.0)
                    _st[0] = now_t

            abort_ms: float | None = None
            abort_chunks: int | None = None
            if abort_spec_fn is not None:
                spec = abort_spec_fn(req)
                if spec is not None:
                    abort_ms, abort_chunks = spec

            rec_status = "client_error"
            try:
                tok_cb = _on_tok if (monitor is not None or has_cp) else None
                rec = await client.send_streaming(
                    model,
                    req,
                    cancel_event=hard_cancel,
                    on_token=tok_cb,
                    capture_text=bool(capture_text or need_echo),
                    scheduled_perf=sched_perf,
                    abort_after_ms=abort_ms,
                    abort_after_chunks=abort_chunks,
                )
                rec_status = rec.status
                scale_est.observe(rec)
                if monitor is not None and rec.status != "client_aborted":
                    monitor.observe_prompt_tokens(rec.prompt_tokens, req.target_prompt_tokens, rec.cached_tokens)
                if need_echo and rec.status == "ok":
                    factory.record_assistant_reply(virt_lane, rec.assistant_content, rec.assistant_reasoning)
                records.append(rec)
            finally:
                if monitor is not None:
                    mon_status = (
                        rec_status
                        if (
                            rec_status != "client_aborted"
                            or hasattr(monitor, "aborted_total")
                            or hasattr(monitor, "client_aborted_total")
                        )
                        else "cancelled_shutdown"
                    )
                    monitor.on_request_end(vis_slot, mon_status)
                if has_cp:
                    cp_tracker.on_request_end(rec_status)
                inflight_count -= 1
                free_slots.append(vis_slot)
                busy_virtual_lanes.discard(virt_lane)
                slot_freed.set()

        req_tasks: list[asyncio.Task[Any]] = []
        window_started_marked = False
        stopped_early = False
        effective_start_perf = window_start_perf
        effective_end_perf = window_end_perf
        effective_warmup_s = warmup_seconds
        aborted_by_interrupt = False

        try:
            for offset_s, cls_spec in schedule:
                if stop_early is not None and stop_early.is_set():
                    stopped_early = True
                    break
                target_t = stage_start_perf + offset_s
                while True:
                    if stop_early is not None and stop_early.is_set():
                        stopped_early = True
                        break
                    now = time.perf_counter()
                    if not window_started_marked and now >= window_start_perf:
                        if telemetry is not None:
                            await asyncio.to_thread(telemetry.mark_window_start)
                        window_started_marked = True
                    if now >= target_t:
                        break
                    phase = "warmup" if now < window_start_perf else "measure"
                    elapsed = (now - stage_start_perf) if phase == "warmup" else (now - window_start_perf)
                    total = warmup_seconds if phase == "warmup" else duration_seconds
                    if phase == "measure" and has_cp:
                        cp_tracker.poll(elapsed, telemetry)
                    _emit_phase(phase, elapsed, total)
                    await asyncio.sleep(min(0.10, max(0.0, target_t - now)))

                if stopped_early or time.perf_counter() >= window_end_perf:
                    break

                # Detect cap-blocking explicitly so coordinated omission is never hidden
                if inflight_count >= eff_max_inflight:
                    if time.perf_counter() >= window_start_perf:
                        cap_blocked_count += 1
                    while inflight_count >= eff_max_inflight and time.perf_counter() < window_end_perf:
                        if stop_early is not None and stop_early.is_set():
                            stopped_early = True
                            break
                        slot_freed.clear()
                        wait_t = min(0.10, max(0.02, window_end_perf - time.perf_counter()))
                        await _wait_event(slot_freed, wait_t)
                    if stopped_early or inflight_count >= eff_max_inflight or time.perf_counter() >= window_end_perf:
                        break

                now_disp = time.perf_counter()
                if not window_started_marked and now_disp >= window_start_perf:
                    if telemetry is not None:
                        await asyncio.to_thread(telemetry.mark_window_start)
                    window_started_marked = True
                if now_disp >= window_start_perf:
                    in_window_dispatched += 1

                inflight_count += 1
                vis_slot = free_slots.pop() if free_slots else 0
                candidates = class_to_lanes.get(cls_spec["name"]) or []
                idle_lanes = [l for l in candidates if l not in busy_virtual_lanes]
                if idle_lanes:
                    virt_lane = lane_rng.choice(idle_lanes)
                else:
                    virt_lane = next_ephemeral_lane
                    next_ephemeral_lane += 1
                busy_virtual_lanes.add(virt_lane)

                need_echo = cls_spec.get("kind") in ("agentic_multiturn", "chat_multiturn") and (
                    echo_assistant or bool(cls_spec.get("echo_assistant", False))
                )
                req = factory.next_request(virt_lane, cls_spec)
                schema = _extract_expected_schema(req)
                if schema is not None:
                    expected_schemas_by_req_id[req.request_id] = schema
                req_tasks.append(asyncio.create_task(run_one(req, vis_slot, virt_lane, need_echo, target_t)))

            while not stopped_early and time.perf_counter() < window_end_perf:
                if stop_early is not None and stop_early.is_set():
                    stopped_early = True
                    break
                now = time.perf_counter()
                if not window_started_marked and now >= window_start_perf:
                    if telemetry is not None:
                        await asyncio.to_thread(telemetry.mark_window_start)
                    window_started_marked = True
                el = now - window_start_perf
                if has_cp:
                    cp_tracker.poll(el, telemetry)
                _emit_phase("measure", el, duration_seconds)
                await asyncio.sleep(min(0.10, max(0.02, window_end_perf - now)))

            if stopped_early:
                now_stop = time.perf_counter()
                if now_stop < window_start_perf:
                    effective_start_perf = stage_start_perf
                    effective_end_perf = max(stage_start_perf + 0.1, now_stop)
                    effective_warmup_s = 0.0
                else:
                    effective_end_perf = max(window_start_perf + 0.1, now_stop)

            actual_meas = max(0.1, effective_end_perf - effective_start_perf)
            if effective_start_perf >= window_start_perf and has_cp:
                cp_tracker.poll(actual_meas, telemetry)
                cp_tracker.flush_final(actual_meas, telemetry)
            if telemetry is not None:
                await asyncio.to_thread(telemetry.mark_window_end)

            if not stopped_early:
                drain_deadline = time.perf_counter() + drain_seconds
                while time.perf_counter() < drain_deadline:
                    if stop_early is not None and stop_early.is_set():
                        break
                    if all(t.done() for t in req_tasks):
                        break
                    _emit_phase("drain", time.perf_counter() - window_end_perf, drain_seconds, force=True)
                    await asyncio.sleep(min(0.10, max(0.02, drain_deadline - time.perf_counter())))
        except (KeyboardInterrupt, asyncio.CancelledError):
            aborted_by_interrupt = True
            hard_cancel.set()
            client.abort_all_inflight(hard_interrupt=True)
            for t in req_tasks:
                if not t.done():
                    t.cancel()
            raise
        finally:
            hard_cancel.set()
            client.abort_all_inflight(hard_interrupt=aborted_by_interrupt)
            if req_tasks:
                if not aborted_by_interrupt:
                    try:
                        _done, pending = await asyncio.wait(req_tasks, timeout=3.0)
                    except asyncio.CancelledError:
                        pending = {t for t in req_tasks if not t.done()}
                    for t in pending:
                        t.cancel()
                else:
                    for t in req_tasks:
                        if not t.done():
                            t.cancel()
                await asyncio.gather(*req_tasks, return_exceptions=True)
            await client.close()

        actual_window_s = max(0.1, effective_end_perf - effective_start_perf)
        open_loop_info: dict[str, Any] = {
            "target_rps": round(rps, 3),
            "achieved_rps": round(in_window_dispatched / max(0.001, actual_window_s), 3),
            "in_window_dispatched": in_window_dispatched,
            "cap_blocked_count": cap_blocked_count,
        }
        return (
            records,
            effective_start_perf,
            effective_end_perf,
            effective_warmup_s,
            stopped_early,
            open_loop_info,
            expected_schemas_by_req_id,
        )

    return _run_coro_sync(_driver)
