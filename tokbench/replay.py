"""Universal JSONL / JSON prompt trace loader and deterministic replay factory.

Loads real production or benchmark traces in OpenAI Chat, ShareGPT, or simple
prompt formats using only Python's standard library, normalizes every entry to a
common schema, and exposes `TracePromptFactory` (duck-type compatible with
`DeterministicPromptFactory`) plus timestamp-preserving open-loop schedule
generation for `--replay-timing`.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from .corpus import GeneratedRequest, estimate_tokens

_SHAREGPT_ROLE_MAP: dict[str, str] = {
    "system": "system",
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
}


def _extract_timestamp(record: dict[str, Any]) -> float | None:
    for key in ("timestamp_s", "timestamp", "t_s"):
        val = record.get(key)
        if val is None or isinstance(val, bool):
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if fval == fval and fval not in (float("inf"), float("-inf")):
            return fval
    return None


def _estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    text_parts: list[str] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            if content:
                text_parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    if part["text"]:
                        text_parts.append(part["text"])
                elif isinstance(part, str) and part:
                    text_parts.append(part)
    if not text_parts:
        return 1
    return estimate_tokens("\n".join(text_parts))


def _normalize_openai_messages(raw_messages: Any) -> list[dict[str, Any]] | None:
    if not isinstance(raw_messages, list) or not raw_messages:
        return None
    normalized: list[dict[str, Any]] = []
    for item in raw_messages:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        if not isinstance(role, str) or not role.strip():
            continue
        if "content" not in item:
            continue
        content = item["content"]
        if not isinstance(content, (str, list)):
            if content is None:
                content = ""
            else:
                content = str(content)
        msg = copy.deepcopy(item)
        msg["role"] = role.strip()
        msg["content"] = content
        normalized.append(msg)
    return normalized if normalized else None


def _normalize_sharegpt_conversations(raw_convs: Any) -> list[dict[str, Any]] | None:
    if not isinstance(raw_convs, list) or not raw_convs:
        return None
    messages: list[dict[str, Any]] = []
    for turn in raw_convs:
        if not isinstance(turn, dict):
            continue
        raw_role = turn.get("from", turn.get("role"))
        if not isinstance(raw_role, str):
            continue
        role = _SHAREGPT_ROLE_MAP.get(raw_role.strip().lower())
        if role is None:
            continue
        raw_val = turn.get("value", turn.get("content"))
        if raw_val is None:
            continue
        content: Any = copy.deepcopy(raw_val) if isinstance(raw_val, list) else str(raw_val)
        messages.append({"role": role, "content": content})

    # Strip trailing assistant turns so the conversation ends on a user turn ready for generation.
    while messages and messages[-1]["role"] == "assistant":
        messages.pop()

    if not messages or not any(m["role"] == "user" for m in messages):
        return None
    return messages


def _normalize_record(record: Any) -> dict[str, Any] | None:
    if not isinstance(record, dict):
        return None

    messages: list[dict[str, Any]] | None = None
    if "messages" in record and isinstance(record["messages"], list):
        messages = _normalize_openai_messages(record["messages"])
    elif "conversations" in record and isinstance(record["conversations"], list):
        messages = _normalize_sharegpt_conversations(record["conversations"])
    elif "prompt" in record and record["prompt"] is not None:
        prompt_val = record["prompt"]
        prompt_content: Any = copy.deepcopy(prompt_val) if isinstance(prompt_val, list) else str(prompt_val)
        if isinstance(prompt_content, str) and not prompt_content.strip():
            return None
        messages = []
        sys_val = record.get("system")
        if isinstance(sys_val, str) and sys_val.strip():
            messages.append({"role": "system", "content": sys_val})
        messages.append({"role": "user", "content": prompt_content})

    if not messages:
        return None

    raw_max = record.get("max_tokens")
    max_tokens = 256
    if raw_max is not None and not isinstance(raw_max, bool):
        try:
            max_tokens = max(1, int(raw_max))
        except (TypeError, ValueError):
            max_tokens = 256

    raw_tools = record.get("tools")
    tools: list[dict[str, Any]] | None = (
        copy.deepcopy(raw_tools) if isinstance(raw_tools, list) and raw_tools else None
    )

    raw_rf = record.get("response_format")
    response_format: dict[str, Any] | None = (
        copy.deepcopy(raw_rf) if isinstance(raw_rf, dict) and raw_rf else None
    )

    raw_schema = record.get("expected_schema")
    expected_schema: dict[str, Any] | None = (
        copy.deepcopy(raw_schema) if isinstance(raw_schema, dict) and raw_schema else None
    )
    if expected_schema is None and isinstance(response_format, dict):
        js = response_format.get("json_schema")
        if isinstance(js, dict) and isinstance(js.get("schema"), dict):
            expected_schema = copy.deepcopy(js["schema"])

    raw_cls = record.get("traffic_class")
    traffic_class = str(raw_cls).strip() if isinstance(raw_cls, str) and raw_cls.strip() else "replay"

    return {
        "messages": messages,
        "max_tokens": max_tokens,
        "tools": tools,
        "response_format": response_format,
        "expected_schema": expected_schema,
        "timestamp_s": _extract_timestamp(record),
        "traffic_class": traffic_class,
        "target_prompt_tokens": _estimate_messages_tokens(messages),
    }


def _parse_raw_records(path: Path, raw_text: str) -> list[Any]:
    stripped = raw_text.strip()
    if not stripped:
        return []

    def _parse_jsonl(text: str) -> list[Any]:
        items: list[Any] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            s = line.strip()
            if not s:
                continue
            try:
                items.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {lineno} of {path}: {exc}") from exc
        return items

    if path.suffix.lower() == ".json":
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError:
            return _parse_jsonl(stripped)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for key in ("records", "entries", "requests", "data"):
                if isinstance(data.get(key), list):
                    return data[key]
            return [data]
        raise ValueError(f"Expected JSON array or object in {path}, got {type(data).__name__}")

    # Default JSONL path (with fallback if a JSON array was saved under another extension)
    if stripped.startswith("["):
        try:
            data = json.loads(stripped)
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            pass
    return _parse_jsonl(stripped)


def load_prompt_trace(path: str | Path) -> list[dict[str, Any]]:
    """Load and normalize a `.jsonl` or `.json` prompt trace file.

    Auto-detects OpenAI Chat (`messages`), ShareGPT (`conversations`), and
    simple prompt (`prompt` + optional `system`) entries. Raises `ValueError`
    when no usable prompt entries exist.
    """
    trace_path = Path(path)
    if not trace_path.is_file():
        raise ValueError(f"Prompt trace file not found: {trace_path}")

    raw_text = trace_path.read_text(encoding="utf-8-sig")
    raw_records = _parse_raw_records(trace_path, raw_text)

    entries: list[dict[str, Any]] = []
    for rec in raw_records:
        norm = _normalize_record(rec)
        if norm is not None:
            entries.append(norm)

    if not entries:
        raise ValueError(f"Prompt trace '{trace_path}' contains 0 usable prompt entries")
    return entries


DEFAULT_CORPUS_TEMPLATE = (
    "Analyze and give me a concise, structured summary of the following supplied "
    "document/report ({{filename}}):\n\n{{doc}}"
)

_SKIP_DIR_NAMES = frozenset({
    ".git", ".hg", ".svn", "__pycache__", "node_modules", ".venv", "venv", ".mypy_cache", ".pytest_cache",
})
_BINARY_EXTS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".svgz",
    ".pdf", ".zip", ".gz", ".bz2", ".xz", ".tar", ".7z", ".rar",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".o", ".a", ".pyc", ".pyo", ".wasm",
    ".woff", ".woff2", ".ttf", ".otf", ".eot",
    ".mp3", ".wav", ".ogg", ".mp4", ".mov", ".mkv", ".avi",
    ".parquet", ".safetensors", ".gguf", ".pt", ".pth", ".onnx", ".db", ".sqlite",
})


def _render_corpus_template(template: str, *, doc: str, filename: str) -> str:
    rendered = template.replace("{{filename}}", filename)
    if "{{doc}}" in rendered:
        return rendered.replace("{{doc}}", doc)
    if "{{this}}" in rendered:
        return rendered.replace("{{this}}", doc)
    return f"{rendered.rstrip()}\n\n{doc}"


def _classify_doc_size(est_tokens: int) -> str:
    if est_tokens < 4000:
        return "doc_small"
    if est_tokens < 16000:
        return "doc_medium"
    return "doc_large"


def load_corpus_dir(
    dir_path: str | Path,
    *,
    template: str | None = None,
    max_tokens: int = 512,
    min_chars: int = 80,
    max_chars: int = 400_000,
) -> tuple[list[dict[str, Any]], str]:
    """Recursively load text files from `dir_path` into normalized one-shot analysis entries.

    Skips hidden/VCS folders and binary files, wraps each document in `template`
    (supporting `{{doc}}`, `{{this}}`, and `{{filename}}`), classifies documents into
    `doc_small` / `doc_medium` / `doc_large` by token size so Per-Traffic-Class exposes
    HoL blocking, and returns `(entries, corpus_sha256_prefix)`.
    """
    root = Path(dir_path)
    if not root.is_dir():
        raise ValueError(f"Corpus directory not found: {root}")

    tmpl = template.strip() if template and template.strip() else DEFAULT_CORPUS_TEMPLATE
    # Allow literal "\n" escapes passed from shell flags like --template "Summarize:\n\n{{doc}}"
    if "\\n" in tmpl and "\n" not in tmpl:
        tmpl = tmpl.replace("\\n", "\n")

    candidates: list[Path] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(root).parts
        if any(part.startswith(".") or part in _SKIP_DIR_NAMES for part in rel_parts):
            continue
        if p.suffix.lower() in _BINARY_EXTS:
            continue
        candidates.append(p)
    candidates.sort(key=lambda p: p.relative_to(root).as_posix())

    entries: list[dict[str, Any]] = []
    digest = hashlib.sha256()
    digest.update(tmpl.encode("utf-8"))
    digest.update(b"\x00")
    sys_msg = (
        "You are a precise technical and security analyst. "
        "Summarize supplied artifacts, reports, and detection rules concisely and accurately."
    )

    for p in candidates:
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:4096]:
            continue
        text = raw.decode("utf-8", errors="replace").strip()
        if len(text) < min_chars:
            continue
        if len(text) > max_chars:
            cut = text.rfind(" ", 0, max_chars)
            text = (text[:cut] if cut > max_chars // 2 else text[:max_chars]) + "\n[truncated]"

        rel_name = p.relative_to(root).as_posix()
        digest.update(rel_name.encode("utf-8"))
        digest.update(b":")
        digest.update(str(len(text)).encode("ascii"))
        digest.update(b"\n")

        user_prompt = _render_corpus_template(tmpl, doc=text, filename=rel_name)
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_prompt},
        ]
        est_toks = _estimate_messages_tokens(messages)
        entries.append({
            "messages": messages,
            "max_tokens": max(32, int(max_tokens)),
            "tools": None,
            "response_format": None,
            "expected_schema": None,
            "timestamp_s": None,
            "traffic_class": _classify_doc_size(est_toks),
            "target_prompt_tokens": est_toks,
        })

    if not entries:
        raise ValueError(f"Corpus directory '{root}' contains 0 usable text documents (min_chars={min_chars})")
    return entries, digest.hexdigest()[:16]


class TracePromptFactory:
    """Deterministic prompt factory replaying normalized trace entries.

    Duck-type compatible with `DeterministicPromptFactory`: supports
    `next_request(lane_id, class_spec)` and `record_assistant_reply(...)`, plus
    `has_timestamps()` and `build_replay_schedule(...)` for `--replay-timing`.
    """

    def __init__(
        self,
        entries: list[dict[str, Any]],
        *,
        seed: int,
        run_nonce: str,
        prompt_scale: float = 1.0,
        output_scale: float = 1.0,
        echo_assistant: bool = False,
    ) -> None:
        if not entries:
            raise ValueError("TracePromptFactory requires at least 1 trace entry")
        self.entries: list[dict[str, Any]] = [copy.deepcopy(e) for e in entries]
        self.seed = int(seed)
        self.run_nonce = run_nonce
        self.prompt_scale = max(0.05, float(prompt_scale))
        self.output_scale = max(0.05, float(output_scale))
        self.echo_assistant = bool(echo_assistant)

        self._lane_counters: dict[int, int] = {}
        self._last_replies: dict[int, tuple[str, str]] = {}

        # Build a deterministic seeded permutation over entry indices so lanes
        # walk entries without repeating until an entire cycle completes.
        order = list(range(len(self.entries)))
        rng = random.Random(self.seed ^ 0x72A4C3E1)
        rng.shuffle(order)
        self._order: list[int] = order

    def _lane_base_offset(self, lane_id: int) -> int:
        h = hashlib.blake2b(
            f"{self.seed}:trace-lane:{lane_id}".encode("utf-8"),
            digest_size=8,
        ).digest()
        return int.from_bytes(h, "little") % len(self._order)

    def _scale_output(self, n: int) -> int:
        return max(1, int(round(int(n) * self.output_scale)))

    def next_request(self, lane_id: int, class_spec: dict[str, Any] | None = None) -> GeneratedRequest:
        seq = self._lane_counters.get(lane_id, 0)
        self._lane_counters[lane_id] = seq + 1

        if isinstance(class_spec, dict) and "_trace_index" in class_spec:
            entry_idx = int(class_spec["_trace_index"]) % len(self.entries)
            entry = self.entries[entry_idx]
        elif isinstance(class_spec, dict) and isinstance(class_spec.get("messages"), list) and class_spec["messages"]:
            entry = class_spec
        else:
            base = self._lane_base_offset(lane_id)
            entry_idx = self._order[(base + seq) % len(self._order)]
            entry = self.entries[entry_idx]

        messages = copy.deepcopy(entry["messages"])
        if self.run_nonce and self.run_nonce != "fixed":
            for idx in range(len(messages) - 1, -1, -1):
                if messages[idx].get("role") == "user":
                    # Only tag plain-text user turns so multimodal list content stays intact.
                    if isinstance(messages[idx].get("content"), str):
                        messages[idx]["content"] = (
                            f"[TraceNonce: {self.run_nonce}-{lane_id}-{seq}]\n"
                            f"{messages[idx]['content']}"
                        )
                    break

        max_tokens = self._scale_output(entry.get("max_tokens", 256))
        traffic_class = str(
            entry.get("traffic_class")
            or (class_spec.get("name") if isinstance(class_spec, dict) else None)
            or "replay"
        )
        target_prompt_tokens = int(
            entry.get("target_prompt_tokens") or _estimate_messages_tokens(messages)
        )
        tools = copy.deepcopy(entry["tools"]) if entry.get("tools") else None
        response_format = copy.deepcopy(entry["response_format"]) if entry.get("response_format") else None
        expected_schema = copy.deepcopy(entry["expected_schema"]) if entry.get("expected_schema") else None
        user_turns = sum(1 for m in messages if m.get("role") == "user")
        turn_index = max(0, user_turns - 1)
        expected_cache_mode = "prefix_hit" if len(messages) > 2 else "cold"

        return GeneratedRequest(
            request_id=f"l{lane_id:02d}-s{seq:04d}",
            traffic_class=traffic_class,
            lane_id=lane_id,
            turn_index=turn_index,
            session_id=f"{self.run_nonce}-trace-l{lane_id}-s{seq}",
            expected_cache_mode=expected_cache_mode,
            target_prompt_tokens=target_prompt_tokens,
            max_tokens=max_tokens,
            messages=messages,
            tools=tools,
            response_format=response_format,
            expected_schema=expected_schema,
        )

    def record_assistant_reply(self, lane_id: int, content: str, reasoning: str = "") -> None:
        """Record server reply cleanly for duck-type compatibility with DeterministicPromptFactory."""
        if content or reasoning:
            self._last_replies[lane_id] = (content, reasoning)

    def has_timestamps(self) -> bool:
        """Return True when at least 2 trace entries carry numeric timestamps."""
        count = 0
        for entry in self.entries:
            if entry.get("timestamp_s") is not None:
                count += 1
                if count >= 2:
                    return True
        return False

    def build_replay_schedule(
        self,
        *,
        warmup_seconds: float,
        duration_seconds: float,
    ) -> list[tuple[float, dict[str, Any]]]:
        """Build an open-loop arrival schedule `[(offset_s, entry_spec), ...]`.

        Normalizes timestamps relative to `min(ts)` and wraps/cycles entries
        cleanly across `[0, warmup_seconds + duration_seconds]`.
        """
        total_s = float(warmup_seconds) + float(duration_seconds)
        if total_s <= 0.0:
            return []

        timed: list[tuple[float, int, dict[str, Any]]] = [
            (float(e["timestamp_s"]), idx, e)
            for idx, e in enumerate(self.entries)
            if e.get("timestamp_s") is not None
        ]
        if not timed:
            raise ValueError("Cannot build replay schedule: trace contains no timestamps")

        timed.sort(key=lambda item: (item[0], item[1]))
        min_ts = timed[0][0]
        rel_items = [(ts - min_ts, idx, entry) for ts, idx, entry in timed]

        max_rel = rel_items[-1][0]
        if len(rel_items) >= 2 and max_rel > 0.0:
            tail_gap = max_rel / float(len(rel_items) - 1)
        else:
            tail_gap = 1.0
        cycle_span = max(1e-3, max_rel + tail_gap)

        schedule: list[tuple[float, dict[str, Any]]] = []
        cycle = 0
        while True:
            cycle_base = cycle * cycle_span
            if cycle_base >= total_s:
                break
            for rel_t, orig_idx, entry in rel_items:
                offset_s = cycle_base + rel_t
                if offset_s >= total_s:
                    return schedule
                entry_spec: dict[str, Any] = {
                    **copy.deepcopy(entry),
                    "name": entry["traffic_class"],
                    "kind": "replay",
                    "_trace_index": orig_idx,
                }
                schedule.append((round(offset_s, 6), entry_spec))
            cycle += 1
        return schedule
