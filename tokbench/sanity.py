"""Fast deterministic output sanity verification and pre/post load canary probes."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from typing import Any

from .client import OpenAISSEClient, RequestRecord
from .corpus import GeneratedRequest

_MD_RULE_CHARS = frozenset("-=*_~`#|+")
_EXCLUDED_CHAR_RUN = frozenset("-=*_~`# \t")

# Single punctuation/symbol/newline repeated 40+ times consecutively.
_CHAR_REPEAT_RE = re.compile(r"([^\w\s]|\n)\1{39,}")
# Single whitespace-delimited token repeated 12+ times consecutively.
_WORD_REPEAT_RE = re.compile(r"(?i)(?:^|\s)([^\s]+)(?:\s+\1){11,}(?=\s|$)")
# Single alphabetic word repeated 12+ times consecutively (even with light punctuation).
_ALPHA_WORD_REPEAT_RE = re.compile(r"(?i)\b([a-z][a-z0-9_']*)\b(?:\s*[,;:]?\s+\1\b){11,}")
# Optional markdown code fence wrapper around JSON output.
_CODE_FENCE_RE = re.compile(r"^\s*```(?:[a-zA-Z0-9_-]+)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)
# Raw leaked tool-calling markup in assistant_content that should have been parsed into tool_calls.
_TOOL_TAG_LEAK_RE = re.compile(
    r"(?i)(?:"
    r"</?tool_call>"
    r"|<\|tool_call\|>"
    r"|<\|tool_calls_section_begin\|>"
    r"|<｜tool▁calls▁begin｜>"
    r"|<function_call>"
    r"|\[TOOL_CALLS\]"
    r"|<invoke\s+name="
    r"|<\|python_tag\|>"
    r")"
)


def _strip_code_fences(text: str) -> str:
    s = (text or "").strip()
    m = _CODE_FENCE_RE.match(s)
    if m:
        return m.group(1).strip()
    return s


def _matches_json_type(val: Any, expected_type: Any) -> bool:
    if isinstance(expected_type, list):
        return any(_matches_json_type(val, t) for t in expected_type)
    if expected_type == "string":
        return isinstance(val, str)
    if expected_type == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected_type == "boolean":
        return isinstance(val, bool)
    if expected_type == "array":
        return isinstance(val, list)
    if expected_type == "object":
        return isinstance(val, dict)
    if expected_type == "null":
        return val is None
    return True


def _validate_json_schema(obj: Any, schema: dict[str, Any]) -> bool:
    if not isinstance(obj, dict):
        return False
    required = schema.get("required")
    if isinstance(required, list):
        for key in required:
            if key not in obj:
                return False
    props = schema.get("properties")
    if isinstance(props, dict):
        for key, prop_spec in props.items():
            if key not in obj or not isinstance(prop_spec, dict):
                continue
            expected_type = prop_spec.get("type")
            if expected_type is not None and not _matches_json_type(obj[key], expected_type):
                return False
    return True


def _has_garbled_utf8(text: str) -> bool:
    if not text:
        return False
    if "\ufffd" in text:
        return True
    ctrl_count = sum(1 for c in text if ord(c) < 32 and c not in "\r\n\t")
    return (ctrl_count / len(text)) > 0.03


def _has_char_repeat_loop(text: str) -> bool:
    for m in _CHAR_REPEAT_RE.finditer(text):
        ch = m.group(1)
        if ch not in _EXCLUDED_CHAR_RUN:
            return True
    return False


def _has_word_repeat_loop(text: str) -> bool:
    for m in _WORD_REPEAT_RE.finditer(text):
        tok = m.group(1)
        if not (set(tok) <= _MD_RULE_CHARS):
            return True
    return _ALPHA_WORD_REPEAT_RE.search(text) is not None


def _has_phrase_repeat_loop(text: str) -> bool:
    # 1) 5+ word phrase repeated 4+ times consecutively.
    words = text.lower().split()
    n_words = len(words)
    if n_words >= 20:
        positions: dict[tuple[str, str, str, str, str], list[int]] = {}
        for i in range(n_words - 4):
            gram = (words[i], words[i + 1], words[i + 2], words[i + 3], words[i + 4])
            positions.setdefault(gram, []).append(i)
        for pos_list in positions.values():
            if len(pos_list) < 4:
                continue
            pos_set = set(pos_list)
            n_pos = len(pos_list)
            for a in range(n_pos - 3):
                p0 = pos_list[a]
                for b in range(a + 1, min(n_pos, a + 10)):
                    span = pos_list[b] - p0
                    if span < 5:
                        continue
                    if p0 + 4 * span > n_words:
                        break
                    if (p0 + 2 * span) in pos_set and (p0 + 3 * span) in pos_set:
                        phrase = words[p0 : p0 + span]
                        if all(set(w) <= _MD_RULE_CHARS for w in phrase):
                            continue
                        if (
                            words[p0 + span : p0 + 2 * span] == phrase
                            and words[p0 + 2 * span : p0 + 3 * span] == phrase
                            and words[p0 + 3 * span : p0 + 4 * span] == phrase
                        ):
                            return True

    # 2) 24+ non-whitespace char substring repeated 4+ times consecutively (allowing whitespace).
    compact = re.sub(r"\s+", "", text)
    n = len(compact)
    if n >= 96:
        for q in range(0, n - 64, 8):
            anchor = compact[q : q + 16]
            if set(anchor) <= _MD_RULE_CHARS:
                continue
            search_start = q + 24
            hits = 0
            while search_start <= n - 16 and hits < 6:
                p = compact.find(anchor, search_start)
                if p == -1:
                    break
                hits += 1
                period = p - q
                if period >= 24 and q + 3 * period <= n:
                    if compact[q : q + 2 * period] == compact[p : p + 2 * period]:
                        left = 0
                        max_left = min(7, q)
                        while left < max_left and compact[q - left - 1] == compact[p - left - 1]:
                            left += 1
                        need_right = 3 * period - left
                        if q + need_right + period <= n and (
                            compact[q + 2 * period : q + need_right]
                            == compact[p + 2 * period : p + need_right]
                        ):
                            start = q - left
                            unit = compact[start : start + period]
                            if not (set(unit) <= _MD_RULE_CHARS):
                                return True
                search_start = p + 1

    return False


def _has_repetition_loop(text: str) -> bool:
    if not text:
        return False
    return (
        _has_char_repeat_loop(text)
        or _has_word_repeat_loop(text)
        or _has_phrase_repeat_loop(text)
    )


def check_response_sanity(
    content: str,
    reasoning: str = "",
    *,
    finish_reason: str | None = None,
    expected_schema: dict[str, Any] | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    expected_tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run fast deterministic sanity checks on a single model response."""
    c_str = content or ""
    r_str = reasoning or ""
    issues: list[str] = []

    if c_str.strip() == "" and r_str.strip() == "" and not tool_calls:
        issues.append("empty")

    combined = c_str + r_str
    if _has_garbled_utf8(combined):
        issues.append("garbled_utf8")

    loop_found = _has_repetition_loop(c_str)
    if not loop_found and len(c_str.strip()) < 160 and r_str:
        loop_found = _has_repetition_loop(r_str)
    if loop_found:
        issues.append("repetition_loop")

    json_valid: bool | None = None
    json_truncated = False
    if expected_schema is not None:
        stripped = _strip_code_fences(c_str)
        try:
            parsed = json.loads(stripped)
        except (json.JSONDecodeError, TypeError):
            # Distinguish max_tokens truncation (reasoning preamble filling budget or
            # valid JSON cut off mid-object) from genuine malformed/non-JSON output.
            is_len_trunc = str(finish_reason or "").lower() == "length"
            reasoning_only_trunc = is_len_trunc and stripped == "" and r_str.strip() != ""
            mid_json_trunc = is_len_trunc and (
                stripped.startswith("{")
                or stripped.startswith("[")
                or c_str.lstrip().startswith("```")
            )
            if reasoning_only_trunc or mid_json_trunc:
                json_truncated = True
                json_valid = None
            else:
                json_valid = False
                issues.append("invalid_json")
        else:
            if _validate_json_schema(parsed, expected_schema):
                json_valid = True
            else:
                json_valid = False
                issues.append("schema_mismatch")

    tool_valid: bool | None = None
    tool_truncated = False
    tool_leak = False
    if expected_tools is not None:
        allowed: dict[str, dict[str, Any]] = {}
        for t in expected_tools:
            if not isinstance(t, dict):
                continue
            fn_def = t.get("function")
            if not isinstance(fn_def, dict):
                continue
            tname = str(fn_def.get("name") or "").strip()
            if tname:
                params = fn_def.get("parameters")
                allowed[tname] = params if isinstance(params, dict) else {}

        tool_leak = bool(_TOOL_TAG_LEAK_RE.search(c_str))
        if tool_leak:
            issues.append("tool_tag_leak")

        is_len_trunc = str(finish_reason or "").lower() == "length"
        if tool_calls:
            any_invalid = False
            any_trunc = False
            for call in tool_calls:
                fn = call.get("function") if isinstance(call, dict) else None
                fname = str(fn.get("name") or "").strip() if isinstance(fn, dict) else ""
                raw_args = fn.get("arguments") if isinstance(fn, dict) else ""
                if fname not in allowed:
                    any_invalid = True
                    continue
                if isinstance(raw_args, dict):
                    parsed_args: Any = raw_args
                else:
                    raw_str = str(raw_args or "")
                    try:
                        parsed_args = json.loads(raw_str.strip())
                    except (json.JSONDecodeError, TypeError):
                        if is_len_trunc and raw_str.lstrip().startswith("{"):
                            any_trunc = True
                        else:
                            any_invalid = True
                        continue
                if not isinstance(parsed_args, dict):
                    any_invalid = True
                    continue
                schema = allowed[fname]
                if schema and not _validate_json_schema(parsed_args, schema):
                    any_invalid = True

            if any_invalid:
                tool_valid = False
                issues.append("invalid_tool_call")
            elif any_trunc:
                tool_truncated = True
                tool_valid = None
            elif tool_leak:
                tool_valid = False
            else:
                tool_valid = True
        else:
            if is_len_trunc and c_str.strip() == "" and r_str.strip() != "":
                tool_truncated = True
                tool_valid = None
            else:
                tool_valid = False
                if not tool_leak:
                    issues.append("missing_tool_call")

    return {
        "clean": len(issues) == 0,
        "issues": issues,
        "json_valid": json_valid,
        "json_truncated": json_truncated,
        "tool_valid": tool_valid,
        "tool_truncated": tool_truncated,
        "tool_leak": tool_leak,
    }


def summarize_sanity(
    records: list[RequestRecord],
    expected_schemas: dict[str, dict[str, Any]] | None = None,
    expected_tools: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Summarize output sanity across all completed ok requests in a stage."""
    schemas = expected_schemas or {}
    tools_map = expected_tools or {}
    checked_count = 0
    clean_count = 0
    empty_count = 0
    loop_count = 0
    garbled_count = 0
    json_checked = 0
    json_valid_count = 0
    json_truncated_count = 0
    tool_checked = 0
    tool_valid_count = 0
    tool_truncated_count = 0
    tool_leak_count = 0
    sample_issues: list[dict[str, Any]] = []

    for rec in records:
        if rec.status != "ok":
            continue
        checked_count += 1
        schema = schemas.get(rec.request_id)
        rec_tool_calls = getattr(rec, "tool_calls", None)
        res = check_response_sanity(
            rec.assistant_content,
            rec.assistant_reasoning,
            finish_reason=rec.finish_reason,
            expected_schema=schema,
            tool_calls=rec_tool_calls,
            expected_tools=tools_map.get(rec.request_id),
        )
        if res["clean"]:
            clean_count += 1
        else:
            issues = res["issues"]
            if "empty" in issues:
                empty_count += 1
            if "repetition_loop" in issues:
                loop_count += 1
            if "garbled_utf8" in issues:
                garbled_count += 1
            if len(sample_issues) < 5:
                raw_text = (rec.assistant_content or rec.assistant_reasoning or "").strip()
                if not raw_text and rec_tool_calls:
                    raw_text = json.dumps(rec_tool_calls)
                excerpt = re.sub(r"\s+", " ", raw_text)[:160]
                sample_issues.append({
                    "request_id": rec.request_id,
                    "class": rec.traffic_class,
                    "issues": list(issues),
                    "excerpt": excerpt,
                })
        if res.get("json_truncated"):
            json_truncated_count += 1
        elif res["json_valid"] is not None:
            json_checked += 1
            if res["json_valid"]:
                json_valid_count += 1
        if res.get("tool_leak"):
            tool_leak_count += 1
        if res.get("tool_truncated"):
            tool_truncated_count += 1
        elif res.get("tool_valid") is not None:
            tool_checked += 1
            if res["tool_valid"]:
                tool_valid_count += 1

    clean_pct = round(clean_count / checked_count * 100.0, 1) if checked_count > 0 else 100.0
    json_valid_pct = round(json_valid_count / json_checked * 100.0, 1) if json_checked > 0 else None
    tool_valid_pct = round(tool_valid_count / tool_checked * 100.0, 1) if tool_checked > 0 else None

    return {
        "checked_count": checked_count,
        "clean_count": clean_count,
        "clean_pct": clean_pct,
        "empty_count": empty_count,
        "loop_count": loop_count,
        "garbled_count": garbled_count,
        "json_checked": json_checked,
        "json_valid_count": json_valid_count,
        "json_valid_pct": json_valid_pct,
        "json_truncated_count": json_truncated_count,
        "tool_checked": tool_checked,
        "tool_valid_count": tool_valid_count,
        "tool_valid_pct": tool_valid_pct,
        "tool_truncated_count": tool_truncated_count,
        "tool_leak_count": tool_leak_count,
        "sample_issues": sample_issues,
    }


def _check_canary_arith(text: str) -> bool:
    return re.search(r"\b10081\b", text) is not None


def _check_canary_json(text: str) -> bool:
    stripped = _strip_code_fences(text)
    candidates = [stripped]
    m = re.search(r"\{[^{}]*\}", stripped, re.DOTALL)
    if m and m.group(0) != stripped:
        candidates.append(m.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except (json.JSONDecodeError, TypeError):
            continue
        if (
            isinstance(obj, dict)
            and obj.get("status") == "ok"
            and obj.get("sum") == 42
            and not isinstance(obj.get("sum"), bool)
        ):
            return True
    return False


def _check_canary_code(text: str) -> bool:
    return re.search(r"\b5\b", text) is not None


CANARY_PROBES: list[dict[str, Any]] = [
    {
        "id": "arith_exact",
        "prompt": "Compute 347 * 29 + 18. Reply with ONLY the final integer, nothing else.",
        "check": _check_canary_arith,
    },
    {
        "id": "json_exact",
        "prompt": (
            "Return ONLY a valid JSON object with keys 'status' set to 'ok' and 'sum' set to 42. "
            "No markdown, no extra text."
        ),
        "check": _check_canary_json,
    },
    {
        "id": "code_trace",
        "prompt": "In Python, what does len('hyperflare'[2:7]) evaluate to? Reply with ONLY the integer.",
        "check": _check_canary_code,
    },
]


def run_canary_suite(
    client: OpenAISSEClient,
    model: str,
    *,
    min_temperature: float = 0.0,
) -> list[dict[str, Any]]:
    """Run deterministic objective canary probes before or after benchmark load."""
    results: list[dict[str, Any]] = []
    has_temp = hasattr(client, "temperature")
    has_seed = hasattr(client, "seed")
    orig_temp = getattr(client, "temperature", None)
    orig_seed = getattr(client, "seed", None)
    try:
        if has_temp:
            client.temperature = max(0.0, float(min_temperature))
        if has_seed and orig_seed is None:
            client.seed = 42

        for probe in CANARY_PROBES:
            pid = str(probe["id"])
            req = GeneratedRequest(
                request_id=f"canary-{pid}",
                traffic_class="canary",
                lane_id=0,
                turn_index=0,
                session_id=f"canary-{pid}",
                expected_cache_mode="cold",
                target_prompt_tokens=32,
                max_tokens=1024,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a precise assistant. Follow formatting instructions exactly.",
                    },
                    {"role": "user", "content": str(probe["prompt"])},
                ],
            )
            rec = client.send_streaming(
                model,
                req,
                cancel_event=threading.Event(),
                capture_text=True,
            )
            text = (rec.assistant_content or "").strip()
            normalized_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
            ok = rec.status == "ok" and bool(probe["check"](text))
            if text:
                excerpt = re.sub(r"\s+", " ", text)[:120]
            elif (rec.assistant_reasoning or "").strip():
                r_snip = re.sub(r"\s+", " ", rec.assistant_reasoning.strip())[:80]
                excerpt = f"[reasoning-only; finish={rec.finish_reason or 'unknown'}] {r_snip}"
            else:
                excerpt = ""
            results.append({
                "id": pid,
                "ok": ok,
                "status": rec.status,
                "hash": normalized_hash,
                "sha256": normalized_hash,
                "excerpt": excerpt,
                "ttft_ms": round(rec.ttft_ms, 2) if rec.ttft_ms is not None else None,
                "error": rec.error_message,
            })
    finally:
        if has_temp:
            client.temperature = orig_temp
        if has_seed:
            client.seed = orig_seed
    return results


def evaluate_canary_pair(
    pre: list[dict[str, Any]],
    post: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare pre-load and post-load canary probe results for corruption or drift."""
    pre_by_id = {str(p.get("id", f"probe-{i}")): p for i, p in enumerate(pre)}
    post_by_id = {str(p.get("id", f"probe-{i}")): p for i, p in enumerate(post)}

    ordered_ids: list[str] = []
    for p in pre:
        pid = str(p.get("id", ""))
        if pid and pid not in ordered_ids:
            ordered_ids.append(pid)
    for p in post:
        pid = str(p.get("id", ""))
        if pid and pid not in ordered_ids:
            ordered_ids.append(pid)
    if not ordered_ids:
        ordered_ids = [str(p["id"]) for p in CANARY_PROBES]

    probe_rows: list[dict[str, Any]] = []
    pre_passed = 0
    post_passed = 0
    hash_matches = 0

    for pid in ordered_ids:
        pr = pre_by_id.get(pid)
        po = post_by_id.get(pid)
        pre_ok = bool(pr and pr.get("ok"))
        post_ok = bool(po and po.get("ok"))
        pre_hash = str(pr.get("hash") or pr.get("sha256") or "") if pr else ""
        post_hash = str(po.get("hash") or po.get("sha256") or "") if po else ""
        h_match = bool(pr is not None and po is not None and pre_hash != "" and pre_hash == post_hash)
        if pre_ok:
            pre_passed += 1
        if post_ok:
            post_passed += 1
        if h_match:
            hash_matches += 1
        probe_rows.append({
            "id": pid,
            "pre_ok": pre_ok,
            "post_ok": post_ok,
            "pre_hash": pre_hash,
            "post_hash": post_hash,
            "pre_sha256": pre_hash,
            "post_sha256": post_hash,
            "hash_match": h_match,
            "drifted": not h_match,
            "pre_excerpt": str(pr.get("excerpt", "")) if pr else "",
            "post_excerpt": str(po.get("excerpt", "")) if po else "",
        })

    total_probes = len(ordered_ids)
    drift_count = total_probes - hash_matches
    passed = total_probes > 0 and pre_passed == total_probes and post_passed == total_probes

    return {
        "passed": passed,
        "total_probes": total_probes,
        "pre_passed": pre_passed,
        "post_passed": post_passed,
        "hash_matches": hash_matches,
        "drift_count": drift_count,
        "probes": probe_rows,
    }
