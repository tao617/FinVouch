"""Keep the usable JSON prefix of a length-limited final answer."""

import json
from functools import lru_cache

from .core.data import ReferenceTokens
from .protocol import LABELS, parse_object

FINAL_OUTPUT_PROTOCOL = "explicit_final_label_v2"


@lru_cache(maxsize=1)
def _reference_tokens():
    return ReferenceTokens()


def truncate_overrun(choice, maximum):
    """Prefer verified provider token bytes when the API sends them."""
    text = choice["message"]["content"]
    logprobs = choice.get("logprobs")
    entries = logprobs.get("content") if isinstance(logprobs, dict) else None
    if isinstance(entries, list):
        try:
            pieces = [bytes(item["bytes"]) if item["bytes"] is not None
                      else item["token"].encode("utf-8") for item in entries]
            if b"".join(pieces) == text.encode("utf-8"):
                return b"".join(pieces[:maximum]).decode("utf-8", errors="ignore"), "provider_token_bytes"
        except (KeyError, TypeError, ValueError, AttributeError):
            pass

    tokenizer = _reference_tokens().tokenizer
    offsets = tokenizer.encode(text, add_special_tokens=False).offsets
    if len(offsets) <= maximum:
        return text, "reference_tokenizer"
    end = offsets[maximum][0]
    prefix = text[:end]
    # A tokenizer can split a Unicode character or tokenize an ending differently.
    while len(tokenizer.encode(prefix, add_special_tokens=False).ids) > maximum:
        end -= 1
        prefix = text[:end]
    return prefix, "reference_tokenizer"


def close_json_prefix(text, *, partial_field=None):
    """Keep complete JSON fields, including inside the named submission envelope."""
    text = text.strip()
    first, _, remainder = text.partition("\n")
    if first.strip().lower() in ("```", "```json"):
        text = remainder.lstrip()
    if not text.startswith("{"):
        return text

    decoder = json.JSONDecoder()
    seen = set()
    end, tail = 1, text[1:].lstrip()
    while tail and not tail.startswith("}"):
        try:
            key, key_end = decoder.raw_decode(tail)
        except ValueError:
            break
        value = tail[key_end:].lstrip()
        if not isinstance(key, str) or not value.startswith(":"):
            break
        if key in seen:
            return text
        seen.add(key)
        value = value[1:].lstrip()
        try:
            parsed_value, value_end = decoder.raw_decode(value)
        except ValueError:
            if key == partial_field and value.startswith("{"):
                nested = close_json_prefix(value)
                if nested != value:
                    return text[:len(text) - len(value)] + nested + "}"
            break
        tail = value[value_end:].lstrip()
        if tail and tail[0] not in ",}":
            break
        if not tail and type(parsed_value) in (int, float):
            break  # A cut-off number can still parse as a shorter number.
        end = len(text) - len(value) + value_end
        if not tail.startswith(","):
            break
        tail = tail[1:].lstrip()
    return text[:end] + "}"


def is_final_label(label):
    return isinstance(label, str) and label in LABELS


def final_content(choice, maximum, *, exceeded=False, envelope=None):
    """Apply the same output boundary to either submission shape."""
    finish = choice.get("finish_reason")
    text = choice["message"]["content"]
    if not isinstance(text, str):
        raise ValueError("missing_final_content")
    truncated = finish in ("stop", "length") and (finish == "length" or exceeded)
    boundary = None
    if truncated:
        if exceeded:
            text, boundary = truncate_overrun(choice, maximum)
        else:
            boundary = "provider_length_stop"
    try:
        parsed = parse_object(text)
        json_complete = True
    except (ValueError, TypeError, RecursionError):
        json_complete = False
        parsed = {}
        if truncated:
            text = close_json_prefix(text, partial_field=envelope)
            try:
                parsed = parse_object(text)
            except (ValueError, TypeError, RecursionError):
                pass
    answer = parsed.get(envelope, {}) if envelope else parsed
    if not isinstance(answer, dict):
        answer = {}
    explanation = answer.get("explanation" if envelope else "reason")
    return text, {"finish_reason": finish, "truncated": truncated, "boundary": boundary,
                  "json_complete": json_complete,
                  "label_valid": finish in ("stop", "length") and is_final_label(answer.get("label")),
                  "explanation_complete": isinstance(explanation, str) and bool(explanation.strip())}
