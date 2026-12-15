"""Bound final replies before extracting usable JSON fields."""

import json
from functools import lru_cache
from urllib.parse import urlsplit

import httpx

from .chat_response import output_usage
from .core.data import ReferenceTokens
from .protocol import LABELS, parse_object

FINAL_OUTPUT_PROTOCOL = "explicit_final_label_v2"
FINAL_REPLY_PHASES = frozenset(("submit", "plain_review"))


@lru_cache(maxsize=1)
def _reference_tokens():
    return ReferenceTokens()


def _provider_token_pieces(choice):
    text = choice["message"]["content"]
    logprobs = choice.get("logprobs")
    entries = logprobs.get("content") if isinstance(logprobs, dict) else None
    if isinstance(entries, list):
        try:
            pieces = [bytes(item["bytes"]) if item.get("bytes") is not None
                      else item["token"].encode("utf-8") for item in entries]
            if b"".join(pieces) == text.encode("utf-8"):
                return pieces
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
            pass
    return None


def request_final_reply_tokens(payload, config):
    provider = config.get("MODEL_PROVIDER")
    if provider == "local":
        payload["return_token_ids"] = True
    elif provider in ("alibaba", "deepseek") or urlsplit(config["MODEL_BASE_URL"]).hostname == "api.deepseek.com":
        payload["logprobs"] = True


def _decode_model_tokens(config, token_ids):
    endpoint = config["MODEL_BASE_URL"].rstrip("/").removesuffix("/v1") + "/detokenize"
    with httpx.Client(timeout=5, trust_env=False) as client:
        result = client.post(endpoint, json={"model": config["MODEL_NAME"], "tokens": token_ids},
                             headers={"Authorization": " ".join(("Bearer", config["MODEL_API_KEY"]))})
        result.raise_for_status()
        return result.json()["prompt"]


def final_reply_prefix(body, maximum, config):
    """Keep a short reply or cut a long one using the provider's token boundaries."""
    choice = body["choices"][0]
    text = choice["message"]["content"]
    completion, visible = output_usage(body, "visible")
    pieces = _provider_token_pieces(choice)
    if pieces is not None:
        if len(pieces) <= maximum:
            return text, None
        return b"".join(pieces[:maximum]).decode("utf-8", errors="ignore"), "provider_token_bytes"
    if not text or (visible is not None and 0 < visible <= maximum):
        return text, None
    if completion is not None and 0 < completion <= maximum:
        return text, None
    ids = choice.get("token_ids")
    if (config.get("MODEL_PROVIDER") == "local" and isinstance(ids, list) and ids
            and all(type(token) is int and token >= 0 for token in ids)
            and (completion is None or completion == len(ids))):
        if len(ids) <= maximum:
            return text, None
        try:
            prefix = _decode_model_tokens(config, ids[:maximum])
            if isinstance(prefix, str):
                if not text.startswith(prefix):
                    # A token boundary can split a UTF-8 character.
                    prefix = prefix.rstrip("\ufffd")
                if text.startswith(prefix):
                    return prefix, "provider_token_ids"
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            pass
    return "", "missing_exact_provider_token_boundaries"


def truncate_overrun(choice, maximum):
    """Prefer verified provider token bytes when the API sends them."""
    pieces = _provider_token_pieces(choice)
    if pieces is not None:
        return b"".join(pieces[:maximum]).decode("utf-8", errors="ignore"), "provider_token_bytes"

    text = choice["message"]["content"]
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


def final_content(choice, maximum, *, exceeded=False, envelope=None, reply_prefix=None):
    """Apply the same output boundary to either submission shape."""
    finish = choice.get("finish_reason")
    text = choice["message"]["content"]
    if not isinstance(text, str):
        raise ValueError("missing_final_content")
    truncated = finish in ("stop", "length") and (finish == "length" or exceeded)
    boundary = None
    if reply_prefix is not None:
        text, boundary = reply_prefix
        truncated = truncated or boundary is not None
    if truncated and boundary is None:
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
