"""Decode buffered Chat Completions while preserving the HTTP response for audit."""
import json


def _events(text):
    data = []
    for line in text.splitlines():
        if not line:
            if data:
                yield "\n".join(data)
                data = []
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
    if data:
        yield "\n".join(data)


def decode_chat_response(response, *, stream):
    if not stream or "text/event-stream" not in response.headers.get("content-type", "").lower():
        return response.json()
    body = {}
    text, reasoning, token_entries, token_ids = [], [], [], []
    finish = None
    for event in _events(response.content.decode("utf-8-sig")):
        if event == "[DONE]":
            break
        chunk = json.loads(event)
        if not isinstance(chunk, dict) or "error" in chunk or not isinstance(chunk.get("choices"), list):
            raise ValueError("invalid_chat_stream_chunk")
        if "id" in chunk and "id" not in body:
            body["id"] = chunk["id"]
        if isinstance(chunk.get("usage"), dict):
            body["usage"] = chunk["usage"]
        choices = chunk["choices"]
        if not choices:
            continue
        if len(choices) != 1 or not isinstance(choices[0], dict) or choices[0].get("index", 0) != 0:
            raise ValueError("invalid_chat_stream_choice")
        choice = choices[0]
        delta = choice.get("delta") or {}
        if not isinstance(delta, dict):
            raise ValueError("invalid_chat_stream_delta")
        content = delta.get("content")
        if content is not None:
            if not isinstance(content, str) or (finish is not None and content):
                raise ValueError("invalid_chat_stream_content")
            text.append(content)
        thought = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(thought, str):
            reasoning.append(thought)
        logprobs = choice.get("logprobs")
        if isinstance(logprobs, dict) and isinstance(logprobs.get("content"), list):
            token_entries.extend(logprobs["content"])
        ids = choice.get("token_ids")
        if isinstance(ids, list):
            token_ids.extend(ids)
        if choice.get("finish_reason") is not None:
            if finish is not None:
                raise ValueError("duplicate_chat_stream_finish")
            finish = choice["finish_reason"]
    if not isinstance(finish, str):
        raise ValueError("incomplete_chat_stream")
    message = {"content": "".join(text)}
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    body["choices"] = [{"finish_reason": finish, "message": message}]
    if token_entries:
        body["choices"][0]["logprobs"] = {"content": token_entries}
    if token_ids:
        body["choices"][0]["token_ids"] = token_ids
    return body


def output_usage(body, cap_scope):
    """Return measured completion usage and the portion bounded by max_tokens."""
    usage = body.get("usage") if isinstance(body, dict) else None
    completion = usage.get("completion_tokens") if isinstance(usage, dict) else None
    if type(completion) is not int or completion < 0:
        return None, None
    if cap_scope == "total":
        return completion, completion
    details = usage.get("completion_tokens_details")
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    if type(reasoning) is int and 0 <= reasoning <= completion:
        return completion, completion - reasoning
    choices = body.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return completion, None
    message = choices[0].get("message")
    if not isinstance(message, dict) or message.get("reasoning_content") or message.get("reasoning"):
        return completion, None
    return completion, completion
