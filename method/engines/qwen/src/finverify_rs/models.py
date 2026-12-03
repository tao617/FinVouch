"""Provider-specific non-thinking requests with shared experiment budgets."""
from dataclasses import dataclass
import json

from .billing import classify_billing_error

QWEN_MODELS = ("Qwen/Qwen3-8B", "Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-27B")
SUPPORTED_MODELS = ("deepseek-flash", "deepseek-v4.1-flash", *QWEN_MODELS)


MODEL_PROVIDERS = ("alibaba", "siliconflow", "local", "deepseek")
THINKING_PAYLOADS = {
    "default": {},
    "enable_thinking": {"enable_thinking": False},
    "deepseek": {"thinking": {"type": "disabled"}},
    "vllm": {"chat_template_kwargs": {"enable_thinking": False}},
    "zero_budget": {"thinking_budget": 0},
}
DEFAULT_ANALYSIS_ESTIMATE = 2048


def _boolean(config, name, default):
    value = config.get(name)
    if value is None:
        return default
    if value not in ("true", "false"):
        raise ValueError("configuration mismatch: " + name)
    return value == "true"


def _positive_integer(config, name):
    value = config.get(name)
    if value is None:
        return None
    try:
        number = int(value)
    except (ValueError, TypeError):
        raise ValueError("configuration mismatch: " + name) from None
    if not isinstance(value, str) or str(number) != value or number <= 0:
        raise ValueError("configuration mismatch: " + name)
    return number


@dataclass(frozen=True)
class ModelOptions:
    provider: str | None
    thinking: str
    json_mode: bool | None
    stream: bool
    stream_usage: bool
    output_cap_scope: str
    analysis_max_tokens: int | None
    analysis_estimated_tokens: int
    rpm: int | None
    tpm: int | None

    def rate_limit(self):
        from .rate_limit import RateLimit
        return RateLimit(rpm=self.rpm, tpm=self.tpm)


def model_options(config):
    model = config.get("MODEL_NAME")
    provider = config.get("MODEL_PROVIDER")
    if not isinstance(model, str) or not model or any(ch.isspace() for ch in model):
        raise ValueError("configuration mismatch: MODEL_NAME")
    if provider is None:
        if model not in SUPPORTED_MODELS:
            raise ValueError("configuration mismatch: MODEL_NAME (set MODEL_PROVIDER)")
        default_thinking = "enable_thinking" if model in QWEN_MODELS else "deepseek"
    elif provider not in MODEL_PROVIDERS:
        raise ValueError("configuration mismatch: MODEL_PROVIDER")
    else:
        default_thinking = "default"
    thinking = config.get("MODEL_THINKING", default_thinking)
    if thinking not in THINKING_PAYLOADS:
        raise ValueError("configuration mismatch: MODEL_THINKING")
    stream = _boolean(config, "MODEL_STREAM", False)
    stream_usage = _boolean(config, "MODEL_STREAM_USAGE", stream and provider != "siliconflow")
    if stream_usage and not stream:
        raise ValueError("MODEL_STREAM_USAGE requires MODEL_STREAM")
    default_scope = "visible" if provider in ("alibaba", "siliconflow") else "total"
    scope = config.get("MODEL_OUTPUT_CAP_SCOPE", default_scope)
    if scope not in ("visible", "total"):
        raise ValueError("configuration mismatch: MODEL_OUTPUT_CAP_SCOPE")
    cap = _positive_integer(config, "MODEL_ANALYSIS_MAX_TOKENS")
    estimate = _positive_integer(config, "MODEL_ANALYSIS_ESTIMATED_TOKENS")
    if cap is not None and estimate is not None and estimate < cap:
        raise ValueError("MODEL_ANALYSIS_ESTIMATED_TOKENS must cover MODEL_ANALYSIS_MAX_TOKENS")
    return ModelOptions(provider, thinking, _boolean(config, "MODEL_JSON_MODE", None),
                        stream, stream_usage, scope, cap, estimate or cap or DEFAULT_ANALYSIS_ESTIMATE,
                        _positive_integer(config, "MODEL_RPM"), _positive_integer(config, "MODEL_TPM"))


def classify_capacity_error(status, body_text):
    """Classify a provider's known rejection without guessing model capacity."""
    if status not in (400, 413, 422):
        return None
    try:
        body = json.loads(body_text)
    except (ValueError, TypeError):
        body = {}
    error = body.get("error", body) if isinstance(body, dict) else {}
    if not isinstance(error, dict):
        error = {"message": str(error)}
    text = str(body_text).lower()
    markers = ("context_length_exceeded", "maximum context length", "context length exceed",
               "context window", "prompt is too long", "input is too long", "input length exceed",
               "input token limit", "too many input tokens", "max input tokens", "max_input_tokens")
    if status != 413 and not any(marker in text for marker in markers):
        return None
    return {"http_status": status, "provider_error_code": error.get("code", error.get("type")),
            "provider_message": str(error.get("message", body_text))[:1500],
            "capacity_source": "api_error_response", "automatically_retried": False}


def global_endpoint_error(config, status, body_text):
    if classify_billing_error(status, body_text) is not None:
        return True
    if classify_capacity_error(status, body_text) is not None:
        return False  # Request-specific size rejection does not disable the API.
    model = config.get("MODEL_NAME")
    glm_air = config.get("MODEL_PROVIDER") == "siliconflow" and model == "zai-org/GLM-4.5-Air"
    # SiliconFlow can reject a single prompt while accepting the same
    # generation options for the other tasks.
    if status == 400 and (model in QWEN_MODELS or glm_air):
        try:
            body = json.loads(body_text)
        except (TypeError, ValueError):
            body = None
        if (isinstance(body, dict) and str(body.get("code")) == "20015"
                and (glm_air or body.get("message") == "JSON decode error")):
            return False
    return status in (400, 401, 403, 404)


def chat_payload(config, messages, max_tokens, *, json_mode=True):
    options = model_options(config)
    payload = {"model": config["MODEL_NAME"], "messages": messages, "temperature": 0,
               "top_p": 1, "stream": options.stream, **THINKING_PAYLOADS[options.thinking]}
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if options.stream_usage:
        payload["stream_options"] = {"include_usage": True}
    use_json_mode = json_mode if options.json_mode is None else options.json_mode
    if use_json_mode:
        payload["response_format"] = {"type": "json_object"}
    return payload
