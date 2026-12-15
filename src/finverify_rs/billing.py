"""Conservative billing-error classification; never queries account balances."""
from __future__ import annotations

import json
import re


BILLING_STOP_REASON = "billing_exhausted"
BILLING_NOTICE_ZH = (
    "服务返回余额不足、欠费或需要支付，已停止发送新请求；在途请求继续收尾。"
    "请检查服务商计费或充值后再继续。"
)
_EXPLICIT_BILLING = re.compile(
    r"\binsufficient[\s_-]*(?:balance|credits?)\b"
    r"|\b(?:balance|credits?)[\s_-]+(?:is[\s_-]+)?insufficient\b"
    r"|\bnot[\s_-]+enough[\s_-]+(?:balance|credits?)\b"
    r"|余额不足|餘額不足|欠费|欠費",
    re.IGNORECASE,
)


def _error_fields(body_text):
    """Return only provider error fields, avoiding generated answer text."""
    try:
        body = json.loads(body_text)
    except (TypeError, ValueError):
        return [body_text] if isinstance(body_text, str) else [], None
    if not isinstance(body, dict):
        return [], None
    error = body.get("error")
    fields = [body.get(key) for key in ("message", "msg", "detail", "error_description", "code")]
    code = body.get("code")
    if isinstance(error, dict):
        fields.extend(error.get(key) for key in ("message", "msg", "detail", "code", "type"))
        code = error.get("code", code)
    elif isinstance(error, str):
        fields.append(error)
    if type(code) is not int and not (isinstance(code, str) and len(code) <= 128):
        code = None
    return [value for value in fields if isinstance(value, str)], code


def classify_billing_error(http_status, body_text=None):
    """Identify HTTP402 or explicit payment-balance errors, never generic quota.

    Error text is not returned. The transport must apply its normal redaction
    to provider codes before persisting them. Successful responses are excluded:
    financial report answers can legitimately contain these phrases.
    """
    if type(http_status) is not int or http_status < 400:
        return None
    fields, code = _error_fields(body_text)
    if http_status != 402 and not any(_EXPLICIT_BILLING.search(value) for value in fields):
        return None
    return {"reason": BILLING_STOP_REASON, "http_status": http_status,
            "provider_error_code": code,
            "classification": "payment_required" if http_status == 402 else "explicit_insufficient_balance"}


def billing_status_report():
    """Offline preflight status; no keys, provider requests or balance promises."""
    return {"balance_status": "unknown", "balance": None, "currency": None,
            "live_balance_checked": False, "sufficient_balance_confirmed": False,
            "failure_detection_supported": True,
            "stop_reason": BILLING_STOP_REASON,
            "message_zh": "未查询服务商实时余额，无法确认余额足够；遇到明确欠费错误会停止新请求并记录提醒。"}
