"""Shared service admission; this module never dispatches or retries HTTP.

Admission belongs before the paid ledger's debit/dispatch transaction. Response
observations belong after its raw response has been saved. A physical retry
therefore uses the same queue and cooldown as every other request and group.
Reference-token estimates are only admission estimates, never billing records.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from email.utils import parsedate_to_datetime
import math
import threading
import time


class RateLimitDeadlineError(ValueError):
    """No HTTP was started; the original request deadline cannot be met."""


class RateLimitCapacityError(ValueError):
    """A single request cannot fit the configured admission window."""


@dataclass(frozen=True)
class RateLimit:
    rpm: int | None = None
    tpm: int | None = None
    token_multiplier: float = 1.20
    window_seconds: float = 60.0
    cooldown_seconds: float = 60.0

    def __post_init__(self):
        for value in (self.rpm, self.tpm):
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError("positive_integer_rate_limit_required")
        for value in (self.token_multiplier, self.window_seconds, self.cooldown_seconds):
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or value <= 0):
                raise ValueError("positive_finite_rate_limit_setting_required")
        if self.token_multiplier < 1:
            raise ValueError("admission_multiplier_must_be_at_least_one")


@dataclass
class Reservation:
    admitted_at: float
    estimated_tokens: int
    accounted_tokens: int
    waited_seconds: float
    provider_tokens: int | None = None
    provider_token_basis: str | None = None
    observed: bool = False


def retry_after_seconds(headers, *, wall_time=None):
    """Support both Retry-After seconds and HTTP dates, without guessing units."""
    raw = next((v for k, v in headers.items() if k.lower() == "retry-after"), None)
    if raw is None:
        return None
    try:
        result = float(raw)
        return max(0.0, result) if math.isfinite(result) else None
    except (ValueError, TypeError):
        try:
            target = parsedate_to_datetime(raw)
            if target.tzinfo is None:
                return None
            return max(0.0, target.timestamp() - (time.time() if wall_time is None else wall_time))
        except (ValueError, TypeError, OverflowError):
            return None


def provider_token_usage(service, body):
    """Return observed provider tokens plus their basis, or an explicit unknown.

    SiliconFlow rerank returns meta.billed_units.input_tokens. Prefer this to
    meta.tokens.input_tokens; neither is replaced with local reference budgets.
    """
    if not isinstance(body, dict):
        return None, None
    usage = body.get("usage") or body.get("meta")
    if not isinstance(usage, dict):
        return None, None

    def valid(value):
        return type(value) is int and value >= 0

    if service == "llm":
        total = usage.get("total_tokens")
        if valid(total):
            return total, "usage.total_tokens"
        prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if valid(prompt) and valid(completion):
            return prompt + completion, "usage.prompt_tokens+completion_tokens"
    for field in ("billed_units", "tokens"):
        nested = usage.get(field)
        if isinstance(nested, dict) and valid(nested.get("input_tokens")):
            return nested["input_tokens"], field + ".input_tokens"
    for field in ("input_tokens", "prompt_tokens"):
        if valid(usage.get(field)):
            return usage[field], "usage." + field
    return None, None


class SharedRateLimiter:
    """FIFO sliding windows shared by all workers, with service-wide cooldown.

    Settings apply to a service, never to R/S groups or answers. Concurrency,
    original deadlines, paid budgets, and retry decisions remain caller-owned.
    """

    def __init__(self, limits, *, emit=None, clock=time.monotonic,
                 wall_clock=time.time, timed_wait=None):
        self.limits = dict(limits)
        if any(not isinstance(value, RateLimit) for value in self.limits.values()):
            raise ValueError("RateLimit_configuration_required")
        self._condition = threading.Condition()
        self._clock, self._wall_clock, self._emit = clock, wall_clock, emit
        self._wait = timed_wait or (lambda condition, seconds: condition.wait(seconds))
        self._states = {service: {"entries": deque(), "queue": deque(), "cooldown_until": 0.0,
            "multiplier": limit.token_multiplier, "admissions": 0, "waited_seconds": 0.0,
            "responses_429": 0, "provider_tokens": 0, "provider_usage_unknown": 0}
            for service, limit in self.limits.items()}

    def acquire(self, service, estimated_tokens, *, deadline=None,
                reserve_seconds=0.0, check=None):
        if type(estimated_tokens) is not int or estimated_tokens < 0:
            raise ValueError("nonnegative_integer_token_estimate_required")
        if service not in self.limits:
            raise ValueError("unconfigured_rate_limit_service")
        limit, state = self.limits[service], self._states[service]
        started, ticket = self._clock(), object()
        with self._condition:
            state["queue"].append(ticket)
            try:
                while True:
                    if check is not None:
                        check()
                    now = self._clock()
                    if deadline is not None and now + reserve_seconds > deadline:
                        raise RateLimitDeadlineError("rate_limit_wait_exceeds_request_deadline")
                    entries = state["entries"]
                    while entries and now - entries[0].admitted_at >= limit.window_seconds:
                        entries.popleft()
                    estimate = math.ceil(estimated_tokens * state["multiplier"])
                    if limit.tpm is not None and estimate > limit.tpm:
                        raise RateLimitCapacityError("request_exceeds_service_token_window")
                    delay = max(0.0, state["cooldown_until"] - now)
                    if limit.rpm is not None and len(entries) >= limit.rpm:
                        delay = max(delay, entries[0].admitted_at + limit.window_seconds - now)
                    if limit.tpm is not None:
                        total = sum(row.accounted_tokens for row in entries)
                        for row in entries:
                            if total + estimate <= limit.tpm:
                                break
                            delay = max(delay, row.admitted_at + limit.window_seconds - now)
                            total -= row.accounted_tokens
                    if state["queue"][0] is ticket and delay <= 0:
                        reservation = Reservation(now, estimated_tokens, estimate, now - started)
                        entries.append(reservation)
                        state["queue"].popleft()
                        state["admissions"] += 1
                        state["waited_seconds"] += reservation.waited_seconds
                        self._condition.notify_all()
                        break
                    wait = min(0.25, delay) if delay > 0 else 0.25
                    if deadline is not None:
                        wait = min(wait, max(0.001, deadline - reserve_seconds - now))
                    self._wait(self._condition, max(0.001, wait))
            except BaseException:
                state["queue"].remove(ticket)
                self._condition.notify_all()
                raise
        self._event({"event": "rate_limit_admitted", "service": service,
            "estimated_reference_tokens": estimated_tokens, "admission_tokens": estimate,
            "waited_seconds": reservation.waited_seconds})
        return reservation

    def observe(self, service, reservation, status_code, headers, body):
        """Call only after durable raw capture; this does not trigger a retry."""
        tokens, basis = provider_token_usage(service, body)
        with self._condition:
            state, limit = self._states[service], self.limits[service]
            if reservation.observed:
                return
            reservation.observed = True
            reservation.provider_tokens, reservation.provider_token_basis = tokens, basis
            if tokens is None:
                state["provider_usage_unknown"] += 1
            else:
                state["provider_tokens"] += tokens
                # Keep the larger estimate until expiry: a smaller observed
                # usage never creates a burst by refunding in-flight headroom.
                reservation.accounted_tokens = max(reservation.accounted_tokens, tokens)
                if reservation.estimated_tokens:
                    observed_ratio = tokens / reservation.estimated_tokens
                    if observed_ratio > state["multiplier"]:
                        state["multiplier"] = observed_ratio * 1.05
            cooldown = None
            if status_code == 429:
                state["responses_429"] += 1
                retry_after = retry_after_seconds(headers, wall_time=self._wall_clock())
                cooldown = limit.cooldown_seconds if retry_after is None else max(1.0, retry_after)
                state["cooldown_until"] = max(state["cooldown_until"], self._clock() + cooldown)
            self._condition.notify_all()
        self._event({"event": "rate_limit_response", "service": service,
            "http_status": status_code, "provider_tokens": tokens, "provider_token_basis": basis,
            "admission_tokens": reservation.accounted_tokens, "cooldown_seconds": cooldown})

    def _event(self, event):
        if self._emit is not None:
            self._emit(event)

    def snapshot(self):
        with self._condition:
            return {service: {"limits": asdict(self.limits[service]),
                "effective_token_multiplier": state["multiplier"],
                "admissions": state["admissions"], "waited_seconds": state["waited_seconds"],
                "responses_429": state["responses_429"], "provider_tokens": state["provider_tokens"],
                "provider_usage_unknown": state["provider_usage_unknown"],
                "waiting": len(state["queue"]),
                "cooldown_remaining_seconds": max(0.0, state["cooldown_until"] - self._clock())}
                for service, state in self._states.items()}


class ResponseHeadersClient:
    """Capture response headers per worker, leaving HTTP and raw capture intact."""

    def __init__(self, client):
        self._client, self._local = client, threading.local()

    @property
    def last_response(self):
        return getattr(self._local, "response", None)

    def post(self, *args, **kwargs):
        self._local.response = None
        response = self._client.post(*args, **kwargs)
        self._local.response = {"status_code": response.status_code,
            "headers": {key: value for key, value in response.headers.items()
                        if key.lower() == "retry-after" or key.lower().startswith("x-ratelimit")}}
        return response

    def close(self):
        return self._client.close()

    def __getattr__(self, name):
        return getattr(self._client, name)
