"""Wrapper-local idle connection lifetime; v14 analysis caps with frozen request/response accounting.

The previous explicit HTTPTransport used its effective defaults (100 total,
20 idle, 5 seconds), independently of the Client's 2/4/8 limits. Keep both
existing pool sizes and all original service/global semaphores unchanged.
"""
import httpx
from httpx._utils import get_environment_proxies
import finverify_rs._engine.transport as frozen
from finverify_rs._engine.transport import *
from finverify_rs.models import chat_payload

KEEPALIVE_EXPIRY_SECONDS = 30.0
EFFECTIVE_MAX_CONNECTIONS = 100
EFFECTIVE_MAX_KEEPALIVE_CONNECTIONS = 20


def _service_client(kind, limit, max_in_flight):
    """Keep explicit pool settings while restoring HTTPX's environment routing.

    HTTPX 0.28 disables automatic environment proxy mounts when ``transport``
    is supplied. Use its own environment parser, including NO_PROXY rules, to
    mount equivalent transports explicitly. Direct and proxy pools retain the
    historical effective sizes; service/global semaphores remain unchanged.
    """
    limits = httpx.Limits(max_connections=EFFECTIVE_MAX_CONNECTIONS,
                         max_keepalive_connections=EFFECTIVE_MAX_KEEPALIVE_CONNECTIONS,
                         keepalive_expiry=KEEPALIVE_EXPIRY_SECONDS)
    created = []
    try:
        direct = httpx.HTTPTransport(retries=0, limits=limits)
        created.append(direct)
        mounts = {}
        for pattern, proxy in get_environment_proxies().items():
            mounted = None if proxy is None else httpx.HTTPTransport(proxy=proxy, retries=0, limits=limits)
            if mounted is not None:
                created.append(mounted)
            mounts[pattern] = mounted
        return httpx.Client(transport=direct, mounts=mounts,
            timeout=httpx.Timeout(**TIMEOUTS[kind]), follow_redirects=False,
            limits=httpx.Limits(max_connections=min(limit, max_in_flight),
                               max_keepalive_connections=min(limit, max_in_flight)))
    except BaseException:
        for transport in created:
            transport.close()
        raise


class ConcurrentServices(frozen.ConcurrentServices):
    def __init__(self, config, ledger, tokens, directory, *,
                 input_reference_limit=None, max_in_flight=8,
                 dispatch_check=None, client=None):
        # The original constructor validates and initializes all state. A local
        # placeholder suppresses its default Client creation without opening or
        # closing transient pools. Injected clients retain original semantics.
        injected = client if client is not None else object()
        super().__init__(config, ledger, tokens, directory,
                         input_reference_limit=input_reference_limit,
                         max_in_flight=max_in_flight,
                         dispatch_check=dispatch_check, client=injected)
        if client is None:
            clients = {}
            try:
                for kind, limit in SERVICE_LIMITS.items():
                    clients[kind] = _service_client(kind, limit, max_in_flight)
            except BaseException:
                for created in clients.values():
                    created.close()
                raise
            self._clients = clients
            self.client = clients["llm"]

    def llm(self, phase, messages, max_tokens, context, deadline=None):
        context = {**context, "phase": phase}
        expected = self.MAX_TOKENS.get(phase)
        if phase == "analysis":
            step = context.get("step")
            if type(step) is not int or step not in (0,1,2):
                raise StageStopped("unallocated_analysis_step")
            expected = (4096,2048,2048)[step]
        if expected is None or max_tokens != expected:
            raise StageStopped("llm_output_max_tokens_changed")
        payload = chat_payload(self.config, messages, max_tokens)
        # All actual serialized request fields, including every complete user
        # message, evidence, prompts, analysis and calculator result, are counted.
        ref = self.count(canonical(payload))
        def validate(body):
            if len(body["choices"]) != 1 or not isinstance(body["choices"][0]["message"].get("content"), str):
                raise ServiceError("llm_response_envelope_malformed")
            return body
        def check_generation(body, common):
            usage = body.get("usage") if isinstance(body, dict) else None
            completion = usage.get("completion_tokens") if isinstance(usage, dict) else None
            known = type(completion) is int and completion >= 0
            exceeded = known and completion > max_tokens
            self.ledger.emit({"event": "generation_usage", **common,
                "completion_tokens": completion if known else None,
                "usage_status": "known" if known else "unknown",
                "unknown_reason": None if known else "completion_tokens_missing_or_invalid",
                "requested_max_tokens": max_tokens,
                "cap_check": "violation" if exceeded else ("within_limit" if known else "unknown")})
            if exceeded:
                raise StageStopped("provider_generation_cap_violation")
        body = self.request("llm:" + phase, self.config["MODEL_BASE_URL"], "/chat/completions",
            self.config["MODEL_API_KEY"], payload,
            {"llm_calls": 1, "llm_generation_reserved": max_tokens, "llm_ref": ref}, validate,
            context=context, response_check=check_generation, deadline=deadline)
        if body["choices"][0].get("finish_reason") != "stop":
            raise ServiceError("llm_finish:" + str(body["choices"][0].get("finish_reason")))
        return body["choices"][0]["message"]["content"]

