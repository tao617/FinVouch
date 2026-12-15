"""One shared HTTP pool and atomic paid ledger, with independent task facades.

This module never reads configuration or starts requests at import time.  Its
caller must supply the newly released exact configuration and total budget.
"""
from __future__ import annotations

import base64
from concurrent.futures import Future
import json
import math
import os
from pathlib import Path
import threading
import time

import httpx
import numpy as np

from finverify_rs.core.data import canonical, digest, write_json
from finverify_rs.core.services import BudgetError, ServiceError, StageStopped, ApiCapacityError, QUERY_PREFIX, RERANK_INSTRUCTION
from finverify_rs.models import model_options, chat_payload, global_endpoint_error, classify_capacity_error
from finverify_rs.chat_response import decode_chat_response
from finverify_rs.billing import BILLING_STOP_REASON, BILLING_NOTICE_ZH, classify_billing_error


TIMEOUTS = {
    "embedding": {"connect":10,"read":180,"write":30,"pool":5},
    "rerank": {"connect":10,"read":60,"write":30,"pool":5},
    "llm": {"connect":10,"read":60,"write":30,"pool":5},
}
SERVICE_LIMITS = {"embedding":2,"rerank":4,"llm":8}

def service_kind(kind): return "llm" if kind.startswith("llm:") else kind

def reserve_seconds(kind): return sum(TIMEOUTS[service_kind(kind)].values())

class AtomicLedger:
    """A fresh ledger; all check/reserve/id/event mutations share one RLock."""

    def __init__(self, path, caps):
        self.path = Path(path)
        if self.path.exists():
            raise ServiceError("existing_ledger_no_automatic_redispatch")
        if not isinstance(caps, dict) or any(v is not None and (type(v) is not int or v < 0) for v in caps.values()):
            raise ValueError("nonnegative_integer_caps_required")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.caps = dict(caps)
        self.used = {key: 0 for key in caps}
        self.next_call = 0
        self.deadline = None
        self.stopped = None
        self.lock = threading.RLock()

    def emit(self, event):
        with self.lock:
            try:
                with self.path.open("a", encoding="utf-8") as out:
                    out.write(canonical({"time": time.time(), **event}) + "\n")
                    out.flush()
                    os.fsync(out.fileno())
            except Exception:
                # Even if logging itself is broken, the in-memory gate stops
                # every queued worker before another physical dispatch.
                self.stopped = self.stopped or "ledger_write_failure"
                raise StageStopped("ledger_write_failure") from None

    def check(self, charges):
        with self.lock:
            if self.stopped:
                raise StageStopped(self.stopped)
            if self.deadline and time.monotonic() + 225 > self.deadline:
                raise StageStopped("request_time_budget")
            for key, value in charges.items():
                if key not in self.caps or type(value) is not int or value < 0:
                    raise StageStopped("invalid_charge:" + key)
                if self.caps[key] is not None and self.used[key] + value > self.caps[key]:
                    raise StageStopped("stage_budget:" + key)

    def commit(self, charges):
        # Public for core compatibility; callers requiring a reservation must
        # hold lock across check + commit (request below does so).
        with self.lock:
            self.check(charges)
            for key, value in charges.items():
                self.used[key] += value

    def pause(self, reason, context):
        with self.lock:
            if self.stopped is None:
                self.stopped = str(reason)
                self.emit({"event": "stage_stopped", "reason": self.stopped,
                           "context": dict(context), "dispatched": self.used.copy()})


class ConcurrentServices:
    mode = "live"
    rerank_instruction = RERANK_INSTRUCTION
    MAX_TOKENS = {"reader": 1024, "analysis": 4096, "submit": 2048}

    def __init__(self, config, ledger, tokens, directory, *,
                 input_reference_limit=None, max_in_flight=8,
                 dispatch_check=None, client=None):
        if type(max_in_flight) is not int or not 1 <= max_in_flight <= 8:
            raise ValueError("global_in_flight_must_be_1_through_8")
        if input_reference_limit is not None:
            raise ValueError("local_input_limit_removed")
        model_options(config)
        self.config, self.ledger, self.tokens = dict(config), ledger, tokens
        self.directory = Path(directory)
        self.input_reference_limit = input_reference_limit
        self.max_in_flight = max_in_flight
        self.dispatch_check = dispatch_check
        self._clients = {kind: (client or httpx.Client(
            transport=httpx.HTTPTransport(retries=0), timeout=httpx.Timeout(**TIMEOUTS[kind]),
            follow_redirects=False, limits=httpx.Limits(max_connections=min(limit,max_in_flight),
                max_keepalive_connections=min(limit,max_in_flight)))) for kind,limit in SERVICE_LIMITS.items()}
        self.client = self._clients["llm"]
        self._service_semaphores = {kind:threading.BoundedSemaphore(min(limit,max_in_flight)) for kind,limit in SERVICE_LIMITS.items()}
        self._semaphore = threading.BoundedSemaphore(max_in_flight)
        self._active = {}
        self._unknown = {}
        self._unavailable = {}
        self._embedding_futures = {}
        self._token_lock = threading.Lock()
        self._closed = False
        self._peak = 0

    @property
    def calls(self):
        with self.ledger.lock:
            return self.ledger.used.get("total_calls", 0)

    def facade(self, **context):
        return ServiceFacade(self, context)

    def safe(self, value):
        result = str(value)
        for name, secret in self.config.items():
            if "KEY" in name and secret:
                result = result.replace(secret, "[redacted]")
        return result

    def count(self, text):
        # Reference tokenizer is shared only behind this lock; retrieval uses
        # each worker's own ReferenceTokens instance.
        with self._token_lock:
            return self.tokens.count(text)

    def snapshot(self):
        with self.ledger.lock:
            return {"normal_in_flight": [dict(x) for x in self._active.values()],
                    "normal_in_flight_count": len(self._active),
                    "unknown_requests": [dict(x) for x in self._unknown.values()],
                    "unknown_count": len(self._unknown),
                    "peak_in_flight": self._peak, "max_in_flight": self.max_in_flight,
                    "unavailable_endpoints": dict(self._unavailable),
                    "stopped": self.ledger.stopped, "used": self.ledger.used.copy(),
                    "next_call": self.ledger.next_call, "client_closed": self._closed}

    def close(self):
        with self.ledger.lock:
            if self._active:
                raise ServiceError("cannot_close_client_with_normal_in_flight_requests")
            if self._closed:
                return
            self._closed = True
        for client in set(self._clients.values()): client.close()

    def _new_logical_request(self, kind, endpoint, payload, context):
        with self.ledger.lock:
            if self._closed:
                raise StageStopped("client_closed")
            if self.ledger.stopped:
                raise StageStopped(self.ledger.stopped)
            self.ledger.next_call += 1
            call_id = self.ledger.next_call
            request_hash = digest(canonical(payload))
            try:
                write_json(self.directory / f"requests/{call_id:04d}.json",
                           {"kind": kind, "payload": payload, "sha256": request_hash,
                            "endpoint": self.safe(endpoint), "context": context})
            except Exception:
                self.ledger.stopped = self.ledger.stopped or "request_record_write_failure"
                raise StageStopped("request_record_write_failure") from None
            return call_id, request_hash

    def _response_event(self, common, started, raw_record, raw_path, **extra):
        return {"event": "response", **common,
                "elapsed": time.monotonic() - started,
                "response_received": raw_record is not None,
                "raw_response": str(raw_path.relative_to(self.directory)) if raw_record is not None else None,
                "usage": raw_record.get("usage") if raw_record else None,
                "trace_id": raw_record.get("trace_id") if raw_record else None,
                "http_status": raw_record.get("http_status") if raw_record else None,
                "cost": None, **extra}

    def request(self, kind, base, endpoint, key, payload, charges, validate,
                *, context, before_dispatch=None, response_check=None, deadline=None):
        """Exactly one possible technical retry; no retry without saved raw body.

        Semaphore waiting and HTTP never hold ledger.lock.  All allocation,
        guard checks, physical reservations and dispatch events do.  A normal
        active HTTP is not unknown; transport termination without a saved body
        makes it unknown and blocks future dispatch while other HTTPs drain.
        """
        context = dict(context)
        payload = json.loads(canonical(payload))
        endpoint_id = base.rstrip("/") + endpoint
        call_id, request_hash = self._new_logical_request(kind, endpoint_id, payload, context)
        attempts = getattr(self, "technical_retry_attempts", 2)
        if attempts not in (2, 3):
            raise ValueError("finite_technical_retry_attempts_required")
        recover_unknown = getattr(self, "retry_unknown", False)
        for attempt in range(attempts):
            common = {"call_id": call_id, "attempt": attempt, "kind": kind,
                      "context": context, "request_sha256": request_hash}
            debit = {"total_calls": 1, **charges}
            # Do not hold a budget/log lock while waiting for global capacity.
            service = service_kind(kind)
            local_semaphore = self._service_semaphores[service]
            def take(semaphore):
                while not semaphore.acquire(timeout=.1):
                    if self.ledger.stopped: raise StageStopped(self.ledger.stopped)
                    if deadline is not None and time.monotonic()+reserve_seconds(kind)>deadline: raise BudgetError("request_time_budget")
            take(local_semaphore)
            try: take(self._semaphore)
            except BaseException:
                local_semaphore.release()
                raise
            registered = False
            transaction_started = False
            try:
                with self.ledger.lock:
                    self.ledger.emit({"event": "planned", **common, "planned": debit})
                try:
                    if self.dispatch_check:
                        self.dispatch_check(kind, endpoint_id, payload, dict(context))
                    with self.ledger.lock:
                        if self._closed:
                            raise StageStopped("client_closed")
                        if endpoint_id in self._unavailable:
                            raise ServiceError("endpoint_unavailable:" + self._unavailable[endpoint_id])
                        if deadline is not None and time.monotonic() + reserve_seconds(kind) > deadline:
                            raise BudgetError("request_time_budget")
                        self.ledger.check(debit)
                        if before_dispatch:
                            before_dispatch.check(attempt)
                        # These callbacks mutate only the acquisition's own
                        # finite physical trace; its check and commit are atomic.
                        transaction_started = True
                        if before_dispatch:
                            before_dispatch.commit(attempt)
                        self.ledger.emit({"event": "reserved", **common, "reserved": debit})
                        self.ledger.commit(debit)
                        self._active[(call_id, attempt)] = dict(common)
                        self._peak = max(self._peak, len(self._active))
                        self.ledger.emit({"event": "dispatch", **common,
                                          "dispatched": debit, "used": self.ledger.used.copy()})
                        registered = True
                except Exception as exc:
                    reason = self.safe(exc)
                    with self.ledger.lock:
                        self._active.pop((call_id, attempt), None)
                        if transaction_started:
                            # A reservation/log transaction is no longer a
                            # rejected preflight. HTTP has not started here.
                            self.ledger.stopped = self.ledger.stopped or "dispatch_transaction_failure"
                            try:
                                self.ledger.emit({"event": "dispatch_transaction_failed", **common,
                                                  "reason": reason, "transport_started": False,
                                                  "used": self.ledger.used.copy()})
                            except StageStopped:
                                pass
                        else:
                            self.ledger.emit({"event": "rejected", **common,
                                              "reason": reason, "dispatched": self.ledger.used.copy()})
                            if isinstance(exc, StageStopped):
                                self.ledger.pause(reason, context)
                    raise
                started = time.monotonic()
                raw_record, raw_path, body = None, None, None
                transport_events=[]
                def trace(event, info):
                    transport_events.append({"event":event,"elapsed":time.monotonic()-started})
                client_request_id=f"{self.directory.name}-{call_id}-{attempt}"
                try:
                    response = self._clients[service].post(endpoint_id,
                        headers={"Authorization": " ".join(("Bearer", key)),"X-Client-Request-ID":client_request_id},
                        json=payload,timeout=httpx.Timeout(**TIMEOUTS[service]),extensions={"trace":trace})
                    raw = response.content
                    for name, secret in self.config.items():
                        if "KEY" in name and secret:
                            raw = raw.replace(secret.encode(), b"[redacted]")
                            raw = raw.replace(json.dumps(secret)[1:-1].encode(), b"[redacted]")
                    trace_id = response.headers.get("x-siliconcloud-trace-id") or response.headers.get("x-request-id")
                    raw_path = self.directory / f"responses/{call_id:04d}-{attempt}.raw.json"
                    record = {"http_status": response.status_code, "context": context,
                              "body_base64": base64.b64encode(raw).decode(),
                              "body_text": raw.decode("utf-8", errors="replace"),
                              "trace_id": self.safe(trace_id) if trace_id is not None else None,
                              "content_type": response.headers.get("content-type"),
                              "client_request_id":client_request_id,"transport_events":transport_events,
                              "usage": None, "request_sha256": request_hash}
                    # Only durable saved raw evidence counts as received.
                    write_json(raw_path, record)
                    raw_record = record
                    if response.status_code >= 400:
                        capacity = classify_capacity_error(response.status_code, record["body_text"])
                        if capacity is not None:
                            self.ledger.emit({"event": "api_capacity_error", **common, **capacity})
                            raise ApiCapacityError("api_capacity_exceeded:" + canonical(capacity), capacity)
                    try:
                        body = (decode_chat_response(response, stream=payload.get("stream", False))
                                if service == "llm" and response.status_code < 400 else response.json())
                    except ValueError:
                        if response.status_code < 400 and response_check:
                            response_check(None, common)
                        raise
                    if isinstance(body, dict):
                        usage = body.get("usage") or body.get("meta")
                        raw_record["usage"] = json.loads(self.safe(json.dumps(usage)),
                            parse_constant=lambda value: {"non_finite": value})
                        raw_record["trace_id"] = raw_record["trace_id"] or (
                            self.safe(body["id"]) if body.get("id") is not None else None)
                        write_json(raw_path, raw_record)
                    if response_check:
                        response_check(body, common)
                    if response.status_code >= 400:
                        raise ServiceError(f"HTTP {response.status_code}: {self.safe(response.text[:1500])}")
                    result = validate(body)
                    write_json(self.directory / f"responses/{call_id:04d}-{attempt}.json",
                               json.loads(self.safe(canonical(body))))
                    self.ledger.emit(self._response_event(common, started, raw_record, raw_path, status="ok"))
                    return result
                except BaseException as exc:
                    reason = self.safe(exc)
                    local_transport_error = (raw_record is None and service == "llm"
                                             and getattr(self, "isolate_local_transport", False)
                                             and isinstance(exc, httpx.TransportError))
                    billing = (classify_billing_error(raw_record["http_status"], raw_record.get("body_text"))
                               if raw_record is not None else None)
                    if billing is not None:
                        # Persist only the code/status, never provider error text.
                        code = billing.get("provider_error_code")
                        if isinstance(code, str):
                            billing["provider_error_code"] = self.safe(code)
                        reason = BILLING_STOP_REASON
                    retry = (attempt < attempts - 1 and (raw_record is not None or recover_unknown) and
                             billing is None and
                             not isinstance(exc, StageStopped) and isinstance(exc, (ValueError, KeyError, TypeError, ServiceError, httpx.TransportError)) and
                             (raw_record is None or raw_record["http_status"] < 400 or raw_record["http_status"] in (408, 409, 425, 429) or
                              raw_record["http_status"] >= 500))
                    with self.ledger.lock:
                        unknown_first_stop = False
                        if raw_record is None:
                            # In-memory classification must remain truthful if
                            # writing the following response event also fails.
                            self._unknown[(call_id, attempt)] = {**common, "reason": reason}
                            stop_for_unknown = not recover_unknown and not local_transport_error
                            unknown_first_stop = self.ledger.stopped is None and stop_for_unknown
                            if stop_for_unknown:
                                self.ledger.stopped = self.ledger.stopped or "unknown_paid_request_no_saved_raw_response"
                        self.ledger.emit(self._response_event(common, started, raw_record, raw_path,
                                         status="error", error=reason, retry=retry,
                                         exception_class=type(exc).__name__,
                                         exception_cause_class=type(exc.__cause__).__name__ if exc.__cause__ else None,
                                         billing_failure=billing,
                                         timeout_config=TIMEOUTS[service], client_request_id=client_request_id,
                                         transport_events=transport_events))
                        if raw_record is None:
                            if unknown_first_stop:
                                self.ledger.emit({"event": "stage_stopped",
                                    "reason": self.ledger.stopped, "context": context,
                                    "dispatched": self.ledger.used.copy()})
                        elif billing is not None:
                            self.ledger.emit({"event": BILLING_STOP_REASON, **common, **billing,
                                              "message_zh": BILLING_NOTICE_ZH,
                                              "action_required": "check_provider_billing_or_recharge",
                                              "new_requests_stopped": True,
                                              "in_flight_policy": "allow_existing_requests_to_finish"})
                            self.ledger.pause(BILLING_STOP_REASON, {**context, "billing_failure": billing})
                        elif isinstance(exc, StageStopped):
                            self.ledger.pause(reason, context)
                        if raw_record is not None and global_endpoint_error(
                                self.config, raw_record["http_status"], raw_record.get("body_text")):
                            self._unavailable[endpoint_id] = reason
                            self.ledger.emit({"event": "endpoint_unavailable", **common,
                                              "endpoint": self.safe(endpoint_id), "reason": reason})
                    if retry:
                        if recover_unknown:
                            from finverify_rs.rate_limit import retry_after_seconds
                            headers = getattr(self._clients[service], "last_response", None) or {}
                            wait = retry_after_seconds(headers.get("headers", {})) or 0
                            wait = max(wait, 2 ** (attempt + 1))
                            self.ledger.emit({"event": "automatic_retry_backoff", **common, "seconds": wait})
                            time.sleep(wait)
                        continue
                    if billing is not None:
                        raise StageStopped(BILLING_STOP_REASON) from None
                    if isinstance(exc, (KeyboardInterrupt, SystemExit, StageStopped)):
                        raise
                    if local_transport_error:
                        raise ServiceError("local_generation_transport_error:" + type(exc).__name__) from None
                    if raw_record is None:
                        raise StageStopped("unknown_paid_request_no_saved_raw_response") from None
                    if isinstance(exc, ApiCapacityError):
                        raise
                    raise ServiceError(kind + "_terminal:" + reason) from None
                finally:
                    with self.ledger.lock:
                        self._active.pop((call_id, attempt), None)
            finally:
                # registered is intentionally not inferred from raw response:
                # an unreceived active request remains normal until it returns.
                if registered:
                    with self.ledger.lock:
                        self._active.pop((call_id, attempt), None)
                self._semaphore.release()
                local_semaphore.release()
        raise AssertionError("unreachable")

    def embedding(self, query, context, deadline=None):
        context = {**context, "phase": "embedding"}
        with self.ledger.lock:
            owner = query not in self._embedding_futures
            if owner:
                self._embedding_futures[query] = Future()
            future = self._embedding_futures[query]
            self.ledger.emit({"event": "query_embedding_singleflight", "context": context,
                              "text_sha256": digest(query), "owner": owner,
                              "cache_state": "new" if owner else ("finished" if future.done() else "waiting")})
        if not owner:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise BudgetError("request_time_budget")
                try:
                    return future.result(timeout=remaining)
                except TimeoutError:
                    raise BudgetError("request_time_budget") from None
            return future.result()
        try:
            text = QUERY_PREFIX + query
            count = self.count(text)
            if count > 300:
                raise BudgetError("embedding_input_reference_limit")
            payload = {"model": "Qwen/Qwen3-Embedding-8B", "input": [text],
                       "dimensions": 4096, "encoding_format": "float"}
            def validate(body):
                data = body["data"]
                if len(data) != 1 or data[0]["index"] != 0:
                    raise ServiceError("embedding_response_index_mismatch")
                array = np.asarray(data[0]["embedding"], dtype=np.float32)
                if array.shape != (4096,) or not np.isfinite(array).all() or np.linalg.norm(array) == 0:
                    raise ServiceError("embedding_response_shape_range_mismatch")
                array.setflags(write=False)
                return array
            result = self.request("embedding", self.config["SILICONFLOW_BASE_URL"], "/embeddings",
                self.config["SILICONFLOW_API_KEY"], payload,
                {"embedding_inputs": 1, "embedding_ref": count}, validate, context=context,
                deadline=deadline)
            future.set_result(result)
            return result
        except BaseException as exc:
            future.set_exception(exc)
            raise

    def rerank(self, query, documents, context, before_dispatch=None, deadline=None):
        context = {**context, "phase": "rerank"}
        payload = {"model": "Qwen/Qwen3-Reranker-8B", "query": query,
                   "documents": documents, "instruction": self.rerank_instruction,
                   "top_n": len(documents), "return_documents": False}
        refs = sum(self.count(query + self.rerank_instruction + d) for d in documents)
        def validate(body):
            rows = body["results"]
            if sorted(x["index"] for x in rows) != list(range(len(documents))):
                raise ServiceError("rerank_response_index_mismatch")
            scores = [None] * len(documents)
            for row in rows:
                score = row["relevance_score"]
                if type(score) not in (float, int) or not math.isfinite(score):
                    raise ServiceError("rerank_nonfinite_score")
                scores[row["index"]] = score
            return scores
        return self.request("rerank", self.config["SILICONFLOW_BASE_URL"], "/rerank",
            self.config["SILICONFLOW_API_KEY"], payload,
            {"rerank_calls": 1, "rerank_pairs": len(documents), "rerank_ref": refs},
            validate, context=context, before_dispatch=before_dispatch, deadline=deadline)

    def llm(self, phase, messages, max_tokens, context, deadline=None):
        context = {**context, "phase": phase}
        if phase not in self.MAX_TOKENS or max_tokens != self.MAX_TOKENS[phase]:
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


class ServiceFacade:
    """One task/R worker owns this mutable context; the shared hub has none."""
    mode = "live"
    rerank_instruction = RERANK_INSTRUCTION

    def __init__(self, shared, context):
        self.shared = shared
        self.context = dict(context)
        self.deadline = None

    @property
    def calls(self):
        return self.shared.calls

    @property
    def ledger(self):
        return self.shared.ledger

    def set_context(self, **context):
        self.context.update(context)

    def embedding(self, query):
        return self.shared.embedding(query, self.context.copy(), self.deadline)

    def rerank(self, query, documents, before_dispatch=None):
        return self.shared.rerank(query, documents, self.context.copy(), before_dispatch, self.deadline)

    def llm(self, phase, messages, max_tokens, context=None):
        # `context` is core's local pack/computation helper, never a replacement
        # for the explicit task/R/S log identity and never an extra model field.
        return self.shared.llm(phase, messages, max_tokens, self.context.copy(), self.deadline)

    def close(self):
        # Facades do not own the one shared client; driver closes after join.
        pass
