"""A longer LLM header wait, bounded by the existing absolute stage deadline.

Payloads, nonstream response handling, keepalive and retry decisions stay with
the original client/controller. The synchronous socket wrapper only tightens
timeouts as the current request's deadline approaches; it starts no workers.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
import threading
import time
import uuid

import httpcore
import httpx

LLM_READ_SECONDS = 300.0
SUPPORTED_HTTP_STACK = ("0.28.1", "1.0.9")


def timeout_spec(kind, *, llm_read_seconds=LLM_READ_SECONDS, long_rerank_timeouts=False):
    service = "llm" if kind.startswith("llm:") else kind
    if service not in ("llm", "embedding", "rerank"):
        raise ValueError("unknown_transport_service")
    if not math.isfinite(llm_read_seconds) or llm_read_seconds <= 0:
        raise ValueError("positive_finite_llm_read_timeout_required")
    read_seconds = {"llm": float(llm_read_seconds), "embedding": 180.0,
                    "rerank": 180.0 if long_rerank_timeouts else 60.0}
    return {"connect": 10.0, "read": read_seconds[service], "write": 30.0, "pool": 5.0}


def reserve_seconds(kind, *, llm_read_seconds=LLM_READ_SECONDS, long_rerank_timeouts=False):
    return sum(timeout_spec(kind, llm_read_seconds=llm_read_seconds,
                            long_rerank_timeouts=long_rerank_timeouts).values())


def _bounded_timeout(local, timeout, operation, error_type):
    state = getattr(local, "active", None)
    if state is None:
        return timeout
    remaining = state["effective_deadline"] - time.monotonic()
    if remaining <= 0:
        raise error_type("absolute_request_deadline_exceeded:" + operation)
    bounded = min(timeout, remaining) if timeout is not None else remaining
    state["metadata"]["last_socket_operation"] = operation
    state["metadata"]["last_socket_timeout_seconds"] = bounded
    return bounded


class _DeadlineStream(httpcore.NetworkStream):
    def __init__(self, stream, local, connection_id=None):
        self._stream, self._local = stream, local
        self._connection_id = connection_id or uuid.uuid4().hex

    def _metadata(self):
        state = getattr(self._local, "active", None)
        if state is None or "metadata" not in state:
            return None
        metadata = state["metadata"]
        metadata["connection_id"] = self._connection_id
        metadata.setdefault("connection_reused", True)
        return metadata

    def read(self, max_bytes, timeout=None):
        metadata = self._metadata()
        started = time.monotonic()
        if metadata is not None:
            metadata["socket_read_operations"] = metadata.get("socket_read_operations", 0) + 1
        try:
            data = self._stream.read(max_bytes, timeout=_bounded_timeout(
                self._local, timeout, "read", httpcore.ReadTimeout))
            if metadata is not None:
                metadata["socket_received_bytes"] = metadata.get("socket_received_bytes", 0) + len(data)
                if data:
                    metadata.setdefault("first_socket_bytes_elapsed_seconds",
                        time.monotonic() - self._local.active["started"])
            return data
        finally:
            if metadata is not None:
                waited = time.monotonic() - started
                metadata["max_socket_read_wait_seconds"] = max(metadata.get("max_socket_read_wait_seconds", 0), waited)

    def write(self, buffer, timeout=None):
        self._metadata()
        return self._stream.write(buffer, timeout=_bounded_timeout(
            self._local, timeout, "write", httpcore.WriteTimeout))

    def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        stream = self._stream.start_tls(ssl_context, server_hostname=server_hostname,
            timeout=_bounded_timeout(self._local, timeout, "tls", httpcore.ConnectTimeout))
        return _DeadlineStream(stream, self._local, self._connection_id)

    def get_extra_info(self, info):
        return self._stream.get_extra_info(info)

    def close(self):
        return self._stream.close()


class _DeadlineBackend(httpcore.NetworkBackend):
    def __init__(self, backend, local):
        self._backend, self._local = backend, local

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        state = getattr(self._local, "active", None)
        if state is not None:
            state["metadata"]["connection_reused"] = False
        stream = self._backend.connect_tcp(host, port,
            timeout=_bounded_timeout(self._local, timeout, "connect", httpcore.ConnectTimeout),
            local_address=local_address, socket_options=socket_options)
        return _DeadlineStream(stream, self._local)

    def connect_unix_socket(self, path, timeout=None, socket_options=None):
        state = getattr(self._local, "active", None)
        if state is not None:
            state["metadata"]["connection_reused"] = False
        stream = self._backend.connect_unix_socket(path,
            timeout=_bounded_timeout(self._local, timeout, "connect", httpcore.ConnectTimeout),
            socket_options=socket_options)
        return _DeadlineStream(stream, self._local)

    def sleep(self, seconds):
        return self._backend.sleep(seconds)


class DeadlineClient:
    """Adapt the actual client used by frozen ``post(..., timeout=...)``.

    Install before workers start. The installed HTTPX version has no public
    network-backend argument, so this narrow hook is checked against the local
    pinned HTTPX/httpcore versions. An explicitly injected MockTransport may
    opt out for offline tests; that mode cannot certify socket deadlines.
    """

    def __init__(self, client, *, llm_read_seconds=LLM_READ_SECONDS,
                 long_rerank_timeouts=False, require_socket_deadline=True):
        timeout_spec("llm:analysis", llm_read_seconds=llm_read_seconds)
        self._client, self._local = client, threading.local()
        self.llm_read_seconds = float(llm_read_seconds)
        self.long_rerank_timeouts = long_rerank_timeouts
        transports = [getattr(client, "_transport", None)]
        transports.extend(mount for mount in (getattr(client, "_mounts", None) or {}).values()
                          if mount is not None)
        real = [transport for transport in transports
                if isinstance(transport, httpx.HTTPTransport) and getattr(transport, "_pool", None) is not None]
        self.socket_deadline_enforced = len(real) == len(transports)
        if require_socket_deadline and not self.socket_deadline_enforced:
            raise RuntimeError("real_HTTPTransport_required_for_absolute_socket_deadline")
        # HTTPS_PROXY and explicit mounts select pools other than _transport.
        # Adapt every real routing pool, once, with the same request-local
        # deadline state; NO_PROXY continues to select the direct pool.
        pools = {id(transport._pool): transport._pool for transport in real}
        if pools:
            if (httpx.__version__, httpcore.__version__) != SUPPORTED_HTTP_STACK:
                raise RuntimeError("unsupported_http_stack_for_absolute_socket_deadline")
            if any(not hasattr(pool, "_network_backend") or isinstance(pool._network_backend, _DeadlineBackend)
                   for pool in pools.values()):
                raise RuntimeError("unsupported_or_already_adapted_http_pool")
            for pool in pools.values():
                pool._network_backend = _DeadlineBackend(pool._network_backend, self._local)

    @contextmanager
    def request_scope(self, kind, deadline, context=None):
        timeout_spec(kind, llm_read_seconds=self.llm_read_seconds)
        if deadline is not None and (not math.isfinite(deadline)):
            raise ValueError("finite_absolute_deadline_required")
        previous = getattr(self._local, "active", None)
        state = {"kind": kind, "stage_deadline": deadline, "context": dict(context or {})}
        self._local.active = state
        try:
            yield self
        finally:
            self._local.last = state.get("metadata")
            self._local.active = previous

    @property
    def last_transport(self):
        state = getattr(self._local, "active", None)
        if state is not None:
            return dict(state["metadata"]) if "metadata" in state else None
        return getattr(self._local, "last", None)

    def post(self, *args, **kwargs):
        state = getattr(self._local, "active", None)
        if state is None:
            raise RuntimeError("transport_request_scope_required")
        started = time.monotonic()
        state["started"] = started
        nominal = timeout_spec(state["kind"], llm_read_seconds=self.llm_read_seconds,
                               long_rerank_timeouts=self.long_rerank_timeouts)
        # A direct caller without a stage deadline still gets a finite total
        # I/O allowance. The live runner supplies its unchanged 600s deadline.
        deadline = state["stage_deadline"]
        if deadline is None:
            deadline = started + sum(nominal.values())
        state["effective_deadline"] = deadline
        remaining = deadline - started
        effective = {name: min(value, max(0.0, remaining)) for name, value in nominal.items()}
        metadata = {"phase": state["kind"], "context": state["context"],
            "configured_timeout": nominal, "effective_timeout": effective,
            "timeout_config": effective,
            "absolute_deadline_remaining_at_start": max(0.0, remaining),
            "absolute_socket_deadline_enforced": self.socket_deadline_enforced,
            "network_phase": "before_network", "transport_retries_added": 0,
            "socket_read_operations": 0, "socket_received_bytes": 0,
            "max_socket_read_wait_seconds": 0.0}
        state["metadata"] = metadata
        if remaining <= 0:
            raise httpx.ReadTimeout("absolute_request_deadline_exceeded:before_network")
        kwargs["timeout"] = httpx.Timeout(**effective)
        extensions = dict(kwargs.get("extensions") or {})
        original_trace = extensions.get("trace")

        def trace(event, info):
            metadata["last_trace_event"] = event
            # Cleanup emits response_closed after a failed read. Preserve the
            # actual failing phase instead of mislabelling it as a close.
            if event.endswith(".failed"):
                metadata["failure_phase"] = event
            if "failure_phase" not in metadata:
                metadata["network_phase"] = event
            else:
                metadata["network_phase"] = metadata["failure_phase"]
            if original_trace is not None:
                original_trace(event, info)

        extensions["trace"] = trace
        kwargs["extensions"] = extensions
        try:
            response = self._client.post(*args, **kwargs)
            metadata["http_status"] = response.status_code
            metadata["response_complete"] = True
            return response
        except BaseException as exc:
            metadata["response_complete"] = False
            metadata["exception_class"] = type(exc).__name__
            raise
        finally:
            metadata["elapsed_seconds"] = time.monotonic() - started

    def close(self):
        return self._client.close()

    def __getattr__(self, name):
        return getattr(self._client, name)
