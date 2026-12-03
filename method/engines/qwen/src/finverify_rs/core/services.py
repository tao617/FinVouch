from __future__ import annotations

import json
import base64
import math
import time
from pathlib import Path

import httpx
import numpy as np
from dotenv import dotenv_values

from .data import PROJECT, canonical, digest, write_json, displayed_cells

RERANK_INSTRUCTION = "Retrieve financial-report material needed to verify the claim, including potentially supporting or contradicting evidence. Rank relevance to the verification task."
QUERY_PREFIX = "Instruct: Given a financial claim or evidence request, retrieve financial-report passages needed to verify or refute it.\nQuery: "


class ServiceError(RuntimeError):
    pass


class BudgetError(ServiceError):
    pass


class ApiCapacityError(ServiceError):
    """A saved, known API response rejected this request's input/context size."""
    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details or {}


class StageStopped(BudgetError):
    """Terminal stage guard: no subsequent paid requests may be scheduled."""


class PhysicalGuardError(StageStopped):
    pass


class DispatchGuard:
    def __init__(self, check, commit):
        self.check, self.commit = check, commit

    def __call__(self, attempt):
        # Controlled stubs simulate an entire dispatch, without a global paid ledger.
        self.check(attempt)
        self.commit(attempt)


class Ledger:
    def __init__(self, path: Path, caps: dict):
        self.path = path
        self.caps = caps
        self.used = {k: 0 for k in caps}
        self.deadline = None
        self.next_call = 0
        self.stopped = None
        if path.exists():
            raise ServiceError("existing ledger; cross-session automatic redispatch prohibited")

    def emit(self, event):
        with self.path.open("a") as out:
            out.write(canonical({"time": time.time(), **event}) + "\n")
            out.flush()
            import os
            os.fsync(out.fileno())

    def check(self, charges):
        if self.stopped:
            raise StageStopped(self.stopped)
        if self.deadline and time.monotonic() + 60 > self.deadline:
            raise BudgetError("request_time_budget")
        for k, v in charges.items():
            if self.used.get(k, 0) + v > self.caps[k]:
                raise StageStopped("stage_budget:" + k)

    def commit(self, charges):
        for k, v in charges.items():
            self.used[k] += v

    def pause(self, reason, context):
        if not self.stopped:
            self.stopped = reason
            self.emit({"event": "stage_stopped", "reason": reason, "context": context,
                       "dispatched": self.used.copy()})


def read_config():
    # Read only valid uppercase assignments, avoiding a legacy human-readable .env line.
    import io, re
    text = (PROJECT / ".env").read_text()
    filtered = "\n".join(line for line in text.splitlines() if re.match(r"^[A-Z][A-Z0-9_]*\s*=", line))
    config = dict(dotenv_values(stream=io.StringIO(filtered)))
    required = ["MODEL_BASE_URL", "MODEL_API_KEY", "MODEL_NAME", "SILICONFLOW_BASE_URL", "SILICONFLOW_API_KEY"]
    missing = [k for k in required if not config.get(k)]
    if missing:
        raise ServiceError("missing configuration: " + ",".join(missing))
    from finverify_rs.models import SUPPORTED_MODELS
    if config["MODEL_NAME"] not in SUPPORTED_MODELS:
        raise ServiceError("configuration mismatch: MODEL_NAME")
    for key, expected in [("QWEN_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-8B"),
                          ("QWEN_RERANKER_MODEL", "Qwen/Qwen3-Reranker-8B"),
                          ("QWEN_EMBEDDING_DIMENSIONS", "4096")]:
        if config.get(key) != expected:
            raise ServiceError("configuration mismatch: " + key)
    return config


def public_config(config, *, include_retrieval=True):
    from urllib.parse import urlsplit
    from dataclasses import asdict
    from finverify_rs.models import model_options

    options = model_options(config)
    names = ("MODEL_BASE_URL", "MODEL_NAME")
    endpoints = ("MODEL_BASE_URL",)
    if include_retrieval:
        names += ("SILICONFLOW_BASE_URL", "QWEN_EMBEDDING_MODEL",
                  "QWEN_RERANKER_MODEL", "QWEN_EMBEDDING_DIMENSIONS")
        endpoints += ("SILICONFLOW_BASE_URL",)
    projected = {k: config[k] for k in names}
    for key in endpoints:
        url = urlsplit(projected[key])
        schemes = ("http", "https") if key == "MODEL_BASE_URL" and options.provider == "local" else ("https",)
        if url.scheme not in schemes or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise StageStopped("unsafe_service_identity:" + key)
    if any(key.startswith("MODEL_") and key not in (*names, "MODEL_API_KEY") for key in config):
        projected["model_options"] = asdict(options)
    return projected


class LiveServices:
    rerank_instruction = RERANK_INSTRUCTION
    mode = "live"

    def __init__(self, config, ledger, tokens, directory):
        self.config, self.ledger, self.tokens, self.directory = config, ledger, tokens, directory
        self.client = httpx.Client(transport=httpx.HTTPTransport(retries=0), timeout=60, follow_redirects=False)
        self.embedding_cache = {}
        self.calls = 0
        self.unavailable = {}
        self.context = {}
        self.dispatch_check = None

    def set_context(self, **context):
        self.context.update(context)

    def close(self):
        self.client.close()

    def safe(self, value):
        result = str(value)
        for k, v in self.config.items():
            if "KEY" in k and v:
                result = result.replace(v, "[redacted]")
        return result

    def request(self, kind, base, endpoint, key, payload, charges, validate, before_dispatch=None, response_check=None):
        endpoint_id = base.rstrip("/") + endpoint
        if endpoint_id in self.unavailable:
            raise ServiceError("endpoint_unavailable:" + self.unavailable[endpoint_id])
        self.ledger.next_call += 1
        call_id = self.ledger.next_call
        request_hash = digest(canonical(payload))
        context = self.context.copy()
        write_json(self.directory / f"requests/{call_id:04d}.json", {"kind": kind, "payload": payload,
                   "sha256": request_hash, "endpoint": self.safe(endpoint_id), "context": context})
        for attempt in (0, 1):
            debit = {"total_calls": 1, **charges}
            common = {"call_id": call_id, "attempt": attempt, "kind": kind, "context": context,
                      "request_sha256": request_hash}
            self.ledger.emit({"event": "planned", **common, "planned": debit})
            try:
                if self.dispatch_check:
                    self.dispatch_check(kind, endpoint_id, payload)
                self.ledger.check(debit)
                if before_dispatch:
                    before_dispatch.check(attempt)
            except BudgetError as e:
                self.ledger.emit({"event": "rejected", **common, "reason": str(e), "dispatched": self.ledger.used.copy()})
                if isinstance(e, StageStopped):
                    self.ledger.pause(str(e), context)
                raise
            self.ledger.emit({"event": "reserved", **common, "reserved": debit})
            if before_dispatch:
                before_dispatch.commit(attempt)
            self.ledger.commit(debit)
            self.calls += 1
            self.ledger.emit({"event": "dispatch", **common, "dispatched": debit, "used": self.ledger.used.copy()})
            started = time.monotonic()
            raw_record, body = None, None
            try:
                response = self.client.post(base.rstrip("/") + endpoint,
                                            headers={"Authorization": "Bearer " + key}, json=payload)
                # Capture complete response evidence before status, JSON or contract validation.
                raw = response.content
                for name, value in self.config.items():
                    if "KEY" in name and value:
                        for secret in (value.encode(), json.dumps(value)[1:-1].encode()):
                            raw = raw.replace(secret, b"[redacted]")
                trace_id = response.headers.get("x-siliconcloud-trace-id") or response.headers.get("x-request-id")
                raw_record = {"http_status": response.status_code, "context": context,
                              "body_base64": base64.b64encode(raw).decode(),
                              "body_text": raw.decode("utf-8", errors="replace"),
                              "trace_id": self.safe(trace_id) if trace_id is not None else None,
                              "content_type": response.headers.get("content-type"), "usage": None,
                              "request_sha256": request_hash}
                raw_path = self.directory / f"responses/{call_id:04d}-{attempt}.raw.json"
                write_json(raw_path, raw_record)
                try:
                    body = response.json()
                    if isinstance(body, dict):
                        usage = body.get("usage") or body.get("meta")
                        # Non-finite response values remain in the raw evidence, represented safely in metadata.
                        raw_record["usage"] = json.loads(self.safe(json.dumps(usage)), parse_constant=lambda token: {"non_finite": token})
                        raw_record["trace_id"] = raw_record["trace_id"] or (self.safe(body["id"]) if body.get("id") is not None else None)
                        write_json(raw_path, raw_record)
                except ValueError:
                    if response.status_code < 400:
                        if response_check:
                            response_check(None, common)
                        raise
                if response_check:
                    response_check(body, common)
                if response.status_code >= 400:
                    raise ServiceError(f"HTTP {response.status_code}: {self.safe(response.text[:1500])}")
                result = validate(body)
                write_json(self.directory / f"responses/{call_id:04d}-{attempt}.json", json.loads(self.safe(canonical(body))))
                self.ledger.emit({"event": "response", **common,
                                  "status": "ok", "elapsed": time.monotonic() - started,
                                  "usage": raw_record["usage"], "cost": None, "raw_response": str(raw_path.relative_to(self.directory)),
                                  "trace_id": raw_record["trace_id"], "http_status": raw_record["http_status"]})
                return result
            except StageStopped as e:
                self.ledger.emit({"event": "response", **common, "status": "error", "error": str(e),
                                  "usage": raw_record["usage"] if raw_record else None,
                                  "raw_response": str(raw_path.relative_to(self.directory)) if raw_record else None,
                                  "trace_id": raw_record["trace_id"] if raw_record else None,
                                  "http_status": raw_record["http_status"] if raw_record else None,
                                  "response_received": raw_record is not None, "retry": False,
                                  "elapsed": time.monotonic() - started})
                self.ledger.pause(str(e), context)
                raise
            except (httpx.HTTPError, ValueError, KeyError, TypeError, ServiceError) as e:
                reason = self.safe(e)
                self.ledger.emit({"event": "response", **common,
                                  "status": "error", "error": reason, "usage": raw_record["usage"] if raw_record else None,
                                  "trace_id": raw_record["trace_id"] if raw_record else None,
                                  "http_status": raw_record["http_status"] if raw_record else None,
                                  "raw_response": str(raw_path.relative_to(self.directory)) if raw_record else None,
                                  "response_received": raw_record is not None, "cost": None,
                                  "elapsed": time.monotonic() - started})
                if attempt == 1:
                    if any(f"HTTP {code}:" in reason for code in (400, 401, 403, 404)):
                        self.unavailable[endpoint_id] = reason
                    raise ServiceError(kind + "_retry_exhausted:" + reason) from None
        raise AssertionError("unreachable")

    def embedding(self, query):
        self.set_context(phase="embedding")
        if query in self.embedding_cache:
            self.ledger.emit({"event": "query_embedding_cache", "text_sha256": digest(query)})
            return self.embedding_cache[query]
        text = QUERY_PREFIX + query
        count = self.tokens.count(text)
        if count > 300:
            raise BudgetError("embedding_input_reference_limit")
        payload = {"model": "Qwen/Qwen3-Embedding-8B", "input": [text], "dimensions": 4096, "encoding_format": "float"}

        def validate(body):
            data = body["data"]
            if len(data) != 1 or data[0]["index"] != 0:
                raise ServiceError("embedding response index mismatch")
            array = np.asarray(data[0]["embedding"], dtype=np.float32)
            if array.shape != (4096,) or not np.isfinite(array).all() or np.linalg.norm(array) == 0:
                raise ServiceError("embedding response shape/range mismatch")
            return array
        result = self.request("embedding", self.config["SILICONFLOW_BASE_URL"], "/embeddings",
                              self.config["SILICONFLOW_API_KEY"], payload,
                              {"embedding_inputs": 1, "embedding_ref": count}, validate)
        self.embedding_cache[query] = result
        return result

    def rerank(self, query, documents, before_dispatch=None):
        payload = {"model": "Qwen/Qwen3-Reranker-8B", "query": query, "documents": documents,
                   "instruction": self.rerank_instruction, "top_n": len(documents), "return_documents": False}

        def validate(body):
            rows = body["results"]
            if sorted(x["index"] for x in rows) != list(range(len(documents))):
                raise ServiceError("rerank response index mismatch")
            scores = [None] * len(documents)
            for row in rows:
                score = row["relevance_score"]
                if not isinstance(score, (float, int)) or not math.isfinite(score):
                    raise ServiceError("rerank nonfinite score")
                scores[row["index"]] = score
            return scores
        refs = sum(self.tokens.count(query + self.rerank_instruction + d) for d in documents)
        return self.request("rerank", self.config["SILICONFLOW_BASE_URL"], "/rerank",
                            self.config["SILICONFLOW_API_KEY"], payload,
                            {"rerank_calls": 1, "rerank_pairs": len(documents), "rerank_ref": refs},
                            validate, before_dispatch)

    def llm(self, phase, messages, max_tokens, context=None):
        self.set_context(phase=phase)
        ref = self.tokens.count(canonical(messages))
        if ref > 28000:
            raise BudgetError("llm_request_reference_limit")
        from finverify_rs.models import chat_payload
        payload = chat_payload(self.config, messages, max_tokens)

        def validate(body):
            if len(body["choices"]) != 1 or not isinstance(body["choices"][0]["message"].get("content"), str):
                raise ServiceError("LLM response envelope malformed")
            return body

        def check_generation(body, common):
            usage = body.get("usage") if isinstance(body, dict) else None
            completion = usage.get("completion_tokens") if isinstance(usage, dict) else None
            known = type(completion) is int and completion >= 0
            reason = None if known else ("completion_tokens_missing" if completion is None else "completion_tokens_invalid")
            exceeded = known and completion > max_tokens
            self.ledger.emit({"event": "generation_usage", **common,
                              "completion_tokens": completion if known else None,
                              "usage_status": "known" if known else "unknown", "unknown_reason": reason,
                              "requested_max_tokens": max_tokens,
                              "cap_check": "violation" if exceeded else ("within_limit" if known else "unknown")})
            if exceeded:
                raise StageStopped("provider_generation_cap_violation")

        body = self.request("llm:" + phase, self.config["MODEL_BASE_URL"], "/chat/completions",
                            self.config["MODEL_API_KEY"], payload,
                            {"llm_calls": 1, "llm_generation_reserved": max_tokens, "llm_ref": ref}, validate,
                            response_check=check_generation)
        # Content/finish failures are terminal, never a trigger for a new answer.
        if body["choices"][0].get("finish_reason") not in ("stop",):
            raise ServiceError("llm_finish:" + str(body["choices"][0].get("finish_reason")))
        return body["choices"][0]["message"]["content"]


class StubServices:
    """Controlled responses, explicitly excluded from model-effect evaluation."""
    rerank_instruction = RERANK_INSTRUCTION
    mode = "stub"

    def __init__(self, report, tokens):
        self.report, self.tokens = report, tokens
        self.calls = 0
        self.model_messages = []
        self.context = {}

    def set_context(self, **context):
        self.context.update(context)

    def close(self):
        pass

    def embedding(self, query):
        vectors, _ = self.report.dense()
        return np.asarray(vectors[0]).copy()  # Synthetic query, not a semantic embedding claim.

    def rerank(self, query, documents, before_dispatch=None):
        from .retrieval import words
        if before_dispatch:
            before_dispatch(0)
        self.calls += 1
        return [float(len(set(words(query)) & set(words(d)))) for d in documents]

    def llm(self, phase, messages, max_tokens, context=None):
        self.calls += 1
        self.model_messages.append({"phase": phase, "messages": messages})
        if phase == "reader":
            return canonical({"requests": [{"kind": "query", "query": "period units thousands millions financial statements", "reason": "controlled second-round flow"}]})
        if phase == "analysis":
            import re
            pack = context["pack"]
            plan = None
            for source in pack["sources"]:
                items = displayed_cells(source) or [{"text": source["text"]}]
                for cell in items:
                    match = re.search(r"[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?", cell["text"])
                    if match:
                        raw = match.group()
                        ref = {"source_id": source["source_id"], "start": match.start(), "end": match.end()}
                        if "cell_id" in cell: ref["cell_id"] = cell["cell_id"]
                        plan = {"display_sha256": pack["display_sha256"], "leaves": [
                            {"id": "x", "kind": "report_literal", "ref": ref, "raw_text": raw,
                             "parse_rule": "grouped_comma_decimal_dot", "decimal_value": raw.replace(",", "")},
                            {"id": "one", "kind": "math_constant", "constant": "ONE"}],
                            "nodes": [{"id": "demo", "op": "add", "inputs": ["x", "one"]}], "outputs": ["demo"]}
                        break
                if plan: break
            return canonical({"analysis": "CONTROLLED STUB: displayed number plus algebraic one exercises the calculator; no financial inference.", "calculation_plan": plan,
                              "gaps": ["stub response; not an assessed answer"], "source_correspondence": [],
                              "necessary_checks": [], "conflicts": []})
        for source in context["pack"]["sources"]:
            items = displayed_cells(source) or [{"text": source["text"]}]
            cell = next((item for item in items if item["text"]), None)
            if cell is not None:
                break
        quote = cell["text"][:80]
        citation = {"source_id": source["source_id"], "report": source["report"], "context_id": source["context_id"],
                    "quote": quote, "locator": source["locator"], "start": 0, "end": len(quote)}
        if "cell_id" in cell:
            citation["cell_id"] = cell["cell_id"]
        calculations = [{"output_id": o["id"], "result": o["value"], "expression": "x + ONE (controlled fixture)",
                         "operand_sources": o["sources"]} for o in context["computation"].get("outputs", []) if o["status"] == "ok"]
        return canonical({"label": "entailed", "explanation": "CONTROLLED STUB ONLY; this label is not a financial verification result.",
                          "citations": [citation],
                          "calculations": calculations, "gaps": ["not evaluated"]})
