"""Original paid-service safeguards for fresh lite runs, without task bans.

The frozen HTTP implementation owns concurrency, response capture, technical
retry accounting and the global stop on a new unknown request. This adapter
supplies the call/input budgets, reduced output allowance, final-submit reserves
and request identities.
Nothing here imports an old driver or starts HTTP at import time.
"""
from __future__ import annotations

from functools import partial

import importlib
import importlib.util
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from types import FunctionType
import uuid
from urllib.parse import urlsplit

from .chat_response import output_usage
from .final_output import FINAL_REPLY_PHASES, final_content, final_reply_prefix, request_final_reply_tokens
from .protocol import AnalysisTruncated, OUTPUT_MAX_TOKENS
from .variants import CHECKER_CAPACITIES, CHECKER_MAX_TOKENS
from .models import chat_payload, model_options

from .core.data import PROJECT as ORIGINAL_PROJECT
HISTORY_POLICY_INDEPENDENT = "independent_execution_history_audit_only"
HISTORY_POLICY_LEGACY = "exact_unresolved_payload_pre_dispatch_rejection_no_task_blacklist"
FULL_CAPS = {
    "total_calls": 99600, "llm_calls": 2000,
    "llm_generation_reserved": 2000 * OUTPUT_MAX_TOKENS, "llm_ref": None,
    "embedding_inputs": 1600, "embedding_ref": 480000,
    "rerank_calls": 96000, "rerank_pairs": 96000, "rerank_ref": 80000000,
}
POSTCHECK_PHASE_CAPS = {"semantic_check": CHECKER_MAX_TOKENS, "plain_check": CHECKER_MAX_TOKENS,
                       "semantic_review": OUTPUT_MAX_TOKENS, "plain_review": None}
POSTCHECK_MODE_PHASES = {"verified": ("semantic_check", "semantic_review"),
                        "plain_review": ("plain_check", "plain_review"),
                        "shadow": ("semantic_check",)}
LLM_PHASES = ("analysis", "submit", *POSTCHECK_PHASE_CAPS)
_MODULES = None
_IMPORT_LOCK = threading.Lock()


def caps_for_tasks(count, *, checker_tokens=CHECKER_MAX_TOKENS, postcheck_s0=False):
    if type(count) is not int or not 1 <= count <= 700:
        raise ValueError("task_count_must_be_1_through_700")
    if type(checker_tokens) is not int or checker_tokens not in CHECKER_CAPACITIES:
        raise ValueError("checker_capacity_must_be_2048")
    if type(postcheck_s0) is not bool:
        raise ValueError("postcheck_s0_must_be_boolean")
    caps = {key: value * count // 100 if value is not None else None for key, value in FULL_CAPS.items()}
    # The original pool reserves 1024 per output call. Each of the two S1
    # allocations per task may use one larger checker, counted as two output
    # units at 2048; solver/review and call caps remain unchanged. Input is counted only.
    caps["llm_generation_reserved"] += 2 * count * max(0, checker_tokens - OUTPUT_MAX_TOKENS)
    if postcheck_s0:
        # Explicit 026 orthogonal review adds two checker/reviewer pairs per
        # task. Preserve the complete original solver and R allocations.
        caps["total_calls"] += 4 * count
        caps["llm_calls"] += 4 * count
        caps["llm_generation_reserved"] += 2 * count * (checker_tokens + OUTPUT_MAX_TOKENS)
    return caps


def service_modules():
    from ._engine import transport, connections
    return transport, connections


def read_config(path=None, *, require_retrieval=True):
    """Read the original local credential file; never include it in artifacts."""
    from dotenv import dotenv_values
    from finverify_rs.core.services import ServiceError
    path = Path(path) if path is not None else ORIGINAL_PROJECT / ".env"
    filtered = "\n".join(line for line in path.read_text().splitlines()
                         if re.match(r"^[A-Z][A-Z0-9_]*\s*=", line))
    config = dict(dotenv_values(stream=io.StringIO(filtered)))
    required = ("MODEL_BASE_URL", "MODEL_API_KEY", "MODEL_NAME")
    if require_retrieval:
        required += ("SILICONFLOW_BASE_URL", "SILICONFLOW_API_KEY")
    missing = [key for key in required if not config.get(key)]
    if missing:
        raise ServiceError("missing configuration: " + ",".join(missing))
    try:
        model_options(config)
    except ValueError as exc:
        raise ServiceError(str(exc)) from None
    expected = {"QWEN_EMBEDDING_MODEL": "Qwen/Qwen3-Embedding-8B",
                "QWEN_RERANKER_MODEL": "Qwen/Qwen3-Reranker-8B",
                "QWEN_EMBEDDING_DIMENSIONS": "4096"}
    for key, value in expected.items():
        if require_retrieval and config.get(key) != value:
            raise ServiceError("configuration mismatch: " + key)
    from finverify_rs.core.services import public_config
    public_config(config, include_retrieval=require_retrieval)
    return config


def _same_local_process(pid, ticks):
    if type(pid) is not int:
        return None
    try:
        raw = (Path("/proc") / str(pid) / "stat").read_text()
    except FileNotFoundError:
        return False
    # Linux field 22 follows the final ')' of the process name.
    current = raw[raw.rfind(")") + 2:].split()[19]
    return str(ticks) == current if ticks is not None else None


def _unresolved_requests(directory):
    from finverify_rs.core.data import canonical, digest
    directory = Path(directory)
    ledger_raw = (directory / "calls.jsonl").read_bytes()
    events = [json.loads(line) for line in ledger_raw.splitlines()]
    dispatch = {(e["call_id"], e["attempt"]): e for e in events if e["event"] == "dispatch"}
    responses = {(e["call_id"], e["attempt"]): e for e in events if e["event"] == "response"}
    records = []
    for key, event in dispatch.items():
        response = responses.get(key, {})
        raw_path = response.get("raw_response")
        if raw_path and (directory / raw_path).is_file() and (directory / raw_path).stat().st_size > 0:
            continue
        request_path = directory / f"requests/{event['call_id']:04d}.json"
        request = json.loads(request_path.read_bytes())
        if (request["sha256"] != event["request_sha256"] or
                digest(canonical(request["payload"])) != event["request_sha256"]):
            raise ValueError("historical_unknown_request_identity_mismatch")
        records.append({"run": directory.name, "call_id": key[0], "attempt": key[1],
                        "kind": event["kind"], "request_sha256": event["request_sha256"],
                        "execution_id": request.get("execution_id"),
                        "logical_request_id": request.get("logical_request_id"),
                        "identity_scope": request.get("identity_scope", "legacy_payload_guard"),
                        "endpoint": request["endpoint"], "ledger_sha256": digest(ledger_raw),
                        "response_received": response.get("response_received"),
                        "request_state": ("unknown_no_saved_raw_response" if response else
                                          "in_flight_or_interrupted_unconfirmed"),
                        "saved_raw_response": False})
    return records


def historical_unknown_state(project=ORIGINAL_PROJECT, *, lite_runs=None):
    root=Path(lite_runs) if lite_runs is not None else Path(project)/"runs"
    records=[]
    for path in sorted(root.glob("*/calls.jsonl")):
        records.extend(_unresolved_requests(path.parent))
    return {"checked_unix":time.time(),"unknown_request_hashes":[r["request_sha256"] for r in records],
            "blocked_request_hashes":[r["request_sha256"] for r in records],
            "possibly_in_flight_request_hashes":[],"original_unknown_request_count":len(records),
            "requests":records,"local_clients":[],"lite_runs_root":str(root.resolve()),
            "historical_unknowns_resolved":False,"historical_task_blacklist_loaded":False}


def resolve_history_runs(history_runs=None, *, current_runs=None):
    """Choose a history archive without omitting any current run's ledger.

    An alternate archive may supply raw files unavailable in this checkout, but
    every current calls.jsonl must exist there under the same run name with the
    same bytes. Directories without a ledger have no dispatched calls to merge.
    This reads only; missing response files retain the existing strict scan.
    """
    current = (Path(current_runs) if current_runs is not None else
               ORIGINAL_PROJECT / "runs").resolve()
    resolved = Path(history_runs).resolve() if history_runs is not None else current
    if history_runs is not None and resolved != current and not resolved.is_dir():
        raise ValueError("history_runs_directory_missing:" + str(resolved))
    if resolved != current:
        for local in sorted(current.glob("*/calls.jsonl")):
            archived = resolved / local.relative_to(current)
            if not archived.is_file():
                raise ValueError("history_runs_current_ledger_missing:" + local.parent.name)
            if hashlib.sha256(local.read_bytes()).digest() != hashlib.sha256(archived.read_bytes()).digest():
                raise ValueError("history_runs_current_ledger_mismatch:" + local.parent.name)
    return resolved


def _execution_id_consumed(execution_id, directory, history_runs, historical_state):
    """Check saved execution claims without treating content as an identity.

    Public live/resume/remeasurement callers hold the shared execution lock.
    Include successful and zero-call claims, not only unresolved requests.
    """
    if any(record.get("execution_id") == execution_id
           for record in historical_state.get("requests", [])):
        return True
    directory = Path(directory).resolve()
    roots = {directory.parent}
    for root in (history_runs, historical_state.get("lite_runs_root")):
        if root is not None:
            roots.add(Path(root).resolve())
    for root in roots:
        if not root.is_dir():
            continue
        for filename in ("execution_identity.json", "config.json"):
            for claim in root.glob("*/" + filename):
                if claim.parent.resolve() == directory or not claim.is_file():
                    continue
                if json.loads(claim.read_bytes()).get("execution_id") == execution_id:
                    return True
    return False


def create_service_hub(directory, tasks, *, config=None, config_path=None,
                       tokens=None, unknown_hashes=None, max_in_flight=8,
                       client=None, extra_check=None, execution_id=None, rate_limits=None,
                       budget_used=None, pending_slots=None, remeasurement_authorizations=None,
                       history_runs=None, history_policy=HISTORY_POLICY_INDEPENDENT,
                       checker_tokens=CHECKER_MAX_TOKENS, protect_solver_budget=False,
                       postcheck_s0=False, input_reference_limit=None, inference_profile=None,
                       long_rerank_timeouts=False, isolate_local_transport=False, windowed_replies=False):
    """Return an original shared hub; use one facade for each task/R job.

    Caller joins workers before close and releases failed allocations using
    ``hub.ledger.release_slot((task_id, r, s))``. ``extra_check`` receives the
    original (kind, endpoint, payload, context), before debit and HTTP dispatch.

    New independent executions use a fresh identity (generated if omitted)
    and a fresh directory. Historical unknown payloads remain audit records;
    identical content in another execution is a new, separately billed call.
    Callers still serialize live executions. Payloads remain byte-for-byte
    model inputs, and a new unknown stops this execution without automatic
    retry. Only an explicitly pinned legacy history policy rejects old content.

    ``remeasurement_authorizations`` is an explicit, single-use exception for
    a separate human-authorized legacy measurement in a fresh execution. Each entry
    binds a historical hash, kind, task/R, optional S, and the fixed reason
    ``user_authorized_separate_remeasurement``. It changes neither old unknown
    states nor ordinary checkpoint eligibility or budget accounting.

    ``protect_solver_budget`` opts a fresh execution into separate physical
    call/output pools for the main solver, checker and review. Safe technical
    retries debit the same pool as their first attempt; no phase can borrow
    another phase's allocation. The original global caps and final-submit
    reserves still apply.
    """
    if type(protect_solver_budget) is not bool:
        raise ValueError("protect_solver_budget_must_be_boolean")
    if protect_solver_budget and budget_used is not None:
        raise ValueError("protected_phase_budget_requires_fresh_execution")
    from .variants import R031_PROFILES
    if input_reference_limit is not None:
        raise ValueError("local_input_limit_removed")
    frozen, keepalive = service_modules()
    from .transport import DeadlineClient, reserve_seconds, timeout_spec
    timeout_spec = partial(timeout_spec, long_rerank_timeouts=long_rerank_timeouts)
    reserve_seconds = partial(reserve_seconds, long_rerank_timeouts=long_rerank_timeouts)
    from finverify_rs.core.data import canonical, digest, write_json
    from finverify_rs.core.services import BudgetError, ServiceError, StageStopped
    from finverify_rs._engine.tokens import CachedReferenceTokens
    if history_policy not in (HISTORY_POLICY_INDEPENDENT, HISTORY_POLICY_LEGACY):
        raise ValueError("invalid_history_policy")
    if execution_id is None and history_policy == HISTORY_POLICY_INDEPENDENT:
        execution_id = uuid.uuid4().hex
    tasks = list(tasks)
    ids = {task.opaque_id for task in tasks}
    if len(ids) != len(tasks):
        raise ValueError("duplicate_allocated_task")
    config = config if config is not None else read_config(config_path)
    options = model_options(config)
    analysis_extra = len(tasks) * 4 * 3 * max(0, (options.analysis_max_tokens or 0) - OUTPUT_MAX_TOKENS)
    caps = caps_for_tasks(len(tasks), checker_tokens=checker_tokens, postcheck_s0=postcheck_s0)
    caps["llm_generation_reserved"] += analysis_extra
    checker_slots = 4 if postcheck_s0 else 2
    phase_caps = ({
        "solver": {"llm_calls": len(tasks) * 4 * 4,
                   "llm_generation_reserved": len(tasks) * 4 * 4 * OUTPUT_MAX_TOKENS + analysis_extra},
        "checker": {"llm_calls": len(tasks) * checker_slots,
                    "llm_generation_reserved": len(tasks) * checker_slots * checker_tokens},
        "review": {"llm_calls": len(tasks) * checker_slots,
                   "llm_generation_reserved": len(tasks) * checker_slots * OUTPUT_MAX_TOKENS},
    } if protect_solver_budget or postcheck_s0 else None)
    initial_used = {key: 0 for key in caps} if budget_used is None else dict(budget_used)
    if (set(initial_used) != set(caps) or any(type(value) is not int or
            not (value >= 0 and (caps[key] is None or value <= caps[key])) for key, value in initial_used.items())):
        raise ValueError("invalid_checkpoint_budget_used")
    all_slots = {(identifier, r, s) for identifier in ids for r in (0, 1) for s in (0, 1)}
    pending_list = list(all_slots) if pending_slots is None else list(pending_slots)
    if any(not isinstance(slot, (list, tuple)) or len(slot) != 3 or
           type(slot[1]) is not int or type(slot[2]) is not int for slot in pending_list):
        raise ValueError("unallocated_checkpoint_pending_slot")
    pending = set(map(tuple, pending_list))
    if len(pending) != len(pending_list) or not pending <= all_slots:
        raise ValueError("unallocated_checkpoint_pending_slot")
    if unknown_hashes is None:
        history_runs = resolve_history_runs(history_runs)
        historical_guard_info = historical_unknown_state(lite_runs=history_runs)
        unknown_hashes = historical_guard_info["blocked_request_hashes"]
    else:
        historical_guard_info = {"unknown_request_hashes": sorted(unknown_hashes),
                                 "source": "caller_supplied_request_identities",
                                 "historical_task_blacklist_loaded": False}
    unknown_hashes = frozenset(unknown_hashes)
    if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
           for value in unknown_hashes):
        raise ValueError("invalid_unknown_request_hash")
    if execution_id is not None and (not isinstance(execution_id, str) or
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{7,127}", execution_id)):
        raise ValueError("invalid_execution_id")
    scoped_execution = execution_id is not None
    blocked_hashes = unknown_hashes if history_policy == HISTORY_POLICY_LEGACY else frozenset()
    if remeasurement_authorizations is not None and not isinstance(remeasurement_authorizations, list):
        raise ValueError("remeasurement_authorizations_must_be_a_list")
    if remeasurement_authorizations and history_policy != HISTORY_POLICY_LEGACY:
        raise ValueError("remeasurement_requires_pinned_legacy_history_policy")
    authorizations = []
    for entry in remeasurement_authorizations or []:
        required = {"request_sha256", "kind", "task", "R", "reason"}
        if (not scoped_execution or not isinstance(entry, dict) or not required <= set(entry)
                or set(entry) - required - {"S"}
                or not isinstance(entry["request_sha256"], str)
                or not isinstance(entry["kind"], str) or not isinstance(entry["task"], str)
                or entry["request_sha256"] not in blocked_hashes
                or entry["kind"] not in ("embedding", "rerank", *("llm:" + phase for phase in LLM_PHASES))
                or entry["task"] not in ids or type(entry["R"]) is not int or entry["R"] not in (0, 1)
                or ("S" in entry and entry["S"] is not None
                    and (type(entry["S"]) is not int or entry["S"] not in (0, 1)))
                or entry["reason"] != "user_authorized_separate_remeasurement"):
            raise ValueError("invalid_separate_remeasurement_authorization")
        clean = {key: entry[key] for key in sorted(entry)}
        for previous in authorizations:
            if (all(previous[key] == clean[key] for key in ("request_sha256", "kind", "task", "R"))
                    and ("S" not in previous or "S" not in clean or previous["S"] == clean["S"])):
                raise ValueError("overlapping_separate_remeasurement_authorizations")
        clean["authorization_id"] = digest(canonical([execution_id, clean]))
        authorizations.append(clean)
    consumed_authorizations = set()
    identity_scope = {"mode": "authorized_execution" if scoped_execution else "legacy_payload_guard",
                      "execution_id": execution_id,
                      "payload_hash_role": "content_fingerprint",
                      "history_policy": history_policy,
                      "historical_payload_matching_blocks_dispatch": history_policy == HISTORY_POLICY_LEGACY,
                      "historical_payload_guard_scope": ("unresolved_requests_only_no_task_blacklist"
                          if history_policy == HISTORY_POLICY_LEGACY else "audit_only_no_cross_execution_content_block")}
    historical_guard_info = {**historical_guard_info, "identity_scope": identity_scope,
                             "active_blocked_request_hashes": sorted(blocked_hashes),
                             "separate_remeasurement_authorizations": authorizations}
    admission_local = threading.local()
    postcheck_slots = {}
    limiter = None
    # Clone only this method's globals. Archived services retain their original
    # timeout/admission policy and no shared module is patched.
    original_request = frozen.ConcurrentServices.request
    request_globals = {**original_request.__globals__,
                       "TIMEOUTS": {kind: timeout_spec(kind) for kind in frozen.SERVICE_LIMITS},
                       "reserve_seconds": reserve_seconds}
    request_impl = FunctionType(original_request.__code__, request_globals,
                                original_request.__name__, original_request.__defaults__,
                                original_request.__closure__)
    request_impl.__kwdefaults__ = original_request.__kwdefaults__.copy()

    class SubmitReservedLedger(frozen.AtomicLedger):
        def __init__(self, path):
            super().__init__(path, caps)
            self.used = dict(initial_used)
            self._request_local = threading.local()
            self._submit_pending = set(pending)
            if phase_caps is not None:
                self.phase_caps = {name: dict(values) for name, values in phase_caps.items()}
                self.phase_used = {name: {charge: 0 for charge in values}
                                   for name, values in phase_caps.items()}

        def set_request_context(self, kind, context):
            self._request_local.kind = kind
            self._request_local.key = (context.get("task"), context.get("R"), context.get("S"))

        def check(self, charges):
            with self.lock:
                super().check(charges)
                if "llm_calls" not in charges:
                    return
                partition = self.request_partition()
                if partition is not None:
                    for charge, maximum in self.phase_caps[partition].items():
                        if self.phase_used[partition][charge] + charges[charge] > maximum:
                            raise BudgetError(f"phase_budget:{partition}:{charge}")
                key = getattr(self._request_local, "key", None)
                submit = getattr(self._request_local, "kind", None) == "llm:submit"
                remaining = len(self._submit_pending) - (submit and key in self._submit_pending)
                if self.used["llm_calls"] + charges["llm_calls"] + remaining > self.caps["llm_calls"]:
                    raise BudgetError("final_submit_call_reserve")
                if (self.used["llm_generation_reserved"] + charges["llm_generation_reserved"]
                        + remaining * OUTPUT_MAX_TOKENS > self.caps["llm_generation_reserved"]):
                    raise BudgetError("final_submit_generation_reserve")

        def commit(self, charges):
            with self.lock:
                super().commit(charges)
                partition = self.request_partition() if "llm_calls" in charges else None
                if partition is not None:
                    for charge in self.phase_used[partition]:
                        self.phase_used[partition][charge] += charges[charge]
                if getattr(self._request_local, "kind", None) == "llm:submit":
                    self._submit_pending.discard(getattr(self._request_local, "key", None))

        def request_partition(self):
            if phase_caps is None:
                return None
            kind = getattr(self._request_local, "kind", None)
            if kind in ("llm:analysis", "llm:submit"):
                return "solver"
            if kind in ("llm:semantic_check", "llm:plain_check"):
                return "checker"
            if kind in ("llm:semantic_review", "llm:plain_review"):
                return "review"
            raise StageStopped("unallocated_protected_LLM_partition")

        def partition_snapshot(self):
            if phase_caps is None:
                return None
            with self.lock:
                return {"caps": {name: dict(values) for name, values in self.phase_caps.items()},
                        "used": {name: dict(values) for name, values in self.phase_used.items()},
                        "every_physical_attempt_charged": True,
                        "borrowing_between_phases": False}

        def release_slot(self, key):
            with self.lock:
                self._submit_pending.discard(tuple(key))

    class RemeasurementDispatch:
        """Compose with original finite acquisition checks; consume under its lock."""

        def __init__(self, original, state):
            self.original, self.state = original, state

        def check(self, attempt):
            authorization = self.state.get("remeasurement_authorization")
            if authorization and (attempt != 0 or authorization["authorization_id"] in consumed_authorizations):
                raise ServiceError("remeasurement_authorization_consumed_no_dispatch")
            if self.original is not None:
                self.original.check(attempt)

        def commit(self, attempt):
            if self.original is not None:
                self.original.commit(attempt)
            authorization = self.state.get("remeasurement_authorization")
            if authorization:
                ledger.emit({"event": "remeasurement_exception_consumed", "execution_id": execution_id,
                    "call_id": self.state["call_id"], "attempt": attempt,
                    "logical_request_id": self.state["logical_request_id"],
                    "kind": self.state["kind"], "context": self.state["context"],
                    "request_sha256": self.state["request_sha256"], "authorization": authorization,
                    "reason": authorization["reason"], "consumed_at": "physical_reservation_transaction",
                    "automatic_retry_authorized": False})
                consumed_authorizations.add(authorization["authorization_id"])

    class LiteServices(keepalive.ConcurrentServices):
        final_cap = None if windowed_replies else OUTPUT_MAX_TOKENS
        MAX_TOKENS = {"analysis": None, "submit": final_cap,
                      **POSTCHECK_PHASE_CAPS, "semantic_check": checker_tokens,
                      "plain_check": checker_tokens, "plain_review": final_cap}

        def facade(self, **context):
            if scoped_execution:
                context = {**context, "execution_id": execution_id}
            return super().facade(**context)

        def _new_logical_request(self, kind, endpoint, payload, context):
            if not scoped_execution:
                return super()._new_logical_request(kind, endpoint, payload, context)
            with self.ledger.lock:
                if self._closed:
                    raise StageStopped("client_closed")
                self.ledger.next_call += 1
                call_id = self.ledger.next_call
                request_hash = digest(canonical(payload))
                logical_id = digest(canonical([execution_id, call_id]))
                state = getattr(admission_local, "state", None)
                if state is not None:
                    state.update(call_id=call_id, request_sha256=request_hash, logical_request_id=logical_id)
                try:
                    write_json(self.directory / f"requests/{call_id:04d}.json",
                               {"kind": kind, "payload": payload, "sha256": request_hash,
                                "endpoint": self.safe(endpoint), "context": context,
                                "identity_scope": "authorized_execution", "execution_id": execution_id,
                                "logical_request_id": logical_id})
                except Exception:
                    self.ledger.stopped = self.ledger.stopped or "request_record_write_failure"
                    raise StageStopped("request_record_write_failure") from None
                return call_id, request_hash

        def request(self, kind, base, endpoint, key, payload, charges, validate, *, context,
                    before_dispatch=None, response_check=None, deadline=None):
            if scoped_execution:
                context = {**context, "execution_id": execution_id}
            prior = getattr(admission_local, "state", None)
            admission_local.state = {"kind": kind, "context": context, "charges": charges, "deadline": deadline,
                                     "reservation": None, "observed": False, "remeasurement_authorization": None}
            try:
                adapter = self._clients[frozen.service_kind(kind)]
                with adapter.request_scope(kind, deadline, context):
                    return request_impl(self, kind, base, endpoint, key, payload, charges, validate,
                        context=context, before_dispatch=RemeasurementDispatch(before_dispatch, admission_local.state),
                        response_check=response_check, deadline=deadline)
            finally:
                admission_local.state = prior

        def _response_event(self, common, started, raw_record, raw_path, **extra):
            transport = self._clients[frozen.service_kind(common["kind"])].last_transport
            if transport is not None:
                extra["transport"] = transport
                extra["timeout_config"] = transport["effective_timeout"]
            state = getattr(admission_local, "state", None)
            if (limiter is not None and raw_record is not None and state is not None
                    and state["reservation"] is not None and not state["observed"]):
                service = frozen.service_kind(common["kind"])
                captured = self._clients[service].last_response or {}
                extra["response_headers"] = {key: self.safe(value) for key, value in captured.get("headers", {}).items()}
                extra["rate_limit_waited_seconds"] = state["reservation"].waited_seconds
                state["observed"] = True
                limiter.observe(service, state["reservation"], raw_record["http_status"],
                                captured.get("headers", {}), {"usage": raw_record.get("usage")})
            return super()._response_event(common, started, raw_record, raw_path, **extra)

        def snapshot(self):
            result = {**super().snapshot(), "identity_scope": identity_scope,
                      "transport_policy": {kind: timeout_spec(kind) for kind in frozen.SERVICE_LIMITS}}
            if protect_solver_budget:
                result["budget_partitions"] = self.ledger.partition_snapshot()
            if authorizations:
                result["separate_remeasurement_exceptions"] = {"registered": len(authorizations),
                    "consumed": len(consumed_authorizations), "remaining": len(authorizations) - len(consumed_authorizations)}
            if limiter is not None:
                result["rate_limits"] = limiter.snapshot()
            return result

        def llm(self, phase, messages, max_tokens, context, deadline=None):
            if phase == "reader":
                raise StageStopped("lite_has_no_model_reader")
            if (phase not in self.MAX_TOKENS or max_tokens != self.MAX_TOKENS[phase]
                    or (max_tokens is not None and type(max_tokens) is not int)):
                raise StageStopped("llm_output_max_tokens_changed")
            if phase == "analysis" and (type(context.get("step")) is not int or
                                        context["step"] not in (0, 1, 2)):
                raise StageStopped("unallocated_analysis_step")
            if phase == "analysis":
                max_tokens = options.analysis_max_tokens
            windowed_reply = windowed_replies and phase in FINAL_REPLY_PHASES
            reservation = OUTPUT_MAX_TOKENS if windowed_reply else max_tokens
            estimate = options.analysis_estimated_tokens if phase == "analysis" else reservation
            context = {**context, "phase": phase}
            payload = chat_payload(self.config, messages, max_tokens)
            final_answer = phase == "submit" or phase.endswith("_review")
            if windowed_reply:
                request_final_reply_tokens(payload, self.config)
            elif final_answer and urlsplit(self.config["MODEL_BASE_URL"]).hostname == "api.deepseek.com":
                payload["logprobs"] = True
            ref = self.count(canonical(payload))
            context = {**context, "request_reference_tokens": ref,
                       "local_input_limit": self.input_reference_limit, "requested_output_tokens": max_tokens,
                       "estimated_output_tokens": estimate}
            optional = phase in POSTCHECK_PHASE_CAPS
            if optional:
                mode = context.get("postcheck_mode")
                selected_checker_tokens = context.get("postcheck_max_tokens", checker_tokens)
                if type(selected_checker_tokens) is not int or selected_checker_tokens != checker_tokens:
                    raise StageStopped("postcheck_max_tokens_changed")
                allowed = POSTCHECK_MODE_PHASES.get(mode, ()) if isinstance(mode, str) else ()
                if (phase not in allowed or context.get("task") not in ids
                        or type(context.get("R")) is not int or context["R"] not in (0, 1)
                        or type(context.get("S")) is not int
                        or context["S"] not in ((0, 1) if postcheck_s0 else (1,))
                        or context.get("step") != phase):
                    raise StageStopped("unallocated_postcheck_stage")
                slot = (context["task"], context["R"], context["S"])
                with self.ledger.lock:
                    state = postcheck_slots.setdefault(slot, {"mode": mode, "checker_tokens": checker_tokens,
                                                              "started": set(), "completed": set()})
                    if state["mode"] != mode:
                        raise StageStopped("postcheck_mode_changed")
                    if state["checker_tokens"] != selected_checker_tokens:
                        raise StageStopped("postcheck_max_tokens_changed")
                    if phase in state["started"]:
                        raise StageStopped("postcheck_stage_already_consumed")
                    if phase.endswith("review") and allowed[0] not in state["completed"]:
                        raise StageStopped("postcheck_review_requires_completed_check")
                    # One logical call consumes this stage. Existing safe HTTP
                    # retries remain inside request(), charged to the same cap.
                    state["started"].add(phase)
            received = {}

            def validate(body):
                if len(body["choices"]) != 1 or not isinstance(body["choices"][0]["message"].get("content"), str):
                    raise ServiceError("llm_response_envelope_malformed")
                return body

            def check_generation(body, common):
                completion, capped_tokens = output_usage(body, options.output_cap_scope)
                exceeded = capped_tokens is not None and max_tokens is not None and capped_tokens > max_tokens
                cap_check = "violation" if exceeded else ("within_limit" if capped_tokens is not None else "unknown")
                if max_tokens is None:
                    cap_check = "not_applicable"
                received.update(common, completion_tokens=completion, exceeded_output_cap=exceeded)
                self.ledger.emit({"event": "generation_usage", **common,
                    "completion_tokens": completion, "capped_output_tokens": capped_tokens,
                    "usage_status": "known" if completion is not None else "unknown",
                    "unknown_reason": None if completion is not None else "completion_tokens_missing_or_invalid",
                    "requested_max_tokens": max_tokens, "cap_check": cap_check})
                if exceeded and not final_answer:
                    raise StageStopped("provider_generation_cap_violation")

            # Keep the frozen HTTP path: same dispatch protection, durable raw
            # capture, usage accounting and technical retry policy.
            # The reply window is an admission estimate. The provider reports
            # actual usage, including tokens generated past the window.
            body = self.request("llm:" + phase, self.config["MODEL_BASE_URL"], "/chat/completions",
                self.config["MODEL_API_KEY"], payload,
                {"llm_calls": 1, "llm_generation_reserved": reservation or 0, "llm_ref": ref}, validate,
                context=context, response_check=check_generation, deadline=deadline)
            choice = body["choices"][0]
            finish = choice.get("finish_reason")
            text = choice["message"]["content"]
            if final_answer and finish in ("stop", "length"):
                prefix = final_reply_prefix(body, OUTPUT_MAX_TOKENS, self.config) if windowed_reply else None
                text, quality = final_content(choice, OUTPUT_MAX_TOKENS,
                                              exceeded=received["exceeded_output_cap"], reply_prefix=prefix)
                self.ledger.emit({"event": "final_output_quality", **received, **quality})
                if quality["truncated"]:
                    self.ledger.emit({"event": "final_output_truncated", **received,
                                      "finish_reason": finish, "requested_max_tokens": max_tokens,
                                      "boundary": quality["boundary"],
                                      **({"reply_window_tokens": OUTPUT_MAX_TOKENS} if windowed_reply else {})})
            elif (phase == "analysis" or optional) and finish == "length":
                raw_path = f"responses/{received['call_id']:04d}-{received['attempt']}.raw.json"
                if not (self.directory / raw_path).is_file():
                    # This is not an admissible downgrade without saved bytes.
                    raise StageStopped("analysis_truncation_without_saved_raw_response")
                details = {"finish_reason": finish, "raw_response": raw_path,
                           "saved_raw_response": True, "requested_max_tokens": max_tokens,
                           "completion_tokens": received["completion_tokens"]}
                self.ledger.emit({"event": "postcheck_truncated" if optional else "analysis_truncated",
                                  **received, **details,
                                  "status": "known_failure_discarded_plan",
                                  "continuation": "preserve_candidate_no_intervention" if optional else "reserved_final_only",
                                  "retry": False})
                return AnalysisTruncated(choice["message"]["content"], details)
            elif finish != "stop":
                raise ServiceError("llm_finish:" + str(finish))
            if optional:
                with self.ledger.lock:
                    state["completed"].add(phase)
            return text

    directory = Path(directory)
    if scoped_execution:
        if any(item.get("same_local_process_alive_now") is True
               for item in historical_guard_info.get("local_clients", [])):
            raise ServiceError("prior_local_client_still_active")
        if any((directory / name).exists() for name in ("execution_identity.json", "calls.jsonl", "requests")):
            raise ServiceError("existing_execution_no_automatic_redispatch")
        if _execution_id_consumed(execution_id, directory, history_runs, historical_guard_info):
            raise ServiceError("execution_id_already_consumed_no_automatic_redispatch")
        # Consume the directory before constructing a ledger/client. Even a
        # crash before the first HTTP cannot silently reopen this execution.
        directory.mkdir(parents=True, exist_ok=True)
        try:
            with (directory / "execution_identity.json").open("x", encoding="utf-8") as out:
                out.write(canonical({**identity_scope, "created_unix": time.time(),
                                     "directory": str(directory.resolve())}) + "\n")
                out.flush()
                os.fsync(out.fileno())
        except FileExistsError:
            raise ServiceError("existing_execution_no_automatic_redispatch") from None
    ledger = SubmitReservedLedger(directory / "calls.jsonl")
    if budget_used is not None:
        ledger.emit({"event": "checkpoint_budget_carried", "used": initial_used,
                     "caps": caps, "pending_final_slots": len(pending)})
    if rate_limits is not None:
        from .rate_limit import SharedRateLimiter
        if set(rate_limits) != set(frozen.SERVICE_LIMITS):
            raise ValueError("rate_limits_require_embedding_rerank_llm")
        limiter = SharedRateLimiter(rate_limits, emit=ledger.emit)

    def guard(kind, endpoint, payload, context):
        if kind == "llm:reader":
            raise StageStopped("lite_has_no_model_reader")
        if context.get("step") in POSTCHECK_PHASE_CAPS and kind in ("embedding", "rerank"):
            raise StageStopped("postcheck_acquisition_disabled")
        request_hash = digest(canonical(payload))
        admission_local.state["remeasurement_authorization"] = None
        if request_hash in blocked_hashes:
            matching = [entry for entry in authorizations if entry["request_sha256"] == request_hash
                        and entry["kind"] == kind and entry["task"] == context.get("task")
                        and entry["R"] == context.get("R")
                        and ("S" not in entry or entry["S"] == context.get("S"))]
            if not matching:
                raise ServiceError("prior_unknown_payload_forbidden_no_dispatch")
            if matching[0]["authorization_id"] in consumed_authorizations:
                raise ServiceError("remeasurement_authorization_consumed_no_dispatch")
            admission_local.state["remeasurement_authorization"] = matching[0]
        if context.get("task") not in ids or type(context.get("R")) is not int or context["R"] not in (0, 1):
            raise StageStopped("unallocated_task_R")
        s = context.get("S")
        if s is not None and (type(s) is not int or s not in (0, 1)):
            raise StageStopped("unallocated_S")
        if kind.startswith("llm:") and (type(s) is not int or s not in (0, 1)):
            raise StageStopped("llm_requires_allocated_S")
        if extra_check is not None:
            extra_check(kind, endpoint, payload, context)
        ledger.set_request_context(kind, context)
        if limiter is not None:
            from .rate_limit import RateLimitCapacityError, RateLimitDeadlineError
            state = admission_local.state
            service = frozen.service_kind(kind)
            estimate = sum(value for key, value in state["charges"].items() if key.endswith("_ref"))
            estimate += context.get("estimated_output_tokens", 0) or 0

            def check_admission():
                # Called while holding the limiter's condition. Do not acquire
                # ledger.lock here: raw-response observations can hold it.
                if hub.ledger.stopped:
                    raise StageStopped(hub.ledger.stopped)
                if hub._closed:
                    raise StageStopped("client_closed")
                if extra_check is not None:
                    extra_check(kind, endpoint, payload, context)

            try:
                state["reservation"] = limiter.acquire(service, estimate,
                    deadline=state["deadline"], reserve_seconds=reserve_seconds(kind),
                    check=check_admission)
                state["observed"] = False
            except (RateLimitCapacityError, RateLimitDeadlineError) as exc:
                raise BudgetError(str(exc)) from None

    hub = LiteServices(config,
                       ledger, tokens if tokens is not None else CachedReferenceTokens(), directory,
                       input_reference_limit=input_reference_limit, max_in_flight=max_in_flight,
                       dispatch_check=guard, client=client)
    hub.isolate_local_transport = isolate_local_transport and options.provider == "local"
    deadline_clients = {}
    for kind, current in hub._clients.items():
        if id(current) not in deadline_clients:
            deadline_clients[id(current)] = DeadlineClient(
                current, require_socket_deadline=client is None, long_rerank_timeouts=long_rerank_timeouts)
        hub._clients[kind] = deadline_clients[id(current)]
    hub.client = hub._clients["llm"]
    if rate_limits is not None:
        from .rate_limit import ResponseHeadersClient
        wrappers = {}
        for service, current in hub._clients.items():
            if id(current) not in wrappers:
                wrappers[id(current)] = ResponseHeadersClient(current)
            hub._clients[service] = wrappers[id(current)]
        hub.client = hub._clients["llm"]
    hub.rate_limiter = limiter
    hub.unknown_request_hashes = unknown_hashes
    hub.blocked_request_hashes = blocked_hashes
    hub.historical_unknown_request_hashes = unknown_hashes
    hub.identity_scope = identity_scope
    hub.historical_guard_info = historical_guard_info
    return hub
