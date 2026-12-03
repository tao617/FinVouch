"""Use the existing 015 retrieval/agent/calculator with a private lite protocol.

Only a private function namespace is adapted. No archive file, globally imported
015 module, service guard, budget, result, or historical request is modified.
"""
from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import threading
from types import FunctionType, ModuleType

from . import protocol

_LOCK = threading.Lock()
_RUNTIME = None


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def adapt(base: ModuleType, *, evidence_tokens=16384) -> ModuleType:
    """Clone module-owned function globals once, before starting any workers."""
    if evidence_tokens is not None and (type(evidence_tokens) is not int or evidence_tokens not in (16384, 32768)):
        raise ValueError("baseline016_evidence_tokens_must_be_16384_or_32768")
    lite = ModuleType("research_lite_agent_016")
    namespace = dict(vars(base))
    for name, value in tuple(namespace.items()):
        if isinstance(value, FunctionType) and value.__globals__ is vars(base):
            cloned = FunctionType(value.__code__, namespace, value.__name__, value.__defaults__, value.__closure__)
            cloned.__kwdefaults__ = value.__kwdefaults__
            namespace[name] = cloned

    # Cloned snapshot functions resolve this private cap, never archived globals.
    namespace["MAX_EVIDENCE_TOKENS"] = evidence_tokens

    def split_claims(task, service, prompts=None, artifact_sink=None):
        statement = task.statement
        if not isinstance(statement, str) or not statement.strip():
            raise ValueError("statement_required")
        result = {"claims": [{"id": "c_root", "text": statement, "start": 0, "end": len(statement),
                              "origin": "program_original_statement"}],
                  "diagnostics": [], "statement_sha256": base.digest(statement)}
        base.emit(artifact_sink, "claims", result)
        return result

    def recent_findings(history):
        result = []
        for row in history[-2:]:
            finding = {key: row[key] for key in ("analysis", "semantic_check", "request_delivery") if key in row}
            rejected = [item for item in row.get("_program", {}).get("request_decisions", [])
                        if item.get("status") == "rejected"]
            if rejected:
                finding["rejected_tools"] = rejected
            failure = row.get("_program", {}).get("analysis_failure")
            if failure:
                finding["analysis_failure"] = failure
            result.append(finding)
        return result

    def step_messages(statement, claims, pack, s, history, tools, limits):
        view = {"statement": statement, "sources": pack["sources"], "display_sha256": pack["display_sha256"]}
        # Exact references remain necessary for executable calculator operands,
        # but no references are required for every word/number of the explanation.
        calculator = {"plan_schema": base.semantic_v13.CALC_SCHEMA,
                      "operators": base.operator_contracts(),
                      "operands": json.loads(base.semantic_v13.selector_inventory(base.catalog(view)))}
        recent = recent_findings(history)
        content = "\n".join((protocol.S1 if s == 1 else protocol.S0, protocol.STEP,
            "STATEMENT\n" + statement, "EVIDENCE\n" + pack["model_display"],
            "TOOLS\n" + _json(calculator), "LIMITS\n" + _json(limits),
            "RECENT_FINDINGS\n" + _json(recent), "EXECUTED_RESULTS\n" + _json(tools)))
        return [{"role": "system", "content": protocol.SYSTEM}, {"role": "user", "content": content}]

    def submit_messages(statement, pack, state, computation):
        recent = recent_findings(state.get("history", []))
        outputs = [{key: item[key] for key in ("id", "status", "value", "error") if key in item}
                   for item in computation.get("outputs", [])]
        errors = [{"step": item["step"], "errors": item.get("contract_errors", [])}
                  for item in computation.get("steps", []) if item.get("contract_errors")]
        content = "\n".join((protocol.FINAL, "STATEMENT\n" + statement,
            "EVIDENCE\n" + pack["model_display"], "RECENT_FINDINGS\n" + _json(recent),
            "EXECUTED_RESULTS\n" + _json(outputs), "TOOL_ERRORS\n" + _json(errors)))
        return [{"role": "system", "content": protocol.SYSTEM}, {"role": "user", "content": content}]

    execute_original = base.execute_bounded

    def execute_bounded(*args, **kwargs):
        try:
            return execute_original(*args, **kwargs)
        except (ValueError, TypeError) as exc:
            # Optional malformed/over-budget plans do not delete an otherwise
            # usable final judgment. Service-level StageStopped is NOT caught.
            warning = protocol.diagnostic("calculation_rejected", error_type=type(exc).__name__, reason=str(exc))
            return None, {"outputs": [], "nodes": [], "operation_units": 0, "status": "error"}, [warning]

    namespace.update(STEP_CAPS=protocol.ANALYSIS_CAPS,
                     build_step_messages=step_messages, build_submit_messages=submit_messages,
                     split_claims=split_claims, execute_bounded=execute_bounded,
                     parse_object=protocol.parse_object, validate_step=protocol.validate_step,
                     normalize_submission=protocol.normalize_submission,
                     validate_submission=protocol.validate_submission)
    solve_original = namespace["solve_agent"]

    class OutputBudgetService:
        """Use the lite cap at the old controller's hardcoded submit boundary."""

        def __init__(self, service):
            self.service = service

        def __getattr__(self, name):
            return getattr(self.service, name)

        def llm(self, phase, messages, max_tokens, context=None):
            if phase in ("analysis", "submit"):
                max_tokens = protocol.OUTPUT_MAX_TOKENS
            return self.service.llm(phase, messages, max_tokens, context)

    def solve_agent(task, seed, s, retriever, service, prompts=None, claims=None, artifact_sink=None):
        if type(s) is not int or s not in (0, 1):
            raise ValueError("invalid_S_condition")
        # Always retain the full original root; caller-supplied child decompositions
        # are not imported from historical experiments.
        claims = split_claims(task, service) if claims is None else claims
        if not any(x.get("id") == "c_root" and x.get("text") == task.statement for x in claims["claims"]):
            raise ValueError("complete_original_root_required")

        def sink(event, payload):
            if event == "assembled":
                payload = {**payload, "interface_version": 16, "research_mode": "lite"}
            base.emit(artifact_sink, event, payload)

        result = solve_original(task, deepcopy(seed), s, retriever,
                                OutputBudgetService(service), prompts, claims, sink)
        result.update(interface_version=16, research_mode="lite")
        return result

    def candidate_prompts():
        return {"version": 16, "mode": "research_lite", "system": protocol.SYSTEM,
                "S0": protocol.S0, "S1": protocol.S1, "step": protocol.STEP,
                "submit": protocol.FINAL, "reader": "program_original_statement_no_model_call"}

    namespace.update(solve_agent=solve_agent, candidate_prompts=candidate_prompts)
    lite.__dict__.update(namespace)
    lite.__name__ = "research_lite_agent_016"
    return lite


def load_runtime(*, evidence_tokens=16384) -> ModuleType:
    """Select this baseline through the shared checkout dependency loader."""
    from ..runtime import load_runtime as load_profile_runtime
    return load_profile_runtime(profile="baseline016", evidence_tokens=evidence_tokens)
