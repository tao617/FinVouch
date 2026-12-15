"""Sparse, fallible claim/evidence alignment inside the existing solver rounds.

Only physical references and explicit calculator input identities are checked.
Model statuses never certify financial meaning, select a label, or by themselves
disable arithmetic. This module cannot read a report, acquire evidence, or call
a service. The caller controls whether its optional plan gate is applied.
"""
from __future__ import annotations

from copy import deepcopy
import json

from . import references as verification


DIMENSIONS = ("entity", "metric", "period", "unit_scope", "relation")
STATUSES = ("matched", "conflict", "unresolved", "not_applicable")
RESOLUTIONS = ("pending", "resolved", "not_resolvable_from_current_evidence")
MAX_TEXT = 240
MAX_REFERENCES = 3
MAX_BINDINGS = 16
MAX_CALCULATIONS = 2
MAX_DIAGNOSTICS = 32
MAX_INPUT_CHARACTERS = 16000
MAX_FEEDBACK_CHARACTERS = 2600


def _text(value, maximum=MAX_TEXT):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= maximum


def _version(view):
    return {"display_sha256": view.get("display_sha256"),
            "snapshot_sha256": view.get("snapshot_sha256", view.get("freeze_sha256"))}


def _sources(view):
    # Authentication of the pack belongs to the controller. The narrower
    # reference checker below can see only the actual delivered source list.
    return {source["source_id"]: source for source in verification._sources(view)}


def _physical_fragment(identity, view, fragments, sources):
    """Resolve a number selector against delivered text, never the full report."""
    item = fragments.get(identity) if isinstance(fragments, dict) else None
    if (not isinstance(item, dict) or item.get("kind") != "number"
            or not isinstance(item.get("ref"), dict)
            or not _text(item.get("text"), 256)):
        return None
    reference = deepcopy(item["ref"])
    reference["quote"] = item["text"]
    if reference.get("source_id") == "claim":
        statement = view.get("statement")
        if not isinstance(statement, str):
            return None
        claim = {"source_id": "claim", "text": statement, "locator": {}}
        located = verification._locate_reference(reference, {"claim": claim})
        kind = "claim_literal"
    else:
        located = verification._locate_reference(reference, sources)
        kind = "report_literal"
    if located is None:
        return None
    return {"fragment_id": identity, "kind": kind, "reference": located}


def normalize_alignment(raw, view, fragments, previous=None, *, step=0,
                        requests=(), computation=None):
    """Return current interpretations plus an append-only local audit history.

    ``raw`` is the optional alignment object, not the whole analysis response.
    Each dimension may contain status, claim, evidence, references, critical,
    resolution, request_indices and calculations. Optional top-level bindings
    are {leaf_id, fragment_id} assertions for the *current* proposed plan only.
    Requests are associated by their original list index; none are generated or
    authorized here. Missing/malformed optional annotations never lose a label.
    """
    diagnostics = []

    def diagnose(code, **details):
        if len(diagnostics) < MAX_DIAGNOSTICS:
            diagnostics.append({"code": code, **details})

    version = _version(view)
    current = deepcopy(previous.get("current", {})) if isinstance(previous, dict) else {}
    history = deepcopy(previous.get("history", [])) if isinstance(previous, dict) else []
    # The controller owns previous state. Reevaluate rather than silently
    # treating an earlier interpretation as current after a delivery change.
    for record in current.values():
        record["stale"] = record.get("evidence_version") != version
    state = {"current": current, "history": history, "bindings": [],
             "binding_contract_valid": True, "evidence_version": version,
             "step": step, "physical_provenance_only": True,
             "semantic_interpretations_verified": False}
    updates = {}
    try:
        sources = _sources(view)
    except (ValueError, TypeError, RecursionError):
        sources = {}
        diagnose("alignment_invalid_delivered_sources")
    value = raw
    if raw is not None:
        try:
            if (not isinstance(raw, dict)
                    or len(json.dumps(raw, ensure_ascii=False, allow_nan=False)) > MAX_INPUT_CHARACTERS):
                raise ValueError("alignment_object_size")
        except (ValueError, TypeError, RecursionError):
            value = None
            diagnose("alignment_invalid_object")
    if isinstance(value, dict):
        unknown = set(value) - set(DIMENSIONS) - {"bindings"}
        if unknown:
            diagnose("alignment_unknown_fields")
        try:
            actual = {item["id"]: item["value"] for item in
                      verification.successful_outputs(computation or {})}
        except (ValueError, TypeError, RecursionError):
            actual = {}
            diagnose("alignment_invalid_actual_computation")
        for dimension in DIMENSIONS:
            if dimension not in value:
                continue
            supplied = value[dimension]
            if not isinstance(supplied, dict) or supplied.get("status") not in STATUSES:
                diagnose("alignment_invalid_dimension", dimension=dimension)
                continue
            record = {"status": supplied["status"], "step": step,
                      "evidence_version": deepcopy(version), "stale": False,
                      "references": [], "physical_verified": False,
                      "calculations": [], "request_indices": []}
            for field in ("claim", "evidence"):
                if field in supplied:
                    if _text(supplied[field]):
                        record[field] = supplied[field]
                    else:
                        diagnose("alignment_invalid_text", dimension=dimension, field=field)
            if "critical" in supplied:
                if type(supplied["critical"]) is bool:
                    record["critical"] = supplied["critical"]
                else:
                    diagnose("alignment_invalid_critical", dimension=dimension)
            if "resolution" in supplied:
                if supplied["resolution"] in RESOLUTIONS:
                    record["resolution"] = supplied["resolution"]
                else:
                    diagnose("alignment_invalid_resolution", dimension=dimension)
            refs = supplied.get("references", [])
            if not isinstance(refs, list) or len(refs) > MAX_REFERENCES:
                diagnose("alignment_reference_limit", dimension=dimension)
            else:
                checked = [verification._locate_reference(ref, sources) for ref in refs]
                record["references"] = [ref for ref in checked if ref is not None]
                record["physical_verified"] = bool(checked) and all(ref is not None for ref in checked)
                record["invalid_reference_count"] = sum(ref is None for ref in checked)
                if record["invalid_reference_count"]:
                    diagnose("alignment_unlocatable_reference", dimension=dimension)
            if record["status"] in ("matched", "conflict") and not record["physical_verified"]:
                diagnose("alignment_interpretation_without_located_basis", dimension=dimension)
            calculations = supplied.get("calculations", [])
            if not isinstance(calculations, list) or len(calculations) > MAX_CALCULATIONS:
                diagnose("alignment_calculation_limit", dimension=dimension)
            else:
                for calc in calculations:
                    if (isinstance(calc, dict) and set(calc) == {"id", "value"}
                            and isinstance(calc["id"], str) and calc["id"] in actual
                            and type(calc["value"]) is type(actual[calc["id"]])
                            and calc["value"] == actual[calc["id"]]):
                        record["calculations"].append(deepcopy(calc))
                    else:
                        diagnose("alignment_unmatched_calculation", dimension=dimension)
            indices = supplied.get("request_indices", [])
            if (not isinstance(indices, list) or len(indices) > 3
                    or not isinstance(requests, (list, tuple))):
                diagnose("alignment_invalid_request_indices", dimension=dimension)
            else:
                for index in indices:
                    if (type(index) is int and 0 <= index < len(requests)
                            and isinstance(requests[index], dict)
                            and requests[index].get("kind") in ("query", "read")):
                        if index not in record["request_indices"]:
                            record["request_indices"].append(index)
                    else:
                        diagnose("alignment_unlinked_request", dimension=dimension)
            current[dimension] = record
            updates[dimension] = deepcopy(record)
        if "bindings" in value:
            supplied = value["bindings"]
            if not isinstance(supplied, list) or len(supplied) > MAX_BINDINGS:
                state["binding_contract_valid"] = False
                diagnose("alignment_binding_limit")
            else:
                seen = set()
                for binding in supplied:
                    valid_shape = (isinstance(binding, dict) and set(binding) == {"leaf_id", "fragment_id"}
                                   and _text(binding.get("leaf_id"), 128)
                                   and _text(binding.get("fragment_id"), 128))
                    if not valid_shape:
                        state["binding_contract_valid"] = False
                        diagnose("alignment_invalid_binding")
                        continue
                    identity = binding["leaf_id"]
                    physical = _physical_fragment(binding["fragment_id"], view, fragments, sources)
                    normalized = {**deepcopy(binding), "physical_verified": physical is not None,
                                  "evidence_version": deepcopy(version)}
                    if physical is not None:
                        normalized.update(physical)
                    state["bindings"].append(normalized)
                    if identity in seen:
                        state["binding_contract_valid"] = False
                        diagnose("alignment_duplicate_binding", leaf_id=identity)
                    seen.add(identity)
                    if physical is None:
                        diagnose("alignment_binding_not_visible_number", leaf_id=identity)
    # Even omitted/malformed updates record the actual evidence version used.
    # Normal solver execution has at most three rounds; full logs are kept in
    # artifacts while feedback below presents only a small view of this state.
    history.append({"step": step, "evidence_version": deepcopy(version),
                    "updates": updates, "bindings": deepcopy(state["bindings"]),
                    "diagnostics": deepcopy(diagnostics)})
    return state, diagnostics


def gate_plan(plan, state, view, fragments):
    """Reject explicit physical binding contradictions, never semantic statuses.

    The caller invokes this only in control mode. Missing alignment/bindings
    preserves the common calculator. The complete plan is rejected on an
    explicit inconsistency so a formula is never silently rewritten. Periods
    can differ by operand role and units can have an explicit conversion: no
    entity/period/unit strings are compared or treated as executable truth.
    """
    if plan is None or not isinstance(state, dict):
        return plan, []
    diagnostics = []

    def reject(code, **details):
        if len(diagnostics) < MAX_DIAGNOSTICS:
            diagnostics.append({"code": code, **details})

    if not state.get("binding_contract_valid", True):
        reject("alignment_plan_binding_contract_invalid")
    bindings = state.get("bindings", [])
    if not bindings:
        return (None if diagnostics else plan), diagnostics
    if state.get("evidence_version") != _version(view):
        reject("alignment_plan_stale_binding")
    if not isinstance(plan, dict) or not isinstance(plan.get("leaves", []), list):
        # Ordinary malformed plans still belong to the common compiler.
        return (None if diagnostics else plan), diagnostics
    leaves = {}
    for leaf in plan.get("leaves", []):
        if isinstance(leaf, dict) and isinstance(leaf.get("id"), str):
            leaves.setdefault(leaf["id"], []).append(leaf)
    try:
        sources = _sources(view)
    except (ValueError, TypeError, RecursionError):
        sources = {}
    for binding in bindings:
        identity = binding["leaf_id"]
        candidates = leaves.get(identity, [])
        if len(candidates) != 1:
            reject("alignment_plan_binding_leaf_missing_or_duplicate", leaf_id=identity)
            continue
        leaf = candidates[0]
        physical = _physical_fragment(binding["fragment_id"], view, fragments, sources)
        if physical is None or not binding.get("physical_verified"):
            reject("alignment_plan_binding_not_visible_number", leaf_id=identity)
        elif (leaf.get("fragment_id") != binding["fragment_id"]
              or leaf.get("kind") != physical["kind"]
              or binding.get("reference") != physical["reference"]):
            reject("alignment_plan_operand_binding_mismatch", leaf_id=identity)
    return (None if diagnostics else plan), diagnostics


def prioritize_requests(requests, original_indices, state, *, step, r, mode):
    """Stably prioritize already admitted requests linked to current gaps.

    The caller supplies only requests admitted by the original normalizer and
    their original response indices. This changes scheduling within that list,
    never tool permission, request contents, limits, or source visibility.
    A physically located model interpretation remains fallible; prioritizing
    its question is not an assertion that its proposed conflict is true.
    """
    trace = {"mode": mode, "step": step, "r_condition": r,
             "reordered": False, "prioritized_original_indices": [],
             "reason": "routing_not_enabled_or_invalid_admitted_mapping",
             "semantic_interpretations_verified": False}
    if (r != 1 or mode != "control" or not isinstance(state, dict)
            or not isinstance(requests, list) or not isinstance(original_indices, list)
            or len(requests) != len(original_indices)
            or any(type(index) is not int for index in original_indices)):
        return requests, original_indices, trace
    priorities = set()
    dimensions = []
    for dimension in DIMENSIONS:
        record = state.get("current", {}).get(dimension)
        if (not isinstance(record, dict) or record.get("step") != step
                or record.get("critical") is not True
                or record.get("status") not in ("conflict", "unresolved")
                or record.get("physical_verified") is not True or record.get("stale") is not False):
            continue
        linked = {index for index in record.get("request_indices", []) if type(index) is int}
        if linked:
            priorities.update(linked)
            dimensions.append(dimension)
    order = sorted(range(len(requests)), key=lambda index: original_indices[index] not in priorities)
    trace.update(reordered=order != list(range(len(requests))), dimensions=dimensions,
                 reason="current_located_critical_gap_links" if priorities else "no_current_located_critical_gap_links",
                 prioritized_original_indices=[original_indices[index] for index in order
                                               if original_indices[index] in priorities],
                 original_indices_before=list(original_indices),
                 original_indices_after=[original_indices[index] for index in order])
    return [requests[index] for index in order], [original_indices[index] for index in order], trace


def feedback(state, view=None):
    """Bounded model feedback; full findings remain in the artifact state."""
    if not isinstance(state, dict):
        return {"semantic_interpretations_verified": False, "current": {}}
    result = {"semantic_interpretations_verified": False,
              "physical_checks_do_not_certify_meaning": True, "current": {}}
    for dimension in DIMENSIONS:
        record = state.get("current", {}).get(dimension)
        if not isinstance(record, dict):
            continue
        brief = {key: deepcopy(record[key]) for key in
                 ("status", "critical", "resolution", "physical_verified", "stale") if key in record}
        brief["evaluated_step"] = record.get("step")
        if view is not None:
            brief["stale"] = record.get("evidence_version") != _version(view)
        for key in ("claim", "evidence"):
            if key in record:
                brief[key] = record[key][:80]
        brief["sources"] = list(dict.fromkeys(ref["source_id"] for ref in record.get("references", [])))
        if record.get("request_indices"):
            brief["request_link"] = {"step": record.get("step"),
                                     "indices": deepcopy(record["request_indices"])}
        result["current"][dimension] = brief
    changes = []
    previous = {}
    for row in state.get("history", []):
        for dimension, record in row.get("updates", {}).items():
            before = previous.get(dimension)
            if before is not None and before != record["status"]:
                changes.append({"field": dimension, "from": before, "to": record["status"], "step": row["step"]})
            previous[dimension] = record["status"]
    if changes:
        result["recent_changes"] = changes[-3:]
    errors = state.get("history", [])[-1].get("diagnostics", []) if state.get("history") else []
    if errors:
        result["diagnostic_codes"] = list(dict.fromkeys(item["code"] for item in errors))[:6]
    # Tiny budgets should retain status and uncertainty before prose or a long
    # source identity. Trimming this view never truncates the stored audit log.
    def size():
        return len(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    if size() > MAX_FEEDBACK_CHARACTERS:
        for brief in result["current"].values():
            for key in ("claim", "evidence", "sources", "request_link"):
                brief.pop(key, None)
        result.pop("recent_changes", None)
    return result
