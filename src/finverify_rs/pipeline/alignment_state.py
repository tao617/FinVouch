"""029 model-envelope diagnostics and canonical flow over029 isolated physical checks.

No alias guessing, prose extraction, invented alignment status or label gating.
"""
from copy import deepcopy
import json

from . import grounding as physical

DIMENSIONS = physical.DIMENSIONS
MAX_FEEDBACK_CHARACTERS = 1800
strip_grounding = physical.strip_grounding
gate_plan = physical.gate_plan
prioritize_requests = physical.prioritize_requests
locate_selector = physical.locate_selector


def extract_alignment(response):
    """Read only explicit structured locations; top level has precedence."""
    diagnostics = []
    if not isinstance(response, dict):
        return None, [{"code": "alignment029_response_not_object", "affects_binary_delivery": False}]
    nested = response.get("analysis")
    nested_present = isinstance(nested, dict) and "alignment" in nested
    if "alignment" in response:
        value = deepcopy(response["alignment"])
        if nested_present and nested["alignment"] != value:
            diagnostics.append({"code": "alignment029_conflicting_alignment_locations",
                                "selected": "top_level", "affects_binary_delivery": False})
    elif nested_present:
        value = deepcopy(nested["alignment"])
        diagnostics.append({"code": "alignment029_nested_alignment_accepted",
                            "location": "analysis.alignment", "preferred": "top_level"})
    else:
        return None, [{"code": "alignment029_missing_alignment", "expected": "top_level_object",
                       "affects_binary_delivery": False}]
    if not isinstance(value, dict):
        diagnostics.append({"code": "alignment029_alignment_not_object", "affects_binary_delivery": False})
    return value, diagnostics


def normalize_alignment(raw, view, fragments, previous=None, *, step=0, requests=(),
                        computation=None, plan=None, request_decisions=(),
                        response=None, phase="analysis", request_namespace=None):
    """Preserve missing/empty/model-update distinctions without inventing facts."""
    if phase not in ("analysis", "final"):
        raise ValueError("aligned029_unknown_response_phase")
    if type(step) is not int or step < 0:
        raise ValueError("aligned029_requires_integer_step")
    if response is not None:
        value, diagnostics = extract_alignment(response)
        location = ("top_level" if isinstance(response, dict) and "alignment" in response else
                    "analysis.alignment" if isinstance(response, dict) and isinstance(response.get("analysis"), dict)
                    and "alignment" in response["analysis"] else "missing")
    else:
        value, diagnostics = extract_alignment({"alignment": raw} if raw is not None else {})
        location = "supplied_alignment" if raw is not None else "missing"
    status = "missing" if location == "missing" else "invalid" if not isinstance(value, dict) else "declared" if value else "empty_delta"
    if status == "empty_delta" and not (isinstance(previous, dict) and previous.get("current")):
        status = "empty_without_prior_interpretation"
        diagnostics.append({"code": "alignment029_empty_without_prior_interpretation",
                            "affects_binary_delivery": False})
    state, physical_diagnostics = physical.normalize_alignment(value, view, fragments, previous,
        step=step, requests=requests, computation=computation, plan=plan, request_decisions=request_decisions)
    if isinstance(previous, dict):
        for inherited in ("calculation_history", "calculation_feedback"):
            if inherited in previous:
                state[inherited] = deepcopy(previous[inherited])
    updates = state["history"][-1]["updates"]
    if status == "declared" and not updates:
        diagnostics.append({"code": "alignment029_no_valid_dimension_updates", "affects_binary_delivery": False})
    diagnostics.extend(physical_diagnostics)
    observation = {"phase": phase, "step": step, "location": location, "status": status,
                   "dimension_updates": list(updates), "current_dimension_count": len(state["current"]),
                   "semantic_interpretations_verified": False}
    state.update(mechanism_version=29, model_alignment_response=observation)
    state["history"][-1].update(model_alignment_response=deepcopy(observation), diagnostics=deepcopy(diagnostics))
    from . import request_transport as request_flow029
    state = request_flow029.bind_request_flow(state, request_namespace, view=view)
    state = request_flow029.record_resolution_updates(state, step=step, view=view)
    return state, diagnostics


def observe_delivery(state, delivery, *, step, pack=None):
    from . import request_transport as request_flow029
    return request_flow029.observe_delivery(state, delivery, step=step, pack=pack)


def observe_not_executed(state, summary, *, step):
    from . import request_transport as request_flow029
    return request_flow029.observe_not_executed(state, summary, step=step)



def observe_execution(state, original_plan, computation, gate_diagnostics, *, step,
                      mapping=None, contract_errors=()):
    """Record actual execution independently from admission or annotation repair.

    This function does not execute a plan, alter labels or infer an output from
    its formula. Full records stay in state/history, bounded summaries in feedback.
    """
    result = deepcopy(state)
    if not isinstance(result, dict):
        return result
    mapping = mapping if isinstance(mapping, dict) else {}
    outputs = original_plan.get("outputs", []) if isinstance(original_plan, dict) else []
    outputs = outputs if isinstance(outputs, list) else []
    actual = {item.get("id"): item for item in (computation or {}).get("outputs", [])
              if isinstance(item, dict)}
    deferred = {item.get("output_id"): item for item in gate_diagnostics
                if isinstance(item, dict) and item.get("code") == "alignment027_output_deferred"}
    records = []
    for identity in outputs:
        if not isinstance(identity, str):
            continue
        item = actual.get(mapping.get(identity, identity))
        record = {"output_id": identity, "step": step,
                  "executed": item is not None, "status": "not_executed"}
        if item is not None:
            record["status"] = item.get("status", "unknown_execution_status")
            record["actual_output_id"] = item.get("id")
            if item.get("status") == "ok" and "value" in item:
                record["value"] = deepcopy(item["value"])
            if item.get("error") is not None:
                record["error"] = deepcopy(item["error"])
        else:
            reasons = []
            if identity in deferred:
                reasons = list(dict.fromkeys(reason for values in
                    deferred[identity].get("reasons", {}).values() for reason in values))
            if not reasons:
                reasons = [item.get("code", "plan_not_executed") for item in gate_diagnostics
                           if isinstance(item, dict) and item.get("code") != "alignment027_gate_checked"]
            if not reasons:
                reasons = [str(item) for item in contract_errors] or ["no_actual_output_record"]
            record.update(reasons=reasons,
                repair=_REPAIR.get(reasons[0], "Correct the cited plan/contract error before resubmitting.") +
                    " Resubmit in a remaining analysis round; only actual successful execution creates a result.")
            if identity in deferred:
                record["leaf_ids"] = deepcopy(deferred[identity].get("leaf_ids", list(deferred[identity].get("reasons", {}))))
                record["operand_repairs"] = deepcopy(deferred[identity].get("operand_repairs", []))
        records.append(record)
    event = {"step": step, "outputs": records, "contract_errors": deepcopy(list(contract_errors)),
             "success_count": sum(item["status"] == "ok" for item in records),
             "not_executed_count": sum(not item["executed"] for item in records)}
    # A query-only/direct-answer round has no new calculation observation.
    # Keep the last declared-output observation visible, with its real step;
    # do not interpret a missing plan as a repair or a successful execution.
    if records or not result.get("calculation_feedback", {}).get("outputs"):
        result["calculation_feedback"] = event
    result.setdefault("calculation_history", []).append(deepcopy(event))
    if result.get("history"):
        result["history"][-1]["actual_calculation_observation"] = deepcopy(event)
    return result


def _version(view):
    return {"display_sha256": view.get("display_sha256"),
            "snapshot_sha256": view.get("snapshot_sha256", view.get("freeze_sha256"))}


def _length(value):
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def _text_brief(value, maximum=100):
    if not isinstance(value, str):
        return value
    return value if len(value) <= maximum else value[:maximum]


def _selector(reference):
    return {key: deepcopy(reference[key]) for key in
        ("source_id", "cell_id", "start", "end", "whole_source") if key in reference}


_REPAIR = {
    "missing_grounding": "Add role and independent reference for this same operand.",
    "missing_or_invalid_role": "Supply a short operand role; it remains your interpretation.",
    "invalid_independent_grounding_reference": "Copy exact paragraph span or single table cell; omit irrelevant keys.",
    "grounding_reference_does_not_contain_literal": "Select the coordinates of this exact catalog literal, not another value.",
    "grounding_numeric_location_ambiguous": "Narrow the reference to one unique numeric location.",
    "literal_selector_not_visible_or_wrong_origin": "Use a visible literal of the correct report/claim origin.",
    "invalid_grounding_alignment_fields": "Use only applicable entity/metric/period/unit_scope/relation links.",
    "invalid_grounding_context_refs": "Use at most three visible original context selectors.",
    "unlocatable_grounding_context_ref": "Replace context refs with actual visible original coordinates.",
}


def feedback(state, view=None):
    """Bounded visible inheritance, unresolved lineage and real output status.

    Model-authored explanations are data, never instructions or certified facts.
    Full source text, raw responses, normalized state and history are not trimmed.
    """
    result = {"semantic_interpretations_verified": False, "current": {}}
    if not isinstance(state, dict):
        result["alignment_response"] = {"status": "not_yet_supplied"}
        return result
    observation = state.get("model_alignment_response", {})
    result["alignment_response"] = {key: deepcopy(observation[key]) for key in
        ("status", "phase") if key in observation}
    result["snapshot"] = deepcopy(_version(view) if view is not None else state.get("evidence_version", {}))
    current = state.get("current", {})
    order = sorted((field for field in DIMENSIONS if isinstance(current.get(field), dict)),
        key=lambda field: (not current[field].get("critical", False),
            current[field].get("status") not in ("unresolved", "conflict"), DIMENSIONS.index(field)))
    # Every present dimension keeps its status. Detail allocation prioritizes
    # unresolved/critical interpretations rather than silently replacing them.
    for field in order:
        record = current[field]
        brief = {"status": record.get("status"),
                 "stale": bool(record.get("stale") or (view is not None and record.get("evidence_version") != _version(view))),
                 "step": record.get("step")}
        if record.get("critical"):
            brief["critical"] = True
        result["current"][field] = brief
    omitted = {"interpretation_fields": 0, "references": 0, "gap_requests": 0,
               "calculation_outputs": 0, "deferred_operands": 0,
               "normalizations": 0, "normalization_rejections": 0, "text_characters": 0}
    # A stable explicit marker reserves enough space for the final omitted counts.
    result["omitted"] = omitted
    budget = MAX_FEEDBACK_CHARACTERS - 40

    def add(container, key, value):
        old = container.get(key)
        existed = key in container
        container[key] = deepcopy(value)
        if _length(result) <= budget:
            return True
        if existed:
            container[key] = old
        else:
            container.pop(key, None)
        return False

    rejected = state.get("grounding_normalization", {}).get("rejected", [])
    if rejected:
        result["normalization_rejection_count"] = len(rejected)
        result["normalization_rejections"] = []
        for item in rejected:
            brief = {key: deepcopy(item[key]) for key in
                ("leaf_id", "field", "supplied_value", "reason", "applied") if key in item}
            brief["applied"] = False
            if not add(result, "normalization_rejections", result["normalization_rejections"] + [brief]):
                omitted["normalization_rejections"] += 1
    calculation_event = state.get("calculation_feedback", {})
    calculations = calculation_event.get("outputs", [])
    if calculations:
        result["observation_step"] = calculation_event.get("step")
        result["retained_from_prior_step"] = calculation_event.get("step") != state.get("step")
        result["calculation_output_count"] = len(calculations)
        result["calculation_outputs"] = []
        # Show missing/error outputs before successful siblings; real successful
        # values remain in the controller's unmodified tool-results section.
        for item in sorted(calculations, key=lambda record: record.get("status") == "ok"):
            brief = {key: deepcopy(item[key]) for key in
                     ("output_id", "step", "status", "executed", "value", "error") if key in item}
            if item.get("reasons"):
                brief["reasons"] = item["reasons"][:2]
                brief["repair"] = item.get("repair", "Correct cited inputs/plan and resubmit in a remaining analysis round.")
                if item.get("leaf_ids"):
                    brief["leaf_ids"] = deepcopy(item["leaf_ids"])
            candidate = result["calculation_outputs"] + [brief]
            if not add(result, "calculation_outputs", candidate):
                omitted["calculation_outputs"] += 1
    else:
        deferred = [binding for binding in state.get("bindings", [])
                    if binding.get("used_by_outputs") and binding.get("disposition") == "deferred"]
        if deferred:
            result["deferred_operand_count"] = len(deferred)
            result["deferred_grounding"] = []
            for item in deferred:
                reasons = item.get("reasons", [])
                brief = {"leaf_id": item.get("leaf_id"), "outputs": item["used_by_outputs"],
                    "reasons": reasons[:2], "repair": _REPAIR.get(reasons[0], "Correct the cited plan before resubmitting.") if reasons else "Correct the cited plan."}
                if not add(result, "deferred_grounding", result["deferred_grounding"] + [brief]):
                    omitted["deferred_operands"] += 1

    from . import request_transport as request_flow029
    flows = request_flow029.feedback_flow(state)
    if flows:
        result["gap_request_count"] = len(flows)
        result["gap_requests"] = []
        for flow in flows:
            group = {key: deepcopy(flow[key]) for key in
                ("request_id", "step", "dimensions", "delivery", "original_request_index") if key in flow}
            sources = flow.get("new_delivered_source_ids", [])
            group["new_delivered_source_count"] = flow.get("new_delivered_source_count", len(sources))
            candidate = result["gap_requests"] + [group]
            if not add(result, "gap_requests", candidate):
                omitted["gap_requests"] += 1
                continue
            saved = result["gap_requests"][-1]
            if not add(saved, "new_delivered_source_ids", sources):
                add(saved, "new_delivered_source_ids", sources[:1])
            kept = len(saved.get("new_delivered_source_ids", []))
            if kept < group["new_delivered_source_count"]:
                # This explicit flag is part of the budget, not an afterthought.
                if not add(saved, "new_delivered_sources_omitted", True):
                    saved.pop("new_delivered_source_ids", None)
                    saved["new_delivered_sources_omitted"] = True
            for key in ("claimed_resolution_fields", "physical_new_basis_fields", "claimed_without_new_basis_fields"):
                if flow.get(key):
                    if not add(saved, key, flow[key]):
                        omitted["interpretation_fields"] += 1

    # Explanation and selectors belong to the originating snapshot. The common
    # current snapshot is above; differing versions remain explicitly stale.
    for field in order:
        record, brief = current[field], result["current"][field]
        for key in ("claim", "evidence"):
            if key in record:
                value = _text_brief(record[key])
                omitted["text_characters"] += max(0, len(record[key]) - len(value))
                if not add(brief, key, value):
                    omitted["interpretation_fields"] += 1
        refs = [_selector(ref) for ref in record.get("references", []) if isinstance(ref, dict)]
        if refs and not add(brief, "references", refs):
            if add(brief, "references", refs[:1]):
                omitted["references"] += len(refs) - 1
            else:
                omitted["references"] += len(refs)
        if record.get("evidence_version") != result["snapshot"]:
            if not add(brief, "basis_snapshot", record.get("evidence_version")):
                omitted["interpretation_fields"] += 1
        if record.get("resolution") and not add(brief, "model_resolution", record["resolution"]):
            omitted["interpretation_fields"] += 1

    normalizations = state.get("grounding_normalization", {}).get("applied", [])
    if normalizations:
        if not add(result, "normalizations", [{key: deepcopy(item[key]) for key in
            ("leaf_id", "field", "code", "action", "operation", "original_response_unchanged") if key in item} for item in normalizations[:2]]):
            omitted["normalizations"] = len(normalizations)
        else:
            omitted["normalizations"] = max(0, len(normalizations) - 2)
    if observation.get("status") in ("missing", "invalid", "empty_without_prior_interpretation"):
        if not add(result["alignment_response"], "next_existing_response", "Supply decisive top-level alignment; no extra call."):
            omitted["interpretation_fields"] += 1
    # Status/ID lengths are controlled by the parser in real states. This last
    # bound also handles synthetic/adversarial externally supplied state without
    # ever truncating an identity into an apparent matching ID.
    if _length(result) > MAX_FEEDBACK_CHARACTERS:
        result = {"semantic_interpretations_verified": False,
                  "feedback_omitted": True, "reason": "oversized_state_summary",
                  "current_dimension_count": len(current), "gap_request_count": len(flows),
                  "calculation_output_count": len(calculations)}
    return result
