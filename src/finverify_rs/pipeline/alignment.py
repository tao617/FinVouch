"""030 explicit identity/action declarations over unchanged029 physical checks.

Declarations never select a label, force a request, certify financial meaning or
create a tool result. Exact identity and physical delivery belong to flow030.
"""
from copy import deepcopy
import json

from . import alignment_state as prior
from . import grounding as physical

DIMENSIONS = physical.DIMENSIONS
ACTION_STATES = (
    "pending_calculation", "missing_source", "definition_or_attribution_unclear",
    "located_conflict", "no_action_available",
)
MAX_FEEDBACK_CHARACTERS = 1800
strip_grounding = physical.strip_grounding
gate_plan = physical.gate_plan
prioritize_requests = physical.prioritize_requests
locate_selector = physical.locate_selector
extract_alignment = prior.extract_alignment
observe_execution = prior.observe_execution


def normalize_alignment(raw, view, fragments, previous=None, *, step=0, requests=(),
                        computation=None, plan=None, request_decisions=(),
                        response=None, phase="analysis", request_namespace=None):
    """Keep model declarations separate from exact, observed physical lineage."""
    if phase not in ("analysis", "final"):
        raise ValueError("aligned030_unknown_response_phase")
    if type(step) is not int or step < 0:
        raise ValueError("aligned030_requires_integer_step")
    if response is None:
        response = {"alignment": raw} if raw is not None else {}
    value, diagnostics = extract_alignment(response)
    nested = response.get("analysis") if isinstance(response, dict) else None
    location = ("top_level" if isinstance(response, dict) and "alignment" in response else
                "analysis.alignment" if isinstance(nested, dict) and "alignment" in nested else "missing")
    status = ("missing" if location == "missing" else "invalid" if not isinstance(value, dict)
              else "declared" if value else "empty_delta")
    if status == "empty_delta" and not (isinstance(previous, dict) and previous.get("current")):
        status = "empty_without_prior_interpretation"
        diagnostics.append({"code": "alignment030_empty_without_prior_interpretation",
                            "affects_binary_delivery": False})
    state, physical_diagnostics = physical.normalize_alignment(value, view, fragments, previous,
        step=step, requests=requests, computation=computation, plan=plan,
        request_decisions=request_decisions)
    diagnostics.extend(physical_diagnostics)
    # The unchanged physical helper also implements legacy027 dimension-based
    # flow/resolution. Discard that generated flow:030 links only explicit IDs.
    for key in ("request_flow", "request_transport", "gaps", "identity_diagnostics"):
        state[key] = deepcopy(previous.get(key, [])) if isinstance(previous, dict) else []
    if isinstance(previous, dict):
        for key in ("calculation_history", "calculation_feedback", "request_identity_namespace"):
            if key in previous:
                state[key] = deepcopy(previous[key])
    updates = state["history"][-1]["updates"]
    for field, record in updates.items():
        supplied = value.get(field, {}) if isinstance(value, dict) else {}
        action = supplied.get("action_state")
        if "action_state" in supplied:
            if isinstance(action, str) and action in ACTION_STATES:
                record["action_state"] = action
            else:
                diagnostics.append({"code": "alignment030_invalid_action_state",
                                    "dimension": field, "affects_binary_delivery": False})
        # Shape-only copies support sparse model-visible inheritance. flow030
        # alone validates exact identities and determines linked/unlinked state.
        if isinstance(supplied.get("gap_id"), str) and len(supplied["gap_id"]) <= 128:
            record["gap_id"] = supplied["gap_id"]
        for key in ("request_ids", "gap_ids"):
            ids = supplied.get(key)
            if (isinstance(ids, list) and len(ids) <= 3
                    and all(isinstance(item, str) and len(item) <= 128 for item in ids)):
                record[key] = deepcopy(ids)
        state["current"][field] = deepcopy(record)
    observation = {"phase": phase, "step": step, "location": location, "status": status,
                   "dimension_updates": list(updates),
                   "current_dimension_count": len(state["current"]),
                   "semantic_interpretations_verified": False}
    state.update(mechanism_version=30, model_alignment_response=observation)
    state["history"][-1]["model_alignment_response"] = deepcopy(observation)
    if status == "declared" and not updates:
        diagnostics.append({"code": "alignment030_no_valid_dimension_updates",
                            "affects_binary_delivery": False})
    from . import request_flow as flow
    before = len(state["identity_diagnostics"])
    state = flow.bind_request_flow(state, request_namespace, view=view)
    state = flow.register_transport(state, requests, list(range(len(requests))),
        step=step, namespace=request_namespace, request_decisions=request_decisions)
    state = flow.bind_gap_updates(state, value, step=step,
        request_namespace=request_namespace, view=view)
    state = flow.record_resolution_updates(state, step=step, view=view)
    diagnostics.extend(deepcopy(state.get("identity_diagnostics", [])[before:]))
    state["history"][-1]["diagnostics"] = deepcopy(diagnostics)
    return state, diagnostics


def observe_delivery(state, delivery, *, step, pack=None):
    from . import request_flow as flow
    return flow.observe_delivery(state, delivery, step=step, pack=pack)


def observe_not_executed(state, summary, *, step):
    from . import request_flow as flow
    return flow.observe_not_executed(state, summary, step=step)


def _length(value):
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def feedback(state, view=None):
    """Keep identity/action and one real-output skeleton together within1800.

    Full history is unchanged. Rows and their optional details have separate
    omission counts. IDs are either complete or omitted, never shortened.
    """
    from . import request_flow as flow
    state = state if isinstance(state, dict) else {}
    physical_state = deepcopy(state)
    physical_state["request_flow"] = []
    base = prior.feedback(physical_state, view=view)
    current = state.get("current", {})
    gaps, transports = flow.feedback_gaps(state), flow.feedback_flow(state)
    diagnostics = flow.feedback_diagnostics(state)
    calculation_event = state.get("calculation_feedback", {})
    outputs = calculation_event.get("outputs", [])
    outputs = outputs if isinstance(outputs, list) else []
    outputs = sorted((row for row in outputs if isinstance(row, dict)),
                     key=lambda row: row.get("status") == "ok")
    omitted = {"gaps": 0, "transports": 0, "diagnostics": 0, "outputs": 0,
               "output_details": 0, "interpretation_fields": 0, "references": 0,
               "text_characters": 0, "normalizations": 0, "operand_repairs": 0}
    result = {"semantic_interpretations_verified": False,
              "alignment_response": deepcopy(base.get("alignment_response", {})),
              "current": {}, "gap_count": len(gaps), "transport_count": len(transports),
              "gaps": [], "transports": [], "identity_diagnostics": [],
              "operand_repairs": [], "omitted": omitted}
    if outputs:
        result.update(observation_step=calculation_event.get("step"),
                      retained_from_prior_step=calculation_event.get("step") != state.get("step"),
                      calculation_output_count=len(outputs), calculation_outputs=[])
    budget = MAX_FEEDBACK_CHARACTERS - 80

    def add(container, key, value):
        old, existed = container.get(key), key in container
        container[key] = deepcopy(value)
        if _length(result) <= budget:
            return True
        if existed:
            container[key] = old
        else:
            container.pop(key, None)
        return False

    # Put actionable operand failures ahead of dimension/transport summaries.
    # Keep IDs and coordinates intact; omit whole additional repair records.
    repairs = list({json.dumps(repair, sort_keys=True): repair for row in outputs
                    for repair in row.get("operand_repairs", [])}.values())
    for repair in repairs:
        proposed = result["operand_repairs"] + [repair]
        if (len(proposed) > 2 or _length(proposed) > 800
                or not add(result, "operand_repairs", proposed)):
            omitted["operand_repairs"] += 1
    # Show a compact real output before identity explanations consume the
    # budget; add siblings after gap and transport skeletons.
    output_details = []
    def add_output(row):
        brief = {key: deepcopy(row[key]) for key in
                 ("output_id", "actual_output_id", "step", "status", "executed") if key in row}
        details = {key: deepcopy(row[key]) for key in ("value", "error", "leaf_ids") if key in row}
        reasons = row.get("reasons", [])
        if reasons:
            reason = reasons[0]
            if isinstance(reason, str):
                brief["reason"] = reason[:80]
                omitted["text_characters"] += max(0, len(reason) - 80)
            else:
                details["reasons"] = deepcopy(reasons)
            if len(reasons) > 1:
                details["additional_reasons"] = deepcopy(reasons[1:])
        elif isinstance(row.get("error"), str):
            brief["reason"] = row["error"][:80]
            omitted["text_characters"] += max(0, len(row["error"]) - 80)
        # Do not duplicate long repair prose; exact gate reasons and unchanged
        # tool sections remain, while detail omissions have their own count.
        if row.get("repair"):
            omitted["output_details"] += 1
        if not add(result, "calculation_outputs", result["calculation_outputs"] + [brief]):
            omitted["outputs"] += 1
            return
        output_details.append((result["calculation_outputs"][-1], details))

    if outputs:
        add_output(outputs[0])
    for field in DIMENSIONS:
        record = current.get(field)
        if isinstance(record, dict):
            brief = {key: deepcopy(record[key]) for key in ("status", "step") if key in record}
            brief["stale"] = bool(base.get("current", {}).get(field, {}).get("stale", record.get("stale")))
            if not add(result["current"], field, brief):
                omitted["interpretation_fields"] += 1
    identity_details = []
    result.update(gaps=[], transports=[])
    row_order = []
    for index in range(max(len(gaps), len(transports))):
        for name, rows in (("gaps", gaps), ("transports", transports)):
            if index < len(rows):
                row_order.append((name, rows[index]))
    for name, row in row_order:
        if name == "gaps":
            keys = ("gap_id", "dimension", "origin_step", "action_state", "status",
                    "model_resolution", "pending_scope", "request_ids")
            brief = {key: deepcopy(row[key]) for key in keys if key in row}
            if "pending" in row:
                brief["physical_pending"] = row["pending"]
            details = {}
            for key in ("claim", "evidence"):
                value = row.get("origin", {}).get(key)
                if isinstance(value, str):
                    details["origin_" + key] = value[:80]
                    omitted["text_characters"] += max(0, len(value) - 80)
            if row.get("basis_observation"):
                details["basis_observation"] = deepcopy(row["basis_observation"])
        else:
            keys = ("request_id", "step", "original_request_index", "dimensions",
                    "gap_ids", "linked", "link_status", "delivery", "new_delivered_source_count")
            brief = {key: deepcopy(row[key]) for key in keys if key in row}
            details = {key: deepcopy(row[key]) for key in
                       ("new_delivered_source_ids", "delivery_reason") if key in row}
        if not add(result, name, result[name] + [brief]):
            omitted[name] += 1
            continue
        identity_details.append((result[name][-1], details))
    for row in outputs[1:]:
        add_output(row)
    for brief, details in output_details:
        for key, value in details.items():
            if not add(brief, key, value):
                omitted["output_details"] += 1
    result["identity_diagnostics"] = []
    for row in diagnostics:
        brief = {key: deepcopy(row[key]) for key in
                 ("code", "step", "dimension", "request_id", "gap_id") if key in row}
        if not add(result, "identity_diagnostics", result["identity_diagnostics"] + [brief]):
            omitted["diagnostics"] += 1
    for brief, details in identity_details:
        for key, value in details.items():
            if not add(brief, key, value):
                omitted["interpretation_fields"] += 1
    if base.get("snapshot") and not add(result, "snapshot", base["snapshot"]):
        omitted["interpretation_fields"] += 1
    base_omitted = base.get("omitted", {})
    omitted["normalizations"] += (base_omitted.get("normalizations", 0)
                                   + base_omitted.get("normalization_rejections", 0))
    for key in ("normalization_rejections", "normalizations"):
        rows = base.get(key, [])
        if rows:
            result[key] = []
            for row in rows:
                if not add(result, key, result[key] + [row]):
                    omitted["normalizations"] += 1
    for field, brief in result["current"].items():
        record = current[field]
        for key in ("action_state", "gap_id", "gap_ids", "request_ids", "resolution"):
            if key in record and not add(brief, key, record[key]):
                omitted["interpretation_fields"] += 1
        for key in ("claim", "evidence"):
            if isinstance(record.get(key), str):
                value = record[key][:80]
                omitted["text_characters"] += len(record[key]) - len(value)
                if not add(brief, key, value):
                    omitted["interpretation_fields"] += 1
        for ref in record.get("references", []):
            if not add(brief, "references", brief.get("references", []) + [prior._selector(ref)]):
                omitted["references"] += 1
    if _length(result) > MAX_FEEDBACK_CHARACTERS:
        return {"semantic_interpretations_verified": False, "feedback_omitted": True,
                "reason": "oversized_state_summary", "gap_count": len(gaps),
                "transport_count": len(transports), "current_dimension_count": len(current),
                "calculation_output_count": len(outputs)}
    return result
