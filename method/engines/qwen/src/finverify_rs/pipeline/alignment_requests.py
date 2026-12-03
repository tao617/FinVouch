"""028 model-envelope diagnostics and canonical flow over027 physical checks.

No alias guessing, prose extraction, invented alignment status or label gating.
"""
from copy import deepcopy
import json

from . import alignment_physical as physical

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
        return None, [{"code": "alignment028_response_not_object", "affects_binary_delivery": False}]
    nested = response.get("analysis")
    nested_present = isinstance(nested, dict) and "alignment" in nested
    if "alignment" in response:
        value = deepcopy(response["alignment"])
        if nested_present and nested["alignment"] != value:
            diagnostics.append({"code": "alignment028_conflicting_alignment_locations",
                                "selected": "top_level", "affects_binary_delivery": False})
    elif nested_present:
        value = deepcopy(nested["alignment"])
        diagnostics.append({"code": "alignment028_nested_alignment_accepted",
                            "location": "analysis.alignment", "preferred": "top_level"})
    else:
        return None, [{"code": "alignment028_missing_alignment", "expected": "top_level_object",
                       "affects_binary_delivery": False}]
    if not isinstance(value, dict):
        diagnostics.append({"code": "alignment028_alignment_not_object", "affects_binary_delivery": False})
    return value, diagnostics


def normalize_alignment(raw, view, fragments, previous=None, *, step=0, requests=(),
                        computation=None, plan=None, request_decisions=(),
                        response=None, phase="analysis", request_namespace=None):
    """Preserve missing/empty/model-update distinctions without inventing facts."""
    if phase not in ("analysis", "final"):
        raise ValueError("aligned028_unknown_response_phase")
    if type(step) is not int or step < 0:
        raise ValueError("aligned028_requires_integer_step")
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
        diagnostics.append({"code": "alignment028_empty_without_prior_interpretation",
                            "affects_binary_delivery": False})
    state, physical_diagnostics = physical.normalize_alignment(value, view, fragments, previous,
        step=step, requests=requests, computation=computation, plan=plan, request_decisions=request_decisions)
    updates = state["history"][-1]["updates"]
    if status == "declared" and not updates:
        diagnostics.append({"code": "alignment028_no_valid_dimension_updates", "affects_binary_delivery": False})
    diagnostics.extend(physical_diagnostics)
    observation = {"phase": phase, "step": step, "location": location, "status": status,
                   "dimension_updates": list(updates), "current_dimension_count": len(state["current"]),
                   "semantic_interpretations_verified": False}
    state.update(mechanism_version=28, model_alignment_response=observation)
    state["history"][-1].update(model_alignment_response=deepcopy(observation), diagnostics=deepcopy(diagnostics))
    from . import request_legacy as request_flow028
    state = request_flow028.bind_request_flow(state, request_namespace, view=view)
    state = request_flow028.record_resolution_updates(state, step=step, view=view)
    return state, diagnostics


def observe_delivery(state, delivery, *, step, pack=None):
    from . import request_legacy as request_flow028
    return request_flow028.observe_delivery(state, delivery, step=step, pack=pack)


def observe_not_executed(state, summary, *, step):
    from . import request_legacy as request_flow028
    return request_flow028.observe_not_executed(state, summary, step=step)


def feedback(state, view=None):
    """Bounded metadata failures plus physical feedback; complete state is logged."""
    result = physical.feedback(state, view=view)
    result.pop("gap_requests", None)
    if not isinstance(state, dict):
        result["alignment_response"] = {"status": "not_yet_supplied", "required": "top_level_alignment"}
        return result
    observation = state.get("model_alignment_response", {})
    result["alignment_response"] = {key: deepcopy(observation[key]) for key in
        ("status", "phase", "dimension_updates") if key in observation}
    if observation.get("status") in ("missing", "invalid", "empty_without_prior_interpretation"):
        result["alignment_response"]["next_existing_response"] = "supply only decisive dimensions in top-level alignment; no extra call"
    from . import request_legacy as request_flow028
    flows = request_flow028.feedback_flow(state)
    if flows:
        result["gap_requests"] = flows
    def size():
        return len(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    omitted = False
    while size() > 1750 and len(result.get("deferred_grounding", [])) > 1:
        result["deferred_grounding"].pop()
        omitted = True
    for key in ("model_alignment_for_outputs", "missing_gap_requests"):
        if size() <= 1750:
            break
        result.pop(key, None)
        omitted = True
    if size() > 1750:
        # Keep the newest failure identity/reason; do not truncate raw state.
        result["deferred_grounding"] = [{"leaf_id": item["leaf_id"], "outputs": item["outputs"][:1],
            "reasons": item["reasons"][:1]} for item in result.get("deferred_grounding", [])[:1]]
        omitted = True
    if size() > 1750 and result.get("gap_requests"):
        for flow in result["gap_requests"]:
            sources = flow.get("new_delivered_source_ids", [])
            if len(sources) > 1:
                flow["new_delivered_source_ids"] = sources[:1]
                flow["new_delivered_sources_omitted"] = True
        result["current"] = {field: {key: value for key, value in record.items() if key in ("status", "critical", "stale")}
                             for field, record in result.get("current", {}).items()}
        result["alignment_response"].pop("dimension_updates", None)
        omitted = True
    if size() > 1750:
        result["current"] = {field: {"status": record["status"]}
                             for field, record in result.get("current", {}).items()}
        result["alignment_response"].pop("next_existing_response", None)
        result["current_flags_omitted"] = True
        omitted = True
    if size() > 1750 and result.get("gap_requests"):
        result["gap_requests"] = [{key: value for key, value in flow.items() if key in (
            "request_id", "original_request_index", "dimensions", "delivery",
            "new_delivered_source_ids", "new_delivered_source_count", "new_delivered_sources_omitted")}
            for flow in result["gap_requests"]]
        result["gap_resolution_details_omitted"] = True
        omitted = True
    if omitted:
        result["detailed_feedback_omitted"] = True
    return result
