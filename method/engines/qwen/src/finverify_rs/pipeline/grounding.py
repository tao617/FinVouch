"""029 narrow paragraph-null compatibility over unchanged027 physical checks.

No value, source, formula, label or original response is repaired. Only an
irrelevant null cell_id on an already complete, unique paragraph number span
may be omitted from an internal copy; every original physical check still runs.
"""
from copy import deepcopy

from . import alignment_physical as physical

DIMENSIONS = physical.DIMENSIONS
strip_grounding = physical.strip_grounding
prioritize_requests = physical.prioritize_requests
locate_selector = physical.locate_selector


def normalize_plan(plan, view, fragments):
    """Return an internal copy and explicit applied/rejected normalization data."""
    result = deepcopy(plan)
    applied, rejected = [], []
    leaves = result.get("leaves", []) if isinstance(result, dict) else []
    if not isinstance(leaves, list):
        return result, applied, rejected
    for index, leaf in enumerate(leaves):
        if not isinstance(leaf, dict) or leaf.get("kind") != "report_literal":
            continue
        grounding = leaf.get("grounding")
        ref = grounding.get("reference") if isinstance(grounding, dict) else None
        if not isinstance(ref, dict) or "cell_id" not in ref or ref["cell_id"] is not None:
            continue
        candidate = {key: deepcopy(value) for key, value in ref.items() if key != "cell_id"}
        actual = physical.locate_selector({"fragment_id": leaf.get("fragment_id")},
                                          view, fragments, allow_claim=False)
        fragment = fragments.get(leaf.get("fragment_id")) if isinstance(fragments, dict) and isinstance(leaf.get("fragment_id"), str) else None
        primary = physical.locate_selector(candidate, view, fragments, primary=True)
        parts = physical._parts(view, candidate.get("source_id"))
        reason = None
        if (not isinstance(fragment, dict) or fragment.get("kind") != "number"
                or not isinstance(actual, dict) or actual.get("source_id") == "claim"):
            reason = "not_visible_report_catalog_number"
        elif (len(parts) != 1 or "cell_id" in parts[0]
                or type(candidate.get("start")) is not int or type(candidate.get("end")) is not int):
            reason = "requires_complete_paragraph_span"
        elif primary is None or not physical._contains(primary, actual):
            reason = "paragraph_span_not_same_catalog_location"
        else:
            positions = {(item["ref"].get("start"), item["ref"].get("end"))
                         for item in fragments.values()
                         if isinstance(item, dict) and item.get("kind") == "number"
                         and isinstance(item.get("ref"), dict)
                         and physical._contains(primary, item["ref"])}
            if positions != {(actual["start"], actual["end"])}:
                reason = "paragraph_span_numeric_location_ambiguous"
        event = {"leaf_id": leaf.get("id"), "leaf_index": index,
                 "field": "grounding.reference.cell_id", "supplied_value": None,
                 "original_response_unchanged": True,
                 "semantic_interpretations_verified": False}
        if reason:
            rejected.append({**event, "reason": reason, "applied": False})
        else:
            grounding["reference"] = candidate
            applied.append({**event, "operation": "omit_irrelevant_null_paragraph_cell_id",
                            "actual_reference": deepcopy(actual), "applied": True})
    return result, applied, rejected


def normalize_alignment(raw, view, fragments, previous=None, *, step=0,
                        requests=(), computation=None, plan=None, request_decisions=()):
    normalized, applied, rejected = normalize_plan(plan, view, fragments)
    state, diagnostics = physical.normalize_alignment(raw, view, fragments, previous,
        step=step, requests=requests, computation=computation, plan=normalized,
        request_decisions=request_decisions)
    observations = {"applied": applied, "rejected": rejected,
                    "scope": "internal_annotation_compatibility_only_no_numeric_or_semantic_repair"}
    state["grounding_normalization"] = observations
    state["history"][-1]["grounding_normalization"] = deepcopy(observations)
    diagnostics.extend({"code": "alignment029_grounding_normalized", **deepcopy(item)} for item in applied)
    diagnostics.extend({"code": "alignment029_null_grounding_not_normalized", **deepcopy(item)} for item in rejected)
    return state, diagnostics


def gate_plan(plan, state, view, fragments):
    normalized, applied, rejected = normalize_plan(plan, view, fragments)
    admitted, diagnostics = physical.gate_plan(normalized, state, view, fragments)
    diagnostics.extend({"code": "alignment029_grounding_normalized", **deepcopy(item)} for item in applied)
    diagnostics.extend({"code": "alignment029_null_grounding_not_normalized", **deepcopy(item)} for item in rejected)
    return admitted, diagnostics


def feedback(state, view=None):
    return physical.feedback(state, view=view)
