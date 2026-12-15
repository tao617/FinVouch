"""027 physical operand grounding and bounded gap/request lineage.

Financial meaning remains a model interpretation. Independent locations are
compared with actual calculator selectors; no role, unit or period string is
treated as financial truth. This module has no report reader or service access.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

from . import alignment_base as base, references as verification

DIMENSIONS = base.DIMENSIONS
STATUSES = base.STATUSES
MAX_REFERENCES = 3
MAX_ROLE = 120
MAX_FEEDBACK_CHARACTERS = 1800


def _version(view):
    return base._version(view)


def _parts(view, source_id):
    if source_id == "claim":
        return [{"text": view.get("statement", "")}]
    try:
        source = base._sources(view).get(source_id)
    except (ValueError, TypeError, RecursionError):
        return []
    return verification._original_parts(source) if source is not None else []


def locate_selector(selector, view, fragments, *, allow_claim=False, primary=False):
    """Resolve only visible original coordinates; never repair a quotation.

    Primary report-operand grounding is independent from the fragment ID: a
    table cell or an explicit paragraph span must be named. Whole sources and
    fragment IDs remain useful context/dimension selectors, not primary numeric
    grounding. A legacy exact quote still requires one unambiguous location.
    """
    if not isinstance(selector, dict):
        return None
    if "fragment_id" in selector:
        if primary or set(selector) != {"fragment_id"} or not isinstance(selector["fragment_id"], str):
            return None
        fragment = fragments.get(selector["fragment_id"]) if isinstance(fragments, dict) else None
        if not isinstance(fragment, dict) or not isinstance(fragment.get("ref"), dict):
            return None
        resolved = locate_selector(fragment["ref"], view, fragments, allow_claim=allow_claim)
        if resolved is None or fragment.get("text") != _slice(resolved, view):
            return None
        return {**resolved, "fragment_id": selector["fragment_id"]}
    if (set(selector) - {"source_id", "cell_id", "start", "end", "quote"}
            or not isinstance(selector.get("source_id"), str)
            or (selector["source_id"] == "claim" and not allow_claim)):
        return None
    sid = selector["source_id"]
    parts = _parts(view, sid)
    if "cell_id" in selector:
        if not base._text(selector["cell_id"], 128):
            return None
        parts = [part for part in parts if part.get("cell_id") == selector["cell_id"]]
    elif any("cell_id" in part for part in parts):
        # A whole structured table is context, never an arbitrary first cell.
        if primary or "start" in selector or "end" in selector or "quote" in selector:
            return None
        sources = base._sources(view)
        source = sources.get(sid)
        return {"source_id": sid, "whole_source": True,
                "original_text_sha256": hashlib.sha256(source["text"].encode()).hexdigest()} if source else None
    if len(parts) != 1:
        return None
    text, part = parts[0]["text"], parts[0]
    explicit = "start" in selector or "end" in selector
    if primary and "cell_id" not in part and not explicit:
        return None
    if explicit:
        start, end = selector.get("start"), selector.get("end")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
            return None
    else:
        start, end = 0, len(text)
        if not text:
            return None
    if "quote" in selector:
        quote = selector["quote"]
        if not base._text(quote, verification.MAX_QUOTE_CHARS):
            return None
        if explicit:
            if text[start:end] != quote:
                return None
        else:
            positions, cursor = [], 0
            while True:
                found = text.find(quote, cursor)
                if found < 0:
                    break
                positions.append(found)
                cursor = found + 1
                if len(positions) > 1:
                    return None
            if len(positions) != 1:
                return None
            start, end = positions[0], positions[0] + len(quote)
    result = {"source_id": sid, "start": start, "end": end,
              "original_text_sha256": hashlib.sha256(text[start:end].encode()).hexdigest()}
    if not explicit and "quote" not in selector and "cell_id" not in part:
        result["whole_source"] = True
    if "cell_id" in part:
        result["cell_id"] = part["cell_id"]
    return result


def _slice(reference, view):
    parts = [part for part in _parts(view, reference["source_id"])
             if part.get("cell_id") == reference.get("cell_id")]
    return parts[0]["text"][reference["start"]:reference["end"]] if len(parts) == 1 and "start" in reference else None


def _contains(container, number):
    return (container.get("source_id") == number.get("source_id")
            and container.get("cell_id") == number.get("cell_id")
            and type(container.get("start")) is int and type(number.get("start")) is int
            and container["start"] <= number["start"] < number["end"] <= container["end"])


def strip_grounding(plan):
    """Remove only this opt-in annotation; never rewrite a formula or selector."""
    copied = deepcopy(plan)
    if isinstance(copied, dict) and isinstance(copied.get("leaves"), list):
        for leaf in copied["leaves"]:
            if isinstance(leaf, dict):
                leaf.pop("grounding", None)
    return copied


def _graph(plan):
    """Physical dependency closure, retaining generic errors for the compiler."""
    graph = {"outputs": [], "closures": {}, "errors": [], "global_errors": []}
    if plan is None:
        return graph
    if (not isinstance(plan, dict) or set(plan) != {"leaves", "nodes", "outputs"}
            or any(not isinstance(plan.get(key), list) for key in ("leaves", "nodes", "outputs"))):
        graph["global_errors"].append("plan_fields_or_arrays")
        return graph
    by_id, node_ids = {}, set()
    for category in ("leaves", "nodes"):
        for item in plan[category]:
            if not isinstance(item, dict) or not base._text(item.get("id"), 128) or item["id"] in by_id:
                graph["global_errors"].append("duplicate_or_invalid_id")
                continue
            by_id[item["id"]] = item
            if category == "nodes":
                node_ids.add(item["id"])
    if any(not isinstance(identity, str) for identity in plan["outputs"]) or len(set(map(str, plan["outputs"]))) != len(plan["outputs"]):
        graph["global_errors"].append("invalid_or_duplicate_output")
        return graph
    graph["outputs"] = list(plan["outputs"])
    for output in graph["outputs"]:
        reached, errors = set(), []

        def visit(identity, pending):
            if identity in pending:
                errors.append("cycle")
                return
            if identity in reached:
                return
            reached.add(identity)
            item = by_id.get(identity)
            if item is None:
                errors.append("undeclared_dependency")
                return
            if identity not in node_ids:
                return
            inputs = item.get("inputs")
            if not isinstance(inputs, list) or any(not isinstance(value, str) for value in inputs):
                errors.append("invalid_inputs")
                return
            dependencies = list(inputs)
            parameters = item.get("parameters", {})
            parameters = parameters if isinstance(parameters, dict) else {}
            # The common compiler accepts this existing parameter alias. Read
            # it for dependency accounting without rewriting the original node;
            # duplicate/conflicting layouts remain its own contract errors.
            parameter_kind = item.get("parameter_kind", parameters.get("parameter_kind"))
            exponent_ref = item.get("exponent_ref", parameters.get("exponent_ref"))
            if parameter_kind == "source_integer" and isinstance(exponent_ref, str):
                dependencies.append(exponent_ref)
            for dependency in dependencies:
                visit(dependency, pending | {identity})

        try:
            visit(output, set())
        except RecursionError:
            errors.append("dependency_depth")
        graph["closures"][output] = sorted(reached)
        if errors:
            graph["errors"].append({"output_id": output, "errors": list(dict.fromkeys(errors))})
    return graph


def _bindings(plan, view, fragments, graph, step, current=None):
    records, diagnostics = [], []
    leaves = plan.get("leaves", []) if isinstance(plan, dict) else []
    if not isinstance(leaves, list):
        return records, diagnostics
    for leaf in leaves:
        if not isinstance(leaf, dict) or leaf.get("kind") not in ("report_literal", "claim_literal"):
            continue
        identity = leaf.get("id")
        if not isinstance(identity, str):
            continue
        used = [output for output, closure in graph["closures"].items() if identity in closure]
        fragment_id = leaf.get("fragment_id")
        fragment = fragments.get(fragment_id) if isinstance(fragment_id, str) and isinstance(fragments, dict) else None
        actual = locate_selector({"fragment_id": fragment_id}, view, fragments, allow_claim=True) if isinstance(fragment_id, str) else None
        physical_ok = (actual is not None and isinstance(fragment, dict) and fragment.get("kind") == "number"
                       and (actual["source_id"] == "claim") == (leaf["kind"] == "claim_literal"))
        record = {"leaf_id": identity, "fragment_id": fragment_id, "kind": leaf["kind"],
                  "step": step, "evidence_version": _version(view), "used_by_outputs": used,
                  "identity_checked": True, "physical_verified": physical_ok,
                  "actual_reference": actual, "grounding_verified": False,
                  "role_verified": False, "semantic_interpretations_verified": False,
                  "grounding_verification_scope": "role_shape_and_independent_physical_containment_only",
                  "reasons": [], "context_refs": [], "alignment_fields": []}
        if not physical_ok:
            record["reasons"].append("literal_selector_not_visible_or_wrong_origin")
        grounding = leaf.get("grounding")
        if leaf["kind"] == "report_literal":
            if not isinstance(grounding, dict):
                record["reasons"].append("missing_grounding")
            else:
                role = grounding.get("role")
                if base._text(role, MAX_ROLE):
                    record["role"] = role
                else:
                    record["reasons"].append("missing_or_invalid_role")
                primary = locate_selector(grounding.get("reference"), view, fragments, primary=True)
                record["grounding_reference"] = primary
                if primary is None:
                    record["reasons"].append("invalid_independent_grounding_reference")
                elif actual is None or not _contains(primary, actual):
                    record["reasons"].append("grounding_reference_does_not_contain_literal")
                else:
                    # An explicit whole-paragraph span is no more independent
                    # than source-only grounding when it covers several numeric
                    # positions. Keep broad headings/context in context_refs;
                    # PRIMARY must identify this one visible numeric occurrence.
                    positions = {(candidate["ref"].get("start"), candidate["ref"].get("end"))
                                 for candidate in fragments.values()
                                 if isinstance(candidate, dict) and candidate.get("kind") == "number"
                                 and isinstance(candidate.get("ref"), dict)
                                 and _contains(primary, candidate["ref"])}
                    if positions != {(actual["start"], actual["end"])}:
                        record["reasons"].append("grounding_numeric_location_ambiguous")
                context_refs = grounding.get("context_refs", [])
                if not isinstance(context_refs, list) or len(context_refs) > MAX_REFERENCES:
                    record["reasons"].append("invalid_grounding_context_refs")
                else:
                    located = [locate_selector(ref, view, fragments) for ref in context_refs]
                    record["context_refs"] = [ref for ref in located if ref is not None]
                    if any(ref is None for ref in located):
                        record["reasons"].append("unlocatable_grounding_context_ref")
                fields = grounding.get("alignment_fields", [])
                if not isinstance(fields, list) or any(field not in DIMENSIONS for field in fields):
                    record["reasons"].append("invalid_grounding_alignment_fields")
                else:
                    record["alignment_fields"] = list(dict.fromkeys(fields))
                record["grounding_verified"] = not record["reasons"]
        else:
            # Claim values are requirements/calculator operands, never report
            # evidence. They retain the original common calculator contract.
            record["grounding_required"] = False
        record["model_alignment_checks"] = {}
        for field in record["alignment_fields"]:
            interpretation = (current or {}).get(field, {})
            record["model_alignment_checks"][field] = {
                "status": interpretation.get("status", "unresolved"),
                "critical": interpretation.get("critical") is True,
                "basis_located": interpretation.get("physical_verified") is True,
                "stale": interpretation.get("evidence_version") != _version(view),
                "semantic_interpretation_verified": False}
        record["disposition"] = ("unused" if not used else "eligible" if not record["reasons"] else "deferred")
        record["repair_details"] = _binding_repairs(record, leaf)
        records.append(record)
        if used and record["reasons"]:
            diagnostics.append({"code": "alignment027_operand_grounding_unresolved", "leaf_id": identity,
                                "output_ids": used, "reasons": deepcopy(record["reasons"])})
    return records, diagnostics


def _binding_repairs(binding, leaf):
    """Explain annotation failures for this catalog operand, without repairing it.

    The expected selector is only the already visible literal's physical
    location. It neither selects a different number nor certifies its meaning.
    """
    actual = binding.get("actual_reference") or {}
    source_kind = ("claim" if actual.get("source_id") == "claim" else
                   "table_cell" if "cell_id" in actual else "paragraph" if actual else "unresolved")
    grounding = leaf.get("grounding")
    ref = grounding.get("reference") if isinstance(grounding, dict) else None
    reference_field = "grounding.reference"
    if isinstance(ref, dict):
        if "fragment_id" in ref:
            reference_field += ".fragment_id"
        elif source_kind == "paragraph" and "cell_id" in ref:
            reference_field += ".cell_id"
        elif actual and ref.get("source_id") != actual.get("source_id"):
            reference_field += ".source_id"
        elif source_kind == "table_cell" and ref.get("cell_id") != actual.get("cell_id"):
            reference_field += ".cell_id"
        else:
            reference_field += ".start/end"
    hints = {
        "literal_selector_not_visible_or_wrong_origin": ("fragment_id", "Select a visible number catalog entry of the declared report/claim origin; text and headers are not numeric leaves."),
        "missing_grounding": ("grounding", "Supply a role and independent reference for this report number."),
        "missing_or_invalid_role": ("grounding.role", "Name this operand's metric, period and function in the formula briefly."),
        "invalid_independent_grounding_reference": (reference_field, "Use paragraph source_id/start/end without cell_id; for a table use its physical cell_id, never a fragment_id."),
        "grounding_reference_does_not_contain_literal": ("grounding.reference", "Locate this same catalog number; the supplied reference points elsewhere."),
        "grounding_numeric_location_ambiguous": ("grounding.reference.start/end", "Narrow the span to this one number; keep broad headers in context_refs."),
        "invalid_grounding_context_refs": ("grounding.context_refs", "Use at most three visible source selectors for relevant headers or definitions."),
        "unlocatable_grounding_context_ref": ("grounding.context_refs", "Replace invalid context selectors with visible original coordinates."),
        "invalid_grounding_alignment_fields": ("grounding.alignment_fields", "Use only entity, metric, period, unit_scope or relation; omit inapplicable links."),
    }
    repairs = []
    for reason in binding["reasons"]:
        field, hint = hints[reason]
        item = {"leaf_id": binding["leaf_id"], "source_kind": source_kind,
                "code": reason, "field": field, "hint": hint}
        # Never propose coordinates for a nonnumeric or wrong-origin fragment.
        if binding["physical_verified"] and field.startswith("grounding.reference"):
            item["expected_reference"] = {key: actual[key] for key in
                ("source_id", "cell_id", "start", "end") if key in actual}
        repairs.append(item)
    return repairs


def _physical_key(binding):
    reference = binding.get("actual_reference")
    if not isinstance(reference, dict) or not binding.get("physical_verified"):
        return None
    return (binding["kind"], reference["source_id"], reference.get("cell_id"),
            reference.get("start"), reference.get("end"), reference.get("original_text_sha256"),
            tuple(binding["used_by_outputs"]))


def normalize_alignment(raw, view, fragments, previous=None, *, step=0, requests=(),
                        computation=None, plan=None, request_decisions=()):
    """Track sparse interpretations, exact selectors and every actual literal."""
    sanitized = deepcopy(raw)
    original_refs = {}
    if isinstance(sanitized, dict):
        sanitized.pop("bindings", None)  # Legacy duplicates never substitute grounding.
        for field in DIMENSIONS:
            item = sanitized.get(field)
            if isinstance(item, dict):
                original_refs[field] = item.pop("references", [])
    state, diagnostics = base.normalize_alignment(sanitized, view, fragments, previous,
        step=step, requests=requests, computation=computation)
    diagnostics = [item for item in diagnostics if item["code"] != "alignment_interpretation_without_located_basis"]
    updates = state["history"][-1]["updates"]
    for field, record in updates.items():
        refs = original_refs.get(field, [])
        if not isinstance(refs, list) or len(refs) > MAX_REFERENCES:
            refs = []
            diagnostics.append({"code": "alignment027_reference_limit", "dimension": field})
        located = [locate_selector(ref, view, fragments) for ref in refs]
        record["references"] = [ref for ref in located if ref is not None]
        record["physical_verified"] = bool(located) and all(ref is not None for ref in located)
        record["invalid_reference_count"] = sum(ref is None for ref in located)
        if record["invalid_reference_count"]:
            diagnostics.append({"code": "alignment027_unlocatable_selector", "dimension": field})
        if record["status"] in ("matched", "conflict") and not record["physical_verified"]:
            diagnostics.append({"code": "alignment027_interpretation_without_located_basis", "dimension": field})
        state["current"][field] = deepcopy(record)
    graph = _graph(plan)
    bindings, binding_diagnostics = _bindings(plan, view, fragments, graph, step, state["current"])
    diagnostics.extend(binding_diagnostics)
    state["bindings"] = bindings
    state["plan_dependencies"] = graph
    state["mechanism_version"] = 27
    state["automatic_identity_binding"] = True
    state["repair_events"] = deepcopy(previous.get("repair_events", [])) if isinstance(previous, dict) else []
    state["current_repair_events"] = []
    previous_bindings = previous.get("bindings", []) if isinstance(previous, dict) else []
    # Count only a demonstrable physical annotation transition for the same
    # original operand and output dependency. A changed role string, changed
    # value/source, or a model's assertion of resolution is not a repair.
    for binding in bindings:
        key = _physical_key(binding)
        if key is None or not binding["used_by_outputs"] or binding["disposition"] != "eligible":
            continue
        matches = [old for old in previous_bindings if _physical_key(old) == key
                   and old["disposition"] == "deferred"]
        if len(matches) != 1:
            continue
        old = matches[0]
        event = {"from_step": old["step"], "to_step": step, "leaf_id": binding["leaf_id"],
                 "previous_leaf_id": old["leaf_id"], "actual_reference": deepcopy(binding["actual_reference"]),
                 "output_ids": deepcopy(binding["used_by_outputs"]), "previous_reasons": deepcopy(old["reasons"]),
                 "scope": "physical_grounding_annotation_transition_not_semantic_or_label_correction"}
        state["current_repair_events"].append(event)
        state["repair_events"].append(deepcopy(event))
    state["request_flow"] = deepcopy(previous.get("request_flow", [])) if isinstance(previous, dict) else []
    decisions = {item["original_index"]: item for item in request_decisions
                 if isinstance(item, dict) and type(item.get("original_index")) is int}
    for field, record in updates.items():
        if record.get("critical") is not True or record["status"] not in ("conflict", "unresolved"):
            continue
        for index in record["request_indices"]:
            request = requests[index]
            decision = decisions.get(index, {})
            state["request_flow"].append({"step": step, "dimension": field, "original_request_index": index,
                "request_id": "request-" + str(index), "kind": request["kind"],
                "target": {key: deepcopy(request[key]) for key in ("query", "source_id", "mode", "rows", "constraints") if key in request},
                "selection": "model_linked_gap", "protocol_admission": decision.get("status", "not_supplied"),
                "protocol_reason": decision.get("reason"), "basis_located": record["physical_verified"],
                "delivery": "pending", "delivered_source_ids": [], "model_reported_resolution": False,
                "new_delivered_source_ids": [],
                "semantic_interpretations_verified": False})
    # Arrival does not resolve a gap. Only a subsequent explicit model update
    # is recorded, together with whether its original basis uses actual delivery.
    for flow in state["request_flow"]:
        record = updates.get(flow["dimension"])
        if flow["step"] >= step or record is None:
            continue
        if record["status"] in ("matched", "not_applicable") or record.get("resolution") == "resolved":
            flow["model_reported_resolution"] = True
            flow["resolution_step"] = step
            cited = {reference["source_id"] for reference in record["references"]}
            flow["new_delivered_basis"] = bool(cited & set(flow.get("new_delivered_source_ids", [])))
    state["history"][-1].update(updates=deepcopy(updates), bindings=deepcopy(bindings),
        plan_dependencies=deepcopy(graph), diagnostics=deepcopy(diagnostics),
        physical_grounding_repairs=deepcopy(state["current_repair_events"]))
    return state, diagnostics


def gate_plan(plan, state, view, fragments):
    """Defer only output closures with unresolved physical operand grounding."""
    stripped = strip_grounding(plan)
    if plan is None or not isinstance(state, dict):
        return stripped, []
    graph = state.get("plan_dependencies", {})
    if graph.get("global_errors"):
        return stripped, [{"code": "alignment027_generic_plan_error_delegated", "errors": graph["global_errors"]}]
    if state.get("evidence_version") != _version(view):
        return None, [{"code": "alignment027_stale_plan_binding"}]
    # Recheck actual numeric identities against the same delivered snapshot.
    actual_graph = _graph(plan)
    bindings, _ = _bindings(plan, view, fragments, actual_graph, state.get("step", 0), state.get("current"))
    if bindings != state.get("bindings") or actual_graph != graph:
        return None, [{"code": "alignment027_plan_binding_changed"}]
    bad = {item["leaf_id"]: item for item in bindings if item["disposition"] == "deferred"}
    generic_outputs = {item["output_id"] for item in graph.get("errors", [])}
    blocked = {output: [identity for identity in closure if identity in bad]
               for output, closure in graph.get("closures", {}).items() if output not in generic_outputs}
    blocked = {output: identities for output, identities in blocked.items() if identities}
    diagnostics = [{"code": "alignment027_output_deferred", "output_id": output,
                    "leaf_ids": identities, "reasons": {identity: bad[identity]["reasons"] for identity in identities},
                    "operand_repairs": [deepcopy(repair) for identity in identities
                                        for repair in bad[identity]["repair_details"]]}
                   for output, identities in blocked.items()]
    admitted_outputs = [output for output in graph.get("outputs", []) if output not in blocked]
    diagnostics.append({"code": "alignment027_gate_checked", "checked": len(bindings),
        "admitted": sum(item["disposition"] == "eligible" for item in bindings),
        "blocked": sum(item["disposition"] == "deferred" for item in bindings),
        "unused": sum(item["disposition"] == "unused" for item in bindings),
        "repair": sum(bool(set(item["output_ids"]) & set(admitted_outputs)) for item in state.get("current_repair_events", [])),
        "repair_scope": "physical_annotation_repaired_and_output_admitted_not_semantic_correctness",
        "admitted_output_ids": admitted_outputs,
        "blocked_output_ids": list(blocked), "semantic_interpretations_verified": False})
    if not graph.get("outputs"):
        return stripped, diagnostics
    retained = [output for output in graph["outputs"] if output not in blocked]
    if not retained:
        return None, diagnostics
    closure = {identity for output in retained for identity in graph["closures"].get(output, [])}
    stripped["outputs"] = retained
    for category in ("leaves", "nodes"):
        stripped[category] = [item for item in stripped[category] if item.get("id") in closure]
    return stripped, diagnostics


def prioritize_requests(requests, original_indices, state, *, step, r, mode):
    return base.prioritize_requests(requests, original_indices, state, step=step, r=r, mode=mode)


def observe_delivery(state, delivery, *, step, pack=None):
    """Record actual request admission/delivery without inferring resolution."""
    result = deepcopy(state)
    if not isinstance(result, dict) or not isinstance(delivery, dict):
        return result
    records = delivery.get("request_validation", delivery.get("requests", []))
    by_id = {item.get("request_id"): item for item in records if isinstance(item, dict)}
    admitted = {}
    if isinstance(pack, dict):
        for bundle in pack.get("admitted_bundles", []):
            admitted.setdefault(bundle.get("request_id"), []).extend(bundle.get("required_source_ids", []))
    for flow in result.get("request_flow", []):
        if flow["step"] != step:
            continue
        record = by_id.get(flow["request_id"])
        if record is not None:
            flow["delivery"] = record.get("status", "unknown")
            flow["delivery_reason"] = record.get("reason")
        flow["delivered_source_ids"] = list(dict.fromkeys(admitted.get(flow["request_id"], [])))
        flow["new_delivered_source_ids"] = [identity for identity in flow["delivered_source_ids"]
                                            if identity in delivery.get("new_source_ids", [])]
        flow["batch_progress"] = delivery.get("progress") is True
        flow["batch_new_source_ids"] = deepcopy(delivery.get("new_source_ids", []))
        flow["delivery_attribution_verified"] = isinstance(pack, dict)
    if result.get("history"):
        result["history"][-1]["observed_delivery"] = {"step": step,
            "request_flow": [deepcopy(flow) for flow in result.get("request_flow", []) if flow["step"] == step]}
    return result


def feedback(state, view=None):
    """Small state, physical failures and gap lineage for existing rounds only."""
    result = {"semantic_interpretations_verified": False, "current": {}}
    if not isinstance(state, dict):
        return result
    for field in DIMENSIONS:
        record = state.get("current", {}).get(field)
        if not isinstance(record, dict):
            continue
        brief = {"status": record["status"], "basis_located": record.get("physical_verified", False)}
        if record.get("critical") is True:
            brief["critical"] = True
        if record.get("stale") or (view is not None and record.get("evidence_version") != _version(view)):
            brief["stale"] = True
        result["current"][field] = brief
    bindings = sorted(state.get("bindings", []), key=lambda item: item["disposition"] != "deferred")
    deferred = [item for item in bindings if item["used_by_outputs"] and item["disposition"] == "deferred"]
    result["deferred_grounding"] = [{"leaf_id": item["leaf_id"][:64],
        "outputs": [output[:64] for output in item["used_by_outputs"][:3]], "reasons": item["reasons"][:3]}
        for item in deferred[:4]]
    result["deferred_operand_count"] = len(deferred)
    output_checks = {}
    for binding in bindings:
        uncertain = {field: record["status"] for field, record in binding.get("model_alignment_checks", {}).items()
                     if record["status"] in ("conflict", "unresolved") or record["stale"]}
        if uncertain:
            for output in binding["used_by_outputs"]:
                output_checks.setdefault(output[:64], {}).update(uncertain)
    if output_checks:
        result["model_alignment_for_outputs"] = dict(list(output_checks.items())[:2])
    flows = state.get("request_flow", [])
    result["gap_requests"] = [{key: deepcopy(flow[key]) for key in
        ("step", "dimension", "original_request_index", "protocol_admission", "delivery", "model_reported_resolution")}
        for flow in flows[-2:]]
    result["missing_gap_requests"] = [field for field, record in state.get("current", {}).items()
        if record.get("critical") is True and record["status"] in ("conflict", "unresolved")
        and (record.get("step") != state.get("step") or not record.get("request_indices"))]
    result["repair_count"] = len(state.get("repair_events", []))
    if result["repair_count"]:
        result["repair_scope"] = "physical_annotation_only"
    def size():
        return len(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    if size() > MAX_FEEDBACK_CHARACTERS:
        # Request details remain in artifacts; blocked dependency reasons take
        # priority in the existing next/final model request.
        result.pop("gap_requests", None)
    while size() > MAX_FEEDBACK_CHARACTERS and len(result["deferred_grounding"]) > 1:
        result["deferred_grounding"].pop()
    return result
