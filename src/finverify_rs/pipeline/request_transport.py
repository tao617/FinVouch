"""029 exact request identity and physical evidence lineage, without semantics.

No suffix/alias matching is permitted. A model's report of resolution and its
reference to attributable new original evidence remain separate observations.
"""
from copy import deepcopy
import hashlib
import json


def _namespace(value):
    if (not isinstance(value, dict) or set(value) != {"task_id", "R", "S"}
            or not isinstance(value["task_id"], str) or not value["task_id"]
            or len(value["task_id"]) > 256 or type(value["R"]) is not int
            or value["R"] not in (0, 1) or type(value["S"]) is not int or value["S"] not in (0, 1)):
        raise ValueError("request029_namespace_required")
    return {"task_id": value["task_id"], "R": value["R"], "S": value["S"]}


def _coverage(sources):
    from .evidence import physical_content
    try:
        return physical_content(sources)
    except (KeyError, TypeError, ValueError):
        return None


def _new_physical(source, before):
    """Subtract original paragraph intervals/HTML rows, never source labels."""
    if not isinstance(before, dict):
        return {"paragraph_spans": [], "table_rows": []}
    cid, locator = source["context_id"], source["locator"]
    if "table_index" in locator:
        old_rows = {tuple(row) for row in before.get("table_rows", [])}
        rows = [[cid, locator["table_index"], row] for row in locator["rows"]
                if (cid, locator["table_index"], row) not in old_rows]
        return {"paragraph_spans": [], "table_rows": rows}
    spans = [(locator["start"], locator["end"])]
    for old_cid, start, end in before.get("paragraph_spans", []):
        if old_cid != cid:
            continue
        remaining = []
        for lo, hi in spans:
            if end <= lo or start >= hi:
                remaining.append((lo, hi))
            else:
                if lo < start:
                    remaining.append((lo, start))
                if end < hi:
                    remaining.append((end, hi))
        spans = remaining
    return {"paragraph_spans": [[cid, lo, hi] for lo, hi in spans if lo < hi], "table_rows": []}


def _reference_uses_new(reference, source, novelty):
    if not isinstance(source, dict) or not isinstance(novelty, dict):
        return False
    cid, locator = source["context_id"], source["locator"]
    if "table_index" in locator:
        new_rows = {tuple(row) for row in novelty.get("table_rows", [])}
        if "cell_id" not in reference:
            return reference.get("whole_source") is True and bool(new_rows)
        try:
            for line in source["text"].splitlines():
                row = json.loads(line)
                for cell in row["cells"]:
                    if cell.get("cell_id") == reference["cell_id"]:
                        return (cid, locator["table_index"], cell["row"]) in new_rows
        except (KeyError, TypeError, ValueError):
            return False
        return False
    start, end = reference.get("start"), reference.get("end")
    if type(start) is not int or type(end) is not int or start >= end:
        return False
    absolute_start, absolute_end = locator["start"] + start, locator["start"] + end
    return any(other == cid and absolute_start < hi and lo < absolute_end
               for other, lo, hi in novelty.get("paragraph_spans", []))


def canonical_request_id(request_namespace, step, original_index):
    scope = _namespace(request_namespace)
    if type(step) is not int or step < 0 or type(original_index) is not int or original_index < 0:
        raise ValueError("request029_nonnegative_original_coordinates_required")
    key = {"version": 29, **scope, "step": step, "original_index": original_index}
    raw = json.dumps(key, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return "q029:" + hashlib.sha256(raw).hexdigest()


def bind_request_flow(state, request_namespace, *, view=None):
    result = deepcopy(state)
    if not isinstance(result, dict):
        return result
    try:
        scope = _namespace(request_namespace)
    except ValueError:
        scope = None
    result["request_identity_namespace"] = scope
    result["request_identity_verified"] = scope is not None
    if isinstance(view, dict):
        result["evidence_physical_coverage"] = _coverage(view.get("sources", []))
        result["evidence_source_ids"] = sorted({source["source_id"] for source in view.get("sources", [])
                                              if isinstance(source, dict) and isinstance(source.get("source_id"), str)})
    for flow in result.get("request_flow", []):
        if scope is None:
            flow.update(request_id=None, request_identity_verified=False,
                        delivery_attribution_verified=False, physical_resolution_basis_verified=False)
            continue
        identity = canonical_request_id(scope, flow["step"], flow["original_request_index"])
        fresh = flow.get("request_id") != identity
        flow.update(request_id=identity, request_identity_verified=True,
                    request_key={**scope, "step": flow["step"], "original_index": flow["original_request_index"]})
        if fresh:
            flow.update(delivery_attribution_verified=False, physical_delivery_match=False,
                        basis_novelty_verified=False, new_delivered_basis=False,
                        new_delivered_basis_referenced=False, physical_resolution_basis_verified=False,
                        delivered_source_ids=[], new_delivered_source_ids=[],
                        delivery="rejected" if flow.get("protocol_admission") == "rejected" else "not_dispatched")
    return result


def observe_delivery(state, delivery, *, step, pack=None):
    """Attribute only exact-ID, admitted, actually new and delivered sources."""
    result = deepcopy(state)
    if not isinstance(result, dict) or not isinstance(delivery, dict):
        return result
    scope = result.get("request_identity_namespace")
    source_by_id = {source["source_id"]: source for source in (pack or {}).get("sources", [])
                    if isinstance(source, dict) and isinstance(source.get("source_id"), str)}
    present = set(source_by_id)
    before = set(result.get("evidence_source_ids", []))
    declared_new = set(delivery.get("new_source_ids", []))
    snapshot_valid = (isinstance(pack, dict)
        and delivery.get("original_snapshot_sha256") == result.get("evidence_version", {}).get("snapshot_sha256")
        and isinstance(delivery.get("original_snapshot_sha256"), str)
        and delivery.get("updated_snapshot_sha256") == pack.get("freeze_sha256")
        and isinstance(pack.get("freeze_sha256"), str))
    records = delivery.get("request_validation", [])
    bundles = (pack or {}).get("admitted_bundles", [])
    for flow in result.get("request_flow", []):
        if flow.get("step") != step:
            continue
        errors = []
        try:
            expected = canonical_request_id(scope, step, flow["original_request_index"])
        except (ValueError, KeyError):
            expected = None
        matches = [row for row in records if isinstance(row, dict) and row.get("request_id") == expected]
        valid_record = (expected is not None and flow.get("request_id") == expected
            and flow.get("request_identity_verified") is True
            and flow.get("protocol_admission") == "admitted" and len(matches) == 1
            and matches[0].get("request_index") == flow["original_request_index"]
            and matches[0].get("status") == "validated")
        if not valid_record:
            errors.append("no_unique_admitted_canonical_validation")
        if not snapshot_valid:
            errors.append("delivery_snapshot_not_bound")
        matched_bundles = [bundle for bundle in bundles if isinstance(bundle, dict)
                           and expected is not None and bundle.get("request_id") == expected]
        ids = set()
        for bundle in matched_bundles:
            required = bundle.get("required_source_ids")
            if not isinstance(required, list) or not required or not all(isinstance(x, str) for x in required):
                errors.append("malformed_matching_bundle")
            elif not set(required) <= present:
                errors.append("matching_bundle_source_not_delivered")
            else:
                ids.update(required)
        physical = bool(ids) and not errors
        delivered = sorted(ids) if physical else []
        candidates = sorted(ids & declared_new - before) if physical else []
        physical_by_source = {}
        for identity in candidates:
            delta = _new_physical(source_by_id[identity], result.get("evidence_physical_coverage"))
            if delta["paragraph_spans"] or delta["table_rows"]:
                physical_by_source[identity] = delta
        novel = sorted(physical_by_source)
        record = matches[0] if len(matches) == 1 else {}
        flow.update(protocol_validation_status=record.get("status"),
            delivery_reason=record.get("reason"), delivered_source_ids=delivered,
            new_delivered_source_ids=novel, new_physical_basis_by_source=physical_by_source,
            source_id_novel_but_physically_covered=sorted(set(candidates) - set(novel)),
            physical_delivery_match=physical,
            basis_novelty_verified=bool(novel), delivery_attribution_verified=bool(novel),
            delivery_attribution_scope="exact_canonical_request_to_new_delivered_original_source",
            attribution_errors=list(dict.fromkeys(errors)), batch_progress=delivery.get("progress") is True,
            batch_new_source_ids=sorted(declared_new), semantic_interpretations_verified=False,
            delivery=("new_evidence_delivered" if novel else "prior_evidence_reused" if physical
                      else "rejected" if record.get("status") == "rejected"
                      or flow.get("protocol_admission") == "rejected" else "no_verified_delivery"))
        # Evidence arrival alone never resolves an interpretation.
        flow.update(new_delivered_basis=False, new_delivered_basis_referenced=False,
                    physical_resolution_basis_verified=False)
    if result.get("history"):
        result["history"][-1]["observed_delivery"] = {"step": step,
            "request_flow": [deepcopy(flow) for flow in result.get("request_flow", []) if flow.get("step") == step]}
    return result


def record_resolution_updates(state, *, step, view=None):
    result = deepcopy(state)
    if not isinstance(result, dict):
        return result
    updates = result.get("history", [{}])[-1].get("updates", {}) if result.get("history") else {}
    for flow in result.get("request_flow", []):
        record = updates.get(flow.get("dimension"))
        flow.update(current_model_update_observed=False, new_delivered_basis=False,
                    new_delivered_basis_referenced=False, physical_resolution_basis_verified=False,
                    resolution_basis_source_ids=[])
        if flow.get("step", step) >= step or not isinstance(record, dict):
            continue
        flow["current_model_update_observed"] = True
        claimed = record.get("status") in ("matched", "not_applicable") or record.get("resolution") == "resolved"
        located = record.get("physical_verified") is True and record.get("step") == step
        sources = {source["source_id"]: source for source in (view or {}).get("sources", [])
                   if isinstance(source, dict) and isinstance(source.get("source_id"), str)}
        basis = sorted({ref["source_id"] for ref in record.get("references", [])
            if isinstance(ref, dict) and ref.get("source_id") in flow.get("new_delivered_source_ids", [])
            and _reference_uses_new(ref, sources.get(ref["source_id"]),
                                   flow.get("new_physical_basis_by_source", {}).get(ref["source_id"]))}) if located else []
        physical = bool(claimed and basis and flow.get("delivery_attribution_verified") is True)
        flow.update(model_reported_resolution=claimed, resolution_step=step,
            new_delivered_basis=physical, new_delivered_basis_referenced=bool(basis),
            physical_resolution_basis_verified=physical, resolution_basis_source_ids=basis,
            semantic_interpretations_verified=False)
        flow.setdefault("resolution_history", []).append({"step": step,
            "model_reported_resolution": claimed, "located_new_basis_source_ids": basis,
            "physical_resolution_basis_verified": physical, "semantic_interpretations_verified": False})
    return result


def observe_not_executed(state, summary, *, step):
    result = deepcopy(state)
    if not isinstance(result, dict):
        return result
    records = summary.get("requests", []) if isinstance(summary, dict) else []
    for flow in result.get("request_flow", []):
        if flow.get("step") != step:
            continue
        matches = [row for row in records if row.get("request_id") == flow.get("request_id")]
        reason = matches[0].get("reason") if len(matches) == 1 else "no_acquisition_dispatched"
        flow.update(delivery="rejected" if flow.get("protocol_admission") == "rejected" else "not_executed",
            delivery_reason=reason, physical_delivery_match=False, delivery_attribution_verified=False,
            basis_novelty_verified=False, delivered_source_ids=[], new_delivered_source_ids=[],
            new_delivered_basis=False, new_delivered_basis_referenced=False,
            physical_resolution_basis_verified=False)
    return result


def feedback_flow(state):
    """Keep unresolved earlier gaps and latest-round mappings within caller budget.

    IDs are execution-scoped. Cross-segment exports must group by
    (execution_id, request_id), never by request_id alone.
    """
    if not isinstance(state, dict):
        return []
    flows = state.get("request_flow", [])
    if not flows:
        return []
    latest = max(flow["step"] for flow in flows)
    groups = {}
    for flow in flows:
        history = flow.get("resolution_history", [])
        last = history[-1] if history else {}
        claimed = last.get("model_reported_resolution", flow.get("model_reported_resolution")) is True
        physical_basis = last.get("physical_resolution_basis_verified", flow.get("physical_resolution_basis_verified")) is True
        if flow["step"] != latest and claimed and physical_basis:
            continue
        identity = flow.get("request_id")
        group = groups.setdefault(identity, {"step": flow["step"],
            "original_request_index": flow["original_request_index"], "request_id": identity,
            "dimensions": [], "delivery": flow.get("delivery"), "new_delivered_source_ids": [],
            "claimed_resolution_fields": [], "physical_new_basis_fields": [],
            "unresolved_fields": [], "claimed_without_new_basis_fields": [], "identity_scope": "execution"})
        if flow["dimension"] not in group["dimensions"]:
            group["dimensions"].append(flow["dimension"])
        group["new_delivered_source_ids"].extend(flow.get("new_delivered_source_ids", []))
        if claimed:
            group["claimed_resolution_fields"].append(flow["dimension"])
            if not physical_basis:
                group["claimed_without_new_basis_fields"].append(flow["dimension"])
        if not (claimed and physical_basis):
            group["unresolved_fields"].append(flow["dimension"])
        if physical_basis:
            group["physical_new_basis_fields"].append(flow["dimension"])
    result = []
    for group in sorted(groups.values(), key=lambda item: (
            not bool(item["unresolved_fields"]), item["step"], item["original_request_index"])):
        sources = sorted(set(group["new_delivered_source_ids"]))
        group.update(new_delivered_source_ids=sources[:8], new_delivered_source_count=len(sources),
                     new_delivered_sources_omitted=len(sources) > 8)
        result.append(group)
    return result
