"""Whole-pool, same-round scoring without historic scores or a new-source quota."""
from copy import deepcopy
import math

from .budget import CandidateRejected
from .snapshots import merge_sources
from finverify_rs.core.data import canonical, digest
from finverify_rs.core.services import DispatchGuard, PhysicalGuardError


def union_pool(report, active, recalled, read_bundles, retriever):
    """One packet per original block; retain all row hits and request ownership."""
    from .retrieval import Candidate
    candidates, packets = {}, {}

    def ensure(cid, item=None):
        if cid not in report.contexts:
            raise ValueError("R031_foreign_original_block")
        if cid not in candidates:
            candidates[cid] = Candidate(cid, 0.0, len(candidates), [])
            packets[cid] = {"cid": cid, "sources": [], "attributions": []}
        if item is not None:
            for hit in getattr(item, "hits", []):
                if hit not in candidates[cid].hits:
                    candidates[cid].hits.append(deepcopy(hit))
        return packets[cid]

    # Recall ranks precede deterministic original-order old-only/read-only ties.
    for item, _ in recalled:
        ensure(item.cid, item)
    order = {cid: index for index, cid in enumerate(report.order)}
    for cid in sorted({s["context_id"] for s in active}, key=order.get):
        ensure(cid)
    for source in active:
        p = ensure(source["context_id"])
        p["sources"] = merge_sources(p["sources"], [source], report)

    def add_bundle(bundle, request_id):
        cid = bundle["cid"]
        required_ids = set(bundle.get("required_source_ids", [bundle["sources"][0]["source_id"]]))
        required = [s for s in bundle["sources"] if s["source_id"] in required_ids]
        if not required or {s["source_id"] for s in required} != required_ids:
            raise ValueError("R031_required_packet_missing")
        if any(s["context_id"] != cid for s in required):
            raise ValueError("R031_required_packet_crosses_original_block")
        p = ensure(cid)
        p["sources"] = merge_sources(p["sources"], required, report)
        if request_id is not None:
            attribution = {"request_id": request_id, "required_source_ids": sorted(required_ids)}
            if attribution not in p["attributions"]:
                p["attributions"].append(attribution)
        # Optional cross-block text becomes an independent, scored block packet.
        for source in bundle["sources"]:
            if source["source_id"] in required_ids:
                continue
            p = ensure(source["context_id"])
            p["sources"] = merge_sources(p["sources"], [source], report)
            if request_id is not None:
                attribution = {"request_id": request_id, "required_source_ids": [source["source_id"]]}
                if attribution not in p["attributions"]:
                    p["attributions"].append(attribution)

    # Call bundling only once per recalled block after row-hit union; no top3.
    owners = {}
    for item, rid in recalled:
        owners.setdefault(item.cid, [])
        if rid not in owners[item.cid]:
            owners[item.cid].append(rid)
    for cid, ids in owners.items():
        for bundle in retriever.bundles([candidates[cid]], 1, phase="supplement"):
            for rid in ids:
                add_bundle(bundle, rid)
    for bundle, rid in read_bundles:
        add_bundle(bundle, rid)
    return list(candidates.values()), packets


def rerank_union(candidates, report, tokens, query, service):
    """Preflight the entire union, then score all blocks with one query/config."""
    from .retrieval import (PAIR_TOKEN_CAP, LOGICAL_REFERENCE_CAP, LOGICAL_PAIR_CAP,
                            BATCH_PAIR_CAP, BATCH_TOKEN_CAP, PHYSICAL_PAIR_CAP, PHYSICAL_REFERENCE_CAP)
    if not isinstance(query, str) or not query.strip():
        raise ValueError("R031_complete_statement_query_required")
    if len({c.cid for c in candidates}) != len(candidates):
        raise ValueError("R031_duplicate_joint_block")
    if len(candidates) > LOGICAL_PAIR_CAP:
        raise CandidateRejected("joint_logical_pair_cap")
    plan, refs = [], 0
    for candidate in candidates:
        text = report.contexts[candidate.cid]["context"]
        source = report.paragraph(candidate.cid, 0, len(text))
        if not report.verify_source(source):
            raise ValueError("R031_rerank_source_identity_mismatch")
        document = canonical(source)
        count = tokens.count(query + service.rerank_instruction + document)
        if count > PAIR_TOKEN_CAP:
            raise CandidateRejected("joint_complete_block_pair_cap")
        refs += count
        plan.append({"cid": candidate.cid, "document": document, "tokens": count,
                     "source_id": source["source_id"], "document_sha256": digest(document)})
    if refs > LOGICAL_REFERENCE_CAP:
        raise CandidateRejected("joint_logical_reference_cap")
    batches, pending, size = [], [], 0
    for item in plan:
        if pending and (len(pending) >= BATCH_PAIR_CAP or size + item["tokens"] > BATCH_TOKEN_CAP):
            batches.append(pending)
            pending, size = [], 0
        pending.append(item)
        size += item["tokens"]
    if pending:
        batches.append(pending)
    if len(plan) > PHYSICAL_PAIR_CAP or refs > PHYSICAL_REFERENCE_CAP:
        raise CandidateRejected("joint_physical_preflight_cap")
    ledger = getattr(service, "ledger", None)
    charges = {"total_calls": len(batches), "rerank_calls": len(batches),
               "rerank_pairs": len(plan), "rerank_ref": refs}
    if ledger is not None:
        # This is an availability check, not a reservation. The original
        # atomic dispatch guard still owns races, retries, stops and debits.
        with ledger.lock:
            if ledger.stopped:
                from finverify_rs.core.services import StageStopped
                raise StageStopped(ledger.stopped)
            if any(ledger.used[k] + v > ledger.caps[k] for k, v in charges.items()):
                raise CandidateRejected("joint_global_service_preflight_cap")
    trace = {"method": "R031_complete_union_same_round_rerank", "rerank_query": query,
             "pool_context_ids": [c.cid for c in candidates], "pool_count": len(candidates),
             "logical_pairs": len(plan), "logical_ref_tokens": refs, "plan": plan,
             "physical_pairs": 0, "physical_ref_tokens": 0, "model_reranker_calls": 0,
             "block_scores": [], "batches": [], "historic_scores_used": False,
             "fallback": None, "omitted": []}
    scores = {}
    try:
        for index, batch in enumerate(batches):
            pairs, count = len(batch), sum(item["tokens"] for item in batch)

            def check_dispatch(attempt):
                if trace["physical_pairs"] + pairs > PHYSICAL_PAIR_CAP or trace["physical_ref_tokens"] + count > PHYSICAL_REFERENCE_CAP:
                    raise PhysicalGuardError("rerank_retry_physical_budget_guard")

            def commit_dispatch(attempt):
                trace["physical_pairs"] += pairs
                trace["physical_ref_tokens"] += count
                trace["model_reranker_calls"] += 1

            service.set_context(batch=index, phase="rerank", retrieval_phase="supplement")
            values = service.rerank(query, [item["document"] for item in batch],
                                    before_dispatch=DispatchGuard(check_dispatch, commit_dispatch))
            if not isinstance(values, (list, tuple)) or len(values) != len(batch):
                raise ValueError("R031_incomplete_same_round_score_coverage")
            trace["batches"].append({"context_ids": [v["cid"] for v in batch], "scores": list(values)})
            for item, score in zip(batch, values, strict=True):
                if type(score) not in (int, float) or not math.isfinite(score):
                    raise ValueError("R031_invalid_same_round_score")
                scores[item["cid"]] = score
                trace["block_scores"].append({"cid": item["cid"], "score": score})
    except Exception as exc:
        trace["error"] = str(exc)
        exc.rerank_trace = trace
        raise
    if set(scores) != {c.cid for c in candidates}:
        raise ValueError("R031_incomplete_same_round_score_coverage")
    report_order = {cid: index for index, cid in enumerate(report.order)}
    ranked = sorted(candidates, key=lambda c: (-scores[c.cid], c.rank, report_order[c.cid]))
    trace["ranked_context_ids"] = [c.cid for c in ranked]
    return [c.cid for c in ranked], trace
