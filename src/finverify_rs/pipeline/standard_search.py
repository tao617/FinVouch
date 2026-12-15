"""Free-text, within-filing search for the ReAct baseline."""
from . import protocol_common as protocol
from .retrieval import Candidate, TOP_K
from .joint_retrieval import rerank_union
from .budget import CandidateRejected


# Keep the Base Agent's decision and calculation instructions byte-for-byte.
# Replace only the section describing FinVouch's acquisition interface.
STEP = protocol.STEP.split("Acquisition belongs to R", 1)[0] + """You may use
standard search over this filing when the current evidence is insufficient.
Choose a short free-text query likely to retrieve a missing fact. To search,
return {"action":"continue","analysis":"...","requests":[{"kind":"query",
"query":"search terms","reason":"why this evidence is needed"}]}. You may
also supply a calculation_plan. Each search returns up to ten original blocks
ranked by ordinary keyword and dense retrieval, replacing the previous evidence.
Inspect the returned evidence in the next round. Make at most one query per
round when LIMITS permits it. When ready, submit your verdict."""


def prompt(mode):
    if mode != "merged":
        return STEP
    return STEP.replace(
        "ranked by ordinary keyword and dense retrieval, replacing the previous evidence.",
        "selected by a shared reranker from the current evidence and the new keyword\n"
        "and dense search candidates. The ten highest-ranked blocks form the next evidence.")


def filter_requests(analysis, warnings):
    """Keep only ordinary free-text queries. No other request reaches a tool."""
    queries = []
    for decision in analysis.get("_program", {}).get("request_decisions", []):
        if decision["status"] != "admitted":
            continue
        request = analysis["requests"][decision["normalized_index"]]
        if request["kind"] == "query":
            decision["normalized_index"] = len(queries)
            queries.append(request)
        else:
            decision.pop("normalized_index")
            decision.update(status="rejected", reason="standard_search_query_only")
            warnings.append(protocol.diagnostic("standard_search_query_only",
                                                request_index=decision["original_index"]))
    analysis["requests"] = queries


def execute(query, retriever, service, session, step, mode):
    """Apply the requested search policy and display selected blocks in filing order."""
    recalled, _ = retriever.retrieve(query, service.embedding(query), 0, phase="standard_search")
    candidates = list(recalled)
    snapshot_before = session.current["freeze_sha256"]
    observation = {"step": step, "query": query, "report": retriever.report.name,
                   "snapshot_before": snapshot_before}
    if mode == "merged":
        active = list(dict.fromkeys(s["context_id"] for s in session.current["sources"]))
        report_order = {cid: index for index, cid in enumerate(retriever.report.order)}
        recalled_ids = [c.cid for c in recalled]
        old_only = sorted(set(active) - set(recalled_ids), key=report_order.__getitem__)
        next_rank = max((c.rank for c in recalled), default=0) + 1
        for offset, cid in enumerate(old_only):
            candidates.append(Candidate(cid, 0.0, next_rank + offset))
        observation.update(active_context_ids=active, recalled_context_ids=recalled_ids)
    observation["pool_context_ids"] = [c.cid for c in candidates]
    if mode == "react":
        ranked = candidates[:TOP_K]
    else:
        try:
            order, trace = rerank_union(candidates, retriever.report, retriever.tokens, query, service)
        except CandidateRejected as exc:
            observation.update(preflight_rejection=str(exc), ranked_context_ids=[],
                               returned_context_ids=[], snapshot_after=snapshot_before)
            return session.current, observation
        by_id = {c.cid: c for c in candidates}
        ranked = [by_id[cid] for cid in order[:TOP_K]]
        observation.update(scored_blocks=trace["block_scores"], rerank_calls=trace["model_reranker_calls"],
                           reference_tokens=trace["logical_ref_tokens"])
    bundles = retriever.bundles(ranked, 0, phase="standard_search")
    snapshot_before = session.current["freeze_sha256"]
    selected = [bundle["cid"] for bundle in bundles]
    sources = [source for bundle in bundles for source in bundle["sources"]]
    if sources:
        pack, registry = session.proposal(sources, [], [], step=step, selection={
            "status": "standard_search", "ranked_context_ids": [candidate.cid for candidate in ranked],
            "context_ids": selected})
        session.commit(pack, registry)
    observation.update(ranked_context_ids=[c.cid for c in ranked], returned_context_ids=selected,
                       snapshot_after=session.current["freeze_sha256"])
    return session.current, observation
