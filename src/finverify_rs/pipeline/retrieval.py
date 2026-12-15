"""Original-block hybrid retrieval followed by the public model reranker.

R0 uses ordinary block recall. R1 adds the raw row/heading search view during
initial recall and supplementation, before fixed RRF.
Each fused candidate is scored once as its complete original context block;
there are no query-selected windows or competing delivery representations.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import re

from ..runtime import load_base
from .evidence import detached, ordinary_non_table_spans, prepare_table_structure, table_row_closure

load_base()  # Register the baseline's reviewed dependency paths only.
from finverify_rs.core.data import canonical, digest
from finverify_rs.core.services import DispatchGuard, PhysicalGuardError
from haystack import Document
from finverify_rs._engine.retrieval import ExactBM25

RETRIEVAL_DEPTH = 60
RRF_K = 60
TOP_K = 10
RETRIEVAL_SCOPE = "original_block_BM25_dense_RRF_reranker;R1_initial_and_supplement_structured_rows_v3"
PAIR_TOKEN_CAP = 24000
LOGICAL_REFERENCE_CAP = 100000
LOGICAL_PAIR_CAP = 120
BATCH_PAIR_CAP = 30
BATCH_TOKEN_CAP = 24000
PHYSICAL_PAIR_CAP = 240
PHYSICAL_REFERENCE_CAP = 200000
_ASSOCIATION = re.compile(r"(?i)\b(?:20\d{2}|millions?|thousands?|billions?|months?|years?|note|footnote|table|percent)\b")


@dataclass
class Candidate:
    cid: str
    fusion: float
    rank: int
    hits: list[dict] = field(default_factory=list)
    score: float | None = None


class RetrieverLite:
    """Reuse raw preparation material without inheriting its method logic."""

    def __init__(self, prepared):
        self.base = prepared
        self.report, self.tokens = prepared.report, prepared.tokens
        # The caller binds the method's R. A shared raw R0 lease is also valid
        # for R1; the lease's legacy child-view flag is deliberately ignored.
        self.r_condition = None
        self._active_r = None
        self._structures = {}
        self._row_sparse = None

    def _check_r(self, r):
        if type(r) is not int or r not in (0, 1):
            raise ValueError("invalid_R_condition")
        if self.r_condition is not None and r != self.r_condition:
            raise ValueError("prepared_retriever_R_condition_changed")

    def _check_phase(self, r, phase):
        self._check_r(r)
        if phase not in ("initial", "supplement", "standard_search"):
            raise ValueError("invalid_retrieval_phase")
        if phase == "standard_search" and r != 0:
            raise ValueError("standard_search_uses_ordinary_block_indexes")
        if r == 0 and phase == "supplement":
            raise ValueError("R0_forbids_supplemental_retrieval")

    def _structure(self, cid, ti):
        key = (cid, ti)
        if key not in self._structures:
            self._structures[key] = prepare_table_structure(self.report, cid, ti)
        return self._structures[key]

    def closed_table(self, source):
        if not self.report.verify_source(source):
            raise ValueError("candidate_original_source_identity_mismatch")
        loc = source["locator"]
        if "table_index" not in loc:
            return detached(source)
        cid, ti = source["context_id"], loc["table_index"]
        return self.report.table_source(cid, ti, table_row_closure(
            self.report, cid, ti, loc["rows"], _structure=self._structure(cid, ti)))

    def related_candidates(self, cid):
        """At most two first-128-token nearby raw association candidates."""
        position = self.report.order.index(cid)
        result = []
        for index in range(max(0, position - 2), min(len(self.report.order), position + 3)):
            other = self.report.order[index]
            context = self.report.contexts[other]
            if other == cid or context["type"] == "table":
                continue
            # Inspect only this fixed original prefix, not query-best windows.
            span = next(iter(self.tokens.spans(context["context"], 128, 0)), None)
            if span and _ASSOCIATION.search(context["context"][span[0]:span[1]]):
                result.append(self.report.paragraph(other, *span, "association_candidate"))
                if len(result) == 2:
                    break
        return result

    def _structured_index(self):
        if self._row_sparse is None:
            documents = []
            for cid in self.report.order:
                text = self.report.contexts[cid]["context"]
                title = text[:text.find("|")] if "|" in text else ""
                notes = self.related_candidates(cid) if self.report.tables.get(cid) else []
                for ti, table in enumerate(self.report.tables.get(cid, ())):
                    structure = self._structure(cid, ti)
                    for row in table["rows"]:
                        if not any(cell["text"].strip() for cell in row["cells"]):
                            continue
                        index = row["row"]
                        # Search uses this row and raw local heading/unit
                        # candidates. The larger delivery prefix is not copied
                        # into every search document as repeated body facts.
                        selected = sorted({index} | structure["local"][index] |
                                          structure["unit_candidates"])
                        projection = "\n".join([title,
                            *("\t".join(cell["text"] for cell in structure["rows_by_id"][ri]["cells"])
                              for ri in selected), *(note["text"] for note in notes)])
                        # This search projection is never delivered as fact.
                        documents.append(Document(id=f"{cid}/row/{ti}/{index}", content=projection,
                            meta={"parent": cid, "table_index": ti, "row": index}))
            self._row_sparse = ExactBM25(documents)
        return self._row_sparse

    def retrieve(self, query, embedding, r, *, phase="initial"):
        self._check_phase(r, phase)
        self._active_r = r
        if not isinstance(query, str) or not query.strip():
            raise ValueError("original_query_required")
        sparse = self.base.parent.run(query, top_k=RETRIEVAL_DEPTH)["documents"][:RETRIEVAL_DEPTH]
        dense = self.base.dense.run(embedding, top_k=RETRIEVAL_DEPTH)["documents"][:RETRIEVAL_DEPTH]
        views = [("original_bm25", [doc.id for doc in sparse]),
                 ("original_dense", [doc.id for doc in dense])]
        hits, row_trace = defaultdict(list), []
        if r == 1:
            rows = self._structured_index().run(query, top_k=RETRIEVAL_DEPTH)["documents"]
            parents, seen = [], set()
            for rank, doc in enumerate(rows, 1):
                cid = doc.meta["parent"]
                if cid not in seen:
                    parents.append(cid)
                    seen.add(cid)
                hit = {"table_index": doc.meta["table_index"], "row": doc.meta["row"],
                       "view_rank": rank, "view_id": doc.id}
                hits[cid].append(hit)
                row_trace.append({"context_id": cid, **hit})
            views.append(("structured_rows_mapped_to_original_blocks", parents))
        scores = defaultdict(float)
        ranks = defaultdict(dict)
        # Equal fixed weights. Deduplication is by original block within each
        # view; repeated row hits cannot multiply a parent's RRF contribution.
        for name, ids in views:
            unique = list(dict.fromkeys(ids))[:RETRIEVAL_DEPTH]
            for rank, cid in enumerate(unique, 1):
                if cid not in self.report.contexts:
                    raise ValueError("retrieval_original_block_identity_mismatch")
                scores[cid] += 1.0 / (RRF_K + rank)
                ranks[cid][name] = rank
        report_order = {cid: index for index, cid in enumerate(self.report.order)}
        fused = sorted(scores, key=lambda cid: (-scores[cid], report_order[cid]))[:RETRIEVAL_DEPTH]
        candidates = [Candidate(cid, scores[cid], rank, detached(hits.get(cid, [])))
                      for rank, cid in enumerate(fused)]
        return candidates, {"query": query, "scope": RETRIEVAL_SCOPE, "R": r, "phase": phase,
            "view_names": [name for name, _ in views], "views": [ids for _, ids in views],
            "weights": [1] * len(views), "rrf_k": RRF_K, "rank_base": 1,
            "recall_depth": RETRIEVAL_DEPTH, "fused": fused,
            "fusion_scores": dict(scores), "parent_view_ranks": dict(ranks),
            "structured_row_hits": row_trace, "model_reranker_calls": 0,
            "reranker_required_for_selection": True,
            "selection_unit": "original_context_id", "tie_break": "original_report_order",
            "structural_semantics_verified": False}

    def rerank(self, candidates, original, query, service, prepared=False, *, phase="initial"):
        """Score each full block once with the original shared rerank limits.

The fixed RRF pool has at most 60 blocks. A block that cannot fit the original
pair/logical reference limits is explicitly omitted, never shortened or
admitted by an unscored RRF fallback. The public service validates response
indices and orders its returned scores; this boundary additionally requires
complete finite score coverage before any selection can be returned.
"""
        r = self._active_r if self._active_r is not None else getattr(service, "r_condition", None)
        self._check_phase(r, phase)
        if not isinstance(original, str) or not original.strip():
            raise ValueError("original_statement_required_for_rerank")
        ordered = sorted(candidates, key=lambda item: item.rank)
        if len(ordered) > RETRIEVAL_DEPTH or len({item.cid for item in ordered}) != len(ordered):
            raise ValueError("invalid_rerank_original_block_pool")
        plan, omitted, references = [], [], 0
        for candidate in ordered:
            candidate.score = None
            if candidate.cid not in self.report.contexts:
                raise ValueError("rerank_original_block_identity_mismatch")
            text = self.report.contexts[candidate.cid]["context"]
            source = self.report.paragraph(candidate.cid, 0, len(text))
            if not self.report.verify_source(source):
                raise ValueError("rerank_original_source_identity_mismatch")
            document = canonical(source)
            count = self.tokens.count(original + service.rerank_instruction + document)
            if count > PAIR_TOKEN_CAP or references + count > LOGICAL_REFERENCE_CAP or len(plan) >= LOGICAL_PAIR_CAP:
                omitted.append({"cid": candidate.cid, "source_id": source["source_id"],
                    "tokens": count, "reason": "complete_original_block_token_or_pair_budget"})
                continue
            plan.append({"cid": candidate.cid, "source_id": source["source_id"],
                         "document": document, "document_sha256": digest(document), "tokens": count})
            references += count
        batches, pending, count = [], [], 0
        for item in plan:
            if pending and (len(pending) == BATCH_PAIR_CAP or count + item["tokens"] > BATCH_TOKEN_CAP):
                batches.append(pending)
                pending, count = [], 0
            pending.append(item)
            count += item["tokens"]
        if pending:
            batches.append(pending)
        trace = {"scope": RETRIEVAL_SCOPE, "phase": phase,
            "method": "fixed_RRF_then_public_model_reranker",
            "scoring_unit": "one_complete_original_context_block",
            "rerank_query": original, "retrieval_query": query, "fused_pool_depth": RETRIEVAL_DEPTH,
            "logical_pairs": len(plan), "logical_ref_tokens": references,
            "physical_pairs": 0, "physical_ref_tokens": 0,
            "plan": plan, "batches": [], "omitted": omitted, "block_scores": [],
            "window_scores": [], "fallback": None, "model_reranker_calls": 0,
            "package_competition": False, "fused_order_preserved": False,
            "tie_break": "RRF_rank_then_original_report_order"}
        scores = {}
        try:
            if ordered and not plan:
                raise ValueError("no_complete_original_block_fits_rerank_budget")
            for index, batch in enumerate(batches):
                pairs, refs = len(batch), sum(item["tokens"] for item in batch)

                def check_dispatch(attempt):
                    if trace["physical_pairs"] + pairs > PHYSICAL_PAIR_CAP or trace["physical_ref_tokens"] + refs > PHYSICAL_REFERENCE_CAP:
                        raise PhysicalGuardError("rerank_retry_physical_budget_guard")

                def commit_dispatch(attempt):
                    trace["physical_pairs"] += pairs
                    trace["physical_ref_tokens"] += refs
                    trace["model_reranker_calls"] += 1

                if hasattr(service, "set_context"):
                    service.set_context(batch=index, phase="rerank", retrieval_phase=phase)
                result = service.rerank(original, [item["document"] for item in batch],
                    before_dispatch=DispatchGuard(check_dispatch, commit_dispatch))
                if not isinstance(result, (list, tuple)) or len(result) != len(batch):
                    raise ValueError("incomplete_original_block_rerank_score_coverage")
                trace["batches"].append({"batch": index, "context_ids": [item["cid"] for item in batch],
                                         "scores": result})
                for item, score in zip(batch, result, strict=True):
                    if type(score) not in (int, float) or not math.isfinite(score):
                        raise ValueError("invalid_original_block_rerank_score")
                    scores[item["cid"]] = score
                    trace["block_scores"].append({"cid": item["cid"],
                        "source_id": item["source_id"], "score": score})
            if set(scores) != {item["cid"] for item in plan}:
                raise ValueError("incomplete_original_block_rerank_score_coverage")
        except Exception as exc:
            trace["error"] = str(exc)
            exc.rerank_trace = trace
            raise
        ranked = [candidate for candidate in ordered if candidate.cid in scores]
        for candidate in ranked:
            candidate.score = scores[candidate.cid]
        report_order = {cid: index for index, cid in enumerate(self.report.order)}
        ranked.sort(key=lambda item: (-item.score, item.rank, report_order[item.cid]))
        trace["ranked_context_ids"] = [candidate.cid for candidate in ranked]
        trace["selected_context_ids"] = [candidate.cid for candidate in ranked[:TOP_K]]
        trace["fused_candidate_count"] = len(ordered)
        trace["scored_candidate_count"] = len(ranked)
        trace["selected_count"] = min(TOP_K, len(ranked))
        trace["selection_target"] = TOP_K
        trace["selection_shortfall"] = max(0, min(TOP_K, len(ordered)) - len(ranked))
        trace["selection_shortfall_reason"] = "complete_original_block_rerank_budget" if trace["selection_shortfall"] else None
        return ranked, trace

    def bundles(self, candidates, r, *, phase="initial"):
        self._check_phase(r, phase)
        structured = r == 1
        result = []
        report_order = {cid: index for index, cid in enumerate(self.report.order)}
        for candidate in sorted(candidates, key=lambda item: report_order[item.cid]):
            cid = candidate.cid
            text = self.report.contexts[cid]["context"]
            key_rows = defaultdict(list)
            if structured:
                for hit in sorted(candidate.hits, key=lambda hit: hit["view_rank"]):
                    own = key_rows[hit["table_index"]]
                    if hit["row"] not in own and len(own) < 2:
                        own.append(hit["row"])
            # R1 delivers physical row/header closure on a row hit in either
            # phase, retaining every non-table original span. R0 stays ordinary.
            spans = ordinary_non_table_spans(text) if structured and key_rows else None
            if spans is None:
                sources = [self.report.paragraph(cid, 0, len(text))] if text else []
            else:
                sources = [self.report.paragraph(cid, start, end) for start, end in spans]
            if structured and key_rows:
                for ti, table in enumerate(self.report.tables.get(cid, ())):
                    rows = [row["row"] for row in table["rows"]]
                    if not rows:
                        continue
                    if key_rows.get(ti):
                        rows = table_row_closure(self.report, cid, ti, key_rows[ti],
                                                 _structure=self._structure(cid, ti))
                    sources.append(self.report.table_source(cid, ti, rows))
            required_ids = [source["source_id"] for source in sources]
            if structured and self.report.tables.get(cid):
                sources.extend(self.related_candidates(cid))
            if not sources:
                continue
            if not all(self.report.verify_source(source) for source in sources):
                raise ValueError("candidate_original_source_identity_mismatch")
            result.append({"cid": cid, "sources": detached(sources),
                "required_source_ids": required_ids, "fusion_rank": candidate.rank,
                "score": candidate.score, "kind": "original_block_with_structure" if structured else "original_block",
                "phase": phase,
                "key_rows": {str(ti): rows for ti, rows in key_rows.items()},
                "unresolved": "raw_heading_period_unit_and_neighbor_candidates;financial_applicability_unverified"})
        return result
