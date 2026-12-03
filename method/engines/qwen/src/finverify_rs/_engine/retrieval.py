from __future__ import annotations

import math
import json
import unicodedata
from collections import Counter, defaultdict, OrderedDict
from dataclasses import dataclass, field
import threading

import numpy as np
import regex
from haystack import Document, component
from haystack.components.joiners import DocumentJoiner

from finverify_rs.core.data import ReferenceTokens, Report, canonical, digest

TOKEN_PATTERN = r"[0-9]+(?:,[0-9]+)*(?:\.[0-9]+)?%?|\p{L}+|[$%()+−＋－-]"


def words(text):
    return regex.findall(TOKEN_PATTERN, unicodedata.normalize("NFKC", text).casefold(), concurrent=False)


@component
class ExactBM25:
    """Thin Haystack retriever: fixed positive IDF, report/view-local statistics."""

    def __init__(self, documents: list[Document]):
        self.docs = documents
        counts = [Counter(words(d.content or "")) for d in documents]
        lengths = [sum(c.values()) for c in counts]
        avg = sum(lengths) / len(lengths) if lengths else 1
        self.postings = defaultdict(list)
        n = len(documents)
        for i, count in enumerate(counts):
            for word, tf in count.items():
                self.postings[word].append((i, tf, lengths[i]))
        self.idf = {w: math.log(1 + (n - len(p) + .5) / (len(p) + .5)) for w, p in self.postings.items()}
        self.avg = avg or 1

    @component.output_types(documents=list[Document])
    def run(self, query: str, top_k: int = 60) -> dict:
        scores = defaultdict(float)
        for word in set(words(query)):
            for i, tf, length in self.postings.get(word, []):
                scores[i] += self.idf[word] * tf * 2.2 / (tf + 1.2 * (.25 + .75 * length / self.avg))
        ranked = sorted(scores, key=lambda i: (-scores[i], i))[:top_k]
        return {"documents": [Document(id=self.docs[i].id, content=self.docs[i].content,
                                       meta=self.docs[i].meta.copy(), score=scores[i]) for i in ranked]}


@component
class MappedDense:
    """Report-local mmap adapter; never converts document vectors to Python lists."""

    def __init__(self, report: Report):
        self.report = report

    @component.output_types(documents=list[Document])
    def run(self, query_embedding: np.ndarray, top_k: int = 60) -> dict:
        vectors, ids = self.report.dense()
        query = np.asarray(query_embedding, dtype=np.float32)
        if query.shape != (4096,) or not np.isfinite(query).all() or np.linalg.norm(query) == 0:
            raise ValueError("query embedding contract mismatch")
        # One report at a time. Reductions allocate only report-sized score/norm arrays.
        if callable(getattr(self.report, "dense_norms", None)):
            # ReportView binds this immutable reduction to its verified entry.
            # Ordinary Report/possibly writable custom vectors keep the exact
            # original per-query calculation and validation below.
            norms = self.report.dense_norms()
        else:
            norms = np.sqrt(np.einsum("ij,ij->i", vectors, vectors))
            if not np.isfinite(norms).all() or (norms == 0).any():
                raise ValueError("invalid loaded report vector norms")
        scores = (vectors @ query) / (norms * np.linalg.norm(query))
        rank = np.argsort(-scores, kind="stable")[:top_k]
        return {"documents": [Document(id=ids[i], content=self.report.contexts[ids[i]]["context"],
                                       score=float(scores[i])) for i in rank]}


@dataclass
class Candidate:
    cid: str
    fusion: float
    rank: int
    hit: dict | None = None
    windows: list[dict] = field(default_factory=list)
    score: float | None = None


class Retriever:
    def __init__(self, report: Report, tokens: ReferenceTokens):
        self.report, self.tokens = report, tokens
        docs = [Document(id=cid, content=c["context"]) for cid, c in report.contexts.items() if c["context"].strip()]
        self.parent = ExactBM25(docs)
        self.dense = MappedDense(report)
        self.fragments = {}
        child_docs = []
        for cid, c in report.contexts.items():
            fragments = self.units(cid, 768, 96, 8)
            self.fragments[cid] = fragments
            for i, source in enumerate(fragments):
                child_docs.append(Document(id=f"{cid}/{i}", content=source["text"],
                                           meta={"parent": cid, "source": source}))
        self.child = ExactBM25(child_docs)
        self.window_cache = {}
        self._window_indexes = OrderedDict()
        self._window_lock = threading.RLock()

    def units(self, cid, size, overlap, max_rows=None):
        report = self.report
        ctx = report.contexts[cid]
        if ctx["type"] != "table" or not report.tables.get(cid):
            return [report.paragraph(cid, a, b) for a, b in self.tokens.spans(ctx["context"], size, overlap)]
        result = []
        for ti, table in enumerate(report.tables[cid]):
            pending = []
            for row in table["rows"]:
                trial = pending + [row["row"]]
                if pending and ((max_rows and len(trial) > max_rows) or
                                self.tokens.count(report.table_source(cid, ti, trial)["text"]) > size):
                    result.append(report.table_source(cid, ti, pending))
                    pending = []
                pending.append(row["row"])
            if pending:
                result.append(report.table_source(cid, ti, pending))
        return result

    def retrieve(self, query, embedding, r):
        sparse = self.parent.run(query)["documents"]
        dense = self.dense.run(embedding)["documents"]
        hits = {}
        views, weights = [sparse, dense], [1, 1]
        if r == 1:
            # Search all children before collapsing; 60 children can represent <60 parents.
            children = self.child.run(query, top_k=len(self.child.docs))["documents"]
            collapsed = []
            for d in children:
                cid = d.meta["parent"]
                if cid in hits:
                    continue
                hits[cid] = d.meta["source"]
                collapsed.append(Document(id=cid, content=self.report.contexts[cid]["context"], score=d.score))
                if len(collapsed) == 60:
                    break
            views, weights = [sparse, collapsed, dense], [.5, .5, 1]
        # Haystack k=61 with zero-based ranks equals the specified k=60 with one-based ranks.
        fused = DocumentJoiner(join_mode="reciprocal_rank_fusion", weights=weights, top_k=60).run(documents=views)["documents"]
        fused.sort(key=lambda d: (-d.score, int(d.id)))
        candidates = [Candidate(d.id, d.score, i, hits.get(d.id)) for i, d in enumerate(fused)]
        return candidates, {"query": query, "views": [[d.id for d in v] for v in views],
                            "child_hits": hits, "fused": [c.cid for c in candidates]}

    def with_structure(self, source):
        loc = source["locator"]
        if "table_index" not in loc:
            return source
        cid, ti = source["context_id"], loc["table_index"]
        rows = self.report.tables[cid][ti]["rows"]
        indices = set(loc["rows"])
        indices.update(r["row"] for r in rows[:6])
        indices.update(r["row"] for r in rows if r["explicit_header"])
        # Retain the origin row of any merged cell spanning a selected row.
        for row in rows:
            if any(any(c["row"] <= i < c["row"] + c["rowspan"] for i in indices)
                   for c in row["cells"]):
                indices.add(row["row"])
        return self.report.table_source(cid, ti, sorted(indices))

    def _window_data(self, cid):
        with self._window_lock:
            if cid not in self.window_cache:
                self.window_cache[cid] = self.units(cid, 1024, 128)
            units = self.window_cache[cid]
            # window_cache retains the original mutable interface. Compare the
            # complete text projection, so caller edits cannot stale the index.
            projection = tuple(unit["text"] for unit in units)
            cached = self._window_indexes.get(cid)
            if cached is None or cached[0] != projection:
                docs = [Document(id=str(i), content=text) for i, text in enumerate(projection)]
                cached = projection, ExactBM25(docs)
                self._window_indexes[cid] = cached
            self._window_indexes.move_to_end(cid)
            while len(self._window_indexes) > 64:
                self._window_indexes.popitem(last=False)
            return units, cached[1]

    def windows(self, candidate, query):
        units, index = self._window_data(candidate.cid)
        ranked = index.run(query, top_k=len(units))["documents"]
        order = [int(d.id) for d in ranked]
        order.extend(i for i in range(len(units)) if i not in order)
        chosen = [units[order[0]]] if order else []
        # The actual child hit is retained even if far beyond the ordinary highest window.
        if candidate.hit:
            if not chosen or candidate.hit["source_id"] != chosen[0]["source_id"]:
                chosen.append(candidate.hit)
        elif len(order) > 1:
            chosen.append(units[order[1]])
        candidate.windows = [self.with_structure(u) for u in chosen[:2]]
        return candidate.windows

    def rerank(self, candidates, original, query, service, prepared=False):
        if not prepared:
            for c in candidates:
                self.windows(c, query)
        plan, omitted = [], []
        for pass_no in range(2):
            for c in candidates:
                if len(c.windows) <= pass_no:
                    continue
                source = c.windows[pass_no]
                n = self.tokens.count(original + service.rerank_instruction + canonical(source))
                item = {"cid": c.cid, "source": source, "tokens": n, "window": pass_no}
                if n > 24000 or sum(x["tokens"] for x in plan) + n > 100000 or len(plan) >= 120:
                    omitted.append({"cid": c.cid, "source_id": source["source_id"], "reason": "window_token_or_pair_budget"})
                else:
                    plan.append(item)
        batches, pending, count = [], [], 0
        for item in plan:
            if pending and (len(pending) == 30 or count + item["tokens"] > 24000):
                batches.append(pending)
                pending, count = [], 0
            pending.append(item)
            count += item["tokens"]
        if pending:
            batches.append(pending)
        trace = {"logical_pairs": len(plan), "logical_ref_tokens": sum(x["tokens"] for x in plan),
                 "physical_pairs": 0, "physical_ref_tokens": 0, "omitted": omitted,
                 "plan": plan, "batches": [], "fallback": None}
        trace["window_scores"] = []
        scores = defaultdict(list)
        try:
            for bi, batch in enumerate(batches):
                documents = [canonical(x["source"]) for x in batch]
                from finverify_rs.core.services import DispatchGuard, PhysicalGuardError
                def check_dispatch(attempt):
                    pairs, refs = len(batch), sum(x["tokens"] for x in batch)
                    if trace["physical_pairs"] + pairs > 240 or trace["physical_ref_tokens"] + refs > 200000:
                        raise PhysicalGuardError("rerank_retry_physical_budget_guard")
                def commit_dispatch(attempt):
                    pairs, refs = len(batch), sum(x["tokens"] for x in batch)
                    trace["physical_pairs"] += pairs
                    trace["physical_ref_tokens"] += refs
                if hasattr(service, "set_context"):
                    service.set_context(batch=bi, phase="rerank")
                result = service.rerank(original, documents, before_dispatch=DispatchGuard(check_dispatch, commit_dispatch))
                trace["batches"].append({"batch": bi, "scores": result})
                for item, score in zip(batch, result, strict=True):
                    scores[item["cid"]].append((score, item["source"]))
                    trace["window_scores"].append({"cid": item["cid"], "source_id": item["source"]["source_id"],
                                                   "score": score, "used_for_parent": False})
        except Exception as e:
            trace["fallback"] = str(e)
            trace["fallback_display_rule"] = "ordinary first window; R1 actual hit if present"
            for c in candidates: c.score = None
            from finverify_rs.core.services import StageStopped
            if isinstance(e, StageStopped):
                e.rerank_trace = trace
                raise
            return candidates, trace
        for c in candidates:
            c.score = max(x[0] for x in scores[c.cid]) if scores[c.cid] else None
            if scores[c.cid] and not c.hit:
                best = max(scores[c.cid], key=lambda x: x[0])[1]
                c.windows = [best] + [w for w in c.windows if w["source_id"] != best["source_id"]]
            if scores[c.cid]:
                winner = max(scores[c.cid], key=lambda x: x[0])[1]["source_id"]
                for scored in trace["window_scores"]:
                    if scored["cid"] == c.cid and scored["source_id"] == winner:
                        scored["used_for_parent"] = True
        ordered = sorted(candidates, key=lambda c: (c.score is None, -(c.score or 0), c.rank, int(c.cid)))
        return ordered, trace

    def bundles(self, candidates, r):
        result = []
        for c in candidates:
            # R1 focuses on actual hit; R0 uses best scored ordinary source. Both keep table structure.
            body = self.with_structure(c.hit) if r and c.hit else (c.windows[0] if c.windows else None)
            if not body:
                continue
            sources = [body]
            if body["locator"].get("table_index") is not None:
                ctx = self.report.contexts[c.cid]["context"]
                title_end = ctx.find("|")
                if title_end > 0 and ctx[:title_end].strip():
                    sources.append(self.report.paragraph(c.cid, 0, title_end, "candidate_title"))
            position = self.report.order.index(c.cid)
            radius = 2 if r else 1
            for pos in range(max(0, position - radius), min(len(self.report.order), position + radius + 1)):
                cid = self.report.order[pos]
                ctx = self.report.contexts[cid]
                if cid == c.cid or ctx["type"] == "table":
                    continue
                text = ctx["context"]
                if regex.search(r"(?i)\b(20[0-9]{2}|million|thousand|billion|months?|years?|note|footnote|table|see|percent)\b|\([a-z0-9*]+\)", text):
                    for a, b in self.tokens.spans(text, 384, 0):
                        sources.append(self.report.paragraph(cid, a, b, "candidate_context"))
            result.append({"cid": c.cid, "sources": sources, "score": c.score,
                           "required_source_ids": [s["source_id"] for s in sources if s["role"] in {"body", "candidate_title"}],
                           "fusion_rank": c.rank, "unresolved": "header_scope_and_footnote_semantics_not_verified"})
        return result


def freeze_pack(report, tokens, first, complements=(), max_tokens=16384, max_contexts=20):
    sources, ids, contexts, dropped = [], set(), set(), []

    def display(items):
        return canonical({"report": report.name, "report_sha256": report.sha256, "sources": items})

    def add_atom(atom, ceiling, request_id=None, rejection_reason="minimum_bundle_budget"):
        pending = [source for source in atom if source["source_id"] not in ids]
        if not pending:
            return True
        if len(contexts | {source["context_id"] for source in pending}) > max_contexts or tokens.count(display(sources + pending)) > ceiling:
            dropped.append({"source_ids": [s["source_id"] for s in atom], "reason": rejection_reason,
                            "request_id": request_id, "roles": [s["role"] for s in atom]})
            return False
        for source in pending:
            sources.append(json.loads(canonical(source)))
            ids.add(source["source_id"])
            contexts.add(source["context_id"])
        return True

    def required(bundle):
        required_ids = set(bundle.get("required_source_ids", [bundle["sources"][0]["source_id"]]))
        return [s for s in bundle["sources"] if s["source_id"] in required_ids]

    selected_complements = []
    first_ids = set(freeze_pack(report, tokens, first, max_tokens=max_tokens,
                               max_contexts=max_contexts)["order"]) if complements else set()
    # One complete new primary source per request, reserved before the original pool.
    for request_bundles in complements:
        for bundle in request_bundles:
            primary = bundle["sources"][0]
            if primary["source_id"] not in first_ids and add_atom(required(bundle), min(4096, max_tokens), bundle.get("request_id")):
                selected_complements.append(bundle)
                break
    all_bundles = list(first) + selected_complements + [b for pool in complements for b in pool]
    # All primary windows before optional context, preserving complete table+header atoms.
    accepted = []
    for bundle in all_bundles:
        if add_atom(required(bundle), max_tokens, bundle.get("request_id")):
            accepted.append(bundle)
    for bundle in accepted:
        required_ids = {s["source_id"] for s in required(bundle)}
        for source in bundle["sources"]:
            if source["source_id"] not in required_ids:
                add_atom([source], max_tokens, bundle.get("request_id"), "optional_context_budget")
    shown = display(sources)
    pack = {"display": shown, "display_sha256": digest(shown), "sources": sources,
            "reference_tokens": tokens.count(shown), "truncation": dropped,
            "order": [s["source_id"] for s in sources], "unresolved": [b["unresolved"] for b in accepted]}
    pack["freeze_sha256"] = digest(canonical(pack))
    return pack
