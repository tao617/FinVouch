"""Immutable evidence snapshots and unbounded, observational read history."""
from copy import deepcopy
from types import FunctionType

from . import evidence as original
from .budget import CandidateRejected, canonical
from .selectors import SelectorRegistry


def merge_sources(existing, incoming, report):
    result = deepcopy(existing)
    by_id = {source["source_id"]: source for source in result}
    for source in incoming:
        if not report.verify_source(source):
            raise ValueError("R031_original_source_identity_mismatch")
        previous = by_id.get(source["source_id"])
        if previous is not None:
            if {k: v for k, v in previous.items() if k != "role"} != {
                    k: v for k, v in source.items() if k != "role"}:
                raise ValueError("R031_source_identity_collision")
        else:
            result.append(deepcopy(source))
            by_id[source["source_id"]] = result[-1]
    return result


def legacy_snapshot(base, budget, report, tokens, statement, prior=None, bundles=(),
                    selected_contexts=(), *, r):
    # Reuse the allocator with candidate-local capacity constants.
    namespace = dict(original.snapshot.__globals__)
    namespace["TOTAL_EVIDENCE_TOKENS"] = budget.evidence_tokens
    allocator = FunctionType(original.snapshot.__code__, namespace, original.snapshot.__name__,
                             original.snapshot.__defaults__, original.snapshot.__closure__)
    return allocator(base, report, tokens, statement, prior, bundles, selected_contexts,
                     evidence_tokens=budget.evidence_tokens, r=r)


class EvidenceState:
    """Owned by one solve; previews cannot mutate its registry, ledger or parent."""
    def __init__(self, base, budget, report, tokens, statement, seed, scope):
        self.base, self.budget, self.report, self.tokens = base, budget, report, tokens
        self.statement, self.scope = statement, deepcopy(scope)
        self.current = base.checked_pack(seed)
        self.ever_sources = merge_sources([], self.current["sources"], report)
        self.high_water = self.evidence_tokens(self.ever_sources)
        self.registry = SelectorRegistry(scope)
        self.registry, initial_fragments = self.registry.preview(base.catalog(self.view(self.current)), initial=True)
        self.initial_registry = self.registry.state(initial_fragments)
        self.archives = {self.current["freeze_sha256"]: deepcopy(self.current)}
        self.transitions = []
        self.last_before_sources = deepcopy(self.ever_sources)

    def view(self, pack):
        return {"statement": self.statement, "sources": pack["sources"],
                "display_sha256": pack["display_sha256"], "snapshot_sha256": pack["freeze_sha256"]}

    def evidence_tokens(self, sources):
        return self.tokens.count(self.base.canonical(self.base.compact_display(
            sources, self.report.name, self.report.sha256, [])))

    def catalog(self, view):
        # This is also used while packing a proposal; preview allocation is pure.
        return self.registry.preview(self.base.catalog(view))[1]

    def limits(self, pack, limits):
        ledger = pack.get("exposure031", {})
        return {**limits, "remaining_evidence_tokens": None, "remaining_context_slots": None,
                "local_input_limit": None, "evidence_budget_mode": "api_managed_no_local_quota",
                "active_evidence_reference_tokens": pack["reference_tokens"],
                "cumulative_reference_tokens_observed": ledger.get("reference_token_high_water", self.high_water),
                "api_context_errors_are_terminal_for_request": True}

    def fits(self, sources, *, joint=True):
        if joint and len({s["context_id"] for s in sources}) > self.budget.joint_blocks:
            return False, "joint_block_cap"
        return True, None

    def _ordered(self, sources):
        by_id = {s["source_id"]: s for s in sources}
        retained = [s for s in self.current["sources"] if s["source_id"] in by_id]
        previous = {s["source_id"] for s in retained}
        order = {cid: index for index, cid in enumerate(self.report.order)}
        added = sorted((s for s in sources if s["source_id"] not in previous),
                       key=lambda s: (order[s["context_id"]], s["locator"].get("table_index", -1),
                                      s["locator"].get("start", -1), s["source_id"]))
        originals = {s["source_id"]: s for s in self.ever_sources}
        # Restore the first-delivered object, including its original role.
        return deepcopy([originals.get(s["source_id"], s) for s in retained + added])

    def proposal(self, sources, admitted, omissions, *, step, selection):
        sources = deepcopy(sources) if selection.get("status") in ("append_control", "standard_search") else self._ordered(sources)
        ever = merge_sources(self.ever_sources, sources, self.report)
        high_water = max(self.high_water, self.evidence_tokens(ever))
        registry, fragments = self.registry.preview(self.base.catalog({
            "statement": self.statement, "sources": sources, "display_sha256": "0" * 64}))
        old_ids = {s["source_id"] for s in self.current["sources"]}
        ever_ids = {s["source_id"] for s in self.ever_sources}
        active_ids = {s["source_id"] for s in sources}
        transition = {"step": step, "parent_snapshot_sha256": self.current["freeze_sha256"],
            "retained": sorted(active_ids & old_ids), "evicted": sorted(old_ids - active_ids),
            "first_seen": sorted(active_ids - ever_ids),
            "reactivated": sorted((active_ids & ever_ids) - old_ids),
            "active_changed": active_ids != old_ids,
            "order_only": active_ids == old_ids and [s["source_id"] for s in sources] != [s["source_id"] for s in self.current["sources"]],
            "historical_references": [{"source_id": sid, "status": "archive_only",
                "origin_snapshot_sha256": self.current["freeze_sha256"]} for sid in sorted(old_ids - active_ids)],
            "selection": deepcopy(selection)}
        shown = self.base.canonical({"report": self.report.name, "report_sha256": self.report.sha256, "sources": sources})
        compact = self.base.canonical(self.base.compact_display(sources, self.report.name, self.report.sha256, []))
        if self.base.expand_display(compact) != sources:
            raise ValueError("R031_lossless_codec_failure")
        physical, earlier = original.physical_content(ever), original.physical_content(self.ever_sources)
        new_rows = sorted({tuple(row) for row in physical["table_rows"]} - {tuple(row) for row in earlier["table_rows"]})
        selected = self.current["seed_context_ids"]
        coverage = original._block_coverage(self.report, selected, sources)
        pack = {"display": shown, "display_sha256": self.base.digest(shown), "sources": sources,
            "model_display": compact, "model_display_sha256": self.base.digest(compact),
            "reference_tokens": self.tokens.count(compact), "original_display_reference_tokens": self.tokens.count(shown),
            "order": [s["source_id"] for s in sources], "seed_context_ids": list(selected),
            "seed_delivered_context_ids": [v["context_id"] for v in coverage if v["status"] != "omitted"],
            "parent_snapshot_sha256": self.current["freeze_sha256"],
            "truncation": deepcopy(self.current["truncation"]) + deepcopy(omissions),
            "admitted_bundles": deepcopy(admitted), "role_reuses": [],
            "request_delivery": [], "request_delivery_details": [],
            "representation": "R031_original_blocks_lossless_joint_snapshot",
            "semantic_support": None, "selected_block_coverage": coverage, "selected_count": len(selected),
            "fully_delivered_selected_count": sum(v["status"] == "full" for v in coverage),
            "partially_delivered_selected_count": sum(v["status"] == "partial" for v in coverage),
            "omitted_selected_count": sum(v["status"] == "omitted" for v in coverage),
            "physical_content": original.physical_content(sources),
            "physical_content_delta": {"new_table_rows": [list(row) for row in new_rows],
                "new_paragraph_characters": physical["paragraph_characters"] - earlier["paragraph_characters"]},
            "allocation": {**self.current["allocation"], "admission_cap": self.budget.evidence_tokens,
                "admission_policy": "R031_pinned_then_fresh_score_complete_packets", "selection_unchanged_by_budget": False},
            "exposure031": {"sources": ever, "reference_token_high_water": high_water,
                "context_ids": sorted({s["context_id"] for s in ever}), "mode": "observed_history_not_quota"},
            "selector_registry031": registry.state(fragments), "transition031": transition,
            "budget031": self.budget.metadata(), "scope031": deepcopy(self.scope)}
        if selection.get("status") == "standard_search":
            pack["representation"] = "ordinary_report_blocks"
            pack["allocation"]["admission_policy"] = "latest_query_rrf_top10"
        pack["freeze_sha256"] = self.base.digest(self.base.canonical(pack))
        return pack, registry

    def commit(self, pack, registry):
        checked = self.base.checked_pack(pack)
        if checked["parent_snapshot_sha256"] != self.current["freeze_sha256"]:
            raise ValueError("R031_snapshot_parent_changed")
        self.last_before_sources = deepcopy(self.ever_sources)
        self.ever_sources = deepcopy(checked["exposure031"]["sources"])
        self.high_water = checked["exposure031"]["reference_token_high_water"]
        self.registry = registry
        self.current = checked
        self.archives[checked["freeze_sha256"]] = deepcopy(checked)
        self.transitions.append(deepcopy(checked["transition031"]))

    def select(self, packets, ranked_ids, pinned, *, step, preflight=None):
        known = {s["source_id"]: s for s in self.current["sources"]}
        if not set(pinned) <= set(known):
            raise ValueError("R031_missing_live_dependency")
        chosen = [s for s in self.current["sources"] if s["source_id"] in pinned]
        ok, reason = self.fits(chosen)
        if not ok:
            return self.current, {"status": "rejected", "reason": "dependency_saturation", "detail": reason}
        omissions, selected = [], []
        for cid in ranked_ids:
            packet = packets[cid]
            if any(source["context_id"] != cid for source in packet["sources"]):
                raise ValueError("R031_joint_packet_crosses_original_block")
            if not packet["sources"]:
                omissions.append({"context_id": cid, "source_ids": [], "required": True,
                                  "reason": "no_original_source_packet", "delivery": "omitted_whole_packet"})
                continue
            proposal = merge_sources(chosen, packet["sources"], self.report)
            ok, reason = self.fits(self._ordered(proposal))
            if not ok:
                omissions.append({"context_id": cid, "source_ids": [s["source_id"] for s in packet["sources"]],
                    "required": True, "reason": reason, "delivery": "omitted_whole_packet"})
                continue
            chosen = proposal
            selected.append(cid)
        if not chosen or not selected:
            return self.current, {"status": "rejected", "reason": "no_feasible_joint_snapshot"}
        chosen_ids = {source["source_id"] for source in chosen}
        current_ids = {source["source_id"] for source in self.current["sources"]}
        if current_ids - chosen_ids and not chosen_ids - current_ids:
            # Do not discard evidence merely because no incoming source was
            # selected. Actual old/new replacement has no cumulative quota.
            return self.current, {"status": "rejected", "reason": "no_evidence_replacement"}
        present = {s["source_id"] for s in chosen}
        admitted = []
        for cid in selected:
            for item in packets[cid].get("attributions", []):
                if item["required_source_ids"] and set(item["required_source_ids"]) <= present:
                    admitted.append({"context_id": cid, **deepcopy(item)})
        selection = {"status": "selected", "context_ids": selected, "pinned_source_ids": sorted(pinned)}
        pack, registry = self.proposal(chosen, admitted, omissions, step=step, selection=selection)
        if preflight is not None:
            try:
                preflight(pack)
            except CandidateRejected as exc:
                return self.current, {"status": "rejected", "reason": str(exc)}
        self.commit(pack, registry)
        return self.current, selection
