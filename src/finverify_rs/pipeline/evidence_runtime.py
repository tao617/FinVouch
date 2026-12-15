"""R-only integration; S030 receives unchanged protocol and physical checks."""
from contextvars import ContextVar
from copy import deepcopy
from types import FunctionType, ModuleType

from .budget import CandidateRejected, canonical
from .snapshots import EvidenceState, legacy_snapshot
from .joint_retrieval import union_pool, rerank_union
from .request_transport import _coverage


class Bindings:
    def __init__(self, base, budget, r, policy, *, dynamic_acquisition=True):
        if policy not in ("joint", "append", "standard_search"):
            raise ValueError("R031_unknown_policy")
        self.original, self.budget, self.r, self.policy = base, budget, r, policy
        self.acquisition_enabled = bool((r or policy == "standard_search") and dynamic_acquisition)
        self.local = ContextVar("R031_task_session", default=None)
        # A separate private module namespace, including cloned base-owned
        # functions. No archived/global base constant or catalog is patched.
        self.base = ModuleType("R031_private_base")
        self.base.__dict__.update(vars(base))
        namespace = self.base.__dict__
        for name, value in tuple(namespace.items()):
            if isinstance(value, FunctionType) and value.__globals__ is vars(base):
                clone = FunctionType(value.__code__, namespace, value.__name__, value.__defaults__, value.__closure__)
                clone.__kwdefaults__ = value.__kwdefaults__
                namespace[name] = clone
        namespace.update(MAX_INPUT_TOKENS=budget.complete_request_tokens,
                         MAX_EVIDENCE_TOKENS=budget.evidence_tokens, catalog=self.catalog)

    def session(self):
        value = self.local.get()
        if value is None:
            raise ValueError("R031_task_session_required")
        return value

    def catalog(self, view):
        session = self.local.get()
        return self.original.catalog(view) if session is None else session.catalog(view)

    def snapshot(self, report, tokens, statement, prior=None, bundles=(), selected_contexts=()):
        if prior is not None and not self.acquisition_enabled:
            bundles = list(bundles)
            if bundles:
                raise ValueError("R0_acquisition_disabled" if not self.r else "dynamic_acquisition_disabled")
        result = legacy_snapshot(self.base, self.budget, report, tokens, statement,
                                 prior, bundles, selected_contexts, r=self.r)
        session = self.local.get()
        if prior is not None and session is not None:
            ok, reason = session.fits(result["sources"], joint=False)
            if not ok:
                session.pending_append_rejection = reason
                return self.original.checked_pack(prior)
            # The append control retains the original packet/order path.
            proposal, registry = session.proposal(result["sources"], result["admitted_bundles"],
                result["truncation"][len(prior["truncation"]):], step=session.prepared["step"],
                selection={"status": "append_control", "policy": "030_append_only"})
            session.pending_append = (proposal, registry)
            return proposal
        return result

    def run(self, function, task, seed, s, retriever, service, prompts, claims, sink):
        if "exposure031" in seed or "transition031" in seed:
            raise ValueError("R031_initial_seed_required_not_dynamic_snapshot")
        context = getattr(service, "context", {})
        execution = context.get("execution_id") if isinstance(context, dict) else None
        if not execution:
            execution = getattr(service, "identity_scope", {}).get("execution_id")
        if not isinstance(execution, str) or not execution:
            raise ValueError("R031_execution_identity_required")
        scope = {"execution_id": execution, "task_id": task.opaque_id, "R": self.r, "S": s,
                 "dynamic_acquisition": self.acquisition_enabled,
                 "policy": self.policy, "budget": self.budget.metadata()}
        session = EvidenceState(self.original, self.budget, retriever.report, retriever.tokens,
                                task.statement, seed, scope)
        token = self.local.set(session)
        try:
            result = function(task, seed, s, retriever, service, prompts, claims, sink)
            lifecycle = {"scope": scope, "budget": self.budget.metadata(),
                "progress_policy": ("model_directed_search" if self.policy == "standard_search" else
                                    "030_new_physical_delta" if self.policy == "append" else "active_source_id_set_change"),
                "initial_selector_registry": deepcopy(session.initial_registry),
                "initial_snapshot_sha256": seed["freeze_sha256"],
                "transitions": deepcopy(session.transitions), "snapshots": deepcopy(session.archives),
                "ever_reference_token_high_water": session.high_water,
                "cumulative_exposure_limited": False,
                "ever_source_ids": [source["source_id"] for source in session.ever_sources],
                "ever_context_ids": sorted({source["context_id"] for source in session.ever_sources})}
            result["retrieval_lifecycle031"] = lifecycle
            self.original.emit(sink, "retrieval_lifecycle031", lifecycle)
            return result
        finally:
            self.local.reset(token)

    def limits(self, pack, limits):
        return {**self.session().limits(pack, limits),
                "evidence_token_cap": self.budget.evidence_tokens,
                "complete_request_reference_cap": self.budget.complete_request_tokens}

    def decorate_messages(self, messages, pack):
        transition = pack.get("transition031")
        if not transition or not transition.get("evicted"):
            return messages
        result = deepcopy(messages)
        result[-1]["content"] += "\nR_EVIDENCE_LIFECYCLE\n" + canonical({
            "parent_snapshot_sha256": transition["parent_snapshot_sha256"],
            "evicted_source_ids": transition["evicted"],
            "archive_sources_available_for_new_calculations": False,
            "retained_successful_calculations_keep_their_original_provenance": True})
        return result

    def prepare(self, *, analysis, alignment_state, outputs, history, compiled_plans, s, step, claims,
                build_messages, delivery_summary, alignment_module, alignment_active):
        session = self.session()
        sources = {source["source_id"]: source for source in session.current["sources"]}
        fragments = self.catalog(session.view(session.current))
        pinned = set()
        ever_ids = {source["source_id"] for source in session.ever_sources}

        def collect(value):
            if isinstance(value, dict):
                sid = value.get("source_id")
                if isinstance(sid, str) and sid in sources:
                    pinned.add(sid)
                elif isinstance(sid, str) and sid in ever_ids:
                    raise ValueError("R031_live_dependency_not_current")
                fid = value.get("fragment_id")
                if isinstance(fid, str) and fid in fragments:
                    fragment = fragments[fid]
                    collect(fragment.get("ref", fragment.get("refs", [])))
                for key, item in value.items():
                    if key != "fragment_id":
                        collect(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    collect(item)

        # Successful results remain displayed/formal even if used_output_ids=[];
        # their complete physical source dependencies therefore remain live.
        for output in outputs:
            if output.get("status") == "ok":
                collect(output)
        successful = {output["id"] for output in outputs if output.get("status") == "ok"}
        for record in compiled_plans:
            plan = record.get("plan")
            if not isinstance(plan, dict):
                continue
            leaves, nodes = plan.get("leaves", []), plan.get("nodes", [])
            by_id = {item["id"]: item for item in [*leaves, *nodes]}
            node_ids = {item["id"] for item in nodes}
            for output in set(plan.get("outputs", [])) & successful:
                for identity in self.original.dependency_closure(output, by_id, node_ids):
                    collect(by_id[identity])
        if isinstance(alignment_state, dict):
            for record in alignment_state.get("current", {}).values():
                if record.get("physical_verified") is True:
                    collect(record.get("references", []))
            for gap in alignment_state.get("gaps", []):
                if gap.get("pending"):
                    collect(gap.get("basis_observation", {}))
            # Validated deferred operand records also retain physical context.
            for binding in alignment_state.get("bindings", []):
                if binding.get("disposition") == "deferred" and binding.get("used_by_outputs"):
                    collect(binding)
        collect(analysis.get("calculation_plan"))
        session.prepared = {"step": step, "pinned": pinned,
                            "before_sources": deepcopy(session.ever_sources)}

        def preflight(pack, detail):
            tentative = deepcopy(history)
            tentative[-1] = {**deepcopy(analysis), "request_delivery": delivery_summary(detail, step)}
            if alignment_active:
                state = alignment_module.observe_delivery(self.flow_state(alignment_state), detail,
                                                          step=step, pack=pack)
                tentative[-1].setdefault("_program", {})["alignment_state"] = state
                tentative[-1]["_program"]["alignment_feedback"] = alignment_module.feedback(state)
            next_step = step + 1
            limits = {"step": next_step, "remaining_supplement_rounds": 2 - next_step,
                "max_requests": 3 if next_step < 2 else 0, "max_queries": 1 if next_step < 2 else 0,
                "remaining_evidence_tokens": 0, "remaining_context_slots": 0,
                "available_physical_coordinates": self.original.physical_availability(session.report, pack["sources"])
                    if next_step < 2 else [], "new_source_acquisition": bool(self.r)}
            tools = [{"output_id": o["id"], "status": o["status"],
                      "result": o.get("value"), "error": o.get("error")} for o in outputs]
            messages = build_messages(session.statement, claims, pack, s, tentative[-2:], tools,
                                      self.limits(pack, limits))
            self.budget.check_messages(session.tokens, messages)
        session.preflight = preflight

    def flow_state(self, state):
        result = deepcopy(state)
        before = self.session().prepared["before_sources"]
        result["evidence_physical_coverage"] = _coverage(before)
        result["evidence_source_ids"] = sorted({source["source_id"] for source in before})
        return result

    def supplemental(self, task, current, requests, retriever, service, claims, sink, step,
                     request_indices=None, request_namespace=None, request_id_module=None):
        if not self.acquisition_enabled:
            raise ValueError("R0_acquisition_disabled" if not self.r else "dynamic_acquisition_disabled")
        if self.policy == "append":
            session = self.session()
            session.pending_append = None
            session.pending_append_rejection = None
            updated, detail = self.legacy_supplemental(task, current, requests, retriever, service, claims,
                None, step, request_indices, request_namespace=request_namespace, request_id_module=request_id_module)
            rejection = session.pending_append_rejection
            if session.pending_append is not None and rejection is None:
                proposal, registry = session.pending_append
                session.pending_append = None
                try:
                    session.preflight(proposal, detail)
                except CandidateRejected as exc:
                    rejection = str(exc)
                else:
                    session.commit(proposal, registry)
            if rejection is not None:
                updated = current
                detail.update(updated_snapshot_sha256=current["freeze_sha256"], progress=False,
                              new_source_ids=[], physical_content_delta={"new_table_rows": [], "new_paragraph_characters": 0},
                              truncation=current["truncation"], append_preflight031={"reason": rejection})
                for record in detail["request_validation"]:
                    record.update(reason=rejection, delivery_status="preflight_rejected",
                                  delivered_source_count=0, new_source_count=0)
                for target in detail["deliveries"]:
                    rows = {row for source in current["sources"]
                        if source["context_id"] == target["context_id"] and source["locator"].get("table_index") == target["table_index"]
                        for row in source["locator"]["rows"]}
                    wanted = set(target["requested_rows"])
                    target.update(delivered_requested_rows=sorted(rows & wanted),
                        unshown_requested_rows=sorted(wanted - rows),
                        status="complete" if wanted <= rows else "partial" if wanted & rows else "rejected")
            self.original.emit(sink, "supplement", detail)
            return updated, detail
        if self.r != 1:
            raise ValueError("R0_acquisition_disabled")
        if len(requests) > 3 or sum(r.get("kind") == "query" for r in requests) > 1 or sum(r.get("kind") == "read" for r in requests) > 2:
            raise ValueError("agent_request_batch_cap")
        indices = list(range(len(requests))) if request_indices is None else request_indices
        if len(indices) != len(requests) or len(set(indices)) != len(indices):
            raise ValueError("agent_optional_request_index_mapping")
        valid, records = self.validate_requests({"requests": requests}, current, retriever.report, task.statement)
        claim_map = {c["id"]: c["text"] for c in claims}
        recalled, reads, queries, traces, table_targets = [], [], [], [], []
        for entry in sorted(valid, key=lambda e: indices[e["request_index"]]):
            request, prepared = entry["request"], entry["prepared"]
            if request.get("claim_id") not in claim_map or not isinstance(request.get("gap"), str) or not request["gap"].strip():
                records[entry["request_index"]].update(status="rejected", reason="agent_request_claim_or_gap_required")
                continue
            original_index = indices[entry["request_index"]]
            rid = request_id_module.canonical_request_id(request_namespace, step, original_index)
            service.set_context(round=step + 1, request_id=rid)
            fields = {"target_claim": claim_map[request["claim_id"]], "gap": request["gap"],
                      "constraints": request.get("constraints", {})}
            if fields["target_claim"] != task.statement:
                fields["original_statement"] = task.statement
            if prepared["kind"] == "query":
                fields["query"] = prepared["query"]
                query = canonical(fields)
                candidates, trace = retriever.retrieve(query, service.embedding(query), 1, phase="supplement")
                recalled.extend((candidate, rid) for candidate in candidates)
                traces.append({"request_id": rid, "effective_query": query, "retrieval": trace})
            elif prepared["kind"] == "table":
                fields["read"] = deepcopy(request)
                reads.append((prepared["full"], rid))
                table_targets.append({"request_id": rid, "kind": "read", "context_id": prepared["coordinate"]["context_id"],
                    "table_index": prepared["coordinate"]["table_index"],
                    "requested_rows": list(request["rows"] if request.get("mode") == "table_rows" else prepared["requested"])})
            else:
                fields["read"] = deepcopy(request)
                for cid in prepared["context_ids"]:
                    units = retriever.base.units(cid, 1024, 128) if hasattr(retriever, "base") else retriever.units(cid, 1024, 128)
                    for unit in units[:2]:
                        if hasattr(retriever, "closed_table"):
                            unit = retriever.closed_table(unit)
                        reads.append(({"cid": cid, "sources": [unit], "required_source_ids": [unit["source_id"]]}, rid))
            queries.append({"original_index": original_index, "request_id": rid, "fields": fields})
        for record in records:
            original_index = indices[record["request_index"]]
            record["normalized_request_index"] = record["request_index"]
            record["request_index"] = original_index
            record["request_id"] = request_id_module.canonical_request_id(request_namespace, step, original_index)
        session = self.session()

        def detail_for(pack):
            prior_ids = {s["source_id"] for s in session.prepared["before_sources"]}
            first = [s["source_id"] for s in pack["sources"] if s["source_id"] not in prior_ids]
            deliveries = []
            for target in table_targets:
                rows = {row for source in pack["sources"]
                        if source["context_id"] == target["context_id"] and source["locator"].get("table_index") == target["table_index"]
                        for row in source["locator"]["rows"]}
                wanted = set(target["requested_rows"])
                deliveries.append({**target, "delivered_requested_rows": sorted(rows & wanted),
                    "unshown_requested_rows": sorted(wanted - rows),
                    "status": "complete" if wanted <= rows else "partial" if rows & wanted else "rejected",
                    "unshown_rows_are_unknown": True, "semantic_completeness_verified": False})
            changed = {s["source_id"] for s in pack["sources"]} != {s["source_id"] for s in current["sources"]}
            for record in records:
                rid = record["request_id"]
                ids = {sid for bundle in pack.get("admitted_bundles", []) if bundle.get("request_id") == rid
                       for sid in bundle["required_source_ids"]}
                ids &= {source["source_id"] for source in pack["sources"]}
                record["delivery_status"] = ("invalid_request" if record.get("status") != "validated" else
                    "evidence_visible" if ids else "preflight_rejected" if decision["status"] == "rejected" else "not_selected")
                record["delivered_source_count"] = len(ids)
                record["new_source_count"] = len(ids & set(first))
                if record["delivery_status"] == "not_selected":
                    record["reason"] = "joint_candidate_not_selected"
                elif record["delivery_status"] == "evidence_visible":
                    # The unchanged 030 1800-character compactor retains
                    # reason, but not our extra artifact-only count fields.
                    record["reason"] = ("R031_visible_sources=" + str(len(ids))
                                        + ";first_source_ids=" + str(record["new_source_count"]))
            return {"step": step, "request_validation": records, "traces": traces,
                "new_source_ids": first, "current_new_source_ids": [s["source_id"] for s in pack["sources"]
                    if s["source_id"] not in {v["source_id"] for v in current["sources"]}],
                "original_snapshot_sha256": current["freeze_sha256"], "updated_snapshot_sha256": pack["freeze_sha256"],
                "deliveries": deliveries, "progress": changed,
                "physical_content_delta": pack["physical_content_delta"] if changed else {
                    "new_table_rows": [], "new_paragraph_characters": 0},
                "semantic_gap_resolution_verified": False, "truncation": pack["truncation"]}

        decision = {"status": "not_triggered", "reason": "no_legal_admitted_request"}
        updated = current
        if queries:
            joint_query = canonical(queries[0]["fields"]) if len(queries) == 1 and "query" in queries[0]["fields"] else canonical({
                "target_claim": task.statement, "requests": [{"original_index": q["original_index"], **q["fields"]} for q in queries]})
            candidates, packets = union_pool(retriever.report, current["sources"], recalled, reads, retriever)
            try:
                service.set_context(request_id=queries[0]["request_id"], joint_request_ids=[q["request_id"] for q in queries])
                ranked, rerank = rerank_union(candidates, retriever.report, retriever.tokens, joint_query, service)
                traces.append({"joint_rerank": rerank})
                updated, decision = session.select(packets, ranked, session.prepared["pinned"], step=step,
                    preflight=lambda pack: session.preflight(pack, detail_for(pack)))
            except CandidateRejected as exc:
                decision = {"status": "rejected", "reason": str(exc), "pool_context_ids": [c.cid for c in candidates]}
            if decision["status"] == "rejected":
                for record in records:
                    if record.get("status") == "validated":
                        record["reason"] = decision["reason"]
        # Compute novelty against the pre-transaction manifest, not the newly
        # committed one. Eviction/reactivation cannot create a new basis.
        detail = detail_for(updated)
        detail["joint_selection031"] = decision
        self.original.emit(sink, "supplement", detail)
        return updated, detail
