"""Private controller over the 016 framework with R-owned acquisition.

The base source codec, calculator, service guards and bounded execution remain
016 dependencies. Only this profile's prompt, delivery and control namespace is
adapted; default baseline016 and archived module globals remain unchanged.
"""
from copy import deepcopy
import json
from types import FunctionType

from .._base.runtime import adapt as adapt016
from ..variants import CHECKER_MAX_TOKENS
from . import protocol_common as protocol


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _recent_findings(history):
    recent = []
    for row in history[-2:]:
        item = {key: deepcopy(row[key]) for key in
                ("analysis", "semantic_check", "request_delivery") if key in row}
        rejected = [decision for decision in row.get("_program", {}).get("request_decisions", [])
                    if decision.get("status") == "rejected"]
        if rejected:
            item["rejected_tools"] = deepcopy(rejected)
        gate_feedback = row.get("_program", {}).get("alignment_gate_diagnostics")
        if gate_feedback:
            item["alignment_gate_diagnostics"] = deepcopy(gate_feedback)
        routing = row.get("_program", {}).get("alignment_request_routing")
        if routing:
            item["alignment_request_routing"] = deepcopy(routing)
        failure = row.get("_program", {}).get("analysis_failure")
        if failure:
            item["analysis_failure"] = deepcopy(failure)
        recent.append(item)
    return recent


def _compact_findings(history):
    """Bounded physical feedback prioritizing operand repairs over summaries."""
    result = []
    for row in history[-3:]:
        program = row.get("_program", {})
        item = {}
        failure = program.get("analysis_failure")
        if isinstance(failure, dict):
            item["analysis_failure"] = {key: failure[key] for key in ("code", "finish_reason") if key in failure}
        diagnostics = program.get("alignment_gate_diagnostics", [])
        if diagnostics:
            repairs = list({_json(repair): repair for d in diagnostics
                for repair in d.get("operand_repairs", [])}.values())
            if repairs:
                item["operand_repairs"] = deepcopy(repairs[:2])
                item["omitted_operand_repairs"] = max(0, len(repairs) - 2)
            item["gate_codes"] = list(dict.fromkeys(d.get("code") for d in diagnostics))[:8]
            deferred = [d for d in diagnostics if d.get("output_id")]
            if deferred:
                item["deferred_output_count"] = len(deferred)
                item["deferred_outputs"] = [{"id": d["output_id"],
                    "reasons": list(dict.fromkeys(reason for reasons in d.get("reasons", {}).values()
                                  for reason in reasons))[:3]} for d in deferred[:3]]
        decisions = program.get("request_decisions", [])
        if decisions:
            item["request_admission"] = [{key: d[key] for key in
                ("original_index", "status", "reason") if key in d} for d in decisions[:3]]
        delivery = row.get("request_delivery")
        if isinstance(delivery, dict):
            item["request_delivery"] = {key: deepcopy(delivery[key]) for key in
                ("step", "progress", "rejected_bundles", "requests_not_executed", "retry") if key in delivery}
            item["request_delivery"]["new_source_ids"] = delivery.get("new_source_ids", [])[:3]
            item["request_delivery"]["new_source_count"] = len(delivery.get("new_source_ids", []))
            item["request_delivery"]["requests"] = [{key: d[key] for key in
                ("request_id", "request_index", "status", "reason") if key in d}
                for d in delivery.get("requests", [])[:3]]
            if delivery.get("table_reads"):
                item["request_delivery"]["table_reads"] = [{"request_id": d.get("request_id"),
                    "status": d.get("status"), "unshown_rows": len(d.get("unshown_requested_rows", []))}
                    for d in delivery["table_reads"][:2]]
        if item:
            result.append(item)
    omitted = False
    while len(_json(result)) > 1800 and len(result) > 1:
        result.pop(0)
        omitted = True
    if len(_json(result)) > 1800:
        # Keep the latest failure identities/status and physical outcomes first.
        latest = result[-1]
        for output in latest.get("deferred_outputs", []):
            output["reasons"] = output["reasons"][:1]
        latest["deferred_outputs"] = latest.get("deferred_outputs", [])[:1]
        delivery = latest.get("request_delivery", {})
        delivery.pop("new_source_ids", None)
        delivery.pop("table_reads", None)
        for request in delivery.get("requests", []):
            if isinstance(request.get("reason"), str):
                request["reason"] = request["reason"][:100]
        for decision in latest.get("request_admission", []):
            if isinstance(decision.get("reason"), str):
                decision["reason"] = decision["reason"][:100]
        omitted = True
    if len(_json(result)) > 1700:
        latest = result[-1]
        latest.pop("request_admission", None)
        for request in latest.get("request_delivery", {}).get("requests", []):
            request.pop("reason", None)
        omitted = True
    if len(_json(result)) > 1700:
        latest = result[-1]
        result = [{"gate_codes": latest.get("gate_codes", [])[:2],
            "operand_repairs": latest.get("operand_repairs", [])[:1],
            "deferred_output_count": latest.get("deferred_output_count", 0),
            "deferred_outputs": latest.get("deferred_outputs", [])[:1],
            "request_delivery": {"progress": latest.get("request_delivery", {}).get("progress"),
                "requests": [{key: value for key, value in d.items() if key in ("request_id", "status")}
                    for d in latest.get("request_delivery", {}).get("requests", [])[:3]]}}]
        omitted = True
    # Repair identity/field/coordinates outrank generic output codes and
    # delivery summaries if the latest observation alone exhausts the budget.
    if len(_json(result)) > 1700:
        latest = result[-1]
        result = [{"operand_repairs": latest.get("operand_repairs", [])[:1]}]
        omitted = True
    if omitted and result:
        result[-1]["older_or_detailed_feedback_omitted"] = True
    return result


def _request_target(request):
    def normalize(value):
        return " ".join(value.casefold().split())

    if request["kind"] == "query":
        constraints = tuple(sorted((key, normalize(value)) for key, value in request["constraints"].items()))
        return "query", normalize(request["query"]), constraints
    mode = request["mode"]
    rows = tuple(sorted(request["rows"])) if mode == "table_rows" else ()
    return "read", request["source_id"], mode, rows


def _exclude_repeated_requests(analysis, previous_targets):
    decisions = analysis.get("_program", {}).get("request_decisions", [])
    remaining = []
    for decision in decisions:
        if decision["status"] != "admitted":
            continue
        request = analysis["requests"][decision["normalized_index"]]
        if _request_target(request) in previous_targets:
            decision.pop("normalized_index")
            decision.update(status="rejected", reason="repeat_after_no_new_evidence")
        else:
            decision["normalized_index"] = len(remaining)
            remaining.append(request)
    analysis["requests"] = remaining


def _retry_feedback(requests, delivery):
    attempted = []
    for request in requests:
        target = {key: request[key] for key in ("kind", "source_id", "mode") if key in request}
        if request.get("mode") == "table_rows":
            target["rows"] = request["rows"]
        if "query" in request:
            target["query"] = request["query"][:400]
        target["reason"] = request["reason"][:240]
        target["constraints"] = {key: value[:100] for key, value in request["constraints"].items()}
        attempted.append(target)
    return {"reason": "no_new_original_evidence", "attempted": attempted,
            "outcomes": delivery["requests"], "table_reads": delivery["table_reads"]}


def _has_new_physical(sources, previous):
    from .evidence import physical_content
    before = physical_content(previous)
    after = physical_content([*previous, *sources])
    return (after["paragraph_characters"] > before["paragraph_characters"]
            or after["physical_table_row_count"] > before["physical_table_row_count"])


def adapt(base, *, paper, r, evidence_tokens=16384, semantic_mode="legacy_prompt",
          profile="clean_hybrid019", checker_tokens=CHECKER_MAX_TOKENS, alignment_mode=None,
          independent_review="off", complete_request_tokens=None, dynamic_acquisition=True,
          semantic_completion=False, standard_search=False):
    if type(r) is not int or r not in (0, 1):
        raise ValueError("clean_hybrid019_requires_explicit_R_condition")
    if type(dynamic_acquisition) is not bool:
        raise ValueError("dynamic_acquisition_requires_boolean")
    from . import standard_search as search
    if standard_search and (r != 0 or profile != "clean_aligned031" or not dynamic_acquisition
                            or alignment_mode != "off" or independent_review != "plain_review"
                            or semantic_completion):
        raise ValueError("standard_search_requires_plain_base_agent")
    acquisition_enabled = bool((r or standard_search) and dynamic_acquisition)
    step_contract = search.prompt(paper.name) if standard_search else protocol.STEP
    final_contract = protocol.FINAL
    review_prompt = protocol.PLAIN_REVIEW
    if paper.uses_router_engine:
        cap_note = " Keep the complete object within 1024 tokens."
        final_contract += cap_note
        review_prompt += cap_note
    if paper.name == "skill":
        from .skill import ANALYSIS, SUBMISSION
        step_contract += "\n" + ANALYSIS
        final_contract += "\n" + SUBMISSION
    acquisition_error = "R0_acquisition_disabled" if r == 0 else "dynamic_acquisition_disabled"
    candidate031 = profile in ("clean_aligned031", "clean_aligned031_append")
    bindings031 = None
    if candidate031:
        from .budget import Budget
        from .evidence_runtime import Bindings
        budget031 = Budget(evidence_tokens, complete_request_tokens)
        bindings031 = Bindings(base, budget031, r, "standard_search" if standard_search else
                               "append" if profile.endswith("_append") else "joint",
                               dynamic_acquisition=dynamic_acquisition)
        base = bindings031.base
    elif complete_request_tokens not in (None, 65536):
        raise ValueError("legacy_profile_complete_request_cap_is_65536")
    if not candidate031 and (type(evidence_tokens) is not int or evidence_tokens != 16384):
        raise ValueError("clean_hybrid019_requires_16384_evidence_tokens")
    from . import evidence as evidence
    from . import _review_helpers as postcheck, references as verification
    checker_tokens = verification.validate_max_tokens(checker_tokens)
    if semantic_mode not in postcheck.MODES:
        raise ValueError("clean_semantic_mode_unknown")
    aligned = grounded = canonical_flow = candidate031
    if alignment_mode not in (None, "off", "diagnostic", "control"):
        raise ValueError("unknown_alignment_mode")
    if independent_review not in ("off", "verified", "plain_review"):
        raise ValueError("unknown_independent_review")
    if not aligned and (alignment_mode is not None or independent_review != "off"):
        raise ValueError("alignment_options_require_clean_aligned026_or_027_or_028")
    alignment_mode = (alignment_mode or "control") if aligned else "off"
    from . import alignment, protocol as alignment_protocol, request_flow
    semantic_mode = independent_review if independent_review != "off" else "legacy_prompt"
    loop = adapt016(base, evidence_tokens=evidence_tokens)
    namespace = loop.seed.__globals__

    def snapshot(report, tokens, statement, prior=None, bundles=(), selected_contexts=()):
        # Defense beyond the model-facing permissions and request normalizer:
        # even a direct internal R0 supplemental call cannot append content.
        if not acquisition_enabled and prior is not None:
            for _ in bundles:
                raise ValueError(acquisition_error)
        if bindings031 is not None:
            return bindings031.snapshot(report, tokens, statement, prior, bundles, selected_contexts)
        return evidence.snapshot(base, report, tokens, statement, prior, bundles,
                                 selected_contexts, evidence_tokens=evidence_tokens, r=r)

    def validate_step(raw, s, claim_ids, view, fragments):
        result, warnings = protocol.validate_step(raw, s, claim_ids, view, fragments)
        if standard_search:
            search.filter_requests(result, warnings)
        if not acquisition_enabled:
            for decision in result.get("_program", {}).get("request_decisions", []):
                if decision.get("status") == "admitted":
                    decision.update(status="rejected", reason=acquisition_error)
                    warnings.append(protocol.diagnostic(acquisition_error,
                                                       request_index=decision["original_index"]))
            result["requests"] = []
        return result, warnings

    def validate_requests(reader, temporary, report, statement):
        if not acquisition_enabled:
            raise ValueError(acquisition_error)
        valid, records = base.validate_requests(reader, temporary, report, statement)
        for entry in valid:
            request, prepared = entry["request"], entry["prepared"]
            if prepared["kind"] != "table" or request.get("mode") != "table_rows":
                continue
            cid, ti = prepared["coordinate"]["context_id"], prepared["coordinate"]["table_index"]
            # A physical row request includes only its known original HTML
            # header closure; it does not certify period/unit applicability.
            closure = evidence.table_row_closure(report, cid, ti, request["rows"])
            source = report.table_source(cid, ti, closure)
            prepared["requested"] = closure
            prepared["full"] = {"cid": cid, "sources": [source],
                                "required_source_ids": [source["source_id"]]}
            # This candidate admits one fixed requested packet or omits it
            # whole, without competing fallback windows or other table rows.
            prepared["chunks"] = iter(())
            prepared["coordinate"] = {**prepared["coordinate"],
                                      "fallback_order": "explicit_rows_with_original_header_closure"}
        return valid, records

    def program_findings(pack, history, active, state):
        findings = [item for item in _compact_findings(history) if item]
        if active and semantic_completion:
            from .semantic_completion import feedback
            supplemental = feedback(pack, history, state)
            if supplemental:
                findings.append(supplemental)
        return "PROGRAM_FEEDBACK\n" + _json(findings)

    def step_messages(statement, claims, pack, s, history, tools, limits):
        view = {"statement": statement, "sources": pack["sources"],
                "display_sha256": pack["display_sha256"]}
        if aligned:
            view["snapshot_sha256"] = pack["freeze_sha256"]
        # The schema describes only the optional PLAN field. Its original
        # enclosing calculator-stage instruction would conflict with STEP.
        plan_schema = base.semantic_v13.CALC_SCHEMA.replace(
            "Return one JSON object: analysis:string, calculation_plan:null or ",
            "calculation_plan is null or ", 1)
        calculator = {"plan_schema": plan_schema, "operators": base.operator_contracts(),
                      "operands": json.loads(base.semantic_v13.selector_inventory(base.catalog(view)))}
        if grounded:
            active = s == 1 and alignment_mode != "off"
            if active:
                calculator["plan_schema"] = alignment_protocol.calculator_schema(plan_schema)
            # Original statement/evidence/operand inventory lead both S sides.
            # Dynamic state and failures follow this stable common prefix.
            sections = ["STATEMENT\n" + statement, "EVIDENCE\n" + pack["model_display"],
                "TOOLS\n" + _json(calculator), protocol.S0,
                alignment_protocol.response_contract(protocol.STEP) if canonical_flow and active else step_contract]
            if active:
                sections.append(alignment_protocol.STEP)
            if candidate031 and limits["max_requests"] and not standard_search:
                sections.append(protocol.REQUIRED_EVIDENCE_REQUEST)
            sections.append("LIMITS\n" + _json(limits))
            prior = None
            if active:
                prior = history[-1].get("_program", {}).get("alignment_state") if history else None
                sections.append("ALIGNMENT_STATE\n" + _json(alignment.feedback(prior, view=view)))
            if standard_search and history and "standard_search" in history[-1]:
                sections.append("SEARCH_OBSERVATION\n" + _json(history[-1]["standard_search"]))
            sections.extend([program_findings(pack, history, active, prior),
                             "EXECUTED_RESULTS\n" + _json(tools)])
            messages = [{"role": "system", "content": protocol.SYSTEM},
                        {"role": "user", "content": "\n".join(sections)}]
            return bindings031.decorate_messages(messages, pack) if bindings031 is not None else messages
        alignment_prompt = ""
        if aligned and s == 1 and alignment_mode != "off":
            prior = history[-1].get("_program", {}).get("alignment_state") if history else None
            alignment_prompt = (protocol.ALIGNMENT_STEP + "\nALIGNMENT_STATE\n"
                + _json(alignment.feedback(prior, view=view)))
        content = "\n".join((protocol.S1 if s == 1 and semantic_mode == "legacy_prompt" and not aligned else protocol.S0,
            protocol.STEP, *([alignment_prompt] if alignment_prompt else []),
            "STATEMENT\n" + statement, "EVIDENCE\n" + pack["model_display"],
            "TOOLS\n" + _json(calculator), "LIMITS\n" + _json(limits),
            "RECENT_FINDINGS\n" + _json(_recent_findings(history)), "EXECUTED_RESULTS\n" + _json(tools)))
        return [{"role": "system", "content": protocol.SYSTEM}, {"role": "user", "content": content}]

    def submit_messages(statement, pack, state, computation):
        draft = state.get("draft_answer")
        draft_section = []
        if draft is not None:
            candidate = {key: draft[key] for key in ("label", "reason", "evidence_ids") if key in draft}
            draft_section.append("ANALYSIS_DRAFT (reassess before submitting)\n" + _json(candidate))
        outputs = [{key: item[key] for key in ("id", "status", "value", "error") if key in item}
                   for item in computation.get("outputs", [])]
        errors = [{"step": item["step"], "errors": item.get("contract_errors", [])}
                  for item in computation.get("steps", []) if item.get("contract_errors")]
        if grounded:
            active = state["s_condition"] == 1 and alignment_mode != "off"
            sections = ["STATEMENT\n" + statement, "EVIDENCE\n" + pack["model_display"],
                alignment_protocol.response_contract(protocol.FINAL, final=True)
                if canonical_flow and active else final_contract]
            if state["s_condition"] == 1 and alignment_mode != "off":
                sections.extend([alignment_protocol.FINAL, "ALIGNMENT_STATE\n" + _json(
                    alignment.feedback(state.get("alignment_state"), view={
                        "display_sha256": pack["display_sha256"], "snapshot_sha256": pack["freeze_sha256"]}))])
            sections.extend([program_findings(pack, state.get("history", []), active, state.get("alignment_state")),
                *draft_section, "EXECUTED_RESULTS\n" + _json(outputs), "TOOL_ERRORS\n" + _json(errors)])
            messages = [{"role": "system", "content": protocol.SYSTEM},
                        {"role": "user", "content": "\n".join(sections)}]
            return bindings031.decorate_messages(messages, pack) if bindings031 is not None else messages
        alignment_prompt = ""
        if aligned and state["s_condition"] == 1 and alignment_mode != "off":
            alignment_prompt = (protocol.ALIGNMENT_FINAL + "\nALIGNMENT_STATE\n"
                + _json(alignment.feedback(state.get("alignment_state"), view={
                    "display_sha256": pack["display_sha256"], "snapshot_sha256": pack["freeze_sha256"]})))
        content = "\n".join((protocol.S1_FINAL if state["s_condition"] == 1 and semantic_mode == "legacy_prompt" and not aligned else protocol.FINAL,
            *([alignment_prompt] if alignment_prompt else []),
            "STATEMENT\n" + statement, "EVIDENCE\n" + pack["model_display"],
            "RECENT_FINDINGS\n" + _json(_recent_findings(state.get("history", []))), *draft_section,
            "EXECUTED_RESULTS\n" + _json(outputs), "TOOL_ERRORS\n" + _json(errors)))
        return [{"role": "system", "content": protocol.SYSTEM}, {"role": "user", "content": content}]

    def observe_coordinates(task, pack, computation, response, report):
        from .semantic_completion import coordinate_observations
        return coordinate_observations(task.statement, pack, computation, response, report)

    def private(function):
        return FunctionType(function.__code__, namespace, function.__name__,
                            function.__defaults__, function.__closure__)

    private_solve, private_seed = private(_solve_agent), private(_seed)

    def finish_candidate(statement, pack, computation, answer, s, service, artifact_sink):
        return postcheck.run(statement, pack, computation, answer, s, service,
            mode=semantic_mode, review_prompt=review_prompt, review_cap=paper.final_cap,
            check_max_tokens=checker_tokens,
            **({"enable_s0": independent_review != "off"} if aligned else {}),
            emit=lambda event, payload: base.emit(artifact_sink, event, payload))

    namespace.update(STANDARD_SEARCH=search if standard_search else None, SEARCH_MODE=paper.name, FINAL_CAP=paper.final_cap,
        STEP_CAPS=protocol.ANALYSIS_CAPS, OUTPUT_MAX_TOKENS=protocol.OUTPUT_MAX_TOKENS,
        snapshot=snapshot, validate_step=validate_step,
        validate_requests=validate_requests, supplemental=private(_supplemental),
        build_step_messages=step_messages, build_submit_messages=submit_messages,
        normalize_submission=protocol.normalize_submission,
        validate_submission=protocol.validate_submission, R_CONDITION=r,
        ACQUISITION_ENABLED=acquisition_enabled,
        seed=private_seed, finish_candidate=finish_candidate, CANDIDATE_PROFILE=profile,
        INTERFACE_VERSION=31 if candidate031 else 30 if profile == "clean_aligned030" else 29 if profile == "clean_aligned029" else 28 if canonical_flow else 27 if grounded else 26 if aligned else 19 if semantic_mode == "legacy_prompt" else 25,
        ALIGNMENT_MODULE=alignment, ALIGNMENT_MODE=alignment_mode, ALIGNED_PROFILE=aligned, GROUNDED_ALIGNMENT=grounded,
        CANONICAL_REQUEST_FLOW=canonical_flow and not standard_search, REQUEST_FLOW_MODULE=request_flow,
        ANALYSIS_TRUNCATED=protocol.AnalysisTruncated,
        R031_BINDINGS=bindings031,
        _delivery_summary=_delivery_summary,
        _not_executed_summary=_not_executed_summary, _has_new_physical=_has_new_physical,
        _request_target=_request_target, _exclude_repeated_requests=_exclude_repeated_requests,
        _retry_feedback=_retry_feedback, SEMANTIC_COMPLETION=semantic_completion,
        observe_coordinates=observe_coordinates)
    if bindings031 is not None:
        bindings031.validate_requests = validate_requests
        bindings031.legacy_supplemental = namespace["supplemental"]
        namespace["supplemental"] = bindings031.supplemental

    def check_r(retriever, service):
        if getattr(service, "r_condition", r) != r or getattr(retriever, "r_condition", r) != r:
            raise ValueError("clean_hybrid019_R_condition_mismatch")

    def seed(task, retriever, service, prompts=None, claims=None, artifact_sink=None):
        check_r(retriever, service)
        return private_seed(task, retriever, service, prompts, claims, artifact_sink)

    def solve_agent(task, seed, s, retriever, service, prompts=None, claims=None, artifact_sink=None):
        if standard_search and s != 0:
            raise ValueError("standard_search_requires_S0")
        if type(s) is not int or s not in (0, 1):
            raise ValueError("invalid_S_condition")
        check_r(retriever, service)
        claims = loop.split_claims(task, service) if claims is None else claims
        if not any(item.get("id") == "c_root" and item.get("text") == task.statement
                   for item in claims["claims"]):
            raise ValueError("complete_original_root_required")
        # JSON detach is compatible with immutable nested preparation sources.
        current = base.checked_pack(seed)
        if current.get("allocation", {}).get("R") != r:
            raise ValueError("clean_hybrid019_seed_R_condition_mismatch")
        display = json.loads(current["display"])
        if (display.get("report") != retriever.report.name
                or display.get("report_sha256") != retriever.report.sha256
                or getattr(task, "report", retriever.report.name) != retriever.report.name
                or not all(retriever.report.verify_source(source) for source in current["sources"])):
            raise ValueError("clean_hybrid019_seed_report_identity_mismatch")
        actual_tokens = retriever.tokens.count(current["model_display"])
        if bindings031 is not None and (
                current.get("allocation", {}).get("evidence_cap") != bindings031.budget.evidence_tokens
                or current.get("allocation", {}).get("admission_cap") != bindings031.budget.initial_cap(r)):
            raise ValueError("R031_seed_capacity_contract_mismatch")
        if actual_tokens != current["reference_tokens"]:
            raise ValueError("clean_hybrid019_seed_budget_mismatch")
        if bindings031 is not None:
            return bindings031.run(private_solve, task, current, s, retriever, service, prompts, claims, artifact_sink)
        return private_solve(task, current, s, retriever,
                             service, prompts, claims, artifact_sink)

    def candidate_prompts():
        reserve = 0
        return {"version": 31 if candidate031 else 30 if profile == "clean_aligned030" else 29 if profile == "clean_aligned029" else 28 if canonical_flow else 27 if grounded else 26 if aligned else 19 if semantic_mode == "legacy_prompt" else 25,
                "profile": profile, "mode": "research_lite",
                "semantic_mode": independent_review if aligned else semantic_mode,
                "system": protocol.SYSTEM, "S0": protocol.S0,
                "S1": protocol.S1 if semantic_mode == "legacy_prompt" and not aligned else protocol.S0,
                "step": step_contract, "submit": final_contract,
                "S1_submit": protocol.S1_FINAL if semantic_mode == "legacy_prompt" and not aligned else protocol.FINAL,
                **({"alignment_mode": alignment_mode, "alignment_step": alignment_protocol.STEP if grounded else protocol.ALIGNMENT_STEP,
                    "alignment_final": alignment_protocol.FINAL if grounded else protocol.ALIGNMENT_FINAL, "alignment_S_conditions": [1],
                    "independent_review": independent_review,
                    "independent_review_S_conditions": [0, 1] if independent_review != "off" else []}
                   if aligned else {}),
                **({"operand_grounding_schema": alignment_protocol.calculator_schema(
                       base.semantic_v13.CALC_SCHEMA.replace(
                           "Return one JSON object: analysis:string, calculation_plan:null or ",
                           "calculation_plan is null or ", 1)),
                    "message_layout": "statement_evidence_tools_prefix;instructions_then_dynamic_feedback",
                    "feedback_policy": "sparse_delta;no_repeated_five_dimension_table"} if grounded else {}),
                **({"S1_response_contract": alignment_protocol.response_contract(protocol.STEP),
                    "S1_final_contract": alignment_protocol.response_contract(protocol.FINAL, final=True),
                    "request_identity_scope": ("active_alignment_S1_physical_q030_execution_task_R_S_step_original_index;S0_and_alignment_off_physical_q029_backend_q030;exact_only"
                        if candidate031 or profile == "clean_aligned030" else "canonical_task_R_S_step_original_index;exact_only"),
                    "final_alignment_metadata": "existing_final_call_only"} if canonical_flow else {}),
                "postcheck": None if semantic_mode == "legacy_prompt" else {
                    "system": verification.checker_system(checker_tokens),
                    "task": protocol.PLAIN_CHECK if semantic_mode == "plain_review" else verification.CHECKER_TASK,
                    "schema": verification.report_schema(checker_tokens),
                    "review": review_prompt if semantic_mode == "plain_review" else protocol.SEMANTIC_REVIEW,
                    "check_max_tokens": checker_tokens,
                    "review_max_tokens": paper.final_cap if semantic_mode == "plain_review" else protocol.OUTPUT_MAX_TOKENS,
                    "maximum_check_calls": 1, "maximum_review_calls": 0 if semantic_mode == "shadow" else 1,
                    "checker_sees_candidate_answer": False, "acquisition": False},
                "reader": "program_original_statement_no_model_call",
                "evidence_allocation": {"total_tokens": evidence_tokens,
                    "initial_tokens": None, "supplement_reserve": reserve},
                "r_condition": r, "calculator": ("common_operators_with_S1_inline_grounding"
                    if grounded else "common_S0_S1"),
                "direct_submission": "analysis_draft_requires_final_submission",
                **({"same_turn_evidence_request": protocol.REQUIRED_EVIDENCE_REQUEST,
                    "no_progress_retry": "one_different_request_in_remaining_round"}
                   if candidate031 and acquisition_enabled and not standard_search else {}),
                "initial_structure": bool(r),
                "new_source_acquisition": acquisition_enabled}

    namespace.update(seed=seed, solve_agent=solve_agent, candidate_prompts=candidate_prompts)
    loop.__dict__.update(namespace)
    loop.__name__ = "research_lite_agent_" + profile
    loop.r_condition = r
    return loop


def _seed(task, retriever, service, prompts=None, claims=None, artifact_sink=None):
    service.set_context(S=None, round=0, step='seed', snapshot_sha256=None)
    candidates, retrieval = retriever.retrieve(task.statement, service.embedding(task.statement), R_CONDITION, phase="initial")
    ranked, ranking = retriever.rerank(candidates, task.statement, task.statement, service, phase="initial")
    selected = []
    for item in ranked:
        if item.cid not in {entry.cid for entry in selected}:
            selected.append(item)
        if len(selected) == INITIAL_CONTEXTS:
            break
    pack = snapshot(retriever.report, retriever.tokens, task.statement,
        bundles=retriever.bundles(selected, R_CONDITION, phase="initial"), selected_contexts=[item.cid for item in selected])
    trace = {'retrieval': retrieval, 'rerank': ranking,
        'selected_context_ids': [item.cid for item in selected], 'selected_count': len(selected),
        'delivered_selected_count': len(pack['seed_delivered_context_ids']),
        'count_unit': 'original_context_id', 'selection_policy': 'dense_BM25_RRF_reranker_top10_then_original_order',
        'retrieval_phase': 'initial', 'structured_table_retrieval_enabled': bool(R_CONDITION),
        'complete_top10_delivery_guaranteed': False, 'r_condition': R_CONDITION}
    emit(artifact_sink, 'seed_retrieval', trace)
    emit(artifact_sink, 'evidence_snapshot', {'pack': pack, 'step': 'seed'})
    return pack, trace


def _solve_agent(task, seed, s, retriever, service, prompts=None, claims=None, artifact_sink=None):
    current = checked_pack(seed)
    seed_hash = current['freeze_sha256']
    claims = claims or {'claims': [{'id':'c_root','text':task.statement,'start':0,'end':len(task.statement)}], 'diagnostics':[]}
    claim_list = claims['claims'] if isinstance(claims,dict) else claims
    claim_ids = [item['id'] for item in claim_list]
    history, tool_executions, all_outputs, all_nodes, compiled_plans = [], [], [], [], []
    protocol_diagnostics, evidence_history = [], []
    stop_reason, direct_answer = 'step_cap', None
    alignment_active = ALIGNED_PROFILE and s == 1 and ALIGNMENT_MODE != 'off'
    alignment_state, alignment_events = None, []
    request_namespace = {'task_id': task.opaque_id, 'R': R_CONDITION, 'S': s} if CANONICAL_REQUEST_FLOW else None
    identity030 = CANDIDATE_PROFILE in ('clean_aligned030', 'clean_aligned031', 'clean_aligned031_append')
    transport_state = None
    if STANDARD_SEARCH:
        identity030 = False
    if identity030:
        context = getattr(service, 'context', {})
        execution_id = context.get('execution_id') if isinstance(context, dict) else None
        if execution_id is None:
            execution_id = getattr(service, 'identity_scope', {}).get('execution_id')
        request_namespace['execution_id'] = execution_id
        transport_state = REQUEST_FLOW_MODULE.bind_request_flow({}, request_namespace)
    physical_request_module = REQUEST_FLOW_MODULE
    physical_request_namespace = request_namespace
    if identity030 and not alignment_active:
        # S0 keeps the exact029 public request IDs/messages. This mapping is
        # backend observation only, never an alias accepted by S1 gap matching.
        from finverify_rs.pipeline import request_transport as request_flow029
        physical_request_module = request_flow029
        physical_request_namespace = {k: v for k, v in request_namespace.items() if k != 'execution_id'}
    previous_failed_targets, retry = set(), None
    for step in range(MAX_STEPS):
        emit(artifact_sink, 'evidence_snapshot', {'pack': current, 'step': step})
        view = {'statement': task.statement, 'display_sha256': current['display_sha256'], 'sources': current['sources']}
        if ALIGNED_PROFILE:
            view['snapshot_sha256'] = current['freeze_sha256']
        fragments = catalog(view)
        tools = [{'output_id':item['id'], 'status':item['status'],
                  'result':item.get('value'), 'error':item.get('error')}
                 for item in all_outputs]
        acquisition_available = bool(ACQUISITION_ENABLED and step < MAX_STEPS-1)
        limits = {'step':step,'remaining_supplement_rounds':MAX_STEPS-step-1 if ACQUISITION_ENABLED else 0,
            'max_requests':(1 if STANDARD_SEARCH else 3) if acquisition_available else 0, 'max_queries':1 if acquisition_available else 0,
            'remaining_evidence_tokens':None,
            'remaining_context_slots':MAX_CONTEXTS-len({source['context_id'] for source in current['sources']}),
            'available_physical_coordinates':physical_availability(retriever.report,current['sources'])
                if acquisition_available and not STANDARD_SEARCH else [], 'new_source_acquisition':ACQUISITION_ENABLED}
        if STANDARD_SEARCH:
            limits.pop("available_physical_coordinates")
        if R031_BINDINGS is not None:
            limits = R031_BINDINGS.limits(current, limits)
        if retry is not None:
            limits["acquisition_retry"] = retry
        messages = build_step_messages(task.statement, claim_list, current, s, history[-2:], tools, limits)
        if R031_BINDINGS is not None:
            R031_BINDINGS.budget.check_messages(retriever.tokens, messages, STEP_CAPS[step])
        service.set_context(S=s, round=step, step=step, request_id=None, snapshot_sha256=current['freeze_sha256'])
        raw = service.llm('analysis', messages, STEP_CAPS[step], {'pack':current})
        emit(artifact_sink, 'llm_raw', {'phase':'analysis','raw':raw,
            'messages_sha256':digest(canonical(messages)), 'step':step,
            'snapshot_sha256':current['freeze_sha256']})
        analysis, diagnostics = validate_step(raw, s, claim_ids, view, fragments)
        if previous_failed_targets:
            _exclude_repeated_requests(analysis, previous_failed_targets)
        plan_for_execution = analysis.get('calculation_plan')
        if identity030 and not alignment_active:
            transport_state['evidence_version'] = {'snapshot_sha256': current['freeze_sha256'],
                                                   'display_sha256': current['display_sha256']}
            transport_state = REQUEST_FLOW_MODULE.bind_request_flow(transport_state, request_namespace, view=view)
            decisions030 = analysis.get('_program', {}).get('request_decisions', [])
            original030 = {d['normalized_index']: d['original_index'] for d in decisions030
                           if d.get('status') == 'admitted'}
            indices030 = [original030[i] for i in range(len(analysis.get('requests', [])))]
            physical030 = {i: physical_request_module.canonical_request_id(physical_request_namespace, step, i)
                           for i in indices030}
            transport_state = REQUEST_FLOW_MODULE.register_transport(transport_state,
                analysis.get('requests', []), indices030, step=step, namespace=request_namespace,
                request_decisions=decisions030, physical_request_ids=physical030)
        gate_diagnostics = []
        if alignment_active:
            try:
                invalid_response = isinstance(raw, ANALYSIS_TRUNCATED) or any(
                    item.get('code') in ('analysis_parse_failed', 'invalid_action_no_tools')
                    for item in diagnostics)
                original = {} if invalid_response else parse_object(raw)
            except (ValueError, TypeError, RecursionError):
                original = {}
            alignment_state, alignment_diagnostics = ALIGNMENT_MODULE.normalize_alignment(
                original.get('alignment'), view, fragments, alignment_state, step=step,
                requests=original.get('requests') or [], computation={'outputs': all_outputs, 'nodes': all_nodes},
                **({'plan': analysis.get('calculation_plan'),
                    'request_decisions': analysis.get('_program', {}).get('request_decisions', [])}
                   if GROUNDED_ALIGNMENT else {}),
                **({'response': original, 'phase': 'analysis', 'request_namespace': request_namespace}
                   if CANONICAL_REQUEST_FLOW else {}))
            diagnostics.extend(alignment_diagnostics)
            if ALIGNMENT_MODE == 'control':
                plan_for_execution, gate_diagnostics = ALIGNMENT_MODULE.gate_plan(
                    plan_for_execution, alignment_state, view, fragments)
                diagnostics.extend(gate_diagnostics)
            elif GROUNDED_ALIGNMENT:
                plan_for_execution = ALIGNMENT_MODULE.strip_grounding(plan_for_execution)
            blocked = analysis.get('calculation_plan') is not None and plan_for_execution is None
            analysis.setdefault('_program', {}).update(alignment_state=deepcopy(alignment_state),
                alignment_feedback=ALIGNMENT_MODULE.feedback(alignment_state),
                alignment_plan_blocked=blocked, alignment_gate_diagnostics=gate_diagnostics)
            if 'alignment' in original:
                analysis['alignment'] = deepcopy(original['alignment'])
            if SEMANTIC_COMPLETION and original:
                observations = observe_coordinates(task, current, {'outputs': all_outputs, 'nodes': all_nodes},
                                                   original, retriever.report)
                if observations:
                    analysis['_program']['coordinate_observations'] = observations
                    emit(artifact_sink, 'semantic_coordinate_observations', {'step': step,
                        'snapshot_sha256': current['freeze_sha256'], 'observations': observations})
            event = {'step': step, 'mode': ALIGNMENT_MODE, 'state': deepcopy(alignment_state),
                'diagnostics': deepcopy(alignment_diagnostics), 'gate_diagnostics': deepcopy(gate_diagnostics),
                'plan_blocked': blocked, 'snapshot_sha256': current['freeze_sha256']}
            alignment_events.append(event)
            emit(artifact_sink, 'alignment', event)
        protocol_diagnostics.extend(diagnostics)
        emit(artifact_sink, 'agent_step', {'step':step, 'analysis':analysis,
            'diagnostics':diagnostics, 'snapshot_sha256':current['freeze_sha256']})
        plan, mapping = namespace_plan(plan_for_execution, step)
        original_plan = analysis.get('calculation_plan')
        original_items = sum(len(original_plan.get(key, [])) for key in ('leaves', 'nodes')
            if isinstance(original_plan.get(key), list)) if isinstance(original_plan, dict) else 0
        executed_items = sum(len(plan.get(key, [])) for key in ('leaves', 'nodes')
            if isinstance(plan.get(key), list)) if isinstance(plan, dict) else 0
        reserved_pruned_items = max(0, original_items - executed_items) if GROUNDED_ALIGNMENT else 0
        compiled, computation, errors = execute_bounded(plan, view, fragments,
            len(all_outputs),sum(item['execution'].get('operation_units',0) for item in tool_executions),
            sum(item['submitted_items'] for item in tool_executions) + reserved_pruned_items)
        if alignment_active and CANDIDATE_PROFILE in ('clean_aligned029', 'clean_aligned030', 'clean_aligned031', 'clean_aligned031_append'):
            alignment_state = ALIGNMENT_MODULE.observe_execution(alignment_state,
                original_plan, computation, gate_diagnostics, step=step,
                mapping=mapping, contract_errors=errors)
            analysis['_program']['alignment_state'] = deepcopy(alignment_state)
            analysis['_program']['alignment_feedback'] = ALIGNMENT_MODULE.feedback(alignment_state, view=view)
            alignment_events[-1]['state_after_execution'] = deepcopy(alignment_state)
            emit(artifact_sink, 'alignment_execution', {'step': step,
                'state': deepcopy(alignment_state), 'snapshot_sha256': current['freeze_sha256']})
        all_outputs.extend(deepcopy(computation.get('outputs',[])))
        all_nodes.extend(deepcopy(computation.get('nodes',[])))
        submitted_items = sum(len(plan.get(key,[])) for key in ('leaves','nodes')
            if isinstance(plan.get(key),list)) if isinstance(plan,dict) else 0
        if GROUNDED_ALIGNMENT:
            submitted_items = original_items
        tool_executions.append({'step':step,'execution':computation,'contract_errors':errors,
                                'submitted_items':submitted_items})
        compiled_plans.append({'step':step,'plan':compiled,'id_mapping':mapping})
        emit(artifact_sink, 'computation', {'step':step,'original_plan':analysis.get('calculation_plan'),
            'id_mapping':mapping,'compiled_calculation_plan':compiled,
            'calculation_execution':computation,'plan_contract_errors':errors,
            'snapshot_sha256':current['freeze_sha256']})
        evidence_history.append({'step':step,'snapshot_sha256':current['freeze_sha256'],
            'display_sha256':current['display_sha256'], 'source_count':len(current['sources'])})
        history.append(analysis)
        if analysis['action'] == 'submit' or step == MAX_STEPS-1 or not analysis.get('requests'):
            summary = _not_executed_summary(analysis, step)
            if CANONICAL_REQUEST_FLOW:
                for item in summary['requests']:
                    item['request_id'] = physical_request_module.canonical_request_id(
                        physical_request_namespace, step, item['request_index'])
                    if step == MAX_STEPS-1 and item.get('reason') == 'no_acquisition_dispatched':
                        item['reason'] = 'step_cap'
                if alignment_active:
                    alignment_state = ALIGNMENT_MODULE.observe_not_executed(alignment_state, summary, step=step)
                    history[-1]['_program']['alignment_state'] = deepcopy(alignment_state)
                    alignment_events[-1]['state_after_not_executed'] = deepcopy(alignment_state)
            if identity030 and not alignment_active:
                transport_state = REQUEST_FLOW_MODULE.observe_not_executed(transport_state, summary, step=step)
            if summary['requests']:
                history[-1] = {**analysis, 'request_delivery':summary}
        if analysis.get('_submission') is not None:
            # No tool work remains in this response. Earlier successful outputs
            # were already shown in this analysis request.
            direct_answer = deepcopy(analysis['_submission'])
            stop_reason = 'direct_submission'
            emit(artifact_sink, 'direct_submission', {'step':step, 'answer':direct_answer,
                'snapshot_sha256':current['freeze_sha256'], 's_condition':s})
            break
        if analysis['action'] == 'submit':
            stop_reason = 'agent_submit'; break
        if step == MAX_STEPS-1:
            if analysis.get('requests'):
                if CANONICAL_REQUEST_FLOW:
                    history[-1].setdefault('request_delivery', {}).update(
                        status='not_executed_step_cap', requests_not_executed=len(analysis['requests']))
                else:
                    history[-1] = {**analysis,'request_delivery':{
                        'status':'not_executed_step_cap','requests_not_executed':len(analysis['requests'])}}
            stop_reason = 'step_cap'; break
        requests = analysis.get('requests',[])
        if not requests:
            # A tool result gets one feedback step. A continue without a new
            # source request or any calculation is a genuine no-progress stop.
            if plan is not None or analysis.get('_program', {}).get('alignment_plan_blocked'):
                continue
            stop_reason = 'no_new_evidence' if retry is not None else 'no_action_progress'
            break
        if STANDARD_SEARCH:
            current, observation = STANDARD_SEARCH.execute(requests[0]["query"], retriever, service,
                R031_BINDINGS.session(), step, SEARCH_MODE)
            history[-1]["standard_search"] = {key: value for key, value in observation.items()
                if key not in ("active_context_ids", "recalled_context_ids")}
            emit(artifact_sink, "standard_search", observation)
            continue
        decisions = analysis.get('_program',{}).get('request_decisions',[])
        admitted_indices = {item['normalized_index']:item['original_index'] for item in decisions
                            if item.get('status')=='admitted'}
        request_indices = [admitted_indices.get(index,index) for index in range(len(requests))]
        if alignment_active:
            requests, request_indices, routing = ALIGNMENT_MODULE.prioritize_requests(
                requests, request_indices, alignment_state, step=step, r=R_CONDITION, mode=ALIGNMENT_MODE)
            analysis['_program']['alignment_request_routing'] = deepcopy(routing)
            if alignment_events:
                alignment_events[-1]['request_routing'] = deepcopy(routing)
            emit(artifact_sink, 'alignment_request_routing', {'step': step, **routing})
        if R031_BINDINGS is not None:
            R031_BINDINGS.prepare(analysis=analysis, alignment_state=alignment_state,
                outputs=all_outputs, history=history, compiled_plans=compiled_plans, s=s, step=step, claims=claim_list,
                build_messages=build_step_messages, delivery_summary=_delivery_summary,
                alignment_module=ALIGNMENT_MODULE, alignment_active=alignment_active)
        updated, progress = supplemental(task,current,requests,retriever,service,
                                         claim_list,artifact_sink,step,request_indices,
                                         **({'request_namespace': physical_request_namespace} if CANONICAL_REQUEST_FLOW else {}),
                                         **({'request_id_module': physical_request_module} if identity030 else {}))
        # Retrieval candidates stay in artifacts; the model sees only actual
        # delivery outcomes and the new admitted snapshot.
        delivery_summary = _delivery_summary(progress, step)
        history[-1] = {**analysis,'request_delivery':delivery_summary}
        if GROUNDED_ALIGNMENT and alignment_active:
            if R031_BINDINGS is not None:
                alignment_state = R031_BINDINGS.flow_state(alignment_state)
            alignment_state = ALIGNMENT_MODULE.observe_delivery(
                alignment_state, progress, step=step, pack=updated)
            history[-1]['_program']['alignment_state'] = deepcopy(alignment_state)
            history[-1]['_program']['alignment_feedback'] = ALIGNMENT_MODULE.feedback(alignment_state)
            alignment_events[-1]['state_after_delivery'] = deepcopy(alignment_state)
            emit(artifact_sink, 'alignment_delivery', {'step': step, 'state': deepcopy(alignment_state),
                'snapshot_sha256': updated['freeze_sha256']})
        if identity030 and not alignment_active:
            if R031_BINDINGS is not None:
                transport_state = R031_BINDINGS.flow_state(transport_state)
            transport_state = REQUEST_FLOW_MODULE.observe_delivery(transport_state, progress, step=step, pack=updated)
        if identity030:
            observed030 = alignment_state if alignment_active else transport_state
            emit(artifact_sink, 'request_transport030', {'step': step,
                'request_transport': deepcopy(observed030.get('request_transport', [])),
                'semantic_interpretations_verified': False})
        current = updated
        if not progress['progress']:
            if (R031_BINDINGS is not None and acquisition_available and retry is None
                    and step + 1 < MAX_STEPS - 1
                    and any(item["status"] == "validated" for item in progress["request_validation"])):
                previous_failed_targets = {_request_target(request) for request in requests}
                retry = _retry_feedback(requests, delivery_summary)
                delivery_summary["retry"] = "different_query_or_read_available"
                continue
            stop_reason = 'no_new_evidence'
            break
        retry, previous_failed_targets = None, set()
    aggregate = {'outputs':all_outputs,'nodes':all_nodes,'steps':tool_executions,
                 'semantic_support':None}
    view = {'statement':task.statement,'display_sha256':current['display_sha256'],'sources':current['sources']}
    if CANONICAL_REQUEST_FLOW:
        view['snapshot_sha256'] = current['freeze_sha256']
    fragments = catalog(view)
    # If a no-progress request changed only bookkeeping, final snapshot still
    # must be persisted and bound before final model dispatch.
    emit(artifact_sink, 'evidence_snapshot', {'pack':current,'step':'final'})
    messages = build_submit_messages(task.statement,current,
        {'claims':claim_list,'history':history,'stop_reason':stop_reason,'s_condition':s,
         'alignment_state':alignment_state,'draft_answer':direct_answer},aggregate)
    if R031_BINDINGS is not None:
        R031_BINDINGS.budget.check_messages(retriever.tokens, messages, FINAL_CAP)
    service.set_context(S=s,round=None,step='final',request_id=None,snapshot_sha256=current['freeze_sha256'])
    raw = service.llm('submit',messages,FINAL_CAP,{'pack':current,'computation':aggregate})
    emit(artifact_sink, 'llm_raw', {'phase':'submit','raw':raw,
        'messages_sha256':digest(canonical(messages)), 'step':'final',
        'snapshot_sha256':current['freeze_sha256']})
    answer = parse_object(raw)
    if CANONICAL_REQUEST_FLOW and alignment_active:
        alignment_state, final_alignment_diagnostics = ALIGNMENT_MODULE.normalize_alignment(
            answer.get('alignment'), view, fragments, alignment_state, step=MAX_STEPS,
            requests=[], computation=aggregate, plan=None, request_decisions=[], response=answer,
            phase='final', request_namespace=request_namespace)
        protocol_diagnostics.extend(final_alignment_diagnostics)
        final_event = {'step': MAX_STEPS, 'phase': 'final', 'mode': ALIGNMENT_MODE,
            'state': deepcopy(alignment_state), 'diagnostics': deepcopy(final_alignment_diagnostics),
            'snapshot_sha256': current['freeze_sha256'], 'label_unchanged_by_program': True}
        alignment_events.append(final_event)
        emit(artifact_sink, 'alignment_final', final_event)
    answer, postcheck_record = finish_candidate(task.statement, current, aggregate,
                                               answer, s, service, artifact_sink)
    normalized_answer, normalization_diagnostics = normalize_submission(answer,view,fragments)
    validation = validate_submission(normalized_answer,view,fragments,aggregate)
    validation['diagnostics'].extend(protocol_diagnostics)
    validation['diagnostics'].extend(normalization_diagnostics)
    validation['diagnostics'].extend(postcheck_record['diagnostics'])
    emit(artifact_sink,'validation',validation)
    if not validation['valid']:
        raise ValueError('agent_final_submission_contract')
    records = formal_records(aggregate)
    result = {'answer':{'label':answer['label'],'explanation':validation['explanation'],
              'citations':validation['citations'],'calculations':records},
        'analysis':history[-1], 'agent_history':history, 'model_submission':answer,
        'normalized_model_submission':normalized_answer,
        'interface_normalization_diagnostics':normalization_diagnostics,
        'claims_diagnostics':claims.get('diagnostics',[]) if isinstance(claims,dict) else [],
        'calculation_execution':aggregate, 'compiled_calculation_plans':compiled_plans,
        'compiled_calculation_plan':compiled_plans[-1]['plan'],
        'calculation_checks':[{'calculation':item,'matches_executed':True} for item in records],
        'plan_contract_errors':[item for execution in tool_executions for item in execution['contract_errors']],
        'citation_checks':validation['citation_checks'],
        'shared_seed_sha256':seed_hash,'display_sha256':current['display_sha256'],
        'freeze_sha256':current['freeze_sha256'],'evidence_input_sha256':digest(model_evidence(task.statement,current)),
        'final_pack':current,'evidence_history':evidence_history,'stop_reason':stop_reason,
        'agent_steps':len(history),'prediction_delivered':validation['prediction_delivered'],
        'product_valid':validation['product_valid'], 'legacy_strict_valid':validation['legacy_strict_valid'],
        'validation_diagnostics':validation['diagnostics'],'provenance_status':validation['provenance_status'],
        'used_output_ids':validation['rendered_output_ids'],
        'numeric_provenance':validation['numeric_provenance'],
        'semantic_support':None,'explanation_fidelity':None,'interface_version':INTERFACE_VERSION,
        'research_mode':'lite','candidate_profile':CANDIDATE_PROFILE,
        'postcheck':postcheck_record, 'candidate_model_submission':postcheck_record['candidate_answer'],
        'candidate_direct_submission':direct_answer is not None,
        'analysis_draft_label':direct_answer.get('label') if direct_answer is not None else None,
        'direct_submission':False,
        'submission_phase':(postcheck_record['calls'][-1]['phase'] if postcheck_record['review_adopted']
                            else 'submit'),
        'final_model_call':True,
        'new_source_acquisition_allowed':ACQUISITION_ENABLED,
        'initial_structure_enabled':bool(R_CONDITION),
        'calculator_policy':('common_operators_with_S1_inline_grounding' if GROUNDED_ALIGNMENT
                             else 'common_S0_S1'),'s_condition':s,'r_condition':R_CONDITION}
    if STANDARD_SEARCH:
        result["standard_search"] = [row["standard_search"] for row in history if "standard_search" in row]
    if ALIGNED_PROFILE:
        result['alignment'] = {'mode': ALIGNMENT_MODE if s == 1 else 'off',
            'active': alignment_active, 'state': alignment_state, 'history': alignment_events,
            'semantic_interpretations_verified': False, 'program_sets_label': False}
    if identity030:
        observed030 = alignment_state if alignment_active else transport_state
        result['request_transport'] = deepcopy(observed030.get('request_transport', []))
        result['request_transport_scope'] = {'execution_id': request_namespace['execution_id'],
            'S0_backend_only': not alignment_active, 'semantic_interpretations_verified': False}
    emit(artifact_sink,'assembled',result)
    return result


def _supplemental(task, current, requests, retriever, service, claims, sink, step, request_indices=None,
                  request_namespace=None, request_id_module=None):
    """Validate all optional actions before dispatch; score their actual gap query."""
    if R_CONDITION != 1:
        raise ValueError('R0_acquisition_disabled')
    if not ACQUISITION_ENABLED:
        raise ValueError('dynamic_acquisition_disabled')
    if (len(requests) > 3 or sum(x.get('kind') == 'query' for x in requests if isinstance(x,dict)) > 1
            or sum(x.get('kind') == 'read' for x in requests if isinstance(x,dict)) > 2):
        raise ValueError('agent_request_batch_cap')
    request_id_module = request_id_module or REQUEST_FLOW_MODULE
    request_indices = request_indices or list(range(len(requests)))
    if len(request_indices) != len(requests):
        raise ValueError('agent_optional_request_index_mapping')
    valid, records = validate_requests({'requests': requests}, current, retriever.report, task.statement)
    claim_map = {item['id']:item['text'] for item in claims}
    bundle_iterators = []
    traces = []
    table_targets = []
    for entry in valid:
        request, prepared = entry['request'], entry['prepared']
        if request.get('claim_id') not in claim_map:
            records[entry['request_index']].update(status='rejected', reason='agent_request_claim_id')
            continue
        if not isinstance(request.get('gap'),str) or not request['gap'].strip():
            records[entry['request_index']].update(status='rejected', reason='agent_request_gap_required')
            continue
        rid = (request_id_module.canonical_request_id(request_namespace, step,
                   request_indices[entry['request_index']]) if CANONICAL_REQUEST_FLOW else
               'step'+str(step)+'_request-'+str(request_indices[entry['request_index']]))
        service.set_context(round=step+1, request_id=rid)
        if prepared['kind'] == 'query':
            # The neutral query is produced with subclaim, missing field and
            # invariant constraints by both S protocols. No target-label filter.
            target = claim_map[request['claim_id']]
            query_fields = {'target_claim':target,'gap':request['gap'],
                'constraints':request.get('constraints',{}),'query':prepared['query']}
            if target != task.statement:
                query_fields['original_statement'] = task.statement
            query = canonical(query_fields)
            candidates, rt = retriever.retrieve(query, service.embedding(query), R_CONDITION, phase="supplement")
            ranked, rr = retriever.rerank(candidates[:30], query, query, service, phase="supplement")
            new, skipped, selected = [], [], []
            # Choose by actual reranker order before evidence.bundles restores
            # report order. Budget admission cannot replace this selection.
            for candidate in ranked[:30]:
                for bundle in retriever.bundles([candidate], R_CONDITION, phase="supplement"):
                    required = bundle.get('required_source_ids', [bundle['sources'][0]['source_id']])
                    originals = [source for source in bundle['sources'] if source['source_id'] in required]
                    if not _has_new_physical(originals, current['sources']):
                        skipped.append({'context_id':bundle['cid'],'required_source_ids':list(required)})
                        continue
                    new.append(bundle)
                    selected.append({'context_id':bundle['cid'],'fusion_rank':getattr(candidate,'rank',None),
                                     'required_source_ids':list(required), 'reranker_score':getattr(candidate,'score',None)})
                    break
                if len(new) >= 3:
                    break
            traces.append({'request_id': rid,'effective_query':query,'retrieval': rt, 'rerank': rr,
                'retrieval_phase':'supplement',
                'selection':{'maximum_bundles':3,'selection_policy':'reranker_order_first_novel',
                             'skipped_already_displayed_packages':skipped,
                             'selected_novel_packages':selected}})
        elif prepared['kind'] == 'table':
            full = prepared['full']
            new = [full]
            table_targets.append({'request_id':rid,'kind':'read',
                'context_id':prepared['coordinate']['context_id'],
                'table_index':prepared['coordinate']['table_index'],
                'requested_rows':list(request['rows'] if request.get('mode') == 'table_rows' else prepared['requested'])})
        else:
            # Neighbors are original-source reads, not scored retrieval hits.
            new = []
            for cid in prepared['context_ids']:
                units = retriever.base.units(cid, 1024, 128) if hasattr(retriever,'base') else retriever.units(cid,1024,128)
                for unit in units[:2]:
                    if hasattr(retriever, 'closed_table'):
                        unit = retriever.closed_table(unit)
                    new.append({'cid':cid,'sources':[unit], 'required_source_ids':[unit['source_id']]})
        def tagged(entries=new, request_id=rid):
            for bundle in entries:
                tagged_bundle = json.loads(canonical(bundle))
                tagged_bundle['request_id'] = request_id
                yield tagged_bundle
        bundle_iterators.append(tagged())
    updated = snapshot(retriever.report, retriever.tokens, task.statement, current,
                       chain.from_iterable(bundle_iterators))
    for record in records:
        original_index = request_indices[record['request_index']]
        record['normalized_request_index'] = record['request_index']
        record['request_index'] = original_index
        record['request_id'] = (request_id_module.canonical_request_id(request_namespace, step, original_index)
                                if CANONICAL_REQUEST_FLOW else 'request-'+str(original_index))
    before = {item['source_id'] for item in current['sources']}
    novel = [item['source_id'] for item in updated['sources'] if item['source_id'] not in before]
    deliveries = []
    for target in table_targets:
        delivered = set()
        for source in updated['sources']:
            loc = source.get('locator',{})
            if source['context_id']==target['context_id'] and loc.get('table_index')==target['table_index']:
                delivered.update(loc['rows'])
        wanted = set(target['requested_rows']); actual = wanted & delivered
        deliveries.append({**target,'delivered_requested_rows':sorted(actual),
            'unshown_requested_rows':sorted(wanted-actual),
            'status':'complete' if actual==wanted else 'partial' if actual else 'rejected',
            'unshown_rows_are_unknown':True,'semantic_completeness_verified':False})
    physical_delta = updated['physical_content_delta']
    physical_progress = bool(physical_delta['new_table_rows'] or physical_delta['new_paragraph_characters'])
    detail = {'step': step, 'request_validation': records, 'traces': traces,
        'new_source_ids': novel, 'original_snapshot_sha256': current['freeze_sha256'],
        'updated_snapshot_sha256': updated['freeze_sha256'],
        'deliveries':deliveries,
        'progress': physical_progress, 'physical_content_delta': physical_delta,
        'semantic_gap_resolution_verified': False,
        'truncation': updated['truncation']}
    emit(sink, 'supplement', detail)
    return updated, detail




def _not_executed_summary(analysis, step):
    return {"step":step, "progress":False, "new_source_ids":[],
        "requests":[{"request_index":item["original_index"], "status":"not_executed",
                     "reason":item.get("reason", "no_acquisition_dispatched")}
                    for item in analysis.get("_program", {}).get("request_decisions", [])],
        "semantic_gap_resolution_verified":False}


def _delivery_summary(progress, step):
    result = {"step":step, "new_source_ids":progress["new_source_ids"],
        "progress":progress["progress"],
        "requests":[{"request_id":item["request_id"], "status":item["status"],
                     "reason":item.get("reason")} for item in progress["request_validation"]],
        "table_reads":[{key:deepcopy(item[key]) for key in
            ("request_id", "requested_rows", "delivered_requested_rows", "unshown_requested_rows", "status")}
            for item in progress["deliveries"]],
        "rejected_bundles":len(progress["truncation"]),
        "unshown_rows_are_unknown":True, "semantic_gap_resolution_verified":False}
    if any("delivery_status" in item for item in progress["request_validation"]):
        for brief, record in zip(result["requests"], progress["request_validation"], strict=True):
            brief.update({key: record[key] for key in
                ("delivery_status", "delivered_source_count", "new_source_count") if key in record})
    return result
