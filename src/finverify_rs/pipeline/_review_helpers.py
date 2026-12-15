"""One isolated check and, on located problems, one frozen-evidence review.

Physical source checks qualify model findings for review; they do not prove
their financial interpretation. Only a model can propose a changed label.
Transport, unknown-request and budget failures propagate to the run controller.
"""
from copy import deepcopy
import json
import time

from . import protocol_common as protocol, references as verification


MODES = ("legacy_prompt", "verified", "plain_review", "shadow")


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compare_frozen(statement, pack, computation, candidate, services, *, emit=None,
                   check_max_tokens=verification.VERIFIER_MAX_TOKENS):
    """Compare no check, semantic check and plain reread on identical inputs.

    The caller supplies two separately allocated service contexts. This helper
    creates no execution, retrieves nothing and reads no historical predictions
    or references. It is an optional diagnostic API, never an automatic run.
    Legacy prompt-only S is available through its separate full solver profile.
    """
    check_max_tokens = verification.validate_max_tokens(check_max_tokens)
    if (not isinstance(services, dict) or set(services) != {"verified", "plain_review"}
            or services["verified"] is services["plain_review"]):
        raise ValueError("fixed_comparison_requires_separate_allocated_services")
    result = {"baseline": {"answer": deepcopy(candidate), "calls": []}}
    for mode in ("verified", "plain_review"):
        answer, record = run(statement, deepcopy(pack), deepcopy(computation),
            deepcopy(candidate), 1, services[mode], mode=mode,
            check_max_tokens=check_max_tokens,
            emit=lambda event, payload, mode=mode: emit(mode, event, payload) if emit else None)
        result[mode] = {"answer": answer, "postcheck": record}
    return result


def run(statement, pack, computation, candidate, s, service, *, mode, emit,
        check_max_tokens=verification.VERIFIER_MAX_TOKENS, enable_s0=False,
        review_prompt=protocol.PLAIN_REVIEW, review_cap=protocol.OUTPUT_MAX_TOKENS):
    """Preserve a valid candidate unless one supported model review replaces it."""
    check_max_tokens = verification.validate_max_tokens(check_max_tokens)
    record = {"mode": mode, "active": (s == 1 or enable_s0) and mode != "legacy_prompt",
              "candidate_answer": deepcopy(candidate), "report": None,
              "review_answer": None, "review_adopted": False, "label_changed": False,
              "calls": [], "diagnostics": [], "snapshot_sha256": pack["freeze_sha256"],
              "new_source_acquisition": False, "semantic_interpretations_verified": False}
    if not record["active"]:
        return candidate, record
    # A checker cannot rescue an invalid solver label or complete its pending
    # work. These retain the common solver's existing validation semantics.
    if (candidate.get("label") not in ("entailed", "refuted")
            or protocol.has_pending_work(candidate)):
        record["diagnostics"].append(protocol.diagnostic("postcheck_no_finished_candidate"))
        emit("postcheck", record)
        return candidate, record

    def call(phase, messages, cap):
        service.set_context(S=s, round=None, step=phase, request_id=None,
                            snapshot_sha256=pack["freeze_sha256"], postcheck_mode=mode,
                            postcheck_max_tokens=check_max_tokens)
        started = time.monotonic()
        raw = service.llm(phase, messages, cap, {"pack": pack})
        elapsed = time.monotonic() - started
        info = {"phase": phase, "max_tokens": cap, "elapsed_seconds": elapsed}
        record["calls"].append(info)
        emit("llm_raw", {**info, "raw": raw, "step": phase,
                         "snapshot_sha256": pack["freeze_sha256"]})
        return raw

    plain = mode == "plain_review"
    check_phase = "plain_check" if plain else "semantic_check"
    messages = verification.build_messages(statement, pack, computation,
        task_prompt=protocol.PLAIN_CHECK if plain else None, max_tokens=check_max_tokens)
    raw = call(check_phase, messages, check_max_tokens)
    if isinstance(raw, protocol.AnalysisTruncated):
        record["diagnostics"].append(protocol.diagnostic("postcheck_check_truncated"))
        emit("postcheck", record)
        return candidate, record
    report, diagnostics = verification.validate_report(raw, pack, computation)
    record["report"] = report
    record["diagnostics"].extend(diagnostics)
    issues = verification.actionable_issues(report)
    # Missing fields and ambiguity can be recorded, but cannot by themselves
    # justify a correction. Shadow mode never calls the reviewer.
    if not issues or mode == "shadow":
        record["disposition"] = "shadow_only" if mode == "shadow" else "no_located_problem"
        emit("postcheck", record)
        return candidate, record

    review_phase = "plain_review" if plain else "semantic_review"
    guidance = {"issues": issues, "physical_provenance_only": True,
                "semantic_interpretations_verified": False}
    content = "\n".join((review_prompt if plain else protocol.SEMANTIC_REVIEW,
        "STATEMENT\n" + statement, "EVIDENCE\n" + pack["model_display"],
        "CANDIDATE_ANSWER\n" + _json(candidate), "LOCATED_FINDINGS\n" + _json(guidance),
        "EXECUTED_RESULTS\n" + _json(verification.successful_outputs(computation))))
    messages = [{"role": "system", "content": protocol.SYSTEM},
                {"role": "user", "content": content}]
    raw = call(review_phase, messages, review_cap if plain else protocol.OUTPUT_MAX_TOKENS)
    if isinstance(raw, protocol.AnalysisTruncated):
        record["diagnostics"].append(protocol.diagnostic("postcheck_review_truncated"))
        emit("postcheck", record)
        return candidate, record
    try:
        review = protocol.parse_object(raw)
    except (ValueError, TypeError, RecursionError):
        record["diagnostics"].append(protocol.diagnostic("postcheck_review_invalid_object"))
        emit("postcheck", record)
        return candidate, record
    record["review_answer"] = deepcopy(review)
    if (review.get("label") not in ("entailed", "refuted")
            or protocol.has_pending_work(review)):
        record["diagnostics"].append(protocol.diagnostic("postcheck_review_unfinished_answer"))
        emit("postcheck", record)
        return candidate, record
    changed = review["label"] != candidate["label"]
    if changed:
        # This qualifies a proposed correction, never makes a semantic decision.
        # Original candidates still have no mandatory explanation/citation gate.
        located_ids = {ref["source_id"] for issue in issues for ref in issue["references"]}
        ids = review.get("evidence_ids")
        citations = {sid for sid in ids if isinstance(sid, str)} if isinstance(ids, list) else set()
        reason = review.get("reason")
        if not isinstance(reason, str) or not reason.strip() or not (located_ids & citations):
            record["diagnostics"].append(protocol.diagnostic("postcheck_correction_without_located_basis"))
            emit("postcheck", record)
            return candidate, record
    record.update(review_adopted=True, label_changed=changed, disposition="review_adopted")
    emit("postcheck", record)
    return review, record
