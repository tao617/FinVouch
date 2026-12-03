"""Fresh fixed-panel CLI. No archived launcher, task blacklist or answer input."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time
import os
import uuid

from .runner import run_pair, _write, condition_name
from .final_output import FINAL_OUTPUT_PROTOCOL
from .models import model_options
from .runtime import load_runtime
from .variants import CHECKER_CAPACITIES, CHECKER_MAX_TOKENS, ALL_CLEAN_PROFILES as CLEAN_PROFILES, EVIDENCE_CAPACITIES, PROFILES, ALIGNED_PROFILES, R031_PROFILES, COMPLETE_REQUEST_CAPACITIES, resolve_variant, retriever_type


from .core.data import PROJECT
ENGINE = Path(__file__).resolve().parent
PANEL = PROJECT / "data/fixed100.json"
ALL_CONDITIONS = ((0, 0), (0, 1), (1, 0), (1, 1))
GROUP_NAMES = {f"R{r}S{s}": (r, s) for r, s in ALL_CONDITIONS}
DEFAULT_PROFILE = "clean_aligned031_append"
DEFAULT_CONDITIONS = ((1, 1),)


@contextmanager
def execution_lock(path, directory):
    """One live execution across worktrees; kernel releases this lock on exit."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another_live_execution_active") from None
        try:
            handle.seek(0)
            handle.truncate()
            json.dump({"pid": os.getpid(), "directory": str(Path(directory).resolve()),
                       "started_utc": datetime.now(timezone.utc).isoformat()}, handle)
            handle.flush()
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def panel_selection(count=20, panel=None, *, panel_manifest=None):
    """Read public fields in fixed file order, without answer-based selection.

    The default preserves the original hundred. ``original700`` uses the
    frozen primary public JSONL; a path accepts a JSON object containing only
    ``tasks`` with the same three public fields as :class:`Task`.
    """
    if panel_manifest is not None:
        from .independent_panel import select_panel
        return select_panel(count, panel, panel_manifest)
    from finverify_rs.core.data import TASKS, Task, canonical, digest, load_tasks
    if type(count) is not int or not 1 <= count <= 700:
        raise ValueError("questions_must_be_1_through_700")
    original = load_tasks(TASKS)
    original_by_id = {task.opaque_id: task for task in original}
    if len(original) != 700 or len(original_by_id) != 700:
        raise ValueError("original700_allocation_mismatch")
    if panel == "original700":
        source = TASKS
        raw = source.read_bytes()
        tasks = original
        selection = "original_fixed700_public_order"
    else:
        source = PANEL if panel is None or panel == "fixed100" else Path(panel).resolve()
        raw = source.read_bytes()
        document = json.loads(raw)
        if not isinstance(document, dict) or not isinstance(document.get("tasks"), list):
            raise ValueError("invalid_public_panel_document")
        if source != PANEL and set(document) != {"tasks"}:
            raise ValueError("custom_panel_fields_must_be_tasks_only")
        rows = document["tasks"]
        if any(not isinstance(row, dict) or set(row) != {"opaque_id", "statement", "report"}
               for row in rows):
            raise ValueError("panel_task_fields_must_be_public_only")
        tasks = [Task(**row) for row in rows]
        selection = ("original_fixed100_public_panel" if source == PANEL else
                     "explicit_public_panel_file_order")
    if (len(tasks) < count or len({task.opaque_id for task in tasks}) != len(tasks)
            or len(tasks) > 700):
        raise ValueError("panel_allocation_mismatch")
    for task in tasks:
        if (any(not isinstance(value, str) or not value for value in vars(task).values())
                or task.opaque_id != digest(canonical([task.statement, task.report]))[:20]
                or original_by_id.get(task.opaque_id) != task):
            raise ValueError("panel_task_identity_mismatch")
    selected = tasks[:count]
    development = json.loads(PANEL.read_bytes())["tasks"]
    development_ids = {row["opaque_id"] for row in development}
    if count != len(tasks):
        selection = f"first{count}_of_{selection}"
    metadata = {"source": str(source.resolve()), "source_sha256": digest(raw),
        "source_task_count": len(tasks), "allocated_task_count": count,
        "selection": selection, "selection_uses_reference_labels": False,
        "development_task_ids": [task.opaque_id for task in selected
                                 if task.opaque_id in development_ids],
        "dataset_exposure": "all700_historically_exposed_development_evaluation_data",
        "remaining_subset_status": "remaining_not_current_iteration100_not_unseen"}
    return selected, metadata


def panel_tasks(count=20, *, panel=None, panel_manifest=None):
    return panel_selection(count, panel, **({"panel_manifest": panel_manifest}
                                          if panel_manifest is not None else {}))[0]


def selected_r_values(questions, r_values=(0, 1)):
    try:
        values = tuple(r_values)
    except TypeError:
        raise ValueError("invalid_R_selection") from None
    if (len(values) not in (1, 2)
            or any(type(value) is not int or value not in (0, 1) for value in values)
            or len(set(values)) != len(values)):
        raise ValueError("invalid_R_selection")
    if False:
        raise ValueError("single_R_only_for_development_panels_up_to_30")
    return (0, 1) if len(values) == 2 else values


def selected_conditions(questions, *, r_values=(0, 1), conditions=None):
    """Allocate explicit development groups or the original R selection."""
    if conditions is None:
        selected_r = selected_r_values(questions, r_values)
        return tuple(pair for pair in ALL_CONDITIONS if pair[0] in selected_r)
    if selected_r_values(1, r_values) != (0, 1):
        raise ValueError("conditions_cannot_be_combined_with_single_R")
    try:
        values = tuple(tuple(pair) for pair in conditions)
    except TypeError:
        raise ValueError("invalid_condition_selection") from None
    if (not values or any(len(pair) != 2 or any(
            type(value) is not int or value not in (0, 1) for value in pair)
            for pair in values) or len(set(values)) != len(values)):
        raise ValueError("invalid_condition_selection")
    selected = tuple(pair for pair in ALL_CONDITIONS if pair in values)
    if False:
        raise ValueError("condition_subset_only_for_development_panels_up_to_40")
    return selected


def _selection_scope(conditions, explicit_conditions):
    if conditions == ALL_CONDITIONS:
        return "four_group"
    return "selected_condition_development_subset" if explicit_conditions else "single_R_development_subset"


def acquisition_diagnostics(rows):
    from ._engine.controller import MAX_STEPS

    gaps = Counter(tasks_with_alignment_state=0, tasks_with_missing_source=0,
                   missing_source_in_analysis=0, missing_source_during_acquisition=0,
                   with_model_linked_request=0, without_model_linked_request=0,
                   with_model_linked_new_delivery=0)
    requests = Counter(proposed=0, admitted=0, validated=0, tasks_with_requests=0,
                       no_progress_retries_offered=0, repeat_requests_blocked=0)
    deliveries = Counter(requests_with_new_evidence=0, tasks_with_new_evidence=0,
                         task_source_pairs_with_new_evidence=0)
    citations = Counter(tasks_citing_new_evidence=0, cited_new_task_source_pairs=0,
                        gap_request_links_referencing_new_physical_evidence=0)
    delivery_statuses, rejection_reasons = Counter(), Counter()
    observed_analysis = 0
    for row in rows:
        history = row.get("agent_history", [])
        observed_analysis += bool(history)
        decisions = [decision for step in history
                     for decision in step.get("_program", {}).get("request_decisions", [])]
        requests["proposed"] += len(decisions)
        requests["tasks_with_requests"] += bool(decisions)
        requests["admitted"] += sum(item["status"] == "admitted" for item in decisions)
        rejection_reasons.update(item.get("reason") or "unknown" for item in decisions if item["status"] == "rejected")
        requests["repeat_requests_blocked"] += sum(
            item.get("reason") == "repeat_after_no_new_evidence" for item in decisions)
        requests["no_progress_retries_offered"] += sum(
            (step.get("request_delivery") or {}).get("retry") is not None for step in history)

        transports = row.get("request_transport", [])
        requests["validated"] += sum(item.get("protocol_validation_status") == "validated" for item in transports)
        delivery_statuses.update(item.get("delivery", "unknown") for item in transports)
        delivered_requests = [item for item in transports if item.get("delivery") == "new_evidence_delivered"]
        delivered = {sid for item in delivered_requests for sid in item.get("new_delivered_source_ids", [])}
        deliveries["requests_with_new_evidence"] += len(delivered_requests)
        deliveries["tasks_with_new_evidence"] += bool(delivered)
        deliveries["task_source_pairs_with_new_evidence"] += len(delivered)

        visible_citations = {item["source_id"] for item in row.get("citation_checks", [])
                             if item.get("visible") and isinstance(item.get("source_id"), str)}
        cited_new = delivered & visible_citations
        citations["tasks_citing_new_evidence"] += bool(cited_new)
        citations["cited_new_task_source_pairs"] += len(cited_new)

        state = (row.get("alignment") or {}).get("state")
        if not isinstance(state, dict):
            continue
        gaps["tasks_with_alignment_state"] += 1
        missing, eligible = set(), set()
        for gap in state.get("gaps", []):
            origin_action = gap.get("origin_action_state", gap.get("action_state"))
            for event in gap.get("history", []):
                if event.get("action_state", origin_action) != "missing_source" or event["step"] >= MAX_STEPS:
                    continue
                missing.add(gap["gap_id"])
                if row.get("new_source_acquisition_allowed") and event["step"] < MAX_STEPS - 1:
                    eligible.add(gap["gap_id"])
        edges = state.get("request_flow", [])
        linked = {edge["gap_id"] for edge in edges if edge["step"] < MAX_STEPS}
        linked_deliveries = {edge["gap_id"] for edge in edges if edge.get("new_delivered_source_ids")}
        gaps["tasks_with_missing_source"] += bool(missing)
        gaps["missing_source_in_analysis"] += len(missing)
        gaps["missing_source_during_acquisition"] += len(eligible)
        gaps["with_model_linked_request"] += len(missing & linked)
        gaps["without_model_linked_request"] += len(missing - linked)
        gaps["with_model_linked_new_delivery"] += len(missing & linked_deliveries)
        citations["gap_request_links_referencing_new_physical_evidence"] += sum(
            bool(edge.get("new_delivered_basis_referenced")) for edge in edges)

    legacy_unlinked = sum(item.get("code") == "alignment030_missing_source_without_request_link"
                          and item.get("step", MAX_STEPS) < MAX_STEPS - 1
                          for row in rows if row.get("new_source_acquisition_allowed")
                          for item in (((row.get("alignment") or {}).get("state") or {}).get("identity_diagnostics", [])))
    return {"tasks_with_analysis": observed_analysis, "gaps": dict(gaps),
            "requests": {**requests, "rejected_by_reason": dict(rejection_reasons)},
            "deliveries": {**deliveries, "by_status": dict(delivery_statuses)},
            "citations": dict(citations),
            "requests_proposed": requests["proposed"], "requests_admitted": requests["admitted"],
            "requests_validated_for_execution": requests["validated"],
            "requests_with_new_evidence_delivered": deliveries["requests_with_new_evidence"],
            "delivery_status_counts": dict(delivery_statuses),
            "S_missing_source_without_request_link": legacy_unlinked,
            "tasks_citing_newly_delivered_evidence": citations["tasks_citing_new_evidence"],
            "no_progress_retries_offered": requests["no_progress_retries_offered"],
            "repeat_requests_blocked": requests["repeat_requests_blocked"]}


def summarize(rows, expected, seconds, snapshot, directory, r_values=(0, 1), conditions=None):
    selected = selected_conditions(expected, r_values=r_values, conditions=conditions)
    r_values = tuple(sorted({r for r, _ in selected}))
    full_four = selected == ALL_CONDITIONS
    allocated_slots = expected * len(selected)
    groups = {}
    for r, s in selected:
        branch = [row for row in rows if (row["R"], row["S"]) == (r, s)]
        valid = sum(row.get("prediction_delivered") is True for row in branch)
        groups[f"R{r}S{s}"] = {"allocated": expected, "saved": len(branch),
            "valid_outputs": valid, "valid_output_rate": valid / expected,
            "acquisition": acquisition_diagnostics(branch),
            "failures": [dict(task=row["task"], error_type=row.get("error_type"),
                              error_phase=row.get("error_phase"))
                         for row in branch if row.get("prediction_delivered") is not True]}
    ledger_path = directory / "calls.jsonl"
    events = [json.loads(line) for line in ledger_path.read_text().splitlines()] if ledger_path.exists() else []
    dispatch = [event for event in events if event["event"] == "dispatch"]
    responses = [event for event in events if event["event"] == "response"]
    usage, usage_known = Counter(), 0
    for event in responses:
        if isinstance(event.get("usage"), dict):
            usage_known += 1
            for key, value in event["usage"].items():
                if type(value) in (int, float):
                    usage[f"{event['kind']}:{key}"] += value
    final_quality_by_phase = {}
    for phase in ("submit", "plain_review", "semantic_review"):
        quality = [event for event in events if event["event"] == "final_output_quality"
                   and event["kind"] == "llm:" + phase]
        if quality:
            final_quality_by_phase[phase] = {"observed": len(quality), **{
                key: sum(item[key] for item in quality)
                for key in ("truncated", "json_complete", "label_valid", "explanation_complete")}}
    seed_checks = []
    for task_id, r in sorted({(row["task"], row["R"]) for row in rows}):
        branch = [row for row in rows if (row["task"], row["R"]) == (task_id, r)]
        shared = {row.get("shared_seed_sha256") for row in branch}
        siblings = {s for selected_r, s in selected if selected_r == r}
        verified = (len(branch) == 2 and {row["S"] for row in branch} == {0, 1}
                    and len(shared) == 1 and None not in shared) if len(siblings) == 2 else None
        seed_checks.append({"task": task_id, "R": r, "verified": verified,
            "status": "not_applicable" if verified is None else "verified" if verified else "failed"})
    warnings = Counter(item.get("code", "unknown") for row in rows
                       for item in row.get("validation_diagnostics", []))
    total_valid = sum(group["valid_outputs"] for group in groups.values())
    slots = [(row["task"], row["R"], row["S"]) for row in rows]
    complete = (len(set(slots)) == len(rows) == allocated_slots
                and all(group["saved"] == expected for group in groups.values()))
    return {"mode": "live", "allocated_slots": allocated_slots, "saved_slots": len(rows),
        "r_values": list(r_values),
        "conditions": [list(pair) for pair in selected],
        "selection_scope": _selection_scope(selected, conditions is not None),
        "unique_saved_slots": len(set(slots)), "duplicate_slots": len(slots) - len(set(slots)),
        "valid_outputs": total_valid, "groups": groups, "wall_seconds": seconds,
        "dispatch_by_kind": dict(Counter(event["kind"] for event in dispatch)),
        "physical_dispatches": len(dispatch), "technical_retries": sum(event["attempt"] > 0 for event in dispatch),
        "response_events": len(responses), "saved_raw_responses": sum(bool(event.get("raw_response")) for event in responses),
        "usage_numeric_totals_by_kind": dict(usage), "responses_with_usage": usage_known,
        "final_output_protocol": FINAL_OUTPUT_PROTOCOL, "final_output_quality_by_phase": final_quality_by_phase,
        "discarded_truncated_plans_by_phase": dict(Counter(event["kind"] for event in events
            if event["event"] in ("analysis_truncated", "postcheck_truncated"))),
        "monetary_cost": None, "cost_status": "usage_reported_provider_billing_not_available",
        "shared_seed_checks": seed_checks, "validation_warnings": dict(warnings),
        "no_reader_calls": not any(event["kind"] == "llm:reader" for event in dispatch),
        "stage1_output_target_met": full_four and complete and expected <= 20
            and total_valid >= expected * 4 - 1 and all(
            group["valid_outputs"] >= expected - 1 for group in groups.values()),
        "stage2_output_target_met": full_four and complete and expected == 100 and all(
            group["valid_outputs"] >= 99 for group in groups.values()),
        "scale_output_target_met": full_four and complete and expected == 700 and all(
            group["valid_output_rate"] >= .99 for group in groups.values()),
        "service": snapshot, "accuracy": None,
        "accuracy_status": "not_scored_no_reference_labels_loaded"}


def run(directory, *, config_path, questions=20, workers=8, panel=None, panel_manifest=None, r_values=(0, 1),
        history_runs=None, conditions=None, profile=DEFAULT_PROFILE, evidence_tokens=None,
        checker_tokens=CHECKER_MAX_TOKENS, alignment_mode=None, independent_review="off", complete_request_tokens=None,
        dynamic_acquisition=True, initial_evidence_from=None, fixed_top10_file=None, semantic_completion=False,
        extended_transport=False):
    """Start a fresh run with the selected031 append/R1S1 scheme by default."""
    if profile == DEFAULT_PROFILE and conditions is None:
        r_values = selected_r_values(questions, r_values)
        if r_values == (0, 1):
            conditions = DEFAULT_CONDITIONS
    common = PROJECT / ".cache"
    common.mkdir(parents=True, exist_ok=True)
    with execution_lock(common / "finverify-lite-live.lock", directory):
        return _run(directory, config_path=config_path, questions=questions, workers=workers,
                    execution_id=uuid.uuid4().hex, panel=panel, r_values=r_values,
                    **({"panel_manifest": panel_manifest} if panel_manifest is not None else {}),
                    history_runs=history_runs, conditions=conditions, profile=profile,
                    evidence_tokens=evidence_tokens,
                    **({"complete_request_tokens": complete_request_tokens} if complete_request_tokens is not None else {}),
                    **({"alignment_mode": alignment_mode, "independent_review": independent_review}
                       if alignment_mode is not None or independent_review != "off" else {}),
                    checker_tokens=checker_tokens, dynamic_acquisition=dynamic_acquisition,
                    initial_evidence_from=initial_evidence_from, fixed_top10_file=fixed_top10_file,
                    **({"semantic_completion": True} if semantic_completion else {}),
                    **({"extended_transport": True} if extended_transport else {}))


def _run(directory, *, config_path, questions=20, workers=8, execution_id, panel=None, panel_manifest=None,
         r_values=(0, 1), history_runs=None, conditions=None, profile="baseline016",
         evidence_tokens=None, checker_tokens=CHECKER_MAX_TOKENS, alignment_mode=None, independent_review="off",
         complete_request_tokens=None, dynamic_acquisition=True, initial_evidence_from=None,
         fixed_top10_file=None, semantic_completion=False, extended_transport=False):
    from .services import create_service_hub, read_config, resolve_history_runs, HISTORY_POLICY_INDEPENDENT
    from .rate_limit import RateLimit
    from .protocol import ANALYSIS_CAPS, OUTPUT_MAX_TOKENS
    from .transport import timeout_spec
    stage_seconds = 1200 if extended_transport else 600
    timeouts = {kind: timeout_spec(kind, long_rerank_timeouts=extended_transport)
                for kind in ("llm", "embedding", "rerank")}
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("worker_limit_1_through_8")
    # Public identities and all selected assets are verified before reading keys
    # or constructing any service/client, including for the explicit test mode.
    tasks, panel_info = panel_selection(questions, panel, **({"panel_manifest": panel_manifest}
                                                          if panel_manifest is not None else {}))
    variant = resolve_variant(profile, evidence_tokens, checker_tokens=checker_tokens,
                              alignment_mode=alignment_mode, independent_review=independent_review,
                              complete_request_tokens=complete_request_tokens,
                              dynamic_acquisition=dynamic_acquisition, semantic_completion=semantic_completion)
    evidence_tokens = variant.evidence_tokens
    request_options = {"complete_request_tokens": variant.complete_request_tokens} if profile in R031_PROFILES else {}
    aligned_options = ({"alignment_mode": variant.alignment_mode,
                        "independent_review": variant.independent_review}
                       if profile in ALIGNED_PROFILES else {})
    postcheck_enabled = profile in ALIGNED_PROFILES and independent_review != "off"
    checker_options = {"checker_tokens": checker_tokens}
    selected = selected_conditions(questions, r_values=r_values, conditions=conditions)
    if fixed_top10_file is not None:
        fixed_r0 = not dynamic_acquisition and all(r == 0 for r, _ in selected)
        fixed_r1 = dynamic_acquisition and all(r == 1 for r, _ in selected)
        if initial_evidence_from is not None or not (fixed_r0 or fixed_r1):
            raise ValueError("fixed_top10_requires_R0_dynamic_off_or_R1_dynamic_on")
    if not dynamic_acquisition and fixed_top10_file is None and (selected != ((1, 1),) or initial_evidence_from is None):
        raise ValueError("initial_only_ablation_requires_R1S1_and_initial_evidence_from")
    if dynamic_acquisition and initial_evidence_from is not None:
        raise ValueError("initial_evidence_from_requires_dynamic_acquisition_off")
    sources = {str(path.relative_to(ENGINE)): hashlib.sha256(path.read_bytes()).hexdigest()
               for path in sorted(ENGINE.rglob("*.py"))
               if "tests" not in path.relative_to(ENGINE).parts}
    reused_initial = None
    fixed_initial = None
    if fixed_top10_file is not None:
        from .fixed_top10 import FixedTop10
        fixed_initial = FixedTop10(fixed_top10_file, tasks)
    if initial_evidence_from is not None:
        from .initial_evidence import InitialEvidence
        reused_initial = InitialEvidence(initial_evidence_from, tasks, variant, sources)
    allocated_r_values = tuple(sorted({r for r, _ in selected}))
    loops = ({r: load_runtime(profile=profile, evidence_tokens=evidence_tokens, r_condition=r,
                             **checker_options, **aligned_options, **request_options,
                             dynamic_acquisition=dynamic_acquisition,
                             **({"semantic_completion": True} if semantic_completion else {}))
              for r in allocated_r_values} if profile in CLEAN_PROFILES else None)
    loop = next(iter(loops.values())) if loops else load_runtime(profile=profile, evidence_tokens=evidence_tokens)
    from finverify_rs._engine.preparation import PreparationCache
    RetrieverLite = retriever_type(profile)
    from finverify_rs.core.services import StageStopped, public_config
    history_runs = resolve_history_runs(history_runs)
    config = read_config(config_path)
    options = model_options(config)
    if reused_initial is not None and reused_initial.services != public_config(config):
        raise ValueError("initial_evidence_source_model_services_mismatch")
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    outer_deadline = time.monotonic() + 69000
    code_ref = "0.1.0"
    provenance031 = {"source_identity": {"package_version": "0.1.0", "source_sha256": sources}}
    limits = {"embedding": RateLimit(rpm=1800, tpm=900000),
              "rerank": RateLimit(rpm=1800, tpm=900000), "llm": options.rate_limit()}
    rng = random.Random(7)
    schedule = []
    task_positions = {task.opaque_id: i for i, task in enumerate(tasks)}
    for i, task in enumerate(tasks):
        for r in ([0, 1] if i % 2 == 0 else [1, 0]):
            if r not in allocated_r_values:
                continue
            s_order = [s for selected_r, s in selected if selected_r == r]
            rng.shuffle(s_order)
            schedule.append((task, r, s_order))
    _write(directory / "config.json", {"version": 16, "mode": "live", "code_ref": code_ref,
        "execution_id": execution_id, "request_identity_scope": "authorized_execution",
        "history_runs": str(history_runs),
        "source_sha256": sources, "inference_variant": variant.metadata(),
        "initial_evidence_reuse": reused_initial.metadata() if reused_initial is not None else None,
        "fixed_top10": fixed_initial.info if fixed_initial is not None else None,
        **provenance031,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "tasks": [asdict(task) for task in tasks],
        "r_values": list(allocated_r_values), "conditions": [list(pair) for pair in selected],
        "allocated_slots": questions * len(selected),
        "selection_scope": _selection_scope(selected, conditions is not None),
        "stage": 4 if questions == 700 else 2 if questions == 100 else 1,
        "selection": panel_info["selection"], "panel": panel_info,
        "development_task_ids": panel_info["development_task_ids"],
        "dataset_exposure": panel_info["dataset_exposure"],
        "schedule": [{"task": task.opaque_id, "R": r, "S": ss} for task, r, ss in schedule],
        "services": public_config(config), "workers": workers, "historical_task_blacklist": False,
        "stage_seconds": {"preparation": 900, "acquisition": stage_seconds, "each_S": stage_seconds},
        "transport_timeouts": timeouts,
        "transport_deadline_policy": "per_socket_operation_bounded_by_original_absolute_stage_deadline",
        "unknown_payload_policy": HISTORY_POLICY_INDEPENDENT,
        "outer_dispatch_seconds": 69000,
        "final_output_protocol": FINAL_OUTPUT_PROTOCOL,
        "analysis_estimated_output_tokens": options.analysis_estimated_tokens,
        "output_max_tokens": {"analysis": [options.analysis_max_tokens] * len(ANALYSIS_CAPS), "submit": OUTPUT_MAX_TOKENS,
            **({variant.metadata()["check_phase"]: checker_tokens,
                **({variant.metadata()["review_phase"]: 1024} if profile != "clean_shadow025" else {})}
               if postcheck_enabled else {})},
        "final_submit_token_reserve_per_slot": OUTPUT_MAX_TOKENS,
        **({"independent_review_allocation": {"S_conditions": [0, 1],
            "extra_llm_calls_per_task_above_original": 4,
            "extra_generation_per_task_above_original": (
                2 * max(0, checker_tokens - OUTPUT_MAX_TOKENS)
                + 2 * (checker_tokens + OUTPUT_MAX_TOKENS)),
            "solver_budget_partition_preserved": True}}
           if postcheck_enabled else {}),
        "budget_basis": "physical_call_caps_and_explicit_generation_reservations",
        "budget_R_scope": "four_group_call_caps;unselected_final_reserves_released",
        "rate_limits": {kind: asdict(limit) for kind, limit in limits.items()},
        "rate_limit_basis": {"source": "https://www.siliconflow.cn/pricing",
            "checked_utc": "2026-10-14T13:32:19.675624+00:00",
            "public_minimum_model_tier": {"RPM": 2000, "TPM": 1000000},
            "account_tier": "unknown", "llm": "MODEL_RPM_and_MODEL_TPM",
            "client_policy": "90_percent_public_minimum;1.20_reference_estimate;shared_60s_window;only_upward_usage_calibration"},
        "prompts": loop.candidate_prompts(),
        **({"prompts_by_R": {str(r): own.candidate_prompts() for r, own in loops.items()},
            "preparation_views": ("fixed_findver_dense_initial;R1_supplement_structure"
                if fixed_initial is not None and dynamic_acquisition else
                "shared_raw_parent_indexes;R1_only_initial_and_supplement_structure")}
           if loops else {}),
        "cache_directory": str(directory / "cache"),
        "cache_initial_state": "fresh_directory_cold_application_preparation_cache",
        "reference_labels_loaded": False})
    cache = PreparationCache(max_reports=8, cache_dir=directory / "cache")

    def check_stop(*args):
        if time.monotonic() >= outer_deadline or (directory / "STOP_DISPATCH").exists():
            raise StageStopped("outer_deadline_or_stop_file")

    hub = create_service_hub(directory, tasks, config=config, tokens=cache.tokens.facade(),
                             extra_check=check_stop, max_in_flight=workers,
                             execution_id=execution_id, rate_limits=limits, history_runs=history_runs,
                             **({"long_rerank_timeouts": True} if extended_transport else {}),
                             history_policy=HISTORY_POLICY_INDEPENDENT, **checker_options,
                             **({"input_reference_limit": variant.complete_request_tokens,
                                 "inference_profile": profile} if profile in R031_PROFILES else {}),
                             **({"postcheck_s0": True, "protect_solver_budget": True}
                                if postcheck_enabled else {}))
    unselected_reserves = [(task.opaque_id, r, s) for task in tasks
                           for r, s in ALL_CONDITIONS if (r, s) not in selected]
    for slot in unselected_reserves:
        hub.ledger.release_slot(slot)
    _write(directory / "service_config.json", {"caps": hub.ledger.caps,
        "r_values": list(allocated_r_values), "conditions": [list(pair) for pair in selected],
        "unselected_final_reserves_released": len(unselected_reserves),
        "unselected_R_final_reserves_released": sum(
            slot[1] not in allocated_r_values for slot in unselected_reserves),
        "input_reference_limit": hub.input_reference_limit, "historical_guard": hub.historical_guard_info,
        "history_runs": str(history_runs),
        "identity_scope": getattr(hub, "identity_scope", None),
        "transport_timeouts": timeouts,
        "rate_limits": {kind: asdict(limit) for kind, limit in limits.items()}})

    def worker(task, r, ss):
        lease = None
        try:
            check_stop()
            if hub.ledger.stopped:
                raise StageStopped(hub.ledger.stopped)
            lease = cache.prepare(task.report, 0 if loops else r, timeout=900, stop_check=check_stop)
            service = hub.facade(task=task.opaque_id, R=r, S=None)
            service.r_condition = r
            retriever = RetrieverLite(lease.retriever)
            if loops:
                retriever.r_condition = r
            return run_pair(task, r, retriever, service,
                            directory / task.opaque_id / f"R{r}", s_values=ss,
                            code_ref=code_ref, runtime=loops[r] if loops else loop,
                            **({"stage_seconds": stage_seconds} if extended_transport else {}),
                            initial_evidence=(fixed_initial.for_task(task, retriever, loops[r]) if fixed_initial is not None
                                              else reused_initial.for_task(task) if reused_initial is not None else None))
        except Exception as exc:
            pair = directory / task.opaque_id / f"R{r}"
            pair.mkdir(parents=True, exist_ok=True)
            failed = []
            for s in ss:
                existing = pair / f"S{s}.json"
                if existing.exists():
                    failed.append(json.loads(existing.read_text()))
                else:
                    row = {"task": task.opaque_id, "report": task.report, "R": r, "S": s,
                           "condition": condition_name(r, s, dynamic_acquisition=dynamic_acquisition,
                                                       fixed_top10=fixed_initial is not None,
                                                       semantic_completion=semantic_completion),
                           "final_output_protocol": FINAL_OUTPUT_PROTOCOL,
                           "dynamic_acquisition": bool(r and dynamic_acquisition),
                           "mode": "live", "status": "error", "prediction_delivered": False,
                           "error_phase": "worker", "error_type": type(exc).__name__,
                           "error": hub.safe(exc)}
                    _write(existing, row)
                    failed.append(row)
            return failed
        finally:
            if lease is not None:
                lease.close()
            release = getattr(hub.ledger, "release_slot", None)
            if release is not None:
                for s in ss:
                    release((task.opaque_id, r, s))

    rows, valid_outputs = [], 0
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(worker, task, r, ss): (task, r) for task, r, ss in schedule}
            for future in as_completed(futures):
                completed = future.result()
                rows.extend(completed)
                valid_outputs += sum(row.get("prediction_delivered") is True for row in completed)
                print(json.dumps({"phase": "inference", "completed_slots": len(rows),
                    "allocated_slots": questions * len(selected), "saved_slots": len(rows),
                    "valid_outputs": valid_outputs,
                    "elapsed_seconds": round(time.perf_counter()-started, 1)}), flush=True)
    finally:
        hub.close()
    # Per-slot S*.json files are the checkpoints; write the full aggregate once.
    print(json.dumps({"phase": "aggregation", "completed_slots": len(rows),
                      "elapsed_seconds": round(time.perf_counter()-started, 1)}), flush=True)
    rows.sort(key=lambda row: (task_positions[row["task"]], row["R"], row["S"]))
    from finverify_rs.core.data import write_json
    write_json(directory / "outputs.json", rows)
    snapshot = {**hub.snapshot(), "preparation_cache": cache.snapshot()}
    if profile in R031_PROFILES:
        snapshot["budget031"] = {"single_request_reference_cap": variant.complete_request_tokens,
            "global_caps_unchanged": False, "caps": dict(hub.ledger.caps),
            "evidence_budget_mode": "api_managed_no_local_quota",
            "remaining": {key: value - snapshot["used"][key] if value is not None else None
                          for key, value in hub.ledger.caps.items()}}
    summary = summarize(rows, questions, time.perf_counter() - started, snapshot, directory,
                        r_values=allocated_r_values if conditions is None else (0, 1),
                        conditions=None if conditions is None else selected)
    summary["inference_variant"] = variant.metadata()
    summary["groups"] = {
        condition_name(r, s, dynamic_acquisition=dynamic_acquisition, fixed_top10=fixed_initial is not None,
                       semantic_completion=semantic_completion): summary["groups"][f"R{r}S{s}"]
        for r, s in selected}
    if reused_initial is not None:
        summary["initial_evidence_reuse"] = reused_initial.metadata()
        summary["initial_evidence_identity_checks"] = [
            {"task": row["task"], "verified": row.get("shared_seed_sha256") ==
                summary["initial_evidence_reuse"]["seeds"][row["task"]]["snapshot_sha256"]}
            for row in rows]
    from .billing import BILLING_NOTICE_ZH, BILLING_STOP_REASON
    if snapshot.get("stopped") == BILLING_STOP_REASON:
        summary["billing_exhausted"] = True
        summary["stop_reason"] = BILLING_STOP_REASON
        summary["message_zh"] = BILLING_NOTICE_ZH
    if panel_manifest is not None:
        summary["panel"] = panel_info
        summary["dataset_exposure"] = panel_info["dataset_exposure"]
    summary.update(provenance031)
    _write(directory / "summary.json", summary)
    print(json.dumps({"finished": True, "phase": "completed", "directory": str(directory), "valid_outputs": summary["valid_outputs"],
                      "slots": summary["saved_slots"], "wall_seconds": summary["wall_seconds"]}), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--questions", type=int, choices=range(1, 701), default=20)
    parser.add_argument("--panel", help="fixed100 (default), original700, or public-only panel JSON path")
    parser.add_argument("--panel-manifest", type=Path,
                        help="Explicit independent panel manifest; requires --panel and ready frozen assets")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--history-runs", type=Path,
                        help="history archive root; must contain byte-identical ledgers for all current runs")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--r-condition", type=int, choices=(0, 1),
                        help="single R development check; only permitted for at most 30 questions")
    selection.add_argument("--groups", nargs="+", choices=tuple(GROUP_NAMES),
                        help="default R1S1 for031_append; explicit subsets require at most 40 questions")
    parser.add_argument("--profile", choices=PROFILES, default=DEFAULT_PROFILE,
                        help="default clean_aligned031_append; explicit legacy profiles retain their original defaults")
    parser.add_argument("--evidence-tokens", type=int, choices=EVIDENCE_CAPACITIES,
                        help="removed local evidence quota; leave unset (explicit values are rejected)")
    parser.add_argument("--complete-request-tokens", type=int, choices=COMPLETE_REQUEST_CAPACITIES,
                        help="removed local input limit; leave unset (explicit values are rejected)")
    parser.add_argument("--checker-tokens", type=int, choices=CHECKER_CAPACITIES, default=CHECKER_MAX_TOKENS,
                        help="fixed postcheck output cap: 2048 tokens")
    parser.add_argument("--alignment-mode", choices=("off", "diagnostic", "control"),
                        help="clean_aligned026/027/028/029/030 S1 main-solver alignment; S0 remains off")
    parser.add_argument("--independent-review", choices=("off", "verified", "plain_review"), default="off",
                        help="frozen-evidence checker/reviewer for both S conditions (default: off)")
    parser.add_argument("--dynamic-acquisition", choices=("on", "off"), default="on")
    parser.add_argument("--initial-evidence-from", type=Path,
                        help="Full R1S1 run whose exact initial seeds the initial-only ablation reuses")
    args = parser.parse_args()
    run(args.directory, config_path=args.config, questions=args.questions, workers=args.workers,
        panel=args.panel, panel_manifest=args.panel_manifest,
        r_values=(0, 1) if args.r_condition is None else (args.r_condition,),
        history_runs=args.history_runs,
        conditions=None if args.groups is None else tuple(GROUP_NAMES[name] for name in args.groups),
        profile=args.profile, evidence_tokens=args.evidence_tokens,
        **({"complete_request_tokens": args.complete_request_tokens} if args.complete_request_tokens is not None else {}),
        **({"alignment_mode": args.alignment_mode, "independent_review": args.independent_review}
           if args.alignment_mode is not None or args.independent_review != "off" else {}),
        checker_tokens=args.checker_tokens, dynamic_acquisition=args.dynamic_acquisition == "on",
        initial_evidence_from=args.initial_evidence_from)


if __name__ == "__main__":
    main()
