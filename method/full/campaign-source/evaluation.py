"""Offline scoring of saved predictions, separate from model inference."""
from collections import Counter
import csv
import json
from pathlib import Path


LABELS = ("entailed", "refuted")
ABLATION_COMPARISONS = (
    ("R1S0", "R0S0"), ("R1S1", "R0S1"),
    ("R0S1", "R0S0"), ("R1S1", "R1S0"),
    ("R1S1", "R1S1_initial_only"), ("R1S1_initial_only", "R0S1"),
    ("R1S1", "R0S0"),
    ("R1S1", "findver_rag_top10_cot"), ("R1S1", "hybrid_top10_cot"),
    ("hybrid_top10_cot", "findver_rag_top10_cot"),
    ("R1S0", "R0S0_dense_top10"), ("R1S1", "R0S1_dense_top10"),
    ("R0S1_dense_top10", "R0S0_dense_top10"), ("R1S1_initial_only", "R0S1_dense_top10"),
    ("R0S0", "R0S0_dense_top10"), ("R0S0_dense_top10", "findver_rag_top10_cot"),
    ("R1S1_semantic_completion", "R1S1"),
    ("R0S1_semantic_completion", "R0S1"),
    ("R0S1_dense_top10_semantic_completion", "R0S1_dense_top10"),
    ("R1S1_semantic_completion", "R1S0"),
    ("R1S1_semantic_completion", "R1S1_initial_only_semantic_completion"),
    ("R1S1_semantic_completion", "R0S1_dense_top10_semantic_completion"),
)


def read_rows(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    document = json.loads(path.read_text())
    return document if isinstance(document, list) else document["predictions"]


def _identifier(row):
    return row.get("task", row.get("opaque_id"))


def _condition(row):
    # The explicit identity takes precedence: both R1S1 variants have R=S=1.
    if "condition" in row:
        condition = row["condition"]
        if not isinstance(condition, str) or not condition.strip():
            raise ValueError("invalid_condition")
        return condition
    if row.get("R") in (0, 1) and row.get("S") in (0, 1):
        suffix = "_initial_only" if row["R"] == 1 and row.get("dynamic_acquisition") is False else ""
        return f"R{row['R']}S{row['S']}{suffix}"
    return "ungrouped"


def _usable(row):
    label = row.get("label", row.get("prediction", (row.get("answer") or {}).get("label")))
    return bool(row.get("valid", row.get("prediction_delivered", True)) and label in LABELS), label


def _score(rows, refs, identifiers):
    valid, correct, correctness = 0, 0, {}
    for identifier in identifiers:
        usable, label = _usable(rows.get(identifier, {"valid": False}))
        valid += usable
        correctness[identifier] = bool(usable and label == refs[identifier]["label"])
        correct += correctness[identifier]
    total = len(identifiers)
    return {"allocated": total, "valid": valid, "failures": total - valid,
            "correct": correct, "accuracy": correct / total if total else None}, correctness


def _review_diagnostics(rows, refs, correctness):
    counts = dict(recorded_candidates=0, candidate_valid_labels=0, candidate_correct=0,
                  final_correct_on_recorded_candidates=0, corrected=0, regressed=0,
                  check_calls=0, review_calls=0, review_adopted=0)
    for identifier, row in rows.items():
        check = row.get("postcheck") or {}
        for call in check.get("calls", []):
            counts["check_calls"] += call.get("phase") in ("plain_check", "semantic_check")
            counts["review_calls"] += call.get("phase") in ("plain_review", "semantic_review")
        counts["review_adopted"] += bool(check.get("review_adopted"))
        if isinstance(check.get("candidate_answer"), dict):
            label = check["candidate_answer"].get("label")
        elif "candidate_label" in row:
            label = row["candidate_label"]
        else:
            continue
        counts["recorded_candidates"] += 1
        counts["candidate_valid_labels"] += label in LABELS
        before = label in LABELS and label == refs[identifier]["label"]
        after = correctness[identifier]
        counts["candidate_correct"] += before
        counts["final_correct_on_recorded_candidates"] += after
        counts["corrected"] += not before and after
        counts["regressed"] += before and not after
    counts["candidates_unavailable"] = len(correctness) - counts["recorded_candidates"]
    counts["net_corrected"] = counts["corrected"] - counts["regressed"]
    counts["scope"] = "Recorded candidate labels versus delivered final answers; not a separate no-review run."
    return counts


def _draft_diagnostics(rows, refs):
    counts = dict(recorded=0, labels_changed=0, corrected=0, regressed=0, submit_label_unavailable=0)
    for identifier, row in rows.items():
        draft = row.get("analysis_draft_label")
        if draft not in LABELS:
            continue
        counts["recorded"] += 1
        submitted = (row.get("candidate_model_submission") or {}).get("label")
        if submitted not in LABELS:
            counts["submit_label_unavailable"] += 1
            continue
        expected = refs[identifier]["label"]
        counts["labels_changed"] += draft != submitted
        counts["corrected"] += draft != expected and submitted == expected
        counts["regressed"] += draft == expected and submitted != expected
    return counts


def _seed_checks(groups, identifiers):
    checks = []
    for first, second in (("R0S0", "R0S1"), ("R0S0_dense_top10", "R0S1_dense_top10"), ("R1S0", "R1S1"),
                          ("R1S1", "R1S1_initial_only"),
                          ("R1S1", "R1S1_semantic_completion"),
                          ("R0S1", "R0S1_semantic_completion"),
                          ("R0S1_dense_top10", "R0S1_dense_top10_semantic_completion"),
                          ("R1S0", "R1S1_semantic_completion"),
                          ("R1S1_semantic_completion", "R1S1_initial_only_semantic_completion")):
        if first not in groups or second not in groups:
            continue
        verified, unavailable, mismatches = 0, 0, []
        for identifier in identifiers:
            a = groups[first].get(identifier, {}).get("shared_seed_sha256")
            b = groups[second].get(identifier, {}).get("shared_seed_sha256")
            if not a or not b:
                unavailable += 1
            elif a == b:
                verified += 1
            else:
                mismatches.append(identifier)
        checks.append({"conditions": [first, second], "verified": verified,
                       "unavailable": unavailable, "mismatched_tasks": mismatches})
    return checks


def evaluate(predictions, references, *, by_condition=False, expected_panel=None):
    """Score one or more files, grouping mixed runs by condition automatically.

    A single condition retains the original flat score unless by_condition is
    requested. An expected public panel fixes the denominator and counts absent
    predictions as failures. Without one, differing condition task sets fail
    instead of silently computing an intersection or comparing partial runs.
    """
    paths = [predictions] if isinstance(predictions, (str, Path)) else list(predictions)
    refs = json.loads(Path(references).read_text())
    groups = {}
    for path in paths:
        for row in read_rows(path):
            identifier, condition = _identifier(row), _condition(row)
            group = groups.setdefault(condition, {})
            if identifier in group or identifier not in refs:
                raise ValueError("duplicate_or_unknown_task")
            group[identifier] = row
    if len(groups) > 1 and "ungrouped" in groups:
        raise ValueError("mixed_predictions_require_condition")
    if expected_panel is not None:
        panel = json.loads(Path(expected_panel).read_text())
        identifiers = [_identifier(row) for row in panel["tasks"]]
        if (not identifiers or len(set(identifiers)) != len(identifiers)
                or any(identifier not in refs for identifier in identifiers)):
            raise ValueError("invalid_expected_panel")
        if any(set(group) - set(identifiers) for group in groups.values()):
            raise ValueError("prediction_outside_expected_panel")
    else:
        identifiers = list(next(iter(groups.values()), {}))
        if any(set(group) != set(identifiers) for group in groups.values()):
            raise ValueError("condition_task_allocation_mismatch_use_expected_panel")
    if not by_condition and len(groups) <= 1:
        return _score(next(iter(groups.values()), {}), refs, identifiers)[0]
    scores, correctness, review, drafts, protocols = {}, {}, {}, {}, {}
    for condition, group in groups.items():
        scores[condition], correctness[condition] = _score(group, refs, identifiers)
        scores[condition].update(saved=len(group), missing=len(identifiers) - len(group))
        protocols[condition] = dict(Counter(row.get("final_output_protocol", "legacy_or_unrecorded")
                                           for row in group.values()))
        subsets = sorted({refs[identifier]["subset"] for identifier in identifiers if "subset" in refs[identifier]})
        if subsets:
            scores[condition]["subsets"] = {
                subset: _score(group, refs, [identifier for identifier in identifiers
                                           if refs[identifier].get("subset") == subset])[0]
                for subset in subsets}
        review[condition] = _review_diagnostics(group, refs, correctness[condition])
        drafts[condition] = _draft_diagnostics(group, refs)
    comparisons = []
    for treatment, control in ABLATION_COMPARISONS:
        if treatment not in groups or control not in groups:
            continue
        a, b = correctness[treatment], correctness[control]
        corrected = sorted(identifier for identifier in identifiers if a[identifier] and not b[identifier])
        regressed = sorted(identifier for identifier in identifiers if b[identifier] and not a[identifier])
        delta = len(corrected) - len(regressed)
        comparisons.append({"treatment": treatment, "control": control,
                            "corrected": len(corrected), "regressed": len(regressed),
                            "delta_correct": delta,
                            "delta_percentage_points": 100 * delta / len(identifiers) if identifiers else None,
                            "corrected_tasks": corrected, "regressed_tasks": regressed})
    return {"groups": scores, "paired_comparisons": comparisons, "review_diagnostics": review,
            "analysis_draft_to_submit": drafts, "final_output_protocols": protocols,
            "shared_seed_checks": _seed_checks(groups, identifiers),
            "allocation": {"tasks_per_condition": len(identifiers),
                           "expected_panel": str(expected_panel) if expected_panel is not None else None,
                           "completeness_verified_against_panel": expected_panel is not None}}


def saved_results(project, verify=False, section="all"):
    """Display saved scores; optional verification sums saved correctness flags."""
    root = Path(project) / "results"
    tables = {"main": root / "scores.csv",
              "joint-plain-review": root / "joint_plain_review/scores.csv"}
    if section == "ablation":
        section = "joint-plain-review"
    if section not in (*tables, "all"):
        raise ValueError("unknown_result_section")
    scores = []
    for name, table in tables.items():
        if section in (name, "all"):
            with table.open(newline="") as handle:
                for score in csv.DictReader(handle):
                    score.setdefault("independent_review", "off")
                    scores.append(score)
    if verify:
        for score in scores:
            rows = read_rows(root / score["predictions"])
            if len(rows) != int(score["allocated"]) or len({r["task"] for r in rows}) != len(rows):
                raise ValueError("result_allocation_mismatch")
            if sum(bool(r["correct"]) for r in rows) != int(score["correct"]):
                raise ValueError("saved_correctness_sum_mismatch")
    return scores


def best_r1s1(scores):
    """Select a complete R1S1 result from the retained experiment tables."""
    candidates = [row for row in scores
                  if (row.get("group", row["method"]).upper() == "R1S1" or row["method"] == "agent")
                  and int(row["allocated"]) == int(row["valid"]) == 700]
    if not candidates:
        raise ValueError("no_complete700_R1S1_result")
    return max(candidates, key=lambda row: int(row["correct"]))
