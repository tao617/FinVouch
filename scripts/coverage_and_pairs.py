"""Recompute reference coverage and paired comparisons from the S1 records.

Run with --export to regenerate only the three derived tables in this module.
The default checks each table without modifying the archived files.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parents[1] / "results" / "frozen_supplement"
MODELS = ("Qwen3.5-27B", "Qwen3.8-Flash", "DeepSeek Flash")
REACT = ("ReAct", "ReAct + shared reranker", "ReAct + Merged Reranker")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def coverage(groups):
    """Compare original block IDs in the first and last windows of each claim."""
    inputs = read("reference_blocks.csv")
    refs, dense, filings = {}, {}, {}
    for row in inputs:
        claim = row["example_id"]
        refs[claim] = set(json.loads(row["relevant_context"]))
        dense[claim] = set(json.loads(row["paragraph_ids"]))
        filings[claim] = row["report"]
        check(refs[claim] and 0 < len(dense[claim]) <= 10, f"Invalid reference or initial evidence for {claim}")
    check(len(inputs) == len(refs) == 700, "Incomplete or duplicate reference panel")
    initial = sum(refs[i] <= dense[i] for i in refs)
    logs = defaultdict(list)
    with (DATA / "router_audit.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            entry = json.loads(line)
            model, claim = entry["backbone"], entry["example_id"]
            check(model in MODELS[1:] and entry["report"] == filings[claim], f"Routing key {model}, {claim}")
            logs[model, claim].append(entry)
    details, summary = [], []
    for model in MODELS[1:]:
        full = groups[model, "Full"]
        check(full.keys() == refs.keys(), f"Coverage panel for {model}")
        changed = {i for i, r in full.items() if int(r["evidence_changed"]) > 0}
        check(changed == {i for m, i in logs if m == model}, f"Recorded routing panel for {model}")
        unchanged = set(full) - changed
        check(all(int(full[i]["reads"]) == int(full[i]["searches"]) == 0 for i in unchanged),
              f"Unexpected requests outside the logged panel for {model}")
        rounds = pins = 0
        part = []
        for claim in sorted(changed):
            trace = sorted(logs[model, claim], key=lambda r: r["step"])
            check(len({r["step"] for r in trace}) == len(trace), f"Duplicate step for {model}, {claim}")
            check(all(a["sources_after"] == b["sources_before"] for a, b in zip(trace, trace[1:])),
                  f"Discontinuous trace for {model}, {claim}")
            before = set(map(int, trace[0]["sources_before"].values()))
            after = set(map(int, trace[-1]["sources_after"].values()))
            check(before == dense[claim] and 0 < len(after) <= 10, f"Evidence boundary for {model}, {claim}")
            changes = 0
            for stage in trace:
                old, new = stage["sources_before"], stage["sources_after"]
                if old.keys() != new.keys():
                    changes += 1
                    for pin in stage["pinned_sources"]:
                        check(old[pin] == new.get(pin), f"Lost protected source for {model}, {claim}")
                        pins += 1
            check(changes == int(full[claim]["evidence_changed"]), f"Change count for {model}, {claim}")
            rounds += changes
            target = refs[claim]
            part.append(dict(model=model, example_id=claim, n_ref=len(target),
                             hits_first=len(before & target), hits_last=len(after & target),
                             gained=len((after - before) & target), lost=len((before - after) & target),
                             all_first=int(target <= before), all_last=int(target <= after)))
        details.extend(part)
        fixed = sum(refs[i] <= dense[i] for i in unchanged)
        first, last = (sum(d[field] for d in part) for field in ("all_first", "all_last"))
        check(fixed + first == initial, f"Initial coverage for {model}")
        summary.append(dict(model=model, changed_claims=len(part), changed_rounds=rounds,
                            protected_occurrences=pins, all_first_of_700=initial, all_last_of_700=fixed + last,
                            all_first=first, all_last=last,
                            incomplete_to_all=sum(d["all_last"] > d["all_first"] for d in part),
                            all_to_incomplete=sum(d["all_last"] < d["all_first"] for d in part),
                            recall_first_pct=round(100 * mean(d["hits_first"]/d["n_ref"] for d in part), 3),
                            recall_last_pct=round(100 * mean(d["hits_last"]/d["n_ref"] for d in part), 3)))
    return summary, sorted(details, key=lambda d: (d["model"], d["example_id"]))


def paired_row(groups, model, control):
    """Join predictions on claim ID and compute one exact McNemar comparison."""
    full = groups[model, "Full"]
    other = groups[model, control]
    check(full.keys() == other.keys() and len(full) == 700, f"Pairing for {model}, {control}")
    check(all(full[i]["gold"] == other[i]["gold"] for i in full), f"Labels for {model}, {control}")
    counts = Counter((r["prediction"] == r["gold"], other[i]["prediction"] == r["gold"])
                     for i, r in full.items())
    a, b = counts[True, False], counts[False, True]
    p = min(1.0, 2 * sum(math.comb(a + b, k) for k in range(min(a, b) + 1)) / 2**(a + b))
    return dict(backbone=model, control=control, n=len(full),
                both_correct=counts[True, True], full_only_correct=a, control_only_correct=b,
                both_incorrect=counts[False, False], delta_pp=round(100 * (a - b) / len(full), 4),
                p_value=p, holm_react9="")


def paired(groups):
    """Reproduce the 19 archived comparisons and the nine-test ReAct correction."""
    rows = []
    for model in MODELS:
        for control in ("Base", "Skill", "w/o Router", "w/o Verifier", *REACT):
            if control == "Skill" and model != MODELS[0]:
                continue  # The other two Skill comparisons are checked separately.
            rows.append(paired_row(groups, model, control))
    family = sorted((r for r in rows if r["control"] in REACT), key=lambda r: r["p_value"])
    check(len(family) == 9, "Expected nine ReAct comparisons")
    adjusted = 0.0
    for j, row in enumerate(family):
        adjusted = min(1.0, max(adjusted, (len(family) - j) * row["p_value"]))
        row["holm_react9"] = adjusted
    return rows


def verify(groups, export=False):
    summary, details = coverage(groups)
    pairs = paired(groups)
    for name, rows in (("coverage.csv", summary), ("coverage_by_claim.csv", details),
                       ("paired_extended.csv", pairs)):
        if export:
            with (DATA / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        expected = [{key: str(value) for key, value in row.items()} for row in rows]
        check(read(name) == expected, f"Summary mismatch in {name}")
        print(f"Verified {name} ({len(rows)} rows)")
    # Section 4.2 gives two additional comparisons outside the archived table.
    for model, expected in zip(MODELS[1:], ("0.0141", "0.0065")):
        p = paired_row(groups, model, "Skill")["p_value"]
        check(f"{p:.4f}" == expected, f"Full vs. Skill: {model}")
        print(f"{model} | Full vs. Skill | exact McNemar p = {p:.4f}")
    for r in summary:
        print(f"{r['model']} | Complete reference coverage, initial and final windows | "
              f"{r['all_first_of_700']}/700 to {r['all_last_of_700']}/700")
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Regenerate the three derived CSV reports")
    options = parser.parse_args()
    groups = defaultdict(dict)
    for record in read("claim_predictions.csv"):
        key = record["backbone"], record["configuration"]
        claim = record["example_id"]
        check(claim not in groups[key], f"Duplicate {key}, {claim}")
        groups[key][claim] = record
    verify(groups, export=options.export)
