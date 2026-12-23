"""Recompute the Section 5.1 Full-system retrieval audit with the Python standard library.

router_audit.jsonl contains one record per acquisition step for the two Flash
models. Backbone, claim and step identify the log entry.
sources_before and sources_after map source IDs to filing block IDs. pinned_sources
are the protected source IDs recorded by the Router. reranked_top10 is the joint
reranker's score order before protection. Each search's ranks rows contain the block
ID and its one-based block BM25, dense and row BM25 ranks. Null means absent in a
view. fused_top60 is the logged prefix of the three-view fusion.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parents[1] / "results" / "frozen_supplement"


def fused_ranking(ranks, nviews):
    scores = {}
    for block, *positions in ranks:
        available = [rank for rank in positions[:nviews] if rank is not None]
        if available:
            scores[block] = sum(1 / (60 + rank) for rank in available)
    return sorted(scores, key=lambda block: (-scores[block], int(block)))


def audit_search(search, admitted):
    ranks = search["ranks"]
    three = fused_ranking(ranks, 3)
    if three[:60] != search["fused_top60"]:
        raise ValueError("Recomputed three-view RRF differs from the logged fusion")
    two = fused_ranking(ranks, 2)
    row_hits = {block for block, _, _, row_rank in ranks if row_rank is not None}
    admitted_row_hits = admitted & row_hits
    # A row-only block can enter the final evidence after joint reranking even
    # if it was below rank 10 in the fused candidate list.
    unique = bool(admitted_row_hits.difference(two))
    promoted = bool(admitted_row_hits.intersection(two, three[:10]).difference(two[:10]))
    return Counter(searches=1, unique=unique, promoted=promoted,
                   both=unique and promoted, either=unique or promoted)


def full_trace_counts():
    counts = {}
    for model, name, search, change in (
        ("Qwen3.8-Flash", "qwen_review_traces.csv", "query", "changes"),
        ("DeepSeek Flash", "deepseek_execution_traces.csv", "search", "evidence_changed"),
    ):
        with (HERE / name).open(newline="", encoding="utf-8") as stream:
            panel = [r for r in csv.DictReader(stream) if r["configuration"] == "Full"
                     and r.get("backbone", model) == model]
        if len(panel) != 700 or len({r["example_id"] for r in panel}) != 700:
            raise ValueError(f"Incomplete or duplicate Full panel for {model}")
        for row in panel:
            if int(row[search]) or int(row["read"]):
                counts[model, row["example_id"]] = (int(row[search]), int(row["read"]), int(row[change]))
    return counts


def main():
    totals = defaultdict(Counter)
    per_claim = defaultdict(Counter)
    by_step = Counter()
    seen = set()
    with (HERE / "router_audit.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            model, claim, step = row["backbone"], row["example_id"], row["step"]
            if (model, claim, step) in seen:
                raise ValueError(f"Duplicate acquisition step for {model}, {claim}, {step}")
            seen.add((model, claim, step))
            old, new = row["sources_before"], row["sources_after"]
            admitted = set(new.values()) - set(old.values())
            for search in row["searches"]:
                totals[model].update(audit_search(search, admitted))
            changed = old.keys() != new.keys()
            retained_pins = {old[source] for source in row["pinned_sources"] if source in new}
            rescued = bool(retained_pins.difference(row["reranked_top10"]))
            if changed and not row["reranked_top10"]:
                raise ValueError(f"Missing reranker order for {model}, {claim}, {step}")
            if changed and rescued:
                by_step[model, step] += 1
            totals[model].update(changed=changed, rescued=changed and rescued)
            per_claim[model, claim].update(searches=len(row["searches"]), reads=row["read_count"],
                                         changed=changed)

    observed = {key: (v["searches"], v["reads"], v["changed"]) for key, v in per_claim.items()}
    if observed != full_trace_counts():
        raise ValueError("Search, read or evidence-change counts disagree with the Full execution traces")
    fields = ("searches", "unique", "promoted", "both", "either", "changed", "rescued")
    expected = {"Qwen3.8-Flash": (136, 9, 49, 4, 54, 147, 31),
                "DeepSeek Flash": (13, 0, 7, 0, 7, 15, 4)}
    observed = {model: tuple(counts[k] for k in fields) for model, counts in totals.items()}
    if by_step != {("Qwen3.8-Flash", 0): 26, ("Qwen3.8-Flash", 1): 5, ("DeepSeek Flash", 0): 4}:
        raise ValueError(f"Retention counts by step disagree: {by_step}")
    if observed != expected:
        raise ValueError(f"Section 5.1 counts disagree: {observed}")
    print("Backbone | searches | row-only | promoted | both | either | changed rounds | updates retaining a cited block outside the top ten")
    for model in expected:
        print(model, *observed[model], sep=" | ")


if __name__ == "__main__":
    main()
