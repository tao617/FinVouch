"""Empirical verdict information and evidence retention from archived trial records."""
import csv
import json
import math
from collections import Counter, defaultdict
from itertools import product

LABELS = ("entailed", "refuted")
CELLS = ("EE", "ER", "RE", "RR")
SUBSETS = ("overall", "ie", "numeric", "knowledge")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def information(records, field="prediction"):
    """Return scored counts, empirical prior, mutual information and residual entropy."""
    matrix = Counter()
    for row in records:
        gold, pred = row["gold"], row[field]
        if pred == "invalid":
            pred = "refuted" if gold == "entailed" else "entailed"
        require(gold in LABELS and pred in LABELS, "Unknown verdict")
        matrix[gold, pred] += 1
    n = sum(matrix.values())
    require(n > 0, "Empty information panel")
    gold_n = {g: sum(matrix[g, p] for p in LABELS) for g in LABELS}
    pred_n = {p: sum(matrix[g, p] for g in LABELS) for p in LABELS}
    prior = -math.fsum(k/n * math.log2(k/n) for k in gold_n.values() if k)
    mi = math.fsum(k/n * math.log2(k*n / (gold_n[g] * pred_n[p]))
                   for (g, p), k in matrix.items() if k)
    cells = dict(zip(CELLS, (matrix[pair] for pair in product(LABELS, repeat=2))))
    return dict(n=n, **cells, H_Y_bits=prior, I_bits=mi, H_residual_bits=prior-mi)


def router_summary(path, groups, models):
    """Average original-block overlap over rounds, counting pins by source ID."""
    steps = set()
    counts = defaultdict(Counter)
    panels = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            model, claim = row["backbone"], row["example_id"]
            key = model, claim, row["step"]
            require(key not in steps and model in models[1:], f"Unexpected routing step {key}")
            steps.add(key)
            old, new = row["sources_before"], row["sources_after"]
            a, b = set(old.values()), set(new.values())
            require(0 < len(a) <= 10 and 0 < len(b) <= 10, f"Block capacity: {key}")
            changed = old.keys() != new.keys()
            counts[model, claim].update(searches=len(row["searches"]), reads=row["read_count"],
                                        changes=changed)
            pins = set(row["pinned_sources"])
            kept = {x for x in pins if x in old and new.get(x) == old[x]}
            require(kept == pins, f"Protected source lost or rebound: {key}")
            rescued = {old[x] for x in kept} - set(row["reranked_top10"])
            data = dict(identifier_changes=int(changed), block_changes=int(a != b),
                        retention=len(a & b)/len(a), jaccard_turnover=1-len(a & b)/len(a | b),
                        rounds_with_pins=int(bool(pins)), pinned_sources=len(pins),
                        retained_pins=len(kept), evictions=len(pins-kept),
                        rescue_rounds=int(changed and bool(rescued)),
                        rescued_blocks=len(rescued) if changed else 0)
            panels[model, "all"].append(data)
            if changed:
                panels[model, "changed"].append(data)
    require(len(steps) == 165, "Incomplete acquisition records")
    results = []
    for model, expected in zip(models[1:], ((147, 31), (15, 4))):
        for claim, r in groups[model, "Full"].items():
            actual = counts.pop((model, claim), Counter())
            for k in ("searches", "reads", "changes"):
                require(actual[k] == int(r[k if k != "changes" else "evidence_changed"]),
                        f"Acquisition trace: {model}, {claim}, {k}")
        for scope in ("all", "changed"):
            rows = panels[model, scope]
            summary = dict(backbone=model, rounds_included=scope, rounds=len(rows))
            for k in rows[0]:
                if k in ("retention", "jaccard_turnover"):
                    summary["mean_"+k] = math.fsum(r[k] for r in rows)/len(rows)
                else:
                    summary[k] = sum(r[k] for r in rows)
            require((summary["identifier_changes"], summary["rescue_rounds"]) == expected,
                    f"Anchor comparison: {model}")
            results.append(summary)
    require(not counts, "Unexpected acquisition claims")
    return results


def summarize(groups, reported, models, configs, root):
    """Compute the auxiliary summaries using token means from results.csv."""
    scores, reviews, efficiency, strata = [], [], [], []
    values = {}
    for model, config in product(models, configs):
        records = list(groups[model, config].values())
        for subset in SUBSETS:
            panel = [r for r in records if subset == "overall" or r["subset"] == subset]
            stats = information(panel)
            ref = reported[model, config, subset]
            require(all(stats[k] == int(ref[k]) for k in ("n", *CELLS)) and stats["H_Y_bits"] == 1,
                    f"Confusion matrix or prior: {model}, {config}, {subset}")
            if (model, config, subset) in (("DeepSeek Flash", "Full", "overall"),
                                           ("DeepSeek Flash", "Full", "numeric")):
                require((stats["EE"]+stats["RR"], stats["n"]) ==
                        ((580, 700) if subset == "overall" else (205, 250)), "Full accuracy")
            values[model, config, subset] = stats["I_bits"]
            scores.append(dict(backbone=model, configuration=config, subset=subset, **stats))

    for model, config in product(models, configs):
        key = dict(backbone=model, configuration=config)
        records = list(groups[model, config].values())
        n = len(records)
        mi = values[model, config, "overall"]
        if any(r.get("preliminary") for r in records):
            pre = information(records, "preliminary")["I_bits"]
            flips = [r for r in records if r["preliminary"] != r["prediction"]]
            require(all(r["reviewed"] == "1" for r in flips), f"Unreviewed change: {key}")
            reviews.append(dict(**key, n=n, reviewed=sum(int(r["reviewed"]) for r in records),
                                corrections=sum(r["prediction"] == r["gold"] for r in flips),
                                regressions=sum(r["preliminary"] == r["gold"] for r in flips),
                                I_pre_bits=pre, I_final_bits=mi, delta_I_rev_bits=mi-pre))
        ref = reported[model, config, "overall"]
        searches, reads = (sum(int(r[f]) for r in records) for f in ("searches", "reads"))
        require(round(searches/n, 3) == float(ref["searches_per_claim"]) and
                round(reads/n, 3) == float(ref["reads_per_claim"]), f"Retrieval request counts: {key}")
        tokens = 1000 * float(ref["backbone_tokens_k_per_claim"])
        requests = searches + reads
        delta = mi - values[model, "Base", "overall"]
        efficiency.append(dict(**key, n=n, I_bits=mi, H_residual_bits=1-mi, delta_I_base_bits=delta,
                               mean_backbone_tokens=int(round(tokens)), bits_per_token=mi/tokens,
                               bits_per_100k_tokens=100000*mi/tokens, online_requests=requests,
                               requests_per_100_claims=100*requests/n,
                               delta_I_per_request_per_100_claims=delta*n/(100*requests) if requests else "",
                               net_bits_per_request=delta*n/requests if requests else ""))
    require(len(reviews) == 13, "Expected 13 complete review panels")

    for model in models:
        full = groups[model, "Full"]
        for changed in (True, False):
            ids = [i for i in sorted(full) if (int(full[i]["evidence_changed"]) > 0) == changed]
            pair = [information(groups[model, config][i] for i in ids)
                    for config in ("w/o Router", "Full")]
            drop = pair[0]["H_residual_bits"] - pair[1]["H_residual_bits"]
            for config, stats in zip(("w/o Router", "Full"), pair):
                strata.append(dict(backbone=model, evidence_changed_in_full=int(changed),
                                   configuration=config, **stats, residual_drop_to_full_bits=drop))
    return {"verdict_information.csv": scores, "review_information.csv": reviews,
            "information_efficiency.csv": efficiency, "evidence_information.csv": strata,
            "router_retention.csv": router_summary(root / "router_audit.jsonl", groups, models)}


def output_tables(tables, root, export=False, verbose=True):
    """Write new summaries on request, otherwise compare against the released CSVs."""
    for name, rows in tables.items():
        path = root / name
        formatted = [{k: f"{v:.12f}" if isinstance(v, float) else str(v) for k, v in row.items()}
                     for row in rows]
        if export:
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(formatted)
        with path.open(newline="", encoding="utf-8") as f:
            actual = list(csv.DictReader(f))
        require(actual == formatted, f"Information summary mismatch: {name}")
        if verbose:
            print(f"Verified {name} ({len(rows)} rows)")
