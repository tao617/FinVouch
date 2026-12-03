"""Recompute FinVouch S1 from the released claim records. No third-party dependencies."""
import csv
import hashlib
import math
import json
from decimal import Decimal
from supplement import verify_router
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

DATA = Path(__file__).resolve().parent / "supplement"
MODELS = ("Qwen3.5-27B", "Qwen3.8-Flash", "DeepSeek Flash")
CONTROLS = ("ReAct", "ReAct + shared reranker", "ReAct + Merged Reranker")
CONFIGS = ("Direct", "Base", "Skill", *CONTROLS, "w/o Router", "w/o Verifier", "Full")
LABELS = {"entailed", "refuted"}
SUBSETS = ("ie", "numeric", "knowledge", "overall")
PANEL_SHA256 = "1e517ced6b7b057206348de2cd8e8c02f30a6ee2a6fcb1a8d1db6785dd1ca773"


def rows(name):
    with (DATA / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def by_key(records, *fields):
    keyed = {tuple(r[f] for f in fields): r for r in records}
    check(len(keyed) == len(records), f"Duplicate key in {fields}")
    return keyed


def load_claims():
    groups = defaultdict(dict)
    for (model, config, claim), r in by_key(rows("claim_predictions.csv"), "backbone", "configuration", "example_id").items():
        check(r["gold"] in LABELS and r["prediction"] in LABELS | {"invalid"}, f"Unknown label for {claim}")
        groups[model, config][claim] = r
    check(set(groups) == set(product(MODELS, CONFIGS)), "Expected three backbones with all nine configurations")
    for key, group in groups.items():
        panel = "".join(f"{i}\t{group[i]['subset']}\t{group[i]['gold']}\n" for i in sorted(group))
        check(hashlib.sha256(panel.encode()).hexdigest() == PANEL_SHA256, f"Official FinDVer ID, subset or label mismatch in {key}")
    return groups


def classification(records):
    matrix, missing = Counter(), Counter()
    for r in records:
        gold, pred = r["gold"], r["prediction"]
        if pred == "invalid":
            missing[gold] += 1
            pred = "refuted" if gold == "entailed" else "entailed"
        matrix[gold, pred] += 1
    ee, er, re, rr = (matrix[a, b] for a, b in product(("entailed", "refuted"), repeat=2))
    n = len(records)
    macro_f1 = 100 * (ee / (2*ee + er + re) + rr / (2*rr + er + re))
    return dict(n=n, correct=ee+rr, invalid=sum(missing.values()), missing_entailed=missing["entailed"],
                missing_refuted=missing["refuted"], EE=ee, ER=er, RE=re, RR=rr, accuracy=100*(ee+rr)/n, f1=macro_f1)


def check_results(groups):
    reported = by_key(rows("results.csv"), "backbone", "configuration", "subset")
    check(set(reported) == set(product(MODELS, CONFIGS, SUBSETS)), "Incomplete classification table")
    for (model, config), group in groups.items():
        for subset in SUBSETS:
            selected = [r for r in group.values() if subset == "overall" or r["subset"] == subset]
            ref = reported[model, config, subset]
            for field, value in classification(selected).items():
                check(math.isclose(value, float(ref[field]), rel_tol=1e-11), f"{model}, {config}, {subset}, {field}")
        overall = reported[model, config, "overall"]
        for src, dst, precision in (("llm_calls", "llm_calls_per_claim", 2), ("searches", "searches_per_claim", 3),
                                    ("reads", "reads_per_claim", 3), ("backbone_tokens", "backbone_tokens_k_per_claim", 1)):
            values = [r[src] for r in group.values()]
            check(src == "backbone_tokens" or all(values), f"Missing {src} in {model}, {config}")
            total = sum(int(v) for v in values if v)
            divisor = 700000 if src == "backbone_tokens" else 700
            check(round(total/divisor, precision) == float(overall[dst]), f"Table 6: {model}, {config}, {src}")
    # Table 6 counts recorded calls. Section 5.1 reports tokens from the scored attempts.
    for config, expected_calls, expected_tokens in (("ReAct", 2881, 33510066), ("Full", 2833, 39361534)):
        group = groups["Qwen3.8-Flash", config]
        check(all(r["llm_calls"] == r["llm_calls_with_token_usage"] for r in group.values()),
              f"Qwen3.8-Flash receipt coverage: {config}")
        calls = sum(int(r["llm_calls"]) for r in group.values())
        tokens = sum(int(r["backbone_tokens"]) for r in group.values())
        check((calls, tokens) == (expected_calls, expected_tokens), f"Qwen3.8-Flash resource totals: {config}")
        print(f"Qwen3.8-Flash | {config} | {calls/len(group):.2f} calls per claim | "
              f"{tokens/1e6:.2f}M scored-attempt backbone tokens")
    recovered = groups["Qwen3.8-Flash", "ReAct"]["numeric-val-90"]
    check((int(recovered["llm_calls"]), int(recovered["backbone_tokens"])) == (5, 52293),
          "Qwen3.8-Flash Standard Search numeric-val-90 recorded calls and scored-attempt tokens")
    return reported


def check_paired(groups):
    paired = by_key(rows("paired_comparisons.csv"), "backbone", "control")
    expected = set(product(MODELS, ("Base", "w/o Router", *CONTROLS)))
    expected.add(("Qwen3.5-27B", "Skill"))
    check(set(paired) == expected, "Incomplete paired comparisons")
    for (model, control), ref in paired.items():
        full, other = groups[model, "Full"], groups[model, control]
        counts = Counter((r["prediction"] == r["gold"], other[i]["prediction"] == r["gold"]) for i, r in full.items())
        a, b = counts[True, False], counts[False, True]
        check(int(ref["n"]) == 700 and (counts[True, True], a, b, counts[False, False]) ==
              tuple(int(ref[k]) for k in ("both_correct", "full_only_correct", "control_only_correct", "both_incorrect")),
              f"Discordant counts: {model}, {control}")
        p = min(1.0, 2 * sum(math.comb(a+b, k) for k in range(min(a,b)+1)) / 2**(a+b))
        check(math.isclose(p, float(ref["p_value"])), f"McNemar p-value: {model}, {control}")


def check_retrieval(groups):
    # Each tuple gives searches, reads, distinct triggered claims, claims with
    # changed evidence, and rounds with changed evidence. None marks unavailable traces.
    reference = {
        "Qwen3.5-27B": ((18, 0, 18, 18, 18), (19, 0, 19, 19, 19),
                        (22, 0, 22, 22, 22), (25, 4, 27, 27, 28)),
        "Qwen3.8-Flash": ((306, 0, 212, 212, 305), (330, 0, 216, 216, 329),
                          (341, 0, 226, None, None), (136, 15, 123, 123, 147)),
        "DeepSeek Flash": ((178, 0, 151, 151, 178), (203, 0, 176, 176, 203),
                           (254, 0, 215, None, None), (13, 2, 15, 15, 15)),
    }
    # Groups are ordered by whether Full changed the visible evidence (yes, no).
    # Each group gives size, correct without Router, correct in Full, wins, losses.
    strata = {
        "Qwen3.5-27B": ((27, 12, 21, 9, 0), (673, 514, 520, 17, 11)),
        "Qwen3.8-Flash": ((123, 66, 95, 33, 4), (577, 474, 484, 26, 16)),
        "DeepSeek Flash": ((15, 7, 14, 7, 0), (685, 558, 566, 24, 16)),
    }
    for model in MODELS:
        for config, expected in zip((*CONTROLS, "Full"), reference[model]):
            group = groups[model, config]
            denominator = len(group)
            check(denominator == 700, f"Table 2 denominator: {model}, {config}")
            searches = sum(int(r["searches"]) for r in group.values())
            reads = sum(int(r["reads"]) for r in group.values())
            requested = [r for r in group.values() if int(r["searches"]) + int(r["reads"]) > 0]
            changes = [int(r["evidence_changed"]) for r in group.values() if r["evidence_changed"] != ""]
            check(len(changes) in (0, denominator), f"Evidence-change trace coverage: {model}, {config}")
            changed_claims = sum(n > 0 for n in changes) if changes else None
            changed_rounds = sum(changes) if changes else None
            check((searches, reads, len(requested), changed_claims, changed_rounds) == expected,
                  f"Retrieval counts: {model}, {config}")
            requests = searches + reads
            print(f"{model} | {config} | {requests} requests ({100*requests/denominator:.2f} per 100 claims), "
                  f"{len(requested)} triggered claims ({100*len(requested)/denominator:.2f}%)")
        fixed = groups[model, "w/o Router"]
        full = groups[model, "Full"]
        for changed, expected in zip((True, False), strata[model]):
            paired = Counter()
            for claim, row in full.items():
                if (int(row["evidence_changed"]) > 0) == changed:
                    paired[fixed[claim]["prediction"] == row["gold"], row["prediction"] == row["gold"]] += 1
            both, wins, losses = paired[True, True], paired[False, True], paired[True, False]
            actual = (sum(paired.values()), both + losses, both + wins, wins, losses)
            check(actual == expected, f"Table 3 paired stratum: {model}, changed={changed}")

    # Physical reranker dispatches in Standard, Shared, Merged and Full order.
    # Qwen3.8 Merged has batch-level counts in merged_reranker_batches.csv.
    rerank_reference = ((0, 43, 63, 79), (0, 700, None, 412), (0, 432, 709, 41))
    for model, expected_totals in zip(MODELS, rerank_reference):
        for config, expected in zip((*CONTROLS, "Full"), expected_totals):
            counts = [int(r["rerank_calls"]) for r in groups[model, config].values() if r["rerank_calls"] != ""]
            if expected is None:
                check(not counts, f"Unexpected per-claim reranker attribution: {model}, {config}")
            else:
                check(len(counts) == 700 and sum(counts) == expected, f"Reranker dispatches: {model}, {config}")

    repeated = {}
    for claim, row in groups["Qwen3.5-27B", "Full"].items():
        counts = (int(row["searches"]), int(row["reads"]))
        if sum(counts) > 1:
            repeated[claim] = counts
    check(repeated == {"knowledge-val-151": (0, 2), "knowledge-val-80": (1, 1)},
          "Qwen3.5-27B Full claims with repeated retrieval")


def check_first_analysis(groups):
    records = by_key(rows("react-pairs.csv"), "example_id")
    standard, shared = (groups["DeepSeek Flash", name] for name in CONTROLS[:2])
    check({claim for claim, in records} == set(standard), "DeepSeek first-request panel")
    different_text = 0
    unsearched_label_differences = 0
    searched = Counter()
    for (claim,), row in records.items():
        digest = row["wire_sha256_plain"]
        check(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
              and digest == row["wire_sha256_shared"]
              and row["messages_equal"] == row["decoding_equal"] == "True", f"First request: {claim}")
        check(row["first_analysis_text_equal"] in {"True", "False"}, f"First text flag: {claim}")
        different_text += row["first_analysis_text_equal"] == "False"
        for prefix, scored in (("plain", standard[claim]), ("shared", shared[claim])):
            check((row[prefix+"_final"], row[prefix+"_searches"], row["gold"]) ==
                  (scored["prediction"], scored["searches"], scored["gold"]), f"ReAct pair: {claim}")
        actions = (int(row["plain_searches"]) > 0, int(row["shared_searches"]) > 0)
        searched[actions] += 1
        if not any(actions):
            unsearched_label_differences += row["plain_final"] != row["shared_final"]
    check(different_text == 681 and unsearched_label_differences == 23, "Pre-retrieval variation")
    check(searched == {(False, False): 480, (True, False): 44, (False, True): 69, (True, True): 107},
          "Search use by paired claim")
    for claim, n in (("ie-val-184", "2"), ("numeric-val-128", "1")):
        row = records[claim,]
        check((row["plain_searches"], row["shared_searches"], row["first_analysis_text_equal"]) ==
              (n, "0", "False"), f"Case-study search path: {claim}")


def check_review_stages(groups):
    stages = by_key(rows("qwen35-review-stages.csv"), "configuration", "example_id")
    expected = {(config, i) for config in ("w/o Verifier", "Full") for i in groups[MODELS[0], config]}
    check(set(stages) == expected, "Independent check panel")
    for (config, claim), stage in stages.items():
        row = groups[MODELS[0], config][claim]
        check(row["preliminary"] in LABELS and stage["independently_checked"] == "1"
              and row["reviewed"] == stage["conditionally_reviewed"], f"Review stages: {config}, {claim}")


def check_reviews(groups):
    # Reference counts are (reviews, corrections, regressions) in Section 4.4.
    reference = {(MODELS[0], "Full"): (192, 1, 3), (MODELS[0], "w/o Verifier"): (169, 0, 3),
                 (MODELS[1], "Full"): (188, 5, 4), (MODELS[2], "Full"): (380, 17, 6),
                 (MODELS[2], "w/o Verifier"): (370, 9, 12)}
    tracked = 0
    for key, group in groups.items():
        data = [r for r in group.values() if r["preliminary"]]
        check(all(bool(r["preliminary"]) == bool(r["reviewed"]) for r in group.values()), f"Incomplete review record: {key}")
        check(len(data) in (0,700), f"Incomplete review group: {key}")
        changes = [r for r in data if r["preliminary"] != r["prediction"]]
        check(all(r["reviewed"] in {"0", "1"} and r["preliminary"] in LABELS | {"invalid"} for r in data)
              and all(r["reviewed"] == "1" for r in changes), f"Review flags: {key}")
        if key in reference:
            counts = (sum(int(r["reviewed"]) for r in data), sum(r["prediction"] == r["gold"] for r in changes),
                      sum(r["preliminary"] == r["gold"] for r in changes))
            check(counts == reference[key], f"Review transitions: {key}")
        tracked += len(data)
    check(tracked == 9100, "Expected 9,100 review records")


def check_cases(groups):
    cases = by_key(rows("numerical_cases.csv"), "backbone", "example_id")
    wanted = set()
    for model in MODELS[1:]:
        for i, r in groups[model, "Full"].items():
            if r["subset"] != "numeric" or r["prediction"] == r["gold"]:
                continue
            if model == MODELS[2] or groups[model, "Base"][i]["prediction"] == r["gold"]:
                wanted.add((model,i))
                case = cases.get((model,i), {})
                check((case.get("gold"), case.get("prediction")) == (r["gold"], r["prediction"]), f"Numerical case: {model}, {i}")
    check(set(cases) == wanted and len(wanted) == 57, "Numerical case coverage")


def check_answer_records(groups):
    remaining = {(model, config, claim): r["prediction"]
                 for (model, config), group in groups.items() for claim, r in group.items()}
    counts = Counter()
    with (DATA / "final-outputs.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["backbone"], row["configuration"], row["example_id"]
            check(key in remaining and remaining.pop(key) == row["scored_label"], f"Output key or label: {key}")
            answer = row["response"]
            status = row["status"]
            if status == "structured_answer":
                check(isinstance(answer, dict) and bool(answer), f"Missing structured response: {key}")
                if row["scored_label"] != "invalid":
                    check(answer.get("label") == row["scored_label"], f"Structured response label: {key}")
            elif status == "response_text":
                check(isinstance(answer, str) and bool(answer.strip()), f"Missing text: {key}")
            else:
                check(status in {"http_429", "no_final_submission", "unavailable"} and answer is None,
                      f"Unknown missing-response status: {key}")
            counts[status] += 1
    check(not remaining, "Output records do not cover all scored claims")
    print("Source answer coverage:", dict(sorted(counts.items())))


def check_additional_evidence(groups):
    prompts = json.loads((DATA / "prompt-templates.json").read_bytes())
    common = prompts["tool_contracts"]["common"]["operators"]
    bound = prompts["tool_contracts"]["source-bound"]["operators"]
    check(len(common) == 17 and common.keys() == bound.keys(), "Calculator contract coverage")
    cases_by_group = Counter(r["manuscript_group"] for r in rows("numerical_cases.csv")
                             if r["backbone"] == "DeepSeek Flash")
    check(cases_by_group == {
        "Metric definition, scope, period or textual nuance": 17,
        "Rounding conventions or numerical tolerance": 15,
        "Alternative accounting interpretations (Section 6.1)": 8,
        "Missing disclosure": 1, "Explanation–verdict mismatch": 1, "Unresolved": 3,
    }, "Section 6.1 error-group counts")
    batches = by_key(rows("merged_reranker_batches.csv"), "backbone", "batch")
    check(len(batches) == 18 and all(k[0] == "Qwen3.8-Flash" for k in batches), "Merged reranker batches")
    check(sum(int(r["claims"]) for r in batches.values()) == 700, "Merged reranker panel")
    check(sum(int(r["reranker_calls"]) for r in batches.values()) == 934, "Merged reranker total")
    for model, expected in [("Qwen3.8-Flash", (104, 80, 66)), ("DeepSeek Flash", (15, 14, 12))]:
        full = groups[model, "Full"]
        merged = groups[model, "ReAct + Merged Reranker"]
        shared = [i for i in full if int(merged[i]["searches"]) and int(full[i]["searches"]) + int(full[i]["reads"])]
        counts = (len(shared), sum(full[i]["prediction"] == full[i]["gold"] for i in shared),
                  sum(merged[i]["prediction"] == merged[i]["gold"] for i in shared))
        check(counts == expected, f"Section 6.1 co-triggered subset: {model}")
    verify_router.main()
    cases = {r["example_id"]: r for r in json.loads((DATA / "case_evidence.json").read_bytes())}
    check(set(cases) == {"ie-val-184", "numeric-val-128"}, "Missing worked case")
    blocks = {x["id"]: x["context"] for x in cases["ie-val-184"]["blocks"]}
    check(all(x in blocks[323] for x in ("219.4", "3.3", "216.1")) and all("780" in blocks[i] for i in (133, 321)) and all(x in blocks[135] for x in ("219.4", "3.3", "216.1")), "Table 4 filing amounts")
    check(Decimal("219.4") - Decimal("3.3") == Decimal("216.1"), "Table 4 net amount")
    blocks = {x["id"]: x["context"] for x in cases["numeric-val-128"]["blocks"]}
    withdrawals = (94489075, 79652874, 50312460)
    check(all(f"{x:,}" in blocks[5] for x in withdrawals) and sum(withdrawals) == 224454409, "Table 5 withdrawals")
    check(all(x in blocks[67] for x in ("634,257", "237,537,270", "72,731,536")), "Table 5 comparison")
    for model in MODELS:
        check(all(r["prediction"] in LABELS for r in groups[model, "Full"].values()), f"Invalid Full verdict: {model}")


def main():
    groups = load_claims()
    reported = check_results(groups)
    check_paired(groups)
    check_retrieval(groups)
    check_reviews(groups)
    check_first_analysis(groups)
    check_review_stages(groups)
    check_cases(groups)
    check_answer_records(groups)
    check_additional_evidence(groups)
    for model in MODELS:
        full = reported[model, "Full", "overall"]
        numeric = reported[model, "Full", "numeric"]
        print(f"{model}: {full['correct']}/700 overall, {numeric['correct']}/250 numerical")
    print("Verified 18,900 verdicts, 108 classification rows, 27 resource rows, 16 paired tests, 9,100 review records and 57 numerical cases.")


if __name__ == "__main__":
    main()
