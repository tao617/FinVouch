"""Recompute Table 6 from the archived claim-level scored-attempt resource records."""
import csv
from collections import Counter
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "frozen_supplement"


DS = "DeepSeek Flash"
QWEN = "Qwen3.8-Flash"
QWEN27 = "Qwen3.5-27B"
SHARED = "ReAct + shared reranker"
MERGED = "ReAct + Merged Reranker"
FIELDS = ("prompt_tokens", "completion_tokens", "llm_calls", "embed_calls", "rerank_calls")
SCHEMA = {"backbone", "configuration", "example_id", *FIELDS}

# Scored-attempt completed backbone usage (excluding failed retries and superseded recovery runs).
# Each tuple lists prompt tokens, completion tokens, LLM, embedding and reranker calls.
DEEPSEEK_TOTALS = {
    "Direct": (2132319, 68889, 700, 0, 0),
    "Base": (19594319, 763948, 2522, 0, 0),
    "Skill": (21644402, 826396, 2650, 0, 0),
    "ReAct": (25455036, 835034, 2938, 178, 0),
    SHARED: (26225627, 847427, 2964, 203, 432),
    MERGED: (26956546, 855356, 3001, 254, 709),
    "w/o Router": (24190412, 1043324, 2661, 0, 0),
    "w/o Verifier": (23232097, 816446, 2700, 23, 76),
    "Full": (26324408, 1067406, 2750, 13, 41),
}
RETRIES = {
    ("Direct", "knowledge-val-54"): (1642, 121, 1, 0, 0),
    ("Direct", "ie-val-239"): (3027, 102, 1, 0, 0),
    ("Direct", "knowledge-val-55"): (3664, 146, 2, 0, 0),
    ("ReAct", "numeric-val-116"): (19432, 1658, 2, 0, 0),
    ("ReAct", "knowledge-val-152"): (21942, 143, 1, 0, 0),
}
QWEN_FIELDS = ("backbone_tokens", "llm_calls", "searches", "reads")
QWEN_TOTALS = {
    "Direct": (2563282, 700, 0, 0),
    "Base": (26335458, 2508, 0, 0),
    "Skill": (28765537, 2607, 0, 0),
    "ReAct": (33510066, 2879, 306, 0),
    SHARED: (34853327, 2909, 330, 0),
    MERGED: (34971030, 2928, 341, 0),
    "w/o Router": (33551717, 2685, 0, 0),
    "w/o Verifier": (33272066, 2676, 121, 44),
    "Full": (39361534, 2833, 136, 15),
}
QWEN27_TOTALS = {
    "Direct": (2510325, 692, 0, 0), "Base": (21020011, 2246, 0, 0),
    "Skill": (22300124, 2299, 0, 0), "ReAct": (21860619, 2295, 18, 0),
    SHARED: (22022896, 2297, 19, 0), MERGED: (21881434, 2296, 22, 0),
    "w/o Router": (29302781, 2522, 0, 0), "w/o Verifier": (24132979, 2371, 19, 3),
    "Full": (32179723, 2600, 25, 4),
}
BACKBONES = (QWEN27, QWEN, DS)
CONFIGURATIONS = tuple(DEEPSEEK_TOTALS)


def read_csv(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def index_file(name, keys, expected, columns=None):
    indexed = {}
    source = ROOT / name
    with source.open(newline="", encoding="utf-8") as handle:
        for line, row in enumerate(csv.DictReader(handle), start=2):
            if columns is not None:
                check(set(row) == columns, f"{name} has unexpected columns on line {line}")
            key = tuple(row[k] for k in keys)
            check(key not in indexed, f"{name}:{line} duplicates {key}")
            indexed[key] = row
    missing = expected - indexed.keys()
    extra = indexed.keys() - expected
    check(not missing and not extra,
          f"{name}: missing {len(missing)} {sorted(missing)[:5]}, extra {len(extra)} {sorted(extra)[:5]}")
    return indexed


def number(row, column):
    value = row[column]
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        return int(value)
    raise ValueError(f"Invalid {column} {value!r} for {row.get('configuration', '')} {row['example_id']}")


def metadata(row, benchmark):
    ref = benchmark[row['example_id'],]
    for field in ("gold", "subset"):
        if field in row:
            check(row[field] == ref[field], f"{row['example_id']}: inconsistent {field}")


def compare_table6(reported, key, tokens, calls, searches, reads, correct):
    actual = {
        "llm_calls_per_claim": f"{calls / 700:.2f}",
        "searches_per_claim": f"{searches / 700:.3f}",
        "reads_per_claim": f"{reads / 700:.3f}",
        "backbone_tokens_k_per_claim": f"{tokens / 700000:.1f}",
        "accuracy_pct": f"{100 * correct / 700:.2f}",
    }
    for field, value in actual.items():
        expected = reported[key][field]
        check(float(value) == float(expected),
              f"Table 6 mismatch for {key}, {field}: records {value}, manuscript {expected}")


def verify_qwen(model, filename, expected_totals, ids, benchmark, predictions, reported, merged, traces):
    schema = {"configuration", "example_id", "gold", "prediction", *QWEN_FIELDS}
    if model == QWEN27:
        schema.add("llm_calls_with_token_usage")
    records = index_file(filename, ("configuration", "example_id"), set(product(expected_totals, ids)), schema)
    totals = {config: Counter() for config in expected_totals}
    for (config, example), row in records.items():
        metadata(row, benchmark)
        trial = predictions[model, config, example]
        check(row.items() <= trial.items(), f"Scored resource record differs: {model}, {config}, {example}")
        values = {field: number(row, field) for field in QWEN_FIELDS if field != "backbone_tokens"}
        if model == QWEN27:
            metered = number(row, "llm_calls_with_token_usage")
            check(metered == values["llm_calls"] and bool(row["backbone_tokens"]) == (metered > 0),
                  f"Inconsistent token receipt coverage: {model}, {config}, {example}")
        if row["backbone_tokens"]:
            values["backbone_tokens"] = number(row, "backbone_tokens")
            check(values["backbone_tokens"] > 0, f"Empty token receipt: {model}, {config}, {example}")
        else:
            check(model == QWEN27 and row["prediction"] == "invalid", f"Missing token count: {model}, {config}, {example}")
        check(values["llm_calls"] > 0 or (model == QWEN27 and row["prediction"] == "invalid"),
              f"Missing LLM dispatch: {model}, {config}, {example}")
        if config == MERGED and model == QWEN:
            ref = merged[model, example]
            check((values["backbone_tokens"], values["llm_calls"], values["searches"], values["reads"])
                  == (number(ref, "tokens"), number(ref, "llm_calls"), number(ref, "searches"), 0),
                  f"Merged control resources differ: {model}, {example}")
        if (model, config, example) in traces:
            trace = traces[model, config, example]
            check((values["searches"], values["reads"], row["prediction"]) ==
                  (number(trace, "query"), number(trace, "read"), trace["final"]),
                  f"Retrieval trace differs: {model}, {config}, {example}")
        if config in ("Direct", "Base", "Skill", "w/o Router"):
            check(values["searches"] == values["reads"] == 0, f"Fixed-evidence retrieval: {model}, {config}, {example}")
        totals[config].update(values)
        totals[config]["correct"] += row["prediction"] == row["gold"]
    if model == QWEN:
        verify_qwen38_full(ids, predictions)
        # Table 6 and Section 5.1 both count completed responses in the scored attempt.
        retried = records["ReAct", "numeric-val-90"]
        check(number(retried, "backbone_tokens") == 52293 and number(retried, "llm_calls") == 3,
              "Qwen3.8 Standard Search recovered claim differs from its scored attempt")
        check(totals["ReAct"]["backbone_tokens"] + 40974 + 2065 == 33553105,
              "Qwen3.8 Standard Search tokens do not reconcile with the full response ledger")
        for config in ("ReAct", "Full"):
            tokens = totals[config]["backbone_tokens"]
            print(f"Section 5.1 | {model} | {config} | {tokens/1_000_000:.2f}M scored-attempt backbone tokens")
    for config, expected in expected_totals.items():
        total = totals[config]
        quantities = tuple(total[f] for f in QWEN_FIELDS)
        check(quantities == expected, f"Manuscript resource totals differ for {model}, {config}: {quantities}")
        compare_table6(reported, (model, config), *quantities, total["correct"])


def check_retrieval_triggers():
    """Reproduce Table 2 using post-initial requests and distinct claim IDs."""
    methods = ("ReAct", SHARED, MERGED, "Full")
    expected = {
        QWEN27: ((18, 18), (19, 19), (22, 22), (29, 27)),
        QWEN: ((306, 212), (330, 216), (341, 226), (151, 123)),
        DS: ((178, 151), (203, 176), (254, 215), (15, 15)),
    }
    counts = {(model, method): {} for model in expected for method in methods}

    def add(model, row, method, requests):
        if method in methods:
            group = counts[model, method]
            key = row["example_id"]
            check(key not in group and requests >= 0, f"Duplicate/invalid retrieval record: {model} {method} {key}")
            group[key] = requests

    for model, filename in ((QWEN27, "qwen35_resource_counts.csv"), (QWEN, "qwen38_resource_counts.csv")):
        for row in read_csv(filename):
            add(model, row, row["configuration"], number(row, "searches") + number(row, "reads"))
    for row in read_csv("deepseek_execution_traces.csv"):
        add(DS, row, row["configuration"], number(row, "search") + number(row, "read"))
    for row in read_csv("merged_control.csv"):
        if row["backbone"] == DS:
            add(DS, row, MERGED, number(row, "searches"))

    for model, references in expected.items():
        for method, reference in zip(methods, references):
            group = counts[model, method]
            requests = sum(group.values())
            triggered = sum(n > 0 for n in group.values())
            check(len(group) == 700 and (requests, triggered) == reference,
                  f"Table 2 mismatch: {model} {method} ({requests} requests, {triggered} triggering claims)")
        full = counts[model, "Full"]
        full_total = sum(full.values())
        for method in methods[:-1]:
            control_total = sum(counts[model, method].values())
            delta = full_total - control_total
            print(f"Table 2 | {model} | {method} to Full | {control_total} to {full_total} requests | "
                  f"{delta:+d} ({100*delta/control_total:+.1f}%)")
        if model == QWEN27:
            print(f"Table 2 | {model} Full | {100*full_total/len(full):.1f} requests per 100 claims")


def verify_qwen38_full(ids, predictions):
    metrics = ("rerank_calls", "llm_calls", "llm_calls_with_token_usage", "backbone_tokens")
    columns = {"backbone", "configuration", "example_id", *(f"scored_attempt_{key}" for key in metrics)}
    records = index_file("qwen38_rerank_counts.csv", ("example_id",), {(i,) for i in ids}, columns)
    totals = Counter()
    for (example,), row in records.items():
        check(row["backbone"] == QWEN and row["configuration"] == "Full", f"Unexpected accounting row: {example}")
        trial = predictions[QWEN, "Full", example]
        for field in metrics:
            count = number(row, f"scored_attempt_{field}")
            check(count == number(trial, field), f"Qwen3.8-Flash Full scored {field} differs for {example}")
            totals[field] += count
    check(tuple(totals[k] for k in metrics) == (412, 2833, 2833, 39361534), "Qwen3.8 Full totals differ")
    print(f"Section 5.2 | {QWEN} Full | {totals['rerank_calls']} scored-attempt reranker dispatches")


def resources():
    subsets = {"ie": 250, "numeric": 250, "knowledge": 200}
    ids = {f"{subset}-val-{i}" for subset, size in subsets.items() for i in range(size)}
    benchmark = index_file("benchmark_claims.csv", ("example_id",), {(i,) for i in ids},
                           {"example_id", "subset", "gold"})
    for (i,), row in benchmark.items():
        check(i.split("-")[0] == row["subset"] and row["gold"] in {"entailed", "refuted"},
              f"Invalid benchmark record for {i}")
    reported = index_file("table6_reported.csv", ("backbone", "configuration"), set(product(BACKBONES, CONFIGURATIONS)))
    predictions = index_file("claim_predictions.csv", ("backbone", "configuration", "example_id"),
                             set(product(BACKBONES, CONFIGURATIONS, ids)))

    physical = index_file("deepseek_resource_counts.csv", ("configuration", "example_id"),
                          set(product(DEEPSEEK_TOTALS, ids)), SCHEMA)
    extra = index_file("resource_retry_overhead.csv", ("configuration", "example_id"), set(RETRIES), SCHEMA)
    for key, row in extra.items():
        check(row["backbone"] == DS and tuple(number(row, f) for f in FIELDS) == RETRIES[key],
              f"Archived retry counts disagree for {key}")

    trace_configs = set(DEEPSEEK_TOTALS) - {"Direct", MERGED}
    traces = index_file("deepseek_execution_traces.csv", ("configuration", "example_id"),
                        set(product(trace_configs, ids)))
    merged = index_file("merged_control.csv", ("backbone", "example_id"),
                        set(product((DS, QWEN), ids)))
    for (model, example), row in merged.items():
        metadata(row, benchmark)
        trial = predictions[model, MERGED, example]
        check(row["prediction"] == trial["prediction"], f"Merged verdict differs: {model}, {example}")
    all_totals = {c: Counter() for c in DEEPSEEK_TOTALS}
    acquisition = {c: Counter() for c in DEEPSEEK_TOTALS}
    for key, row in physical.items():
        config, example = key
        check(row["backbone"] == DS, f"Unexpected backbone for {key}")
        chosen = {f: number(row, f) for f in FIELDS}
        check(all(v >= 0 for v in chosen.values()) and chosen["llm_calls"] > 0
              and chosen["prompt_tokens"] > 0, f"Invalid selected-attempt use for {key}")
        trial = predictions[DS, config, example]
        check(chosen["prompt_tokens"] + chosen["completion_tokens"] == number(trial, "backbone_tokens")
              and chosen["llm_calls"] == number(trial, "llm_calls")
              and chosen["rerank_calls"] == number(trial, "rerank_calls")
              and chosen["embed_calls"] == number(trial, "searches"), f"DeepSeek resource record differs: {key}")
        if config == "Direct":
            check(chosen["llm_calls"] == 1 and chosen["embed_calls"] == chosen["rerank_calls"] == 0,
                  f"Direct selected response mismatch for {key}")
        elif config == MERGED:
            ref = merged[DS, example]
            check(chosen["llm_calls"] == number(ref, "llm_calls") and
                  chosen["prompt_tokens"] + chosen["completion_tokens"] == number(ref, "tokens"),
                  f"Merged call/token counts disagree for {key}")
            check(number(ref, "searches") == number(trial, "searches"), f"Merged search count differs: {example}")
            acquisition[config]["search"] += number(ref, "searches")
        else:
            ref = traces[key]
            metadata(ref, benchmark)
            check(chosen["llm_calls"] == number(ref, "llm_calls"), f"Trace call count disagrees for {key}")
            for field in ("search", "read"):
                trial_field = "searches" if field == "search" else "reads"
                check(number(ref, field) == number(trial, trial_field), f"Trace {field} count differs: {key}")
                acquisition[config][field] += number(ref, field)
        all_totals[config].update(chosen)
    for c, expected in DEEPSEEK_TOTALS.items():
        physical_sum = all_totals[c]
        check(tuple(physical_sum[f] for f in FIELDS) == expected, f"Original ledger totals disagree for {c}")
        tokens = physical_sum["prompt_tokens"] + physical_sum["completion_tokens"]
        correct = sum(predictions[DS, c, i]["prediction"] == benchmark[i,]["gold"] for i in ids)
        compare_table6(reported, (DS, c), tokens, physical_sum["llm_calls"],
                       acquisition[c]["search"], acquisition[c]["read"], correct)

    qtrace_configs = {"Full", "w/o Router", "w/o Verifier"}
    qtrace_keys = set(product((QWEN, QWEN27), qtrace_configs, ids))
    qtraces = index_file("qwen_review_traces.csv", ("backbone", "configuration", "example_id"), qtrace_keys)
    verify_qwen(QWEN, "qwen38_resource_counts.csv", QWEN_TOTALS, ids, benchmark, predictions, reported, merged, qtraces)
    verify_qwen(QWEN27, "qwen35_resource_counts.csv", QWEN27_TOTALS, ids, benchmark, predictions, reported, merged, qtraces)
    print("Table 6 | backbone | configuration | LLM calls/claim | searches/claim | reads/claim | "
          "backbone tokens (k)/claim | accuracy (%)")
    for (model, config), row in reported.items():
        print(" | ".join((model, config, row["llm_calls_per_claim"], row["searches_per_claim"],
                          row["reads_per_claim"], row["backbone_tokens_k_per_claim"], row["accuracy_pct"])))
    print("Verified all 27 Table 6 rows against resource records, scored verdicts and manuscript rounding.")
    check_retrieval_triggers()


if __name__ == "__main__":
    resources()
