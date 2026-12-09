"""Check a FinVouch manuscript against immutable released claim-level records.

Standard library only. No inference, network, or source-data mutation.
Example:
  python3 verify_manuscript.py --manuscript /path/experiments.tex \
    --supplement /path/FinVouch-Supplement.zip \
    --source-predictions /path/current/source/supplement/claim_predictions.csv
"""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

MODELS = ("Qwen3.5-27B", "Qwen3.8-Flash", "DeepSeek Flash")
CONTROLS = ("ReAct", "ReAct + shared reranker", "ReAct + Merged Reranker")
CONFIGS = ("Direct", "Base", "Skill", *CONTROLS, "w/o Router", "w/o Verifier", "Full")
LABELS = {"entailed", "refuted"}
PANEL_SHA256 = "1e517ced6b7b057206348de2cd8e8c02f30a6ee2a6fcb1a8d1db6785dd1ca773"
DISPLAY = {
    "Dense Top-10 Direct": "Direct", "Base Agent": "Base", "Skill Agent": "Skill",
    "ReAct + Standard Search": "ReAct", "ReAct + Shared Reranker": CONTROLS[1],
    "ReAct + Merged Reranker": CONTROLS[2], "FinVouch (Full)": "Full",
    "FinVouch (w/o Router)": "w/o Router", "FinVouch (w/o Verifier)": "w/o Verifier",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Records:
    def __init__(self, source):
        self.path = Path(source)
        self.archive = zipfile.ZipFile(self.path) if self.path.is_file() else None

    def read(self, filename):
        if self.archive:
            matches = [p for p in self.archive.namelist() if p.endswith("/supplement/" + filename)]
            require(len(matches) == 1, f"Expected one supplement/{filename}, found {matches}")
            data = self.archive.read(matches[0]).decode("utf-8-sig")
        else:
            choices = [self.path / filename, self.path / "supplement" / filename]
            matches = [p for p in choices if p.is_file()]
            require(len(matches) == 1, f"Expected one {filename} below {self.path}")
            data = matches[0].read_text(encoding="utf-8-sig")
        return list(csv.DictReader(io.StringIO(data)))


def index(rows, fields):
    keyed = {tuple(row[f] for f in fields): row for row in rows}
    require(len(keyed) == len(rows), f"Duplicate keys: {fields}")
    return keyed


def score(rows):
    confusion = Counter()
    for row in rows:
        gold, prediction = row["gold"], row["prediction"]
        require(gold in LABELS and prediction in LABELS | {"invalid"}, "Unknown binary label")
        if prediction == "invalid":
            prediction = "refuted" if gold == "entailed" else "entailed"
        confusion[gold, prediction] += 1
    ee, er, re_, rr = (confusion[a, b] for a, b in product(("entailed", "refuted"), repeat=2))
    return [100 * (ee + rr) / len(rows),
            100 * (ee / (2 * ee + er + re_) + rr / (2 * rr + er + re_))]


def table(tex, label):
    pieces = tex.split("\\label{" + label + "}")
    require(len(pieces) == 2, f"Missing or duplicate table {label}")
    return pieces[1].split("\\end{table}", 1)[0]


def numeric(cell):
    cell = re.sub(r"\\[A-Za-z]+", " ", cell)
    return [float(x) for x in re.findall(r"[+-]?\d+(?:\.\d+)?", cell)]


def display_rows(text):
    model = None
    for line in text.splitlines():
        for name in MODELS:
            if "\\textit{" + name + "}" in line:
                model = name
        cells = [cell.strip() for cell in line.split("&")]
        if model and len(cells) > 1 and cells[0] in DISPLAY:
            yield model, DISPLAY[cells[0]], cells[1:]


def same_numbers(actual, expected, context):
    require(len(actual) == len(expected) and all(math.isclose(a, b, abs_tol=1e-10)
            for a, b in zip(actual, expected)), f"{context}: displayed {actual}, records {expected}")


def check_classification_table(tex, label, groups, wanted):
    found = set()
    for model, config, cells in display_rows(table(tex, label)):
        key = model, config
        require(key not in found, f"Duplicate row in {label}: {key}")
        found.add(key)
        values = [numeric(c)[0] for c in cells if numeric(c)]
        group = list(groups[key].values())
        expected = []
        for subset in ("ie", "numeric", "knowledge", "overall"):
            selected = [r for r in group if subset == "overall" or r["subset"] == subset]
            expected += [round(x, 2) for x in score(selected)]
        if label == "tab:ablation":
            expected += [round(score(group)[0] - score(list(groups[model, "Base"].values()))[0], 2)]
        same_numbers(values, expected, f"{label}: {key}")
        if label == "tab:main_results" and config == "Full":
            gain = re.search(r"_\{\(\+(\d+\.\d+)\)\}", " ".join(cells))
            require(gain is not None, f"Missing Full gain: {model}")
            same_numbers([float(gain.group(1))], [round(score(group)[0] - score(list(groups[model, "Base"].values()))[0], 2)], f"Full subscript {model}")
    require(found == set(product(MODELS, wanted)), f"Wrong classification rows in {label}: {found}")
    return len(found)


def check_requests(tex, groups):
    found = set()
    model = None
    names = {"Standard Search": CONTROLS[0], "Shared Reranker": CONTROLS[1], "Merged Reranker": CONTROLS[2]}
    for line in table(tex, "tab:react_comparison").splitlines():
        for name in MODELS:
            if "\\textit{" + name + "}" in line:
                model = name
        cells = [x.strip() for x in line.split("&")]
        if not model or cells[0] not in names:
            continue
        config = names[cells[0]]
        require((model, config) not in found, f"Duplicate Table 2 row: {model}, {config}")
        found.add((model, config))
        control, full = groups[model, config], groups[model, "Full"]
        requests = lambda group: sum(int(r["searches"]) + int(r["reads"]) for r in group.values())
        before, after = requests(control), requests(full)
        control_score, full_score = score(list(control.values()))[0], score(list(full.values()))[0]
        numeric_score = lambda group: score([r for r in group.values() if r["subset"] == "numeric"])[0]
        expected = [before, after, after-before, round(100*(after-before)/before, 1),
                    round(control_score, 2), round(full_score, 2), round(numeric_score(control), 2),
                    round(numeric_score(full), 2), round(full_score-control_score, 2)]
        same_numbers([v for c in cells[1:] for v in numeric(c)], expected, f"Table 2: {model}, {config}")
    require(found == set(product(MODELS, CONTROLS)), "Table 2 must cover all nine controls")
    return len(found)


def check_strata(tex, groups):
    found = set()
    for line in table(tex, "tab:ablation").splitlines():
        cells = [c.strip() for c in line.split("&")]
        if cells[0] not in MODELS:
            continue
        model = cells[0]
        require(model not in found, "Duplicate evidence-update stratum")
        found.add(model)
        full, control = groups[model, "Full"], groups[model, "w/o Router"]
        expected = []
        for changed in (True, False):
            chosen = [i for i, r in full.items() if (int(r["evidence_changed"]) > 0) == changed]
            correctness = Counter((control[i]["prediction"] == full[i]["gold"],
                                   full[i]["prediction"] == full[i]["gold"]) for i in chosen)
            expected += [len(chosen), correctness[True, True]+correctness[True, False],
                         correctness[True, True]+correctness[False, True],
                         correctness[False, True], correctness[True, False]]
        same_numbers([v for c in cells[1:] for v in numeric(c)], expected, f"Table 3 strata: {model}")
    require(found == set(MODELS), "Missing evidence-update strata")
    return len(found)


def check_resources(tex, groups):
    found = set()
    for model, config, cells in display_rows(table(tex, "tab:resource_usage")):
        require((model, config) not in found, "Duplicate resource row")
        found.add((model, config))
        rows = groups[model, config].values()
        totals = {field: sum(int(r[field]) for r in rows if r[field])
                  for field in ("llm_calls", "searches", "reads", "backbone_tokens")}
        expected = [round(totals["llm_calls"]/700, 2), round(totals["searches"]/700, 3),
                    round(totals["reads"]/700, 3), round(totals["backbone_tokens"]/700000, 1),
                    round(score(list(groups[model, config].values()))[0], 2)]
        same_numbers([v for c in cells for v in numeric(c)], expected, f"Table 6: {model}, {config}")
    require(found == set(product(MODELS, CONFIGS)), "Wrong Table 6 coverage")
    return len(found)


def check_paired(records, groups, tex):
    paired = index(records.read("paired_comparisons.csv"), ("backbone", "control"))
    require(set(paired) == set(product(MODELS, ("Base", "w/o Router", *CONTROLS))) | {(MODELS[0], "Skill")}, "Wrong paired-test coverage")
    probabilities = {}
    for key, row in paired.items():
        model, config = key
        full, control = groups[model, "Full"], groups[key]
        counts = Counter((r["prediction"] == r["gold"], control[i]["prediction"] == r["gold"])
                         for i, r in full.items())
        a, b = counts[True, False], counts[False, True]
        p = min(1.0, 2*sum(math.comb(a+b, k) for k in range(min(a, b)+1))/2**(a+b))
        same_numbers([int(row[k]) for k in ("both_correct", "full_only_correct", "control_only_correct", "both_incorrect")],
                     [counts[True, True], a, b, counts[False, False]], f"Paired counts {key}")
        require(int(row["n"]) == 700 and math.isclose(p, float(row["p_value"])), f"Paired p-value {key}")
        probabilities[key] = p
    paragraph_keys = {
        "Combining qualifier-driven retrieval": [(MODELS[0], "Base"), (MODELS[1], "Base"), (MODELS[2], "Base"), (MODELS[0], "Skill")],
        "The advantage over free-text ReAct search": [
            (MODELS[1], CONTROLS[1]), (MODELS[1], CONTROLS[2]), (MODELS[0], CONTROLS[0]),
        ],
        "Enabling the Router improves overall accuracy": [(MODELS[0], "w/o Router"), (MODELS[1], "w/o Router"), (MODELS[2], "w/o Router")],
    }
    linked = 0
    for start, keys in paragraph_keys.items():
        require(tex.count(start) == 1, f"Missing or duplicated paired-test paragraph {start}")
        paragraph = tex.split(start)[1].split("\n\n", 1)[0]
        displayed = re.findall(r"\$(?:p=)?(\d[^$]*)\$", paragraph)
        require(len(displayed) == len(keys), f"Wrong p-value coverage in {start}: {displayed}")
        for token, key in zip(displayed, keys):
            scientific = re.fullmatch(r"(\d+\.\d+)\\times10\^\{(-?\d+)\}", token)
            if scientific:
                coefficient, exponent = scientific.groups()
                actual = round(probabilities[key] / 10**int(exponent), len(coefficient.split(".")[1]))
                expected = float(coefficient)
            else:
                require(re.fullmatch(r"\d+\.\d+", token) is not None, f"Unrecognized p-value {token}")
                actual, expected = round(probabilities[key], len(token.split(".")[1])), float(token)
            same_numbers([actual], [expected], f"Narrative p-value {key}")
            linked += 1
    return len(paired), linked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript", required=True, type=Path)
    parser.add_argument("--supplement", required=True, type=Path)
    parser.add_argument("--source-predictions", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    records = Records(args.supplement)
    predictions = records.read("claim_predictions.csv")
    keyed = index(predictions, ("backbone", "configuration", "example_id"))
    groups = defaultdict(dict)
    for (model, config, claim), row in keyed.items():
        groups[model, config][claim] = row
    require(set(groups) == set(product(MODELS, CONFIGS)), "Expected all 27 configurations")
    for key, group in groups.items():
        panel = "".join(f"{i}\t{group[i]['subset']}\t{group[i]['gold']}\n" for i in sorted(group))
        require(hashlib.sha256(panel.encode()).hexdigest() == PANEL_SHA256, f"Official benchmark mismatch {key}")
    if args.source_predictions:
        current = index(list(csv.DictReader(args.source_predictions.open(encoding="utf-8-sig", newline=""))),
                        ("backbone", "configuration", "example_id"))
        require(current.keys() == keyed.keys(), "Latest source/archived supplement key mismatch")
        for key, row in current.items():
            require(all(row[f] == keyed[key][f] for f in ("gold", "prediction", "subset")), f"Latest source/archived supplement value mismatch {key}")
    tex = args.manuscript.read_text(encoding="utf-8")
    summary = {
        "verified": True, "manuscript": str(args.manuscript.resolve()), "scored_records": len(predictions),
        "source_prediction_identity": "18900 keys/gold/prediction/subset match" if args.source_predictions else "not requested",
        "table1_rows_8_metrics": check_classification_table(tex, "tab:main_results", groups, CONFIGS[:6] + ("Full",)),
        "table2_rows": check_requests(tex, groups),
        "table3_rows_8_metrics_and_delta": check_classification_table(tex, "tab:ablation", groups, ("Base", "w/o Router", "w/o Verifier", "Full")),
        "table3_strata_rows": check_strata(tex, groups), "table6_rows": check_resources(tex, groups),
    }
    summary["paired_tests"], summary["narrative_p_value_links"] = check_paired(records, groups, tex)
    summary["model_calls"] = 0
    output = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
