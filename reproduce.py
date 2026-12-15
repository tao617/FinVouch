"""Replay published verdicts, check a mounted panel, or run fresh inference."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SEEDS = DATA / "baseline_top10/findver.json"
RESULTS = ROOT / "results/frozen_supplement"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))

from finverify_rs.paper import BACKBONES, CONFIGURATIONS, Experiment

LABELS = ("entailed", "refuted")
MODELS = {
    "Qwen/Qwen3.5-27B": BACKBONES[0],
    "qwen3.5-27b": BACKBONES[0],
    "qwen3.8-flash": BACKBONES[1],
    "deepseek-flash": BACKBONES[2],
}


def score(rows):
    """Use the frozen binary confusion matrix convention for invalid outputs."""
    matrix = Counter()
    invalid = 0
    for row in rows:
        gold, prediction = row["gold"], row["prediction"]
        if prediction not in LABELS:
            invalid += 1
            prediction = "refuted" if gold == "entailed" else "entailed"
        matrix[gold, prediction] += 1
    correct = sum(matrix[label, label] for label in LABELS)
    errors = len(rows) - correct
    f1 = 0
    for label in LABELS:
        tp = matrix[label, label]
        if 2 * tp + errors:
            f1 += tp / (2 * tp + errors)
    return correct, 100 * correct / len(rows), 100 * f1, invalid


def report(paper, rows):
    print(f"{paper.backbone} | {paper.label}")
    for subset in ("overall", "ie", "numeric", "knowledge"):
        selected = [row for row in rows if subset == "overall" or row["subset"] == subset]
        if selected:
            correct, accuracy, f1, invalid = score(selected)
            print(f"{subset:10} {correct:3}/{len(selected):<3}  Accuracy {accuracy:5.2f}%  "
                  f"Macro-F1 {f1:5.2f}%  Invalid {invalid}")


def replay(paper):
    with (RESULTS / "claim_predictions.csv").open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["backbone"] == paper.backbone and r["configuration"] == paper.label]
    if len(rows) != 700 or len({r["example_id"] for r in rows}) != 700:
        raise ValueError("Expected 700 unique published verdicts")
    report(paper, rows)


def score_run(paper, output, tasks):
    # References are opened only after inference has finished.
    gold = json.loads((DATA / "references.json").read_bytes())
    if paper.name == "direct":
        records = [json.loads(line) for line in (output / "predictions.jsonl").read_bytes().splitlines()]
    else:
        records = json.loads((output / "outputs.json").read_bytes())
    if len(records) != len(tasks) or {r["task"] for r in records} != {t.opaque_id for t in tasks}:
        raise ValueError("Incomplete panel output")
    rows = []
    for record in records:
        reference = gold[record["task"]]
        if paper.name == "direct":
            prediction = record.get("label") if record.get("valid") else None
        else:
            prediction = (record.get("answer") or {}).get("label") if record.get("prediction_delivered") else None
        rows.append(dict(example_id=reference["example_id"], subset=reference["subset"],
                         gold=reference["label"], prediction=prediction or "invalid"))
    with (output / "verdicts.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    report(paper, rows)


def infer(args):
    if not SEEDS.is_file():
        raise SystemExit("Mount the verified Zenodo data directory first. See README.md.")
    os.environ.update(FINVERIFY_PROJECT_DIR=str(ROOT), FINVERIFY_DATA_DIR=str(DATA),
                      HAYSTACK_TELEMETRY_ENABLED="False")
    from finverify_rs import baseline, live
    from finverify_rs.core.data import ReferenceTokens
    from finverify_rs.fixed_top10 import FixedTop10
    from finverify_rs.models import chat_payload
    from finverify_rs.runtime import load_runtime
    from finverify_rs.services import read_config

    panel = DATA / "panels" / f"{args.panel}.json"
    count = 20 if args.panel == "smoke" else 700
    tasks = live.panel_tasks(count, panel=panel)
    backbone = args.backbone
    if args.config is not None:
        config = read_config(args.config, require_retrieval=args.configuration != "direct")
        backbone = MODELS.get(config["MODEL_NAME"])
        if backbone is None:
            raise ValueError("Use a model name from configs/README.md")
        if any(config.get(key) != "2048" for key in
               ("MODEL_ANALYSIS_MAX_TOKENS", "MODEL_ANALYSIS_ESTIMATED_TOKENS")):
            raise ValueError("Set both analysis token limits to 2048")
        chat_payload(config, [], 2048)
    paper = Experiment(args.configuration, backbone)
    if args.action == "check":
        FixedTop10(SEEDS, tasks)
        ReferenceTokens()
        if paper.name != "direct":
            load_runtime(r_condition=paper.conditions[0], **paper.settings()).candidate_prompts()
        print(f"Checked {paper.backbone} | {paper.label} | {count} tasks | no network requests")
        return

    options = dict(config_path=args.config, questions=count, panel=panel, workers=args.workers)
    if paper.name == "direct":
        baseline.run(args.output, "findver_rag_top10_cot", top10_file=SEEDS, **options)
    else:
        live.run(args.output, conditions=(paper.conditions,), fixed_top10_file=SEEDS,
                 extended_transport=True, **paper.settings(), **options)
    score_run(paper, args.output, tasks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("replay", "check", "run"):
        sub = actions.add_parser(action)
        sub.add_argument("configuration", choices=CONFIGURATIONS)
        if action != "run":
            sub.add_argument("--backbone", choices=BACKBONES, default=BACKBONES[2])
        if action != "replay":
            sub.add_argument("--panel", choices=("smoke", "testmini"), default="smoke")
            sub.add_argument("--config", type=Path, required=action == "run",
                             help="Use the backbone named in a local API configuration")
        if action == "run":
            sub.add_argument("--output", type=Path, required=True, help="New output directory")
            sub.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    if args.action == "replay":
        replay(Experiment(args.configuration, args.backbone))
    else:
        infer(args)


if __name__ == "__main__":
    main()
