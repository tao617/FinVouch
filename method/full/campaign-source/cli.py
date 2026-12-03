"""Financial claim verification commands."""
import argparse
import json
from pathlib import Path


def main(argv=None):
    from .variants import INDEPENDENT_REVIEW_MODES
    parser = argparse.ArgumentParser(prog="finverify", description="Financial claim verification with R/S controls")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run the financial verification agent")
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--config", type=Path, default=Path(".env"))
    run.add_argument("--questions", type=int, choices=range(1, 701), default=700, metavar="1..700")
    run.add_argument("--panel", type=Path, help="Public task panel JSON; contains no evaluation labels")
    run.add_argument("--panel-manifest", type=Path,
                     help="Enable explicit manifest-bound independent panels; requires --panel")
    run.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    run.add_argument("--groups", nargs="+", choices=("R0S0", "R1S0", "R0S1", "R1S1"), default=["R1S1"])
    run.add_argument("--evidence-policy", choices=("append", "joint"), default="append",
                     help="Evidence acquisition policy (default: append)")
    run.add_argument("--independent-review", choices=INDEPENDENT_REVIEW_MODES, default="off",
                     help="Independent frozen-evidence check and conditional answer review (default: off)")
    run.add_argument("--semantic-completion", action="store_true",
                     help="Report original table-coordinate and linked acquisition observations to S1")
    run.add_argument("--dynamic-acquisition", choices=("on", "off"), default="on",
                     help="Disable dynamic tools for the R1S1 initial-structure-only ablation")
    run.add_argument("--initial-evidence-from", type=Path,
                     help="Full R1S1 run providing identical initial seeds; required when dynamic acquisition is off")
    run.add_argument("--fixed-top10-file", type=Path,
                     help="Original FinDVer embedding Top10 for R0 with acquisition off or R1 with it on")
    base = commands.add_parser("baseline", help="Run a single-answer baseline")
    base.add_argument("--condition", required=True, choices=("fullreport_direct", "fullreport_cot", "hybrid_top10_cot", "findver_rag_top10_cot"))
    base.add_argument("--output", required=True, type=Path)
    base.add_argument("--config", type=Path, default=Path(".env"))
    base.add_argument("--questions", type=int, choices=range(1, 701), default=700, metavar="1..700")
    base.add_argument("--panel", type=Path, help="Public task panel JSON; contains no evaluation labels")
    base.add_argument("--panel-manifest", type=Path,
                      help="Enable explicit manifest-bound independent panels; requires --panel")
    base.add_argument("--top10-file", type=Path,
                      help="Frozen retrieval output for Top10; required for independent Top10 panels")
    base.add_argument("--workers", type=int, choices=range(1, 33), default=32)
    score = commands.add_parser("evaluate", help="Score a prediction file offline")
    score.add_argument("--predictions", required=True, nargs="+", type=Path,
                       help="One or more saved prediction files; mixed conditions are scored separately")
    score.add_argument("--references", type=Path)
    score.add_argument("--by-condition", action="store_true",
                       help="Include paired comparisons, review diagnostics and shared-seed checks")
    score.add_argument("--expected-panel", type=Path,
                       help="Public task panel fixing each condition's denominator; missing rows count as failures")
    score.add_argument("--output", type=Path)
    results = commands.add_parser("results", help="Show the bundled experiment scores")
    results.add_argument("--section", choices=("comparison", "all", "main", "ablation", "joint-plain-review"), default="comparison",
                         help="Selected four baselines and four joint ordinary-review groups")
    results.add_argument("--verify", action="store_true", help="Check saved counts without re-scoring")
    results.add_argument("--best-r1s1", action="store_true",
                         help="Show the complete 700-task R1S1 result in the selected tables")
    prep = commands.add_parser("prepare-data", help="Import, download or verify report assets")
    prep.add_argument("--source", type=Path)
    prep.add_argument("--download", action="store_true")
    prep.add_argument("--vectors", action="store_true")
    prep.add_argument("--build-vectors", action="store_true")
    prep.add_argument("--model-revision", help="Pinned Qwen revision for a new local index")
    prep.add_argument("--device", default="cuda")
    prep.add_argument("--batch-size", type=int, default=4)
    commands.add_parser("doctor", help="Check local installation and input availability")
    args = parser.parse_args(argv)
    if args.command in ("run", "baseline") and args.panel_manifest is not None and args.panel is None:
        parser.error("--panel-manifest requires --panel")
    if args.command == "run":
        if args.fixed_top10_file is not None:
            fixed_r0 = args.dynamic_acquisition == "off" and all(
                group in ("R0S0", "R0S1") for group in args.groups)
            fixed_r1 = args.dynamic_acquisition == "on" and all(
                group in ("R1S0", "R1S1") for group in args.groups)
            if args.initial_evidence_from is not None or not (fixed_r0 or fixed_r1):
                parser.error("--fixed-top10-file requires R0 with acquisition off or R1 with it on")
        if args.dynamic_acquisition == "off" and args.fixed_top10_file is None and (args.groups != ["R1S1"] or args.initial_evidence_from is None):
            parser.error("--dynamic-acquisition off requires --groups R1S1 and --initial-evidence-from")
        if args.dynamic_acquisition == "on" and args.initial_evidence_from is not None:
            parser.error("--initial-evidence-from requires --dynamic-acquisition off")
    from .core.data import PROJECT, DATA
    if args.command == "run":
        from .live import run
        result = run(args.output, config_path=args.config, questions=args.questions, workers=args.workers,
                     panel=args.panel or "original700", panel_manifest=args.panel_manifest,
                     conditions=tuple((int(s[1]), int(s[3])) for s in args.groups),
                     profile="clean_aligned031_append" if args.evidence_policy == "append" else "clean_aligned031",
                     evidence_tokens=None, complete_request_tokens=None,
                     alignment_mode="control", independent_review=args.independent_review,
                     dynamic_acquisition=args.dynamic_acquisition == "on",
                     initial_evidence_from=args.initial_evidence_from, fixed_top10_file=args.fixed_top10_file,
                     **({"semantic_completion": True} if args.semantic_completion else {}))
    elif args.command == "baseline":
        from .baseline import run
        result = run(args.output, args.condition, args.config, args.questions, args.workers,
                     panel=args.panel, panel_manifest=args.panel_manifest, top10_file=args.top10_file)
    elif args.command == "evaluate":
        from .evaluation import evaluate
        result = evaluate(args.predictions, args.references or DATA / "references.json",
                          by_condition=args.by_condition, expected_panel=args.expected_panel)
        if args.output:
            with args.output.open("x") as handle:
                json.dump(result, handle, indent=2)
    elif args.command == "results":
        from .evaluation import saved_results, best_r1s1
        result = saved_results(PROJECT, args.verify, "all" if args.section == "comparison" else args.section)
        if args.best_r1s1:
            result = best_r1s1(result)
    elif args.command == "prepare-data":
        from .prepare import prepare, build_vectors
        if args.build_vectors:
            if not args.model_revision:
                parser.error("--build-vectors requires --model-revision")
            result = build_vectors(DATA,args.model_revision,args.device,args.batch_size)
        else:
            result = prepare(DATA, args.source, args.download, args.vectors)
    else:
        from .runtime import load_runtime
        from .core.data import ReferenceTokens
        loop = load_runtime()
        ReferenceTokens()
        result = {"project": str(PROJECT), "tasks": (DATA / "tasks.jsonl").is_file(),
                  "reports": len(list((DATA / "reports").glob("*.json"))),
                  "vector_files": len(list((DATA / "vectors").glob("*.dense.f32"))),
                  "evidence_tokens": loop.MAX_EVIDENCE_TOKENS,
                  "complete_request_tokens": loop.MAX_INPUT_TOKENS,
                  "R_policy": loop.R031_BINDINGS.policy, "model_calls": 0}
    print(json.dumps(result, ensure_ascii=False, indent=2))
