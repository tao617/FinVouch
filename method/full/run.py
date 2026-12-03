"""Load the registered Qwen3.5-27B Full engine or run it on a frozen panel."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PANEL = ROOT / "experiments/dense-r1s1-20261112/panels"
SEEDS = ROOT / "configs/baseline_top10/findver.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run"))
    parser.add_argument("--panel", choices=("testmini", "smoke"), default="testmini")
    parser.add_argument("--config", type=Path, help="Model and retrieval service configuration")
    parser.add_argument("--output", type=Path, help="A new directory for execution records")
    args = parser.parse_args()
    if args.action == "run" and (args.config is None or args.output is None):
        parser.error("run requires --config and --output")
    os.environ["FINVERIFY_PROJECT_DIR"] = str(ROOT)
    os.environ["FINVERIFY_DATA_DIR"] = str(ROOT / "data")
    os.environ["HAYSTACK_TELEMETRY_ENABLED"] = "False"
    sys.dont_write_bytecode = True

    with tempfile.TemporaryDirectory() as temp:
        package = Path(temp) / "finverify_rs"
        shutil.copytree(ROOT / "engines/qwen/src/finverify_rs", package)
        for original in (HERE / "campaign-source").glob("*.py"):
            shutil.copyfile(original, package / original.name)
        registered = json.loads((HERE / "recorded-python-sha256.json").read_bytes())
        hashes = {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in package.rglob("*.py")}
        if hashes != registered:
            raise ValueError("Full engine source differs from the Qwen3.5-27B run registry")
        sys.path.insert(0, temp)
        from finverify_rs.fixed_top10 import FixedTop10
        from finverify_rs.live import panel_tasks, run
        from finverify_rs.models import chat_payload
        from finverify_rs.runtime import load_runtime
        from finverify_rs.services import read_config

        panel = PANEL / f"{args.panel}.json"
        count = len(json.loads(panel.read_bytes())["tasks"])
        tasks = panel_tasks(count, panel=panel)
        FixedTop10(SEEDS, tasks)
        settings = dict(profile="clean_aligned031", alignment_mode="control",
                        independent_review="plain_review", dynamic_acquisition=True,
                        semantic_completion=True)
        runtime = load_runtime(r_condition=1, **settings)
        runtime.candidate_prompts()
        if args.config is not None:
            config = read_config(args.config)
            if (config.get("MODEL_ANALYSIS_MAX_TOKENS") != "2048"
                    or config.get("MODEL_ANALYSIS_ESTIMATED_TOKENS") != "2048"):
                raise ValueError("Set both analysis token limits to 2048")
            if config["MODEL_NAME"] not in ("qwen3.5-27b", "Qwen/Qwen3.5-27B"):
                raise ValueError("Set MODEL_NAME to the Qwen3.5-27B identifier served by your endpoint")
            for cap in (1024, 2048):
                body = chat_payload(config, [], cap)
                thinking = body.get("enable_thinking", body.get("chat_template_kwargs", {}).get("enable_thinking"))
                if (thinking is not False or body["model"] != config["MODEL_NAME"]
                        or body["temperature"] != 0 or body["top_p"] != 1
                        or body["stream"] or body["max_tokens"] != cap
                        or body.get("response_format") != {"type": "json_object"}):
                    raise ValueError("Full model request options differ from the recorded protocol")
        if args.action == "check":
            print(f"Loaded the registered Full engine, enabled both modules and validated {count} frozen inputs.")
            return
        run(args.output, config_path=args.config.resolve(), questions=count, workers=8,
            panel=panel, conditions=((1, 1),), fixed_top10_file=SEEDS, extended_transport=True, **settings)


if __name__ == "__main__":
    main()
