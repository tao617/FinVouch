"""Reuse only authenticated initial evidence for the R internal ablation.

No model answers, reasoning, final evidence or evaluation labels are read.
All requested seeds are checked before a new run constructs model services.
"""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

from .core.data import ReferenceTokens, digest
from .runtime import load_base


class InitialEvidence:
    def __init__(self, directory, tasks, variant, source_hashes):
        self.directory = Path(directory).resolve()
        config_raw = (self.directory / "config.json").read_bytes()
        config = json.loads(config_raw)
        self.services = config.get("services")
        source_variant = config.get("inference_variant", {})
        target = variant.metadata()
        ignored = {"dynamic_acquisition", "dynamic_acquisition_by_R", "R1_new_source_acquisition", "ablation"}
        comparable = lambda value: {k: v for k, v in value.items() if k not in ignored}
        if (variant.dynamic_acquisition or source_variant.get("dynamic_acquisition") is not True
                or comparable(source_variant) != comparable(target)
                or config.get("source_sha256") != source_hashes
                or [1, 1] not in config.get("conditions", [])):
            raise ValueError("initial_evidence_source_configuration_mismatch")
        source_tasks = {row["opaque_id"]: row for row in config.get("tasks", [])}
        self.seeds = {}
        base, tokens = load_base(), ReferenceTokens()
        for task in tasks:
            if source_tasks.get(task.opaque_id) != asdict(task):
                raise ValueError("initial_evidence_source_task_mismatch")
            relative = Path(task.opaque_id) / "R1" / "seed.json"
            raw = (self.directory / relative).read_bytes()
            pack = base.checked_pack(json.loads(raw))
            allocation = pack.get("allocation", {})
            display = json.loads(pack["display"])
            if (pack.get("parent_snapshot_sha256") is not None or "exposure031" in pack
                    or "transition031" in pack or allocation.get("R") != 1
                    or allocation.get("evidence_cap") != variant.evidence_tokens
                    or allocation.get("admission_cap") != variant.evidence_tokens
                    or tokens.count(pack["model_display"]) != pack["reference_tokens"]
                    or display.get("report") != task.report):
                raise ValueError("initial_evidence_source_seed_mismatch")
            origin = {"source_run": str(self.directory), "seed_file": relative.as_posix(),
                      "file_sha256": digest(raw), "snapshot_sha256": pack["freeze_sha256"],
                      "config_sha256": digest(config_raw), "answers_reused": False}
            self.seeds[task.opaque_id] = (pack, origin)

    def for_task(self, task):
        return deepcopy(self.seeds[task.opaque_id])

    def metadata(self):
        return {"source_run": str(self.directory), "seed_count": len(self.seeds),
                "initial_evidence_only": True, "answers_reused": False,
                "seeds": {key: deepcopy(value[1]) for key, value in self.seeds.items()}}
