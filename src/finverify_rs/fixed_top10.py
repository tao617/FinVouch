"""Authenticated, retrieval-only initial evidence for FinDVer Dense controls."""
from copy import deepcopy
import json
from pathlib import Path

from .core.data import digest, canonical
from .independent_panel import load_top10
from .pipeline.retrieval import Candidate


class FixedTop10:
    def __init__(self, path, tasks):
        self.rows, self.info = load_top10(path, tasks)
        document = json.loads(Path(path).read_bytes())
        if document.get("retriever") != "text-embedding-3-large":
            raise ValueError("fixed_agent_requires_original_findver_embedding_top10")
        self.info.update(retriever=document["retriever"],
                         original_artifact_sha256=document.get("original_artifact_sha256"),
                         original_identity_sha256=document.get("original_identity_sha256"))
        for task in tasks:
            row = self.rows[task.report, digest(task.statement)]
            if (len(row["paragraph_ids"]) != 10
                    or row.get("selected_ranked_ids") != row["paragraph_ids"]):
                raise ValueError("original_findver_top10_order_mismatch")

    def for_task(self, task, retriever, runtime):
        r = retriever.r_condition
        if r not in (0, 1) or bool(r or runtime.inference_config.get("standard_search")) != runtime.inference_config["dynamic_acquisition"]:
            raise ValueError("fixed_top10_requires_R0_dynamic_off_or_R1_dynamic_on")
        ids = [str(i) for i in self.rows[task.report, digest(task.statement)]["paragraph_ids"]]
        candidates = [Candidate(cid, 0.0, rank, []) for rank, cid in enumerate(ids)]
        bundles = retriever.bundles(candidates, r)
        if r:
            for bundle in bundles:
                required = set(bundle["required_source_ids"])
                bundle["sources"] = [source for source in bundle["sources"]
                                     if source["source_id"] in required]
        pack = runtime.R031_BINDINGS.snapshot(
            retriever.report, retriever.tokens, task.statement,
            bundles=bundles, selected_contexts=ids)
        if (pack["seed_delivered_context_ids"] != ids
                or {source["context_id"] for source in pack["sources"]} != set(ids)):
            raise ValueError("fixed_top10_delivery_or_order_changed")
        origin = {**self.info, "evidence_type": "fixed_findver_top10",
                  "task": task.opaque_id, "report": task.report,
                  "report_sha256": retriever.report.sha256, "paragraph_ids": ids,
                  "snapshot_sha256": pack["freeze_sha256"],
                  "ordered_sources_sha256": digest(canonical(pack["sources"])),
                  "answers_reused": False}
        return deepcopy((pack, origin))
