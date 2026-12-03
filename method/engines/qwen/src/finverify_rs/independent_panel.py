"""Explicit, offline preflight for manifest-bound independent public panels.

This module never reads offline references or prepares/downloads assets. Missing
reports or indexes remain blockers until they are admitted to the core frozen
data allowlist. Every execution still allocates at most 700 tasks.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from .core import data


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _digest_value(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _bound_path(root, relative):
    _require(isinstance(relative, str) and bool(relative), "independent_panel_invalid_relative_path")
    path = Path(relative)
    _require(not path.is_absolute() and ".." not in path.parts and "\\" not in relative,
             "independent_panel_path_outside_allowed_root")
    resolved = (root / path).resolve()
    _require(resolved.is_relative_to(root.resolve()), "independent_panel_symlink_outside_allowed_root")
    return resolved


def _read_manifest(path):
    path = Path(path).resolve()
    payload = path.read_bytes()
    checksums = json.loads((path.parent / "checksums.json").read_bytes())
    expected = checksums.get("files", {}).get(path.name)
    _require(checksums.get("algorithm") == "sha256" and _digest_value(expected)
             and data.digest(payload) == expected, "independent_panel_manifest_sha256_mismatch")
    manifest = json.loads(payload)
    _require(isinstance(manifest, dict) and manifest.get("schema_version") == 1
             and manifest.get("kind") == "independent_test", "invalid_independent_panel_manifest")
    local = manifest.get("local_data_root")
    _require(isinstance(local, str) and not Path(local).is_absolute(),
             "independent_panel_local_data_root_must_be_relative")
    _require((path.parent / local).resolve() == data.DATA.resolve(),
             "independent_panel_local_data_root_must_match_core_DATA")
    return path, manifest, data.digest(payload)


def _validate_assets(manifest, tasks):
    entries = manifest.get("report_assets")
    _require(isinstance(entries, list) and all(isinstance(e, dict) for e in entries),
             "independent_panel_invalid_asset_manifest")
    assets_by_report = {e.get("report"): e for e in entries}
    _require(len(assets_by_report) == len(entries), "independent_panel_duplicate_asset_report")
    frozen_entries = data.frozen_data_manifest()["reports"]
    frozen = {entry["report"]: entry for entry in frozen_entries}
    _require(len(frozen) == len(frozen_entries), "independent_panel_duplicate_core_allowlist_report")
    selected_reports = sorted({task.report for task in tasks})
    unavailable = [name for name in selected_reports if name not in assets_by_report
                   or assets_by_report[name].get("ready") is not True or name not in frozen]
    _require(not unavailable, "independent_panel_report_assets_not_ready_or_not_core_allowlisted: "
             + ", ".join(unavailable[:5])
             + (f" (+{len(unavailable) - 5} more)" if len(unavailable) > 5 else ""))
    for name in selected_reports:
        entry, recorded = frozen[name], assets_by_report[name]
        _require(recorded.get("frozen_entry") == entry,
                 f"independent_panel_frozen_entry_mismatch: {name}")
        dense = entry["parent_dense"]
        expected = {
            "report": (entry["path"], entry["sha256"]),
            "vector_metadata": (dense["metadata_path"], dense["metadata_file_sha256"]),
            "vector": ("vectors/" + dense["vector_reference"]["file"],
                       dense["vector_reference"]["sha256"]),
        }
        for kind, (relative, digest) in expected.items():
            asset = recorded.get("assets", {}).get(kind, {})
            _require(asset.get("exists") is True and asset.get("status") == "verified"
                     and asset.get("path") == relative and asset.get("sha256") == digest
                     and _digest_value(digest), f"independent_panel_unverified_asset: {name}: {kind}")
            target = _bound_path(data.DATA, relative)
            _require(target.is_file(), f"independent_panel_missing_asset: {name}: {kind}")
            _require(_sha256(target) == digest, f"independent_panel_asset_sha256_mismatch: {name}: {kind}")
    return selected_reports


def select_panel(count, panel, panel_manifest):
    """Load only public tasks, validate all identities, and preflight selected assets."""
    _require(type(count) is int and 1 <= count <= 700, "questions_must_be_1_through_700")
    _require(panel is not None, "independent_panel_requires_explicit_panel")
    manifest_path, manifest, manifest_digest = _read_manifest(panel_manifest)
    panels = manifest.get("panels")
    _require(isinstance(panels, dict) and bool(panels), "independent_panel_manifest_missing_panels")
    candidates = {}
    for name, entry in panels.items():
        _require(isinstance(entry, dict), "independent_panel_invalid_panel_entry")
        target = _bound_path(manifest_path.parent, entry.get("path"))
        _require(target not in candidates, "independent_panel_duplicate_manifest_path")
        candidates[target] = (name, entry)
    requested = panels.get(str(panel))
    source = (_bound_path(manifest_path.parent, requested["path"]) if requested is not None
              else Path(panel).resolve())
    _require(source in candidates, "independent_panel_path_not_bound_to_manifest")
    name, entry = candidates[source]
    raw = source.read_bytes()
    _require(_digest_value(entry.get("sha256")) and data.digest(raw) == entry["sha256"],
             "independent_panel_source_sha256_mismatch")
    document = json.loads(raw)
    _require(isinstance(document, dict) and set(document) == {"tasks"}
             and isinstance(document["tasks"], list), "independent_panel_fields_must_be_tasks_only")
    rows = document["tasks"]
    _require(type(entry.get("count")) is int and entry["count"] == len(rows)
             and count <= len(rows), "independent_panel_allocation_mismatch")
    tasks = []
    identities = set()
    for row in rows:
        _require(isinstance(row, dict) and set(row) == {"opaque_id", "statement", "report"},
                 "panel_task_fields_must_be_public_only")
        _require(all(isinstance(v, str) and bool(v) for v in row.values())
                 and Path(row["report"]).name == row["report"]
                 and "\\" not in row["report"] and row["report"] not in (".", ".."),
                 "independent_panel_invalid_task")
        task = data.Task(**row)
        _require(task.opaque_id == data.digest(data.canonical([task.statement, task.report]))[:20],
                 "independent_panel_task_identity_mismatch")
        _require(task.opaque_id not in identities, "independent_panel_duplicate_task_identity")
        identities.add(task.opaque_id)
        tasks.append(task)
    original = data.load_tasks(data.TASKS)
    _require(not identities.intersection(task.opaque_id for task in original),
             "independent_panel_contains_original_development_claims")
    _require(manifest.get("development_source", {}).get("sha256") == _sha256(data.TASKS),
             "independent_panel_development_source_sha256_mismatch")
    selected = tasks[:count]
    selected_reports = _validate_assets(manifest, selected)
    original_reports = {task.report for task in original}
    shared = sorted(set(selected_reports).intersection(original_reports))
    selection_uses_labels = entry.get("sampling_uses_offline_labels")
    _require(type(selection_uses_labels) is bool, "independent_panel_missing_sampling_label_policy")
    selection = entry.get("selection", "manifest_bound_public_order")
    if count < len(tasks):
        selection = f"first{count}_of_{selection}"
    return selected, {
        "source": str(source), "source_sha256": data.digest(raw), "panel_name": name,
        "panel_manifest": str(manifest_path), "panel_manifest_sha256": manifest_digest,
        "source_task_count": len(tasks), "allocated_task_count": count,
        "selection": selection, "selection_uses_reference_labels": selection_uses_labels,
        "inference_reference_labels_loaded": False, "development_task_ids": [],
        "dataset_exposure": "independent_new_claim_ids_report_overlap_explicit_prior_external_exposure_not_audited",
        "claim_disjoint_from_original700": True,
        "selected_report_count": len(selected_reports), "reports_shared_with_original700": shared,
        "claims_on_shared_reports": sum(task.report in original_reports for task in selected),
        "report_disjoint_from_original700": not shared,
        "independence_scope": "Canonical claim IDs differ from original700; report overlap is reported. Company and near-duplicate overlap, model pretraining exposure and prior external runs are not audited.",
        "assets_verified_against_core_allowlist": True,
    }


def load_top10(path, tasks, report_factory=None):
    """Validate explicit frozen retrieval outputs before credentials or HTTP clients.

    Paragraph IDs are positional indices used by the baseline's original prompt
    builder. No retrieval calls or fallback to the original700 exports occur.
    """
    source = Path(path).resolve()
    raw = source.read_bytes()
    document = json.loads(raw)
    _require(isinstance(document, dict) and isinstance(document.get("items"), list),
             "invalid_explicit_top10_document")
    rows = {}
    allowed = {"report", "query_sha256", "paragraph_ids", "selected_ranked_ids",
               "status", "error", "example_id", "opaque_id", "task"}
    for item in document["items"]:
        _require(isinstance(item, dict) and set(item).issubset(allowed)
                 and {"report", "query_sha256", "paragraph_ids"}.issubset(item),
                 "explicit_top10_item_fields_must_be_retrieval_only")
        _require(isinstance(item["report"], str) and _digest_value(item["query_sha256"]),
                 "invalid_explicit_top10_identity")
        key = (item["report"], item["query_sha256"])
        _require(key not in rows, "duplicate_explicit_top10_identity")
        rows[key] = item
    selected_keys = {(task.report, data.digest(task.statement)) for task in tasks}
    _require(selected_keys.issubset(rows), "explicit_top10_missing_selected_task_no_original700_fallback")
    factory = report_factory or data.Report
    for report_name in sorted({task.report for task in tasks}):
        report = factory(report_name)
        contexts = report.data["context"]
        for key in selected_keys:
            if key[0] != report_name:
                continue
            row, ids = rows[key], rows[key]["paragraph_ids"]
            _require(row.get("status", "completed") == "completed" and row.get("error") is None,
                     "explicit_top10_selected_retrieval_not_completed")
            _require(isinstance(ids, list) and 1 <= len(ids) <= 10
                     and all(type(i) is int and 0 <= i < len(contexts) for i in ids)
                     and len(set(ids)) == len(ids)
                     and all(str(contexts[i]["id"]) == str(i) for i in ids),
                     "explicit_top10_invalid_paragraph_ids")
    return rows, {"source": str(source), "source_sha256": data.digest(raw),
                  "selected_task_coverage": len(selected_keys),
                  "paragraph_ids_verified_against_original_reports": True,
                  "retrieval_api_calls": 0}
