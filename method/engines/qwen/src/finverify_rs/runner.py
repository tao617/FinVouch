"""Small new-run entry point using caller-supplied report and service adapters.

This is not a replacement HTTP client. Reuse the original service's shared
concurrency, billing ledger, redaction and unknown-request protections.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import time

from .runtime import load_runtime
from .final_output import FINAL_OUTPUT_PROTOCOL


def condition_name(r, s, *, dynamic_acquisition, fixed_top10=False, semantic_completion=False):
    suffix = "_dense_top10" if fixed_top10 else "_initial_only" if r and not dynamic_acquisition else ""
    if s and semantic_completion:
        suffix += "_semantic_completion"
    return f"R{r}S{s}{suffix}"


def _write(path, value):
    import os
    import uuid
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, path)  # Atomic publication without replacing checkpoints.
    finally:
        temporary.unlink()


class _RecordedService:
    def __init__(self, service, directory):
        self.service, self.directory, self.sequence = service, directory, 0

    def __getattr__(self, name):
        return getattr(self.service, name)

    def llm(self, phase, messages, max_tokens, context=None):
        self.sequence += 1
        path = self.directory / "model_calls" / f"{self.sequence:04d}"
        _write(path.with_suffix(".request.json"), {"phase": phase, "messages": messages,
               "max_tokens": max_tokens, "context": deepcopy(getattr(self.service, "context", {}))})
        started = time.perf_counter()
        try:
            raw = self.service.llm(phase, messages, max_tokens, context)
        except Exception as exc:
            _write(path.with_suffix(".failure.json"), {"error_type": type(exc).__name__,
                   "seconds": time.perf_counter() - started, "automatically_retried_by_lite_runner": False})
            raise
        _write(path.with_suffix(".response.json"), {"raw": raw, "seconds": time.perf_counter() - started})
        return raw


def run_pair(task, r, retriever, service, directory, *, s_values=(0, 1), code_ref=None, runtime=None,
             stage_seconds=600, initial_evidence=None):
    """Run requested S branches from one shared seed; preserve every assigned slot.

    The caller owns service creation/close and shared request budgets. The output
    directory must not exist. No historical task blacklist or old run is loaded.
    Technical StageStopped from the service stops the remaining branch as well.
    """
    if type(stage_seconds) is not int or stage_seconds <= 0:
        raise ValueError("positive_stage_seconds_required")
    if type(r) is not int or r not in (0, 1) or getattr(service, "r_condition", None) != r:
        raise ValueError("service_R_condition_mismatch")
    s_values = tuple(s_values)
    if not s_values or any(type(s) is not int or s not in (0, 1) for s in s_values) or len(set(s_values)) != len(s_values):
        raise ValueError("invalid_S_selection")
    if getattr(retriever.report, "name", None) != task.report:
        raise ValueError("designated_report_mismatch")
    loop = runtime if runtime is not None else load_runtime()
    inference_config = getattr(loop, "inference_config", None)
    from .variants import ALL_CLEAN_PROFILES as CLEAN_PROFILES
    if isinstance(inference_config, dict) and inference_config.get("profile") in CLEAN_PROFILES:
        from .variants import retriever_type
        if getattr(loop, "r_condition", None) != r:
            raise ValueError("runtime_R_condition_mismatch")
        if not isinstance(retriever, retriever_type(inference_config["profile"])):
            raise ValueError("retriever_inference_variant_mismatch")
        if getattr(retriever, "r_condition", None) != r:
            raise ValueError("retriever_R_condition_mismatch")
    if runtime is None and isinstance(inference_config, dict) and "profile" in inference_config:
        from .variants import retriever_type
        if not isinstance(retriever, retriever_type(inference_config["profile"])):
            raise ValueError("retriever_inference_variant_mismatch")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    mode = getattr(service, "mode", "unknown")
    _write(directory / "run.json", {"version": 16, "mode": mode, "code_ref": code_ref,
           "task": {"opaque_id": task.opaque_id, "statement": task.statement, "report": task.report},
           "R": r, "S": s_values, "effect_evaluation_eligible": mode == "live",
           "inference_variant": deepcopy(inference_config),
           "historical_runs_reused": initial_evidence is not None,
           "historical_answers_reused": False,
           "initial_evidence_origin": initial_evidence[1] if initial_evidence is not None else None})
    recorded = _RecordedService(service, directory)
    rows, seed_error, stopped = [], None, False
    pack = claims = None

    def sink(event, payload):
        with (directory / "trace.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": event, "payload": payload}, ensure_ascii=False, allow_nan=False) + "\n")

    def failure(exc):
        shared = getattr(service, "shared", service)
        redact = getattr(shared, "safe", lambda value: type(exc).__name__)
        result = {"error_type": type(exc).__name__, "error": redact(exc)}
        from .core.services import ApiCapacityError
        if isinstance(exc, ApiCapacityError):
            result["api_capacity_error"] = deepcopy(exc.details)
        return result

    started = time.perf_counter()
    try:
        service.deadline = time.monotonic() + stage_seconds
        recorded.set_context(task=task.opaque_id, R=r, S=None, stage="acquisition",
                             round=0, step=None, batch=None, request_id=None)
        claims = loop.split_claims(task, recorded, artifact_sink=sink)
        if initial_evidence is None:
            pack, trace = loop.seed(task, retriever, recorded, claims=claims, artifact_sink=sink)
        else:
            fixed = initial_evidence[1].get("evidence_type") == "fixed_findver_top10"
            dynamic = isinstance(inference_config, dict) and inference_config.get("dynamic_acquisition")
            if (not isinstance(inference_config, dict)
                    or (fixed and dynamic is not bool(r))
                    or (not fixed and (r != 1 or dynamic is not False))):
                raise ValueError("initial_evidence_reuse_requires_R1_initial_only")
            pack, origin = deepcopy(initial_evidence)
            if pack.get("freeze_sha256") != origin.get("snapshot_sha256"):
                raise ValueError("initial_evidence_origin_mismatch")
            trace = {"mode": "reused_exact_initial_evidence", "origin": origin,
                     "embedding_calls": 0, "reranker_calls": 0}
            sink("initial_evidence_reused", trace)
        _write(directory / "seed.json", pack)
        _write(directory / "retrieval.json", trace)
    except Exception as exc:
        seed_error = failure(exc)
        _write(directory / "seed.failure.json", seed_error)
    for s in s_values:
        row = {"task": task.opaque_id, "report": task.report, "R": r, "S": s, "mode": mode}
        if isinstance(inference_config, dict):
            row["dynamic_acquisition"] = bool(r and inference_config.get("dynamic_acquisition", True))
            row["condition"] = condition_name(r, s, dynamic_acquisition=row["dynamic_acquisition"],
                fixed_top10=initial_evidence is not None and initial_evidence[1].get("evidence_type") == "fixed_findver_top10",
                semantic_completion=bool(inference_config.get("semantic_completion")))
        if mode == "live":
            row["final_output_protocol"] = FINAL_OUTPUT_PROTOCOL
        if initial_evidence is not None:
            row["initial_evidence_origin"] = deepcopy(initial_evidence[1])
        if pack is not None:
            row["shared_seed_sha256"] = pack.get("freeze_sha256")
        branch_started = time.perf_counter()
        if seed_error or stopped:
            row.update(status="error", prediction_delivered=False,
                       **(seed_error or {"error_type": "StageStopped"}),
                       error_phase="seed" if seed_error else "service_stop")
        else:
            try:
                service.deadline = time.monotonic() + stage_seconds
                recorded.set_context(task=task.opaque_id, R=r, S=s, stage=f"S{s}",
                                     round=None, step=None, batch=None, request_id=None)
                result = loop.solve_agent(task, deepcopy(pack), s, retriever, recorded,
                                          claims=claims, artifact_sink=sink)
                final_pack = result.pop("final_pack")
                _write(directory / f"S{s}.evidence.json", final_pack)
                row.update(result, status="ok", evidence_file=f"S{s}.evidence.json")
            except Exception as exc:
                row.update(status="error", prediction_delivered=False,
                           **failure(exc), error_phase="solve")
                terminal = getattr(loop, "StageStopped", None)
                stopped = terminal is not None and isinstance(exc, terminal)
        row["seconds"] = time.perf_counter() - branch_started
        _write(directory / f"S{s}.json", row)
        rows.append(row)
    _write(directory / "summary.json", {"slots": len(rows),
           "valid_outputs": sum(row.get("prediction_delivered") is True for row in rows),
           "wall_seconds": time.perf_counter() - started, "model_calls": recorded.sequence,
           "accuracy": None, "accuracy_status": "not_scored_no_reference_labels_loaded"})
    return rows
