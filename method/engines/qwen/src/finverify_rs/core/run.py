from __future__ import annotations

import argparse
import importlib.metadata
import json
import random
import time
from dataclasses import asdict, replace
from pathlib import Path

from .data import DEV, DESIGN, ROOT, ReferenceTokens, Report, canonical, digest, load_tasks, write_json
from .reasoning import CALC_SCHEMA, READER_SCHEMA, SUBMIT_SCHEMA, evidence_message, frozen_prompts, parse_object, solve
from .retrieval import Candidate, Retriever, freeze_pack
from .services import BudgetError, Ledger, LiveServices, QUERY_PREFIX, RERANK_INSTRUCTION, ServiceError, StageStopped, StubServices, read_config
from .services import public_config

CAPS = {"total_calls": 1992, "llm_calls": 40, "llm_generation_reserved": 106496,
        "llm_ref": 1120000, "embedding_inputs": 32, "embedding_ref": 9600,
        "rerank_calls": 1920, "rerank_pairs": 1920, "rerank_ref": 1600000}
SUPPLEMENT = DESIGN.parent / "v1.3.1"


def supplement_binding():
    frozen_path = SUPPLEMENT / "FREEZE_MANIFEST.json"
    frozen = json.loads(frozen_path.read_text())
    for entry in frozen["files"]:
        if digest((SUPPLEMENT / entry["file"]).read_bytes()) != entry["sha256"]:
            raise StageStopped("protocol_supplement_changed")
    return {"version": "1.3.1", "parent": "1.3.0", "path": str(SUPPLEMENT.resolve()),
            "freeze_manifest_sha256": digest(frozen_path.read_bytes()), "files": frozen["files"]}


def second_round(retriever, complements, r, statement, services):
    combined = {}
    for req, candidates, rt in complements:
        for c in candidates:
            if c.cid not in combined or c.rank < combined[c.cid].rank:
                combined[c.cid] = replace(c, hit=None, windows=[], score=None)
    parents = sorted(combined.values(), key=lambda c: (c.rank, int(c.cid)))[:60]
    by_parent = {c.cid: c for c in parents}
    owners = []
    for index, (req, candidates, rt) in enumerate(complements):
        request_id = f"request-{index}"
        request_owners = []
        for c in candidates:
            query = req.get("query", statement)
            own_windows = list({w["source_id"]: w for w in retriever.windows(c, query)}.values())
            primary = retriever.with_structure(c.hit) if c.hit and (r or req.get("mode") == "full_table") else (own_windows[0] if own_windows else None)
            record = {"request_id": request_id, "cid": c.cid, "primary": primary,
                      "own_windows": own_windows, "window_status": []}
            parent = by_parent.get(c.cid)
            # First request retains ordinary-best then actual-hit/ordinary-second.
            # Later requests prioritize their own primary, never a different request's hit.
            ordered = own_windows if parent is None or not parent.windows else (
                ([primary] if primary else []) + [w for w in own_windows if not primary or w["source_id"] != primary["source_id"]])
            for window in ordered:
                status = {"source_id": window["source_id"], "locator": window["locator"], "admitted": False}
                if parent is None:
                    status["reason"] = "parent_pool_cap"
                elif window["source_id"] in {w["source_id"] for w in parent.windows}:
                    status["admitted"] = True
                    status["reason"] = "identical_window_reuse"
                elif len(parent.windows) < 2:
                    parent.windows.append(window)
                    status["admitted"] = True
                    status["reason"] = "remaining_parent_window_slot"
                else:
                    status["reason"] = "request_window_cap"
                record["window_status"].append(status)
            request_owners.append(record)
        owners.append(request_owners)
    services.set_context(round=2, batch=None, request_id=None)
    ranked, rr = retriever.rerank(parents, statement, statement, services, prepared=True)
    scores = {w["source_id"]: w["score"] for w in rr["window_scores"]} if not rr["fallback"] else {}
    pools, requests_trace = [], []
    for index, ((req, candidates, rt), request_owners) in enumerate(zip(complements, owners, strict=True)):
        owner_map = {entry["cid"]: entry for entry in request_owners}
        bundles = []
        for parent in ranked:
            owner = owner_map.get(parent.cid)
            if not owner or not owner["primary"]:
                continue
            admitted_ids = {w["source_id"] for w in owner["window_status"] if w["admitted"]}
            if owner["primary"]["source_id"] not in admitted_ids:
                owner["bundle_status"] = "own_primary_not_admitted"
                continue
            own = [w for w in owner["own_windows"] if w["source_id"] in admitted_ids]
            if req.get("mode") == "full_table":
                own = [owner["primary"]]
            elif not r and scores:
                own.sort(key=lambda w: -scores.get(w["source_id"], float("-inf")))
            view = replace(parent, windows=own, hit=owner["primary"] if r else None)
            bundle = retriever.bundles([view], r)[0]
            bundle["request_id"] = f"request-{index}"
            bundles.append(bundle)
            owner["bundle_status"] = "own_admitted_source"
            owner["packed_source_id"] = bundle["sources"][0]["source_id"]
        pools.append(bundles)
        positions = [{"request_id": entry["request_id"], "cid": entry["cid"],
                      "primary_source_id": entry["primary"]["source_id"] if entry["primary"] else None,
                      "primary_locator": entry["primary"]["locator"] if entry["primary"] else None,
                      "window_status": entry["window_status"], "bundle_status": entry.get("bundle_status", "parent_not_admitted"),
                      "packed_source_id": entry.get("packed_source_id")} for entry in request_owners]
        requests_trace.append({"request_id": f"request-{index}", "request": req, "retrieval": rt,
                               "position_ownership": positions})
    return pools, {"requests": requests_trace, "rerank": rr, "combined_parents": list(by_parent)}


def acquire(task, retriever, services, prompts):
    r = services.r_condition
    services.set_context(task=task.opaque_id, R=r, S=None, round=1, batch=None, request_id=None)
    first_candidates, retrieval_trace = retriever.retrieve(task.statement, services.embedding(task.statement), r)
    ranked, rerank_trace = retriever.rerank(first_candidates, task.statement, task.statement, services)
    first = retriever.bundles(ranked, r)
    temporary = freeze_pack(retriever.report, retriever.tokens, first)
    trace = {"rounds": [{"retrieval": retrieval_trace, "rerank": rerank_trace}], "reader": None,
             "temporary_display_sha256": temporary["display_sha256"], "stop_reason": "reader_empty"}
    messages = [{"role": "system", "content": prompts["system"]},
                {"role": "user", "content": prompts["reader"] + "\n" + READER_SCHEMA + "\n" + evidence_message(task.statement, temporary)}]
    raw = services.llm("reader", messages, 1024)
    reader = parse_object(raw)
    requests = reader.get("requests")
    if not isinstance(requests, list) or len(requests) > 3:
        raise ValueError("reader request schema invalid")
    trace["reader"] = reader  # Isolated here; never sent to either S.
    complements = []
    for request_index, req in enumerate(requests):
        services.set_context(round=2, batch=None, request_id=f"request-{request_index}")
        if req.get("kind") == "query" and isinstance(req.get("query"), str) and req["query"].strip():
            query = req["query"]
            if query == task.statement:
                continue
            candidates, rt = retriever.retrieve(query, services.embedding(query), r)
            complements.append((req, candidates, rt))
        elif req.get("kind") == "read":
            source = next((s for s in temporary["sources"] if s["source_id"] == req.get("source_id")), None)
            if not source or req.get("mode") not in {"neighbors", "full_table"}:
                raise ValueError("invalid reader read locator")
            cid = source["context_id"]
            if req["mode"] == "neighbors":
                i = retriever.report.order.index(cid)
                ids = retriever.report.order[max(0, i - 2):i + 3]
            else:
                ids = [cid]
            candidates = [Candidate(c, 0., i) for i, c in enumerate(ids)]
            if req["mode"] == "full_table":
                loc = source["locator"]
                if "table_index" not in loc:
                    raise ValueError("read full_table requires table source")
                ti = loc["table_index"]
                indices = [r["row"] for r in retriever.report.tables[cid][ti]["rows"]]
                candidates[0].hit = retriever.report.table_source(cid, ti, indices)
            complements.append((req, candidates, {"read": req}))
        else:
            raise ValueError("reader request schema invalid")
    # One combined second-round parent pool, at most60; no per-query budget reset.
    pools = []
    if complements:
        pools, round_trace = second_round(retriever, complements, r, task.statement, services)
        trace["rounds"].append(round_trace)
        trace["stop_reason"] = "two_round_limit"
    pack = freeze_pack(retriever.report, retriever.tokens, first, pools)
    trace["displayed_contexts"] = sorted({s["context_id"] for s in pack["sources"]})
    trace["displayed_sources"] = pack["order"]
    return pack, trace


def dependency_versions():
    return {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}


def code_files():
    code = {str(p.relative_to(ROOT)): digest(p.read_bytes()) for folder in ("src", "tests", "configs")
            for p in (ROOT / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    code.update({name: digest((ROOT / name).read_bytes()) for name in ("pyproject.toml", "requirements.lock")})
    return code


def bind_contract(path, identity, code_sha256, parameters):
    path = Path(path).resolve()
    raw = path.read_bytes()
    contract = json.loads(raw)
    overrides_path = ROOT / "configs/user-overrides.json"
    expected = {"kind": "SERVICE_CONTRACT", "service_identity": identity, "code_sha256": code_sha256,
                "parameters": parameters, "user_overrides_sha256": digest(overrides_path.read_bytes())}
    if any(canonical(contract.get(k)) != canonical(v) for k, v in expected.items()):
        raise StageStopped("service_contract_identity_mismatch")
    documents = contract.get("document_files")
    if not isinstance(documents, list) or not documents:
        raise StageStopped("service_contract_documents_missing")
    for document in documents:
        if digest(Path(document["path"]).read_bytes()) != document["sha256"]:
            raise StageStopped("service_contract_document_changed")
    return {"path": str(path), "sha256": digest(raw), "document_files": documents,
            "user_overrides_sha256": expected["user_overrides_sha256"]}


def manifest(tasks, mode, prompts, config=None, contract_path=None):
    rng = random.Random(7)
    schedule = []
    for i, task in enumerate(tasks):
        for r in ([0, 1] if i % 2 == 0 else [1, 0]):
            ss = [0, 1]
            rng.shuffle(ss)
            schedule.append({"task": task.opaque_id, "R": r, "S_order": ss})
    code = code_files()
    spec = {"kind": "RUN_MANIFEST", "protocol": "1.3.1", "protocol_supplement": supplement_binding(), "mode": mode, "seed": 7, "run": "run-1",
            "sample_rule": "first2 rows of unchanged dev100; no gold or outcome selection",
            "tasks": [asdict(t) for t in tasks], "task_file_sha256": digest(DEV.read_bytes()),
            "data_manifest_sha256": digest((DESIGN / "DATA_MANIFEST.json").read_bytes()),
            "freeze_manifest_sha256": digest((DESIGN / "FREEZE_MANIFEST.json").read_bytes()),
            "code_sha256": digest(canonical(code)), "files": code, "dependencies": dependency_versions(),
            "tokenizer_sha256": ReferenceTokens.SHA256,
            "prompts": prompts, "prompt_hashes": {k: digest(v) for k, v in prompts.items()},
            "mechanical_schemas": {"calculator": CALC_SCHEMA, "reader": READER_SCHEMA, "submit": SUBMIT_SCHEMA},
            "model": "deepseek-flash", "parameters": {"temperature": 0, "top_p": 1, "thinking": {"type": "disabled"},
                "max_tokens": {"reader": 1024, "analysis": 4096, "submit": 2048}, "stream": False,
                "response_format": {"type": "json_object"}, "timeout": 60, "task_R_deadline_seconds": 600, "concurrency": 1},
            "embedding": {"model": "Qwen/Qwen3-Embedding-8B", "dimensions": 4096, "prefix": QUERY_PREFIX},
            "reranker": {"model": "Qwen/Qwen3-Reranker-8B", "instruction": RERANK_INSTRUCTION,
                         "batch_pairs": 30, "batch_ref": 24000, "logical_pairs_per_round": 120,
                         "logical_ref_per_round": 100000, "physical_pairs_per_round": 240, "physical_ref_per_round": 200000},
            "caps_including_retry": CAPS, "schedule": schedule, "physical_main_logical_calls": 20,
            "price_snapshot": None, "cost_status": "unavailable; token/call caps enforced; formal monetary gate required",
            "evaluation": "stub excluded from effect evaluation; live gold and semantic support not read"}
    if mode == "live":
        if config is None or contract_path is None:
            raise StageStopped("prepared_service_contract_required")
        spec["service_identity"] = public_config(config)
        spec["endpoints"] = {"llm": config["MODEL_BASE_URL"].rstrip("/") + "/chat/completions",
                             "embedding": config["SILICONFLOW_BASE_URL"].rstrip("/") + "/embeddings",
                             "rerank": config["SILICONFLOW_BASE_URL"].rstrip("/") + "/rerank"}
        spec["user_overrides"] = json.loads((ROOT / "configs/user-overrides.json").read_text())
        spec["service_contract"] = bind_contract(contract_path, spec["service_identity"], spec["code_sha256"], spec["parameters"])
    return spec


PREPARATION_FIELDS = {"dispatch_ready", "preparation_status", "execution_identity_sha256"}


def execution_identity(spec):
    return {k: v for k, v in spec.items() if k not in PREPARATION_FIELDS}


def verify_prepared(spec, path, expected_sha256=None):
    raw = Path(path).read_bytes()
    prepared = json.loads(raw)
    if expected_sha256 is not None and digest(raw) != expected_sha256:
        raise StageStopped("prepared_manifest_changed")
    base = execution_identity(prepared)
    if prepared.get("execution_identity_sha256") != digest(canonical(base)) or canonical(base) != canonical(spec):
        raise StageStopped("prepared_manifest_identity_mismatch")
    if prepared.get("dispatch_ready") is not True:
        raise StageStopped("prepared_manifest_not_released")
    if code_files() != spec["files"] or public_config(read_config()) != spec["service_identity"]:
        raise StageStopped("prepared_code_or_configuration_changed")
    if canonical(supplement_binding()) != canonical(spec["protocol_supplement"]):
        raise StageStopped("prepared_protocol_supplement_changed")
    if bind_contract(spec["service_contract"]["path"], spec["service_identity"], spec["code_sha256"],
                     spec["parameters"]) != spec["service_contract"]:
        raise StageStopped("prepared_service_contract_changed")
    return digest(raw)


def check_dispatch(spec, prepared_path, prepared_sha256, kind, endpoint, payload):
    try:
        verify_prepared(spec, prepared_path, prepared_sha256)
    except StageStopped:
        raise
    except Exception as e:
        raise StageStopped("prepared_binding_unreadable:" + type(e).__name__) from None
    if kind.startswith("llm:"):
        phase = kind.split(":", 1)[1]
        expected = {k: spec["parameters"][k] for k in ("temperature", "top_p", "thinking", "stream", "response_format")}
        expected.update(model=spec["model"], max_tokens=spec["parameters"]["max_tokens"].get(phase))
        target = spec["endpoints"]["llm"]
    elif kind == "embedding":
        expected = {"model": spec["embedding"]["model"], "dimensions": spec["embedding"]["dimensions"], "encoding_format": "float"}
        target = spec["endpoints"]["embedding"]
    else:
        expected = {"model": spec["reranker"]["model"], "instruction": spec["reranker"]["instruction"],
                    "top_n": len(payload.get("documents", [])), "return_documents": False}
        target = spec["endpoints"]["rerank"]
    if endpoint != target or any(canonical(payload.get(k)) != canonical(v) for k, v in expected.items()):
        raise StageStopped("prepared_dispatch_parameters_changed")


def execute(mode, directory, prepared_path=None):
    # Fixed two-task prototype only: no hidden path to launch dev100/700.
    tasks = load_tasks(limit=2)
    prompts = frozen_prompts()
    directory.mkdir(parents=True, exist_ok=False)
    ledger = Ledger(directory / "calls.jsonl", CAPS)
    outcomes = []
    reports = {}
    tokens = ReferenceTokens()
    live = None
    stage_stop = None
    spec = None
    if mode == "live":
        try:
            if prepared_path is None:
                raise StageStopped("prepared_manifest_required")
            prepared = json.loads(Path(prepared_path).read_text())
            config = read_config()
            spec = manifest(tasks, mode, prompts, config, prepared["service_contract"]["path"])
            prepared_sha256 = verify_prepared(spec, prepared_path)
            write_json(directory / "RUN_MANIFEST.json", {**spec, "prepared_manifest": {
                "path": str(Path(prepared_path).resolve()), "sha256": prepared_sha256,
                "execution_identity_sha256": digest(canonical(spec))}})
            live = LiveServices(config, ledger, tokens, directory)
            live.dispatch_check = lambda kind, endpoint, payload: check_dispatch(spec, prepared_path, prepared_sha256, kind, endpoint, payload)
        except Exception as e:
            write_json(directory / "BLOCKED.json", {"error": str(e), "api_calls": 0})
            stage_stop = "configuration_error:" + str(e)
            spec = spec or manifest(tasks, "stub", prompts)
            spec.update(mode="live", preparation_error=str(e), dispatch_ready=False)
            write_json(directory / "RUN_MANIFEST.json", spec)
    else:
        spec = manifest(tasks, mode, prompts)
        write_json(directory / "RUN_MANIFEST.json", spec)
    try:
        task_map = {t.opaque_id: t for t in tasks}
        for step in spec["schedule"]:
            task, r = task_map[step["task"]], step["R"]
            key = f"{task.opaque_id}/R{r}"
            started = time.monotonic()
            ledger.deadline = started + 600
            service = None
            pack = None
            if stage_stop:
                for s in step["S_order"]:
                    outcomes.append({"task": task.opaque_id, "R": r, "S": s, "status": "error", "error": "stage_stopped:" + stage_stop})
                write_json(directory / key / "acquisition_error.json", {"error": "stage_stopped:" + stage_stop, "dispatch": False})
                write_json(directory / "outputs.json", outcomes)
                continue
            try:
                if task.report not in reports:
                    report = Report(task.report)
                    reports[task.report] = Retriever(report, tokens)
                retriever = reports[task.report]
                service = live or StubServices(retriever.report, tokens)
                service.r_condition = r
                pack, acquisition = acquire(task, retriever, service, prompts)
                write_json(directory / key / "evidence.json", pack)
                write_json(directory / key / "acquisition.json", acquisition)
            except Exception as e:
                if isinstance(e, StageStopped):
                    stage_stop = str(e)
                    ledger.pause(stage_stop, {"task": task.opaque_id, "R": r})
                write_json(directory / key / "acquisition_error.json", {"error": str(e), "elapsed": time.monotonic() - started,
                           "rerank_trace": getattr(e, "rerank_trace", None)})
                for s in step["S_order"]:
                    outcomes.append({"task": task.opaque_id, "R": r, "S": s, "status": "error", "error": str(e)})
                write_json(directory / "outputs.json", outcomes)
                continue
            for s in step["S_order"]:
                row = {"task": task.opaque_id, "report": task.report, "R": r, "S": s, "mode": mode}
                try:
                    if stage_stop:
                        raise StageStopped("stage_stopped:" + stage_stop)
                    service.set_context(task=task.opaque_id, R=r, S=s, round=None, batch=None, request_id=None)
                    result = solve(task, pack, s, service, prompts)
                    row.update(status="ok", **result)
                except Exception as e:
                    if isinstance(e, StageStopped) and not stage_stop:
                        stage_stop = str(e)
                        ledger.pause(stage_stop, {"task": task.opaque_id, "R": r, "S": s})
                    row.update(status="error", error=str(e), display_sha256=pack["display_sha256"],
                               freeze_sha256=pack["freeze_sha256"])
                outcomes.append(row)
                write_json(directory / key / f"S{s}.json", row)
                write_json(directory / "outputs.json", outcomes)
            if mode == "stub":
                write_json(directory / key / "stub_messages.json", service.model_messages)
            ledger.emit({"event": "task_R_completed", "task": task.opaque_id, "R": r,
                         "elapsed": time.monotonic() - started})
    finally:
        if live:
            live.close()
        write_json(directory / "RESOURCE_SUMMARY.json", {"reserved": ledger.used,
                    "dispatched": ledger.used, "stage_stop": stage_stop,
                    "reserved_counter_semantics": "upper work reserved for actually dispatched attempts; planned/rejected excluded",
                    "in_flight_reservations": 0,
                    "unknown_service_cost_not_zero": True, "mode": mode})
    summary = {"allocated": 8, "outputs": len(outcomes), "ok": sum(x["status"] == "ok" for x in outcomes),
               "error": sum(x["status"] != "ok" for x in outcomes), "mode": mode,
               "label_accuracy": None, "semantic_citation_support": None, "independent_review": "尚未独立审查"}
    write_json(directory / "SUMMARY.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Fixed first2 dev tasks, four conditions, one run only.")
    parser.add_argument("mode", choices=["offline", "smoke", "prepare"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contract", type=Path, help="Current documentary service contract for prepare")
    parser.add_argument("--prepared", type=Path, help="Released prepared manifest required for smoke")
    args = parser.parse_args()
    if args.mode == "prepare":
        if args.contract is None:
            parser.error("prepare requires --contract")
        spec = manifest(load_tasks(limit=2), "live", frozen_prompts(), read_config(), args.contract)
        write_json(args.output, {**spec, "execution_identity_sha256": digest(canonical(spec)),
                               "dispatch_ready": False, "preparation_status": "PENDING_INDEPENDENT_REVIEW"})
        print("Prepared manifest; API calls=0")
        return
    print(canonical(execute("stub" if args.mode == "offline" else "live", args.output.resolve(), args.prepared)))


if __name__ == "__main__":
    main()
