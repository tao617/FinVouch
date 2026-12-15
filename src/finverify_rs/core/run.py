"""Pool the second round of candidates for the retrieval controller."""
from dataclasses import replace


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
