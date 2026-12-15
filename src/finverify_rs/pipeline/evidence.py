"""Original-coordinate evidence delivery for the clean hybrid candidate.

Selection happens before this allocator. Initial complete primary packets are
admitted in rerank order, followed by optional original association candidates.
The selected display is then sorted by original report coordinates. Current
R031 runs disable the legacy token quotas and reserve; complete packets are
kept within the unchanged active-block selection policy.
"""
from __future__ import annotations

import json
import re

TOTAL_EVIDENCE_TOKENS = 16384
INITIAL_SUPPLEMENT_RESERVE = 2048
_NUMBER = re.compile(r"\d")
_VALUE = re.compile(r"^[\s$€£¥(−+\-]*\d[\d\s,.%()−+\-]*$")
_UNITS = re.compile(r"(?i)\b(?:millions?|thousands?|billions?|percent|unaudited)\b|per[- ]share")


def detached(value):
    """Detach JSON-compatible immutable preparation-cache containers safely."""
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def prepare_table_structure(report, cid, ti):
    """Index physical HTML edges and raw heading candidates, without meaning."""
    rows = report.tables[cid][ti]["rows"]
    by_row = {row["row"]: row for row in rows}
    by_id, dependencies, local = {}, {}, {}
    heading_band, section = set(), None
    units = set()
    for row in rows:
        index, cells = row["row"], row["cells"]
        # A th row label alongside a numerical td is an ordinary body row.
        column_heading = row.get("explicit_header") and not any(
            cell.get("tag") != "th" and _VALUE.fullmatch(cell["text"])
            for cell in cells)
        if column_heading:
            heading_band = (heading_band | {index} if index - 1 in heading_band else {index})
        nonempty = [cell for cell in cells if cell["text"].strip()]
        if (nonempty and not any(_NUMBER.search(cell["text"]) for cell in nonempty)
                and (len(nonempty) == 1 or any(cell.get("colspan", 1) > 1 for cell in cells))):
            section = index
        local[index] = heading_band | ({section} if section is not None else set())
        if any(_UNITS.search(cell["text"]) for cell in cells):
            units.add(index)
        for cell in cells:
            identity = cell.get("attributes", {}).get("id")
            if isinstance(identity, str):
                by_id.setdefault(identity, set()).add(index)
            for covered in range(cell["row"] + 1, cell["row"] + cell.get("rowspan", 1)):
                if covered in by_row:
                    dependencies.setdefault(covered, set()).add(index)
    for row in rows:
        for cell in row["cells"]:
            references = cell.get("attributes", {}).get("headers", ())
            if isinstance(references, str):
                references = references.split()
            if isinstance(references, (list, tuple)):
                for reference in references:
                    if isinstance(reference, str):
                        dependencies.setdefault(row["row"], set()).update(by_id.get(reference, ()))
    return {"rows_by_id": by_row, "dependencies": dependencies, "local": local,
            "prefix": {row["row"] for row in rows[:6]}, "unit_candidates": units}


def table_row_closure(report, cid, ti, indices, *, _structure=None):
    """Keep raw prefix/local headings, unit candidates, and HTML dependencies.

    The fixed six-row prefix also retains untagged period headings. These are
    association candidates only: no unit, period, metric or operand is selected
    as financially applicable by this function.
    """
    structure = _structure or prepare_table_structure(report, cid, ti)
    requested = set(indices)
    if (not requested or any(type(index) is not int or index not in structure["rows_by_id"]
                             for index in requested)):
        raise ValueError("invalid_physical_structure_rows")
    selected = requested | structure["prefix"] | structure["unit_candidates"]
    for index in requested:
        selected.update(structure["local"][index])
    pending = list(selected)
    while pending:
        for dependency in structure["dependencies"].get(pending.pop(), ()):
            if dependency not in selected:
                selected.add(dependency)
                pending.append(dependency)
    return sorted(selected)


def _merge_spans(spans):
    result = []
    for start, end in sorted(spans):
        if result and start <= result[-1][1]:
            result[-1][1] = max(end, result[-1][1])
        else:
            result.append([start, end])
    return result


def ordinary_non_table_spans(text):
    """Keep every raw character outside complete Markdown table lines.

    This fixed syntax rule is independent of the query. It preserves headings,
    notes between tables and trailing prose, rather than just a title prefix.
    A table context without this serialization is retained whole by callers.
    """
    table_lines = list(re.finditer(r"(?m)^[ \t]*\|[^\n]*\|[ \t]*(?:\n|$)", text))
    if not table_lines:
        return None
    spans, start = [], 0
    for match in table_lines:
        if match.start() > start:
            spans.append((start, match.start()))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def physical_content(sources):
    """Count exact original text spans and physical rows once across views."""
    paragraphs, rows = {}, set()
    for source in sources:
        cid, loc = source["context_id"], source["locator"]
        if "table_index" in loc:
            rows.update((cid, loc["table_index"], row) for row in loc["rows"])
        else:
            paragraphs.setdefault(cid, []).append((loc["start"], loc["end"]))
    spans = [[cid, start, end] for cid, values in sorted(paragraphs.items())
             for start, end in _merge_spans(values)]
    return {"paragraph_spans": spans, "table_rows": [list(row) for row in sorted(rows)],
            "paragraph_characters": sum(end - start for _, start, end in spans),
            "physical_table_row_count": len(rows),
            "context_ids": sorted({source["context_id"] for source in sources})}


def _covered(source, sources):
    coverage = physical_content(sources)
    cid, loc = source["context_id"], source["locator"]
    if "table_index" in loc:
        return set((cid, loc["table_index"], row) for row in loc["rows"]) <= {
            tuple(row) for row in coverage["table_rows"]}
    return any(other == cid and start <= loc["start"] and end >= loc["end"]
               for other, start, end in coverage["paragraph_spans"])


def _block_coverage(report, selected, sources):
    coverage = physical_content(sources)
    spans, rows = coverage["paragraph_spans"], {tuple(row) for row in coverage["table_rows"]}
    records = []
    for cid in selected:
        length = len(report.contexts[cid]["context"])
        shown_spans = [[start, end] for other, start, end in spans if other == cid]
        full_text = bool(length) and shown_spans == [[0, length]]
        expected_rows = {(cid, ti, row["row"]) for ti, table in enumerate(report.tables.get(cid, ()))
                         for row in table["rows"]}
        shown_rows = sorted(row for row in rows if row[0] == cid)
        any_visible = bool(shown_spans or shown_rows)
        # Ordinary serialized table text is already the full original content
        # block. It does not claim that HTML row coordinates were delivered.
        # A structured representation is complete only if all non-table text
        # and all physical rows are visible.
        non_table = ordinary_non_table_spans(report.contexts[cid]["context"])
        other_text_complete = non_table is not None and all(
            any(a <= start and b >= end for a, b in shown_spans) for start, end in non_table)
        complete = full_text or (other_text_complete and expected_rows <= rows)
        records.append({"context_id": cid,
            "status": "full" if complete else "partial" if any_visible else "omitted",
            "original_context_characters": length, "delivered_context_spans": shown_spans,
            "ordinary_original_block_complete": full_text,
            "original_table_row_count": len(expected_rows),
            "delivered_table_rows": [list(row) for row in shown_rows],
            "omitted_table_rows": [list(row) for row in sorted(expected_rows - rows)],
            "financial_applicability_verified": False})
    return records


def snapshot(base, report, tokens, statement, prior=None, bundles=(), selected_contexts=(),
             evidence_tokens=TOTAL_EVIDENCE_TOKENS, r=0):
    """Allocate original packets; None capacities disable legacy token gates."""
    if type(r) is not int or r not in (0, 1):
        raise ValueError("invalid_R_condition")
    if evidence_tokens != TOTAL_EVIDENCE_TOKENS or (evidence_tokens is not None and type(evidence_tokens) is not int):
        raise ValueError("clean_hybrid019_requires_16384_evidence_tokens")
    previous = base.checked_pack(prior) if prior is not None else None
    if previous:
        displayed_report = json.loads(previous["display"])
        if (displayed_report.get("report") != report.name or
                displayed_report.get("report_sha256") != report.sha256):
            raise ValueError("prior_original_report_identity_mismatch")
    if previous and previous.get("allocation", {}).get("R") != r:
        raise ValueError("evidence_R_condition_changed")
    sources = detached(previous["sources"]) if previous else []
    if any(not report.verify_source(source) for source in sources):
        raise ValueError("agent_original_source_identity_mismatch")
    reserve = INITIAL_SUPPLEMENT_RESERVE if r and evidence_tokens is not None else 0
    cap = evidence_tokens - (reserve if previous is None else 0) if evidence_tokens is not None else None
    order = {cid: index for index, cid in enumerate(report.order)}
    selected_input = list(selected_contexts)
    if (len(selected_input) > 10 or len(set(selected_input)) != len(selected_input)
            or any(cid not in report.contexts for cid in selected_input)):
        raise ValueError("invalid_selected_original_blocks")
    packets = list(bundles)
    if any(packet.get("cid") not in report.contexts for packet in packets):
        raise ValueError("packet_original_block_identity_mismatch")
    if previous is None:
        # selected_contexts is the rerank order, independent of the packet
        # producer's report-order serialization. Spend the budget in that order.
        priority = {cid: rank for rank, cid in enumerate(selected_input)}
        packets.sort(key=lambda item: (priority.get(item["cid"], len(priority)), order[item["cid"]]))
    else:
        packets.sort(key=lambda item: order[item["cid"]])
    omissions, admitted, reuses, optional_redundant = [], [], [], []

    def final_order(items):
        if previous is not None:
            return items
        return sorted(items, key=lambda source: (order[source["context_id"]],
            source["locator"].get("table_index", -1), source["locator"].get("start", -1),
            min(source["locator"].get("rows", [-1]))))

    def fits(items):
        items = final_order(items)
        if len({item["context_id"] for item in items}) > base.MAX_CONTEXTS:
            return False, "context_cap"
        if cap is None and base.MAX_INPUT_TOKENS is None:
            return True, None
        compact = base.canonical(base.compact_display(items, report.name, report.sha256, []))
        if cap is not None and tokens.count(compact) > cap:
            return False, "initial_evidence_reserve" if cap < evidence_tokens else "evidence_token_cap"
        view = {"statement": statement, "display_sha256": "0" * 64, "sources": items}
        static = base.canonical({"statement": statement, "evidence": compact,
            "selectors": base.selector_display(base.catalog(view)),
            "operators": base.operator_contracts(), "submit_schema": base.SUBMIT_SCHEMA})
        if base.MAX_INPUT_TOKENS is not None and tokens.count(static) + 8192 > base.MAX_INPUT_TOKENS:
            return False, "complete_request_dynamic_reservation"
        return True, None

    def admit(atom, packet, required):
        extra, existing = [], {source["source_id"]: source for source in sources}
        for original in atom:
            source = detached(original)
            if not report.verify_source(source):
                raise ValueError("agent_original_source_identity_mismatch")
            if not r and source["context_id"] != packet["cid"]:
                raise ValueError("R0_forbids_associated_external_content")
            if not r and previous is not None and not _covered(source, sources):
                raise ValueError("R0_forbids_new_evidence")
            old = existing.get(source["source_id"])
            if old is not None:
                if {key: value for key, value in old.items() if key != "role"} != {
                        key: value for key, value in source.items() if key != "role"}:
                    raise ValueError("agent_source_identity_collision")
                if old.get("role") != source.get("role"):
                    reuses.append({"source_id": source["source_id"], "preserved_role": old.get("role"),
                                   "incoming_role": source.get("role")})
            else:
                extra.append(source)
                existing[source["source_id"]] = source
        ok, reason = fits(sources + extra)
        if ok:
            sources.extend(extra)
            return True
        omissions.append({"context_id": packet["cid"], "source_ids": [source["source_id"] for source in atom],
            "required": required, "reason": reason, "request_id": packet.get("request_id"),
            "delivery": "omitted_whole_packet" if required else "omitted_whole_optional_source"})
        return False

    # Required packets remain atomic; optional context cannot displace them.
    accepted = []
    for packet in packets:
        if packet.get("fallback_bundles"):
            raise ValueError("clean_hybrid019_forbids_fallback_packets")
        required_ids = set(packet.get("required_source_ids", [packet["sources"][0]["source_id"]]))
        required = [source for source in packet["sources"] if source["source_id"] in required_ids]
        if not required or {source["source_id"] for source in required} != required_ids:
            raise ValueError("required_packet_source_missing")
        if previous is None and packet["cid"] not in selected_input:
            raise ValueError("packet_outside_selected_original_blocks")
        if any(source["context_id"] != packet["cid"] for source in required):
            raise ValueError("primary_packet_crosses_original_block")
        if not r:
            if (len(packet["sources"]) != 1 or len(required) != 1 or
                    "table_index" in required[0]["locator"] or
                    required[0]["locator"].get("start") != 0 or
                    required[0]["locator"].get("end") != len(report.contexts[packet["cid"]]["context"])):
                raise ValueError("R0_requires_one_complete_original_block")
        if admit(required, packet, True):
            accepted.append((packet, required_ids))
            admitted.append({"context_id": packet["cid"], "required_source_ids": sorted(required_ids),
                             "request_id": packet.get("request_id")})
    optional = [(source, packet) for packet, required_ids in accepted for source in packet["sources"]
                if source["source_id"] not in required_ids]
    optional.sort(key=lambda item: (order[item[0]["context_id"]],
                                  item[0]["locator"].get("start", -1), item[0]["source_id"]))
    for source, packet in optional:
        if not report.verify_source(source):
            raise ValueError("agent_original_source_identity_mismatch")
        if _covered(source, sources):
            optional_redundant.append(source["source_id"])
        else:
            admit([source], packet, False)
    # An initial display follows original report/coordinate order even though
    # optional candidates were admitted last. Later snapshots stay append-only.
    if previous is None:
        sources = final_order(sources)
    if not fits(sources)[0]:
        raise ValueError("final_pack_budget_invariant")
    shown = base.canonical({"report": report.name, "report_sha256": report.sha256, "sources": sources})
    compact = base.canonical(base.compact_display(sources, report.name, report.sha256, []))
    if base.expand_display(compact) != sources:
        raise ValueError("agent_lossless_codec_failure")
    selected = list(previous["seed_context_ids"]) if previous else selected_input
    block_records = _block_coverage(report, selected, sources)
    physical = physical_content(sources)
    earlier = physical_content(previous["sources"] if previous else [])
    row_delta = sorted({tuple(row) for row in physical["table_rows"]} -
                       {tuple(row) for row in earlier["table_rows"]})
    pack = {"display": shown, "display_sha256": base.digest(shown), "sources": sources,
        "model_display": compact, "model_display_sha256": base.digest(compact),
        "reference_tokens": tokens.count(compact), "original_display_reference_tokens": tokens.count(shown),
        "order": [source["source_id"] for source in sources], "seed_context_ids": selected,
        "seed_delivered_context_ids": [item["context_id"] for item in block_records if item["status"] != "omitted"],
        "parent_snapshot_sha256": previous["freeze_sha256"] if previous else None,
        "truncation": (detached(previous["truncation"]) if previous else []) + omissions,
        "admitted_bundles": admitted, "role_reuses": reuses,
        "request_delivery": [], "request_delivery_details": [],
        "representation": "clean_original_blocks_lossless_table_arrays_append_only",
        "semantic_support": None, "selected_block_coverage": block_records,
        "selected_count": len(selected),
        "fully_delivered_selected_count": sum(item["status"] == "full" for item in block_records),
        "partially_delivered_selected_count": sum(item["status"] == "partial" for item in block_records),
        "omitted_selected_count": sum(item["status"] == "omitted" for item in block_records),
        "physical_content": physical,
        "physical_content_delta": {"new_table_rows": [list(row) for row in row_delta],
            "new_paragraph_characters": physical["paragraph_characters"] - earlier["paragraph_characters"]},
        "allocation": {"R": r, "evidence_cap": evidence_tokens, "admission_cap": cap,
            "initial_supplement_reserve": reserve, "admission_policy": (
                "rerank_order_complete_primary_packets_then_optional" if previous is None
                else "report_order_complete_primary_packets_then_optional"),
            "display_order": "original_report_coordinates",
            "selection_unchanged_by_budget": True, "backfill": False,
            "redundant_optional_source_ids": optional_redundant}}
    pack["freeze_sha256"] = base.digest(base.canonical(pack))
    return pack
