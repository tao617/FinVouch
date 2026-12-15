"""Compare decisive model references against alternative visible table coordinates."""

from fractions import Fraction
import re

from . import references
from .semantic_tables import _PERIOD, _period_key, bound_value_rows


_WORDS = re.compile(r"\w+")
_MONEY = re.compile(r"(?<![-−(])\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*(thousand|million|billion)\b", re.I)
_SCALES = {"thousand": 1000, "million": 1000000, "billion": 1000000000}
_SELECTOR = ("source_id", "cell_id", "start", "end", "quote")


def _words(text):
    return " " + " ".join(_WORDS.findall(text.casefold())) + " "


def _selectors(candidate, computation):
    alignment = candidate.get("alignment")
    if isinstance(alignment, dict):
        for field in alignment.values():
            if isinstance(field, dict) and isinstance(field.get("references"), list):
                yield from field["references"]
    calculations = candidate.get("calculations")
    if not isinstance(calculations, list) or not calculations:
        return
    for output in references.successful_outputs(computation):
        if not any(isinstance(item, dict) and item.get("id") == output["id"]
                   and item.get("value") == output["value"] for item in calculations):
            continue
        for node in [output, *output.get("dependency_nodes", [])]:
            for source in node.get("sources", []):
                ref = source["ref"]
                yield {**ref, **({"quote": source["raw_text"]} if "raw_text" in source else {})}


def _exact_ref(source_id, cell_id, raw):
    return {"source_id": source_id, "cell_id": cell_id, "quote": raw, "start": 0, "end": len(raw)}


def _selected_cells(selectors, cells, originals):
    for item in selectors:
        if not isinstance(item, dict):
            continue
        sid, cid = item.get("source_id"), item.get("cell_id")
        if not isinstance(sid, str) or not isinstance(cid, str) or (sid, cid) not in cells:
            continue
        raw = cells[sid, cid]["value"]
        selector = {key: item[key] for key in _SELECTOR if key in item}
        if "quote" not in selector:
            start, end = selector.get("start", 0), selector.get("end", len(raw))
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(raw):
                continue
            selector["quote"] = raw[start:end]
        located = references._locate_reference(selector, originals)
        if located and any(character.isdecimal() for character in located["quote"]):
            yield sid, cid


def _amount_anchor(candidate, statement, cells, cited_sources):
    """A source-only citation can anchor one explicit, exactly scaled amount."""
    if candidate.get("label") != "entailed" or statement.count("$") != 1:
        return None
    amount = _MONEY.search(statement)
    if len(cited_sources) != 1 or amount is None:
        return None
    sid, = cited_sources
    claim = Fraction(amount[1].replace(",", "")) * _SCALES[amount[2].casefold()]
    matched = []
    for key, cell in cells.items():
        if key[0] != sid:
            continue
        scale = next((factor for word, factor in _SCALES.items()
                      if word + "s" in cell.get("unit", "").casefold()), None)
        value = cell["value"].strip().replace(",", "")
        if scale and re.fullmatch(r"\$?\s*\d+(?:\.\d+)?", value):
            if Fraction(value.lstrip("$").strip()) * scale == claim:
                matched.append(key)
    return matched[0] if len(matched) == 1 else None


def coordinate_observations(statement, pack, computation, candidate, report):
    """Report two original cells when one sibling fits the literal headings."""
    claim_dates = [_period_key(match["date"]) for match in _PERIOD.finditer(statement)]
    if len(claim_dates) != 1 or claim_dates[0] is None:
        return []
    selectors = list(_selectors(candidate, computation))
    originals = {source["source_id"]: source for source in references._sources(pack)}
    cited = candidate.get("evidence_ids")
    cited_sources = {sid for sid in cited if isinstance(sid, str) and sid in originals} if isinstance(cited, list) else set()
    alignment = candidate.get("alignment")
    inline_source = alignment.get("evidence_id") if isinstance(alignment, dict) else None
    if isinstance(inline_source, str) and inline_source in originals:
        cited_sources.add(inline_source)
    selected_sources = {item["source_id"] for item in selectors if isinstance(item, dict)
                        and isinstance(item.get("source_id"), str)}
    selected_sources.update(cited_sources)
    if not selected_sources:
        return []

    rows = list(bound_value_rows(pack["model_display"], report, selected_sources))
    cells = {(sid, cid): cell for sid, row in rows for cid, cell in row.items()}
    selected = set(_selected_cells(selectors, cells, originals))
    selection_basis = "model_cell_reference"
    if not selected and (anchor := _amount_anchor(candidate, statement, cells, cited_sources)):
        selected.add(anchor)
        selection_basis = "claim_amount_in_cited_source"
    if not selected:
        return []

    # A single date in a comparative claim can still need two periods.
    if re.search(r"\b(?:increase[ds]?|decrease[ds]?|growth|change[ds]?|compared|versus|relative to|prior year)\b",
                 statement, re.I):
        return []

    claim_words = _words(statement)
    results = []
    for sid, row in rows:
        picked = [cid for cid in row if (sid, cid) in selected]
        if len(picked) != 1 or _words(row[picked[0]]["row_label"]) not in claim_words:
            continue
        chosen = picked[0]
        # All literal headings mentioned by the claim must fit the same cell.
        # A repeated date is useful only when another stated heading resolves it.
        headings = {cid: {_words(header) for header in cell["column_headers"]}
                    for cid, cell in row.items()}
        stated = {header for path in headings.values() for header in path if header in claim_words}
        targets = [cid for cid, path in headings.items() if stated <= path]
        if (len(targets) != 1 or chosen == targets[0]
                or not any(_period_key(header) == claim_dates[0]
                           for header in row[targets[0]]["column_headers"])):
            continue
        target = targets[0]
        if row[chosen]["value"].strip() == row[target]["value"].strip():
            continue
        picked_path = " / ".join(row[chosen]["column_headers"])
        target_path = " / ".join(row[target]["column_headers"])
        picked_value, target_value = (row[cid]["value"].strip() for cid in (chosen, target))
        description = (f'{row[chosen]["row_label"]}: {picked_value} in "{picked_path}"; '
                       f'{target_value} in "{target_path}".')
        refs = [_exact_ref(sid, cid, row[cid]["value"]) for cid in (chosen, target)]
        located = [references._locate_reference(ref, originals) for ref in refs]
        if all(located) and len(description) <= references.MAX_DESCRIPTION_CHARS:
            missing = [header for header in row[target]["column_headers"]
                       if _words(header) in stated - headings[chosen]]
            period = any(_period_key(header) or re.search(r"\bended\b", header, re.I)
                         for header in missing)
            results.append({"type": "different_table_column", "dimension": "period" if period else "metric",
                            "description": description, "references": located,
                            "selection_basis": selection_basis})
    return results[:2]


def _delivery(gap, request, visible, link_basis):
    ids = [sid for sid in request.get("new_delivered_source_ids", []) if sid in visible]
    if not ids:
        return None
    return {"gap_id": gap["gap_id"], "request_id": request["request_id"], "dimension": gap["dimension"],
            "new_source_ids": ids[:3], "link_basis": link_basis}


def _inferred_delivery(step, requests, pending, visible):
    # Recover only a single missing link backed by a literal model constraint.
    # Use the action recorded for that turn so a later update cannot erase it.
    gaps = [gap for gap in pending.values() if any(
        event["step"] == step
        and event.get("action_state", gap["action_state"]) == "missing_source"
        for event in gap["history"])]
    if len(gaps) != 1 or len(requests) != 1:
        return None
    gap, request = gaps[0], requests[0]
    field = gap["dimension"]
    if field not in ("entity", "metric", "period"):
        return None
    delivery = _delivery(gap, request, visible, "literal_request_constraint")
    if not delivery:
        return None
    claim = gap["origin"].get("claim", "")
    constraint = request["target"].get("constraints", {}).get(field, "")
    normalized = _words(constraint)
    if len(normalized.strip()) < 3 or normalized not in _words(claim):
        return None
    return delivery


def _linked_delivery(state, visible):
    state = state or {}
    pending = {gap["gap_id"]: gap for gap in state.get("gaps", []) if gap.get("pending")}
    transports = state.get("request_transport", [])
    if not pending or not transports:
        return []
    edges = state.get("request_flow", [])
    latest_step_by_gap = {}
    deliveries = []
    for step in sorted({item["step"] for item in transports}, reverse=True):
        explicit = [edge for edge in edges if edge["step"] == step]
        if explicit:
            for edge in explicit:
                gap_id = edge["gap_id"]
                if gap_id not in pending or latest_step_by_gap.get(gap_id, step) != step:
                    continue
                delivery = _delivery(pending[gap_id], edge, visible, "model_request_link")
                if delivery:
                    latest_step_by_gap[gap_id] = step
                    deliveries.append(delivery)
        else:
            requests = [item for item in transports if item["step"] == step]
            delivery = _inferred_delivery(step, requests, pending, visible)
            if delivery and delivery["gap_id"] not in latest_step_by_gap:
                latest_step_by_gap[delivery["gap_id"]] = step
                deliveries.append(delivery)
    return deliveries


def feedback(pack, history, state):
    """Return current coordinates and all visible deliveries from each pending gap's latest valid step."""
    latest = history[-1].get("_program", {}) if history else {}
    visible = {source["source_id"] for source in pack["sources"]}
    observations = [item for item in latest.get("coordinate_observations", [])
                    if all(ref["source_id"] in visible for ref in item["references"])]
    delivered = _linked_delivery(state, visible)
    result = {}
    if observations:
        result["table_coordinate_observations"] = observations
    if delivered:
        result["linked_original_evidence"] = delivered
    return result
