"""Read explicit row and column bindings for numeric cells in delivered tables."""

from collections import defaultdict
from datetime import date
from itertools import combinations
import json
import re


_MONTHS = (
    "January February March April May June July August September October November December"
).split()
_DATE = rf"(?:{'|'.join(_MONTHS)}) \d{{1,2}}, *\d{{4}}|\d{{4}}-\d{{2}}-\d{{2}}"
_DURATION = r"(?:(?:three|six|nine|twelve|3|6|9|12) months?|(?:fiscal )?years?) ended"
_PERIOD_PREFIX = rf"as of|{_DURATION}"
_PERIOD = re.compile(rf"(?:(?P<prefix>{_PERIOD_PREFIX}) )?(?P<date>{_DATE})", re.I)
_UNIT = re.compile(
    r"\(?\s*(?:(?:\$|USD|Dollars|Amounts)\s*)?(?:in\s+)?(?:thousands|millions|billions)\s*\)?", re.I
)


_YEAR = re.compile(r"(?:19|20)\d{2}")
_VALUE = re.compile(r"\(?\s*[$€£]?\s*[+−-]?\s*\d+(?:,\d{3})*(?:\.\d+)?\s*\)?\s*%?")
_CAPTION_UNIT = re.compile(r"(\([^()\n]+\))\s*[:.]?\s*$")
_NON_MONEY = re.compile(r"\b(?:per share|shares|percent|basis points|ratios?)\b", re.I)


def _period_key(text):
    match = _PERIOD.fullmatch(text)
    if not match:
        return None
    raw_date = match["date"]
    try:
        if "-" in raw_date:
            day = date.fromisoformat(raw_date)
        else:
            month, day, year = raw_date.replace(",", " ").split()
            day = date(int(year), _MONTHS.index(month.title()) + 1, int(day))
    except ValueError:
        return None
    return (match["prefix"] or "").lower(), day


def _text(cell):
    return " ".join(cell["text"].replace("\u200b", "").split())


def _covers(header, cell):
    return (header["column"] <= cell["column"]
            and cell["column"] + cell["colspan"] <= header["column"] + header["colspan"])



def _nonempty(row):
    return [cell for cell in row["cells"] if _text(cell)]


def _numeric(text):
    return bool(_VALUE.fullmatch(text) and (text.startswith("(") == (")" in text)))


def _dated(cell):
    text = _text(cell)
    return bool(_period_key(text) or _YEAR.fullmatch(text))


def _body(cells):
    if len(cells) < 2:
        return False
    first = _text(cells[0])
    if _dated(cells[0]) or _UNIT.fullmatch(first) or _numeric(first) or first in ("$", "€", "£"):
        return False
    if first.casefold() in ("year", "fiscal year") and all(_dated(cell) for cell in cells[1:]):
        return False
    return any(_numeric(_text(cell)) for cell in cells[1:])


def _caption_unit(source, siblings, report):
    cid = source["context_id"]
    if len(report.tables[cid]) != 1:
        return None
    for part in siblings:
        locator = part["locator"]
        if locator.get("start") != 0:
            continue
        match = _CAPTION_UNIT.search(part["text"])
        if match and _UNIT.fullmatch(match[1]):
            return match[1]
    return None


def _heading_path(cell, header_rows, row_label, header_by_id):
    ids = cell.get("attributes", {}).get("headers", ())
    if isinstance(ids, str):
        ids = ids.split()
    if ids:
        row_id = row_label.get("attributes", {}).get("id")
        explicit = [identity for identity in ids if identity != row_id]
        if any(len(header_by_id.get(identity, ())) != 1 for identity in explicit):
            return None
        headings = [header_by_id[identity][0] for identity in dict.fromkeys(explicit)]
        return sorted(headings, key=lambda heading: (heading["row"], heading["column"]))
    return [heading for row in header_rows for heading in row if _covers(heading, cell)]


def _bindings(source, siblings, report, visible):
    locator = source["locator"]
    table = report.tables[source["context_id"]][locator["table_index"]]
    rows = [_nonempty(row) for row in table["rows"]]
    start = next((i for i, cells in enumerate(rows) if _body(cells)), len(rows))
    if start == len(rows):
        return {}
    headers = rows[:start]
    if not any(sum(map(_dated, row)) >= 2 for row in headers):
        return {}
    stub = rows[start][0]["column"]
    units = [cell for row in headers for cell in row if _UNIT.fullmatch(_text(cell))]
    shared_units = [cell for cell in units if cell["column"] <= stub]
    caption_unit = _caption_unit(source, siblings, report)
    header_by_id = defaultdict(list)
    for row in headers:
        for cell in row:
            if identity := cell.get("attributes", {}).get("id"):
                header_by_id[identity].append(cell)
    last_period_row = max(i for i, row in enumerate(headers) if sum(map(_dated, row)) >= 2)
    section = next((row[0] for row in reversed(headers[last_period_row + 1:])
                    if len(row) == 1 and row[0]["column"] == stub
                    and row[0] not in units and not _dated(row[0])), None)
    result = {}
    for cells in rows[start:]:
        if not cells:
            continue
        label, *values = cells
        if not _body(cells):
            # A later date band or unit declaration could replace the first
            # header hierarchy. A plain stub section has no such effect.
            if any(_dated(cell) or _UNIT.fullmatch(_text(cell)) for cell in cells):
                break
            if not values and label["column"] == stub:
                section = label
            continue
        if label["cell_id"] not in visible or (section is not None and section["cell_id"] not in visible):
            continue
        for index, value in enumerate(values):
            if (value["cell_id"] not in visible or not _numeric(_text(value))
                    or label["column"] + label["colspan"] > value["column"]):
                continue
            chain = _heading_path(value, headers, label, header_by_id)
            if not chain or not any(map(_dated, chain)):
                continue
            if any(cell["cell_id"] not in visible for cell in chain):
                continue
            path = [cell for cell in chain if cell not in units]
            if any(not (_covers(left, right) or _covers(right, left)) for left, right in combinations(path, 2)):
                continue
            cell_units = [cell for cell in chain if cell in units] or shared_units
            facts = {"value": value["text"], "row_label": _text(label), "column_headers": [_text(cell) for cell in path]}
            if section is not None:
                facts["row_group"] = _text(section)
            next_cell = values[index + 1] if index + 1 < len(values) else None
            if (_text(value).endswith("%") or (next_cell is not None and _text(next_cell) == "%"
                    and next_cell["column"] == value["column"] + value["colspan"]
                    and next_cell["cell_id"] in visible)):
                facts["unit"] = "%"
            elif not _NON_MONEY.search(" ".join([_text(label), *facts["column_headers"]])):
                if len(cell_units) == 1 and cell_units[0]["cell_id"] in visible:
                    facts["unit"] = _text(cell_units[0])
                elif not units and caption_unit:
                    facts["unit"] = caption_unit
            result[value["cell_id"]] = facts
    return result


def _bound_sources(display, report):
    document = json.loads(display)
    positions = {column: i for i, column in enumerate(document["cell_columns"])}
    source_groups = defaultdict(list)
    for source in document["sources"]:
        source_groups[source["context_id"]].append(source)
    return document, positions, source_groups


def _bound_rows(document, positions, source_groups, report, selected_sources):
    for source in document["sources"]:
        if source["source_id"] in selected_sources and "physical_rows" in source:
            rows = [{cell[positions["cell_id"]]: cell for cell in row}
                    for _, _, row in source["physical_rows"]]
            by_id = {identity: cell for row in rows for identity, cell in row.items()}
            facts = _bindings(source, source_groups[source["context_id"]], report, by_id)
            yield source["source_id"], rows, by_id, facts


def bound_value_rows(display, report, selected_sources):
    """Yield visible numeric cells grouped by their original physical row."""
    for source_id, rows, _, facts in _bound_rows(*_bound_sources(display, report), report, selected_sources):
        for row in rows:
            values = {identity: facts[identity] for identity in row if identity in facts}
            if values:
                yield source_id, values
