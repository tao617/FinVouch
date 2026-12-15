from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from bs4 import BeautifulSoup
from tokenizers import Tokenizer

import os
ROOT = Path(__file__).resolve().parents[1]
_checkout = Path(__file__).resolve().parents[3]
PROJECT = Path(os.environ.get("FINVERIFY_PROJECT_DIR", _checkout if (_checkout / "pyproject.toml").is_file() else Path.cwd())).resolve()
DATA = Path(os.environ.get("FINVERIFY_DATA_DIR", PROJECT / "data")).resolve()
DESIGN = ROOT / "resources/contracts"
TASKS = DATA / "tasks.jsonl"
DEV = DATA / "fixed100.jsonl"
REPORTS = DATA / "reports"
VECTORS = DATA / "vectors"


def digest(value: bytes | str) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


@lru_cache(maxsize=1)
def frozen_data_manifest():
    filename = os.environ.get("FINVERIFY_MANIFEST", "manifest.json")
    if Path(filename).name != filename:
        raise ValueError("manifest_must_be_a_filename")
    manifest = json.loads((DATA / filename).read_text())
    for name in ("primary", "fixed_mechanism_panel"):
        manifest[name]["path"] = str(DATA / manifest[name]["path"])
    return manifest


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic replace keeps recovery artifacts complete.
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


@dataclass(frozen=True)
class Task:
    opaque_id: str
    statement: str
    report: str


def load_tasks(path: Path = DEV, limit: int | None = None) -> list[Task]:
    manifest = frozen_data_manifest()
    entry = next((manifest[k] for k in ("primary", "fixed_mechanism_panel")
                  if Path(manifest[k]["path"]).resolve() == path.resolve()), None)
    if entry is None:
        raise ValueError("task path is outside frozen allowlist")
    raw = path.read_bytes()
    if digest(raw) != entry["sha256"]:
        raise ValueError("task snapshot mismatch")
    return _task_projection(raw.decode(), limit)


def _task_projection(text, limit=None):
    """Pure allowlist projection; production reads go through load_tasks identity gate."""
    result = []
    for line in text.splitlines():
        row = json.loads(line)
        # Explicit allowlist: all evaluation fields and meaningful IDs are discarded.
        statement, report = row["statement"], row["report"]
        if not isinstance(statement, str) or not statement or Path(report).name != report:
            raise ValueError("invalid task")
        result.append(Task(digest(canonical([statement, report]))[:20], statement, report))
    return result[:limit]


class ReferenceTokens:
    SHA256 = "c8bd2f5eac9761aa0dd0c85f8069c9f330ebce9a50098f5630780a5f80aea883"

    def __init__(self):
        path = DATA / "reference_tokenizer/tokenizer.json"
        if digest(path.read_bytes()) != self.SHA256:
            raise ValueError("reference tokenizer identity mismatch")
        self.tokenizer = Tokenizer.from_file(str(path))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=True).ids)

    def spans(self, text: str, size=768, overlap=96):
        # One special token is included by count(); reserve it in each emitted window.
        if type(size) is not int or type(overlap) is not int or size <= 1 or not 0 <= overlap < size - 1:
            raise ValueError("invalid token window parameters")
        size -= 1
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        offsets = encoded.offsets
        start = 0
        while start < len(offsets):
            end = min(start + size, len(offsets))
            a, b = offsets[start][0], offsets[end - 1][1]
            # Prefer a sentence/newline boundary in the final quarter of a window.
            if end < len(offsets):
                tail_start = offsets[start + max(1, (end - start) * 3 // 4)][0]
                matches = list(re.finditer(r"\n|[.!?]\s+", text[tail_start:b]))
                if matches:
                    b = tail_start + matches[-1].end()
                    while end > start + 1 and offsets[end - 1][1] > b:
                        end -= 1
                    b = offsets[end - 1][1]
            while self.count(text[a:b]) > size + 1 and end > start + 1:
                end -= 1
                b = offsets[end - 1][1]
            if self.count(text[a:b]) > size + 1:
                raise ValueError("token boundary cannot fit complete original character")
            yield a, b
            if end == len(offsets):
                break
            start = max(start + 1, end - overlap)


class Report:
    def __init__(self, name: str):
        if Path(name).name != name:
            raise ValueError("report path outside allowed directory")
        # Check membership and identity before JSON/HTML parsing, not after it.
        self.frozen_entry = next((x for x in frozen_data_manifest()["reports"] if x["report"] == name), None)
        if self.frozen_entry is None:
            raise ValueError("report outside frozen task scope")
        self.name = name
        path = REPORTS / name
        if path.resolve().parent != REPORTS.resolve():
            raise ValueError("report symlink outside allowed directory")
        raw = path.read_bytes()
        self.sha256 = digest(raw)
        if self.sha256 != self.frozen_entry["sha256"]:
            raise ValueError("report snapshot mismatch")
        # Verify the release bytes above. Original source IDs use the input
        # file digest from before equivalent Unicode escaping in the archive.
        self.sha256 = self.frozen_entry["source_sha256"]
        self.vector_dir = VECTORS
        self._initialize(raw)

    def _initialize(self, raw):
        self.data = json.loads(raw)
        self.contexts = {str(c["id"]): c for c in self.data["context"]}
        self.order = list(self.contexts)
        self._vectors = None
        self.tables = {}
        html_index = 0
        for cid, ctx in self.contexts.items():
            if ctx["type"] != "table":
                continue
            html = self.data["html_tables"][html_index]
            soup = BeautifulSoup(html, "html.parser")
            physical = []
            for ti, table in enumerate(soup.find_all("table")):
                rows, occupied = [], {}
                for ri, tr in enumerate(table.find_all("tr")):
                    if tr.find_parent("table") is not table:
                        continue
                    cells, col = [], 0
                    for ci, cell in enumerate(tr.find_all(["td", "th"], recursive=False)):
                        while (ri, col) in occupied:
                            col += 1
                        rs, cs = int(cell.get("rowspan", 1)), int(cell.get("colspan", 1))
                        original = cell.get_text()  # No numerical or semantic normalization.
                        cells.append({"cell_id": f"h{html_index}.t{ti}.r{ri}.c{ci}",
                                      "row": ri, "column": col, "rowspan": rs, "colspan": cs,
                                      "text": original, "tag": cell.name,
                                      "attributes": {k: cell.get(k) for k in ("id", "headers", "scope") if cell.has_attr(k)}})
                        for r in range(ri, ri + rs):
                            for c in range(col, col + cs):
                                occupied[r, c] = True
                        col += cs
                    rows.append({"row": ri, "cells": cells,
                                 "explicit_header": bool(tr.find("th") or tr.find_parent("thead"))})
                physical.append({"html_entry": html_index, "table_index": ti, "rows": rows})
            self.tables[cid] = physical
            html_index += 1
        if html_index != len(self.data["html_tables"]):
            raise ValueError("table context/HTML count mismatch")

    def dense(self):
        if self._vectors is None:
            stem = Path(self.name).stem
            metadata_path = self.vector_dir / (stem + ".dense.json")
            if metadata_path.resolve().parent != self.vector_dir.resolve():
                raise ValueError("metadata symlink outside allowed directory")
            raw = metadata_path.read_bytes()
            if digest(raw) != self.frozen_entry["parent_dense"]["metadata_file_sha256"]:
                raise ValueError("frozen vector metadata identity mismatch")
            meta = json.loads(raw)
            ordered_ids = meta["vectors"]["context_ids"]
            if digest(canonical(ordered_ids)) != self.frozen_entry["parent_dense"]["context_ids_sha256"]:
                raise ValueError("frozen vector ordered mapping mismatch")
            ids = list(map(str, ordered_ids))
            if meta["metadata"]["dimension"] != 4096 or meta["vectors"]["dtype"] != "float32-le":
                raise ValueError("vector format mismatch")
            expected = {cid for cid, c in self.contexts.items() if c["context"].strip()}
            if len(set(ids)) != len(ids) or set(ids) != expected:
                raise ValueError("context/vector mapping mismatch")
            path = self.vector_dir / meta["vectors"]["file"]
            if path.resolve().parent != self.vector_dir.resolve() or path.stat().st_size != len(ids) * 4096 * 4:
                raise ValueError("vector file size/path mismatch")
            self._vectors = np.memmap(path, dtype="<f4", mode="r", shape=(len(ids), 4096))
            self.vector_ids = ids
        return self._vectors, self.vector_ids

    def paragraph(self, cid, start, end, role="body"):
        if cid not in self.contexts:
            raise ValueError("invalid context coordinate")
        text = self.contexts[cid]["context"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
            raise ValueError("invalid original character span")
        return self.source(cid, text[start:end], {"context_id": cid, "start": start, "end": end}, role)

    def source(self, cid, text, locator, role="body"):
        identity = canonical([self.sha256, cid, locator, text])
        result = {"source_id": "s-" + digest(identity)[:24], "report": self.name,
                  "report_sha256": self.sha256, "context_id": cid,
                  "locator": locator, "text": text, "role": role}
        return result

    def table_source(self, cid, ti, indices):
        if cid not in self.tables or type(ti) is not int or not 0 <= ti < len(self.tables[cid]):
            raise ValueError("invalid physical table coordinate")
        table = self.tables[cid][ti]
        available = {r["row"] for r in table["rows"]}
        if not indices or len(indices) != len(set(indices)) or any(type(i) is not int or i not in available for i in indices):
            raise ValueError("invalid physical row coordinate")
        selected = [r for r in table["rows"] if r["row"] in indices]
        cells = [c for r in selected for c in r["cells"]]
        # Cell records are the displayed physical representation; retain empty cells and spans.
        # Store one reversible representation; do not repeat the same cells in a text field.
        text = "\n".join(canonical(r) for r in selected)
        locator = {"context_id": cid, "context_span": None, "html_entry": table["html_entry"],
                   "table_index": ti, "rows": [r["row"] for r in selected]}
        # The cells field is removed at freeze; calculator reconstructs cells from displayed text.
        return self.source(cid, text, locator)

    def verify_source(self, source):
        if source["report"] != self.name or source["report_sha256"] != self.sha256:
            return False
        loc = source["locator"]
        if "table_index" in loc:
            expected = self.table_source(source["context_id"], loc["table_index"], loc["rows"])
        else:
            expected = self.paragraph(source["context_id"], loc["start"], loc["end"])
        return expected["text"] == source["text"] and expected["source_id"] == source["source_id"] and "cells" not in source


def displayed_cells(source):
    """Derive calculator cell visibility solely from the frozen displayed row representation."""
    if "table_index" not in source["locator"]:
        return []
    rows = [json.loads(line) for line in source["text"].splitlines()]
    return [cell for row in rows for cell in row["cells"]]
