"""Bounded offline report preparation; no service, credential or live launcher.

Only immutable report/index bytes are shared. Each lease owns an independent
ReportView, Retriever window cache, Candidate objects and tokenizer facade.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from pathlib import Path
import inspect
import math
import platform
import sys
import threading
import time
import unicodedata

import haystack
import numpy
import regex
import tokenizers
from haystack import Document

from finverify_rs.core.data import REPORTS, VECTORS, ReferenceTokens, Report, canonical, digest, frozen_data_manifest
import finverify_rs.core.data as core_data
import finverify_rs._engine.retrieval as retrieval_v9
import finverify_rs._engine.index_store as index_store
from finverify_rs._engine.retrieval import ExactBM25, MappedDense, Retriever
from finverify_rs._engine.index_store import IndexStore
from finverify_rs._engine.tokens import CachedReferenceTokens

DEFAULT_CACHE_DIR = core_data.PROJECT / ".cache" / "report_indexes"
CHILD_PARAMETERS = {"size": 768, "overlap": 96, "max_rows": 8}


def runtime_identity():
    """Bind cached segmentation/statistics to the actual loaded runtime."""
    return {"regex": regex.__version__, "tokenizers": tokenizers.__version__,
            "numpy": numpy.__version__, "haystack": haystack.__version__,
            "unicode_database": unicodedata.unidata_version,
            "python_implementation": platform.python_implementation(),
            "python_version": platform.python_version(), "python_build": sys.version,
            "python_cache_tag": sys.implementation.cache_tag, "byteorder": sys.byteorder}


class FrozenDict(dict):
    """JSON-compatible read-only dictionary; nested arrays become tuples."""
    def _immutable(self, *args, **kwargs):
        raise TypeError("immutable_prepared_report")
    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _immutable


def freeze(value):
    if isinstance(value, FrozenDict):
        return value
    if isinstance(value, dict):
        return FrozenDict({key: freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    return value


def thaw(value):
    """Fresh mutable sources per lease, preserving original list/dict types."""
    if isinstance(value, dict):
        return {key: thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw(item) for item in value]
    return value


@dataclass(frozen=True)
class DocumentSpec:
    id: str
    content: str
    meta: FrozenDict


@dataclass(frozen=True)
class PreparedBM25:
    docs: tuple
    postings: FrozenDict
    idf: FrozenDict
    avg: float

    @classmethod
    def build(cls, docs):
        core = ExactBM25(docs)
        return cls(tuple(DocumentSpec(d.id, d.content, freeze(d.meta)) for d in core.docs),
                   freeze(core.postings), freeze(core.idf), core.avg)

    def run(self, query, top_k=60):
        # The exact frozen implementation performs scoring and stable ordering;
        # it creates fresh Documents and mutable top-level metadata for callers.
        return ExactBM25.run(self, query, top_k)

    def payload(self):
        return {"docs": [{"id": d.id, "content": d.content, "meta": d.meta} for d in self.docs],
                "postings": self.postings, "idf": self.idf, "avg": self.avg}

    @classmethod
    def restore(cls, value, expected_docs):
        """Validate serialization without re-tokenizing the entire report."""
        if not isinstance(value, dict) or set(value) != {"docs", "postings", "idf", "avg"}:
            raise ValueError("invalid_index_schema")
        expected = [{"id": d.id, "content": d.content, "meta": d.meta} for d in expected_docs]
        if canonical(value["docs"]) != canonical(expected):
            raise ValueError("cached_document_projection_mismatch")
        postings, idf, avg = value["postings"], value["idf"], value["avg"]
        if (not isinstance(postings, dict) or not isinstance(idf, dict)
                or set(postings) != set(idf) or type(avg) not in (float, int)
                or not math.isfinite(avg) or avg <= 0):
            raise ValueError("invalid_cached_statistics")
        n, lengths, totals = len(expected), {}, {}
        for word, rows in postings.items():
            if not isinstance(word, str) or not word or not isinstance(rows, list) or not rows:
                raise ValueError("invalid_cached_postings")
            previous = -1
            for row in rows:
                if (not isinstance(row, list) or len(row) != 3
                        or any(type(item) is not int for item in row)):
                    raise ValueError("invalid_cached_posting")
                i, tf, length = row
                if not previous < i < n or not 0 < tf <= length:
                    raise ValueError("invalid_cached_posting_coordinates")
                if i in lengths and lengths[i] != length:
                    raise ValueError("inconsistent_cached_document_length")
                lengths[i] = length
                totals[i] = totals.get(i, 0) + tf
                previous = i
            if (type(idf[word]) not in (float, int) or not math.isfinite(idf[word])
                    or idf[word] != math.log(1 + (n - len(rows) + .5) / (len(rows) + .5))):
                raise ValueError("invalid_cached_idf")
        if totals != lengths or avg != ((sum(lengths.values()) / n if n else 1) or 1):
            raise ValueError("invalid_cached_average_length")
        return cls(tuple(DocumentSpec(d.id, d.content, freeze(d.meta)) for d in expected_docs),
                   freeze(postings), freeze(idf), avg)


@dataclass(frozen=True)
class ReportSnapshot:
    name: str
    sha256: str
    frozen_entry: FrozenDict
    data: FrozenDict
    contexts: FrozenDict
    order: tuple
    tables: FrozenDict
    source_signature: tuple
    parent: PreparedBM25
    source_identity_sha256: str
    persistent_identity: FrozenDict = field(default_factory=FrozenDict)


@dataclass(frozen=True)
class ChildSnapshot:
    index: PreparedBM25
    fragments: FrozenDict


@dataclass(frozen=True)
class WindowSnapshot:
    units: tuple
    index: PreparedBM25


@dataclass
class _Entry:
    key: tuple
    base: Future = field(default_factory=Future)
    child: Future | None = None
    dense: Future | None = None
    dense_norms: Future | None = None
    windows: OrderedDict = field(default_factory=OrderedDict)
    pins: int = 0
    phases: dict = field(default_factory=dict)
    deadline: float = math.inf
    stop_check: object = None


class TokenizerPool:
    """One verified native tokenizer per thread, reused across report jobs."""
    def __init__(self, factory=CachedReferenceTokens):
        self._factory, self._local = factory, threading.local()
        self._lock, self.loads, self.load_seconds = threading.Lock(), 0, 0.0

    def _get(self):
        if not hasattr(self._local, "tokens"):
            started = time.perf_counter()
            self._local.tokens = self._factory()
            elapsed = time.perf_counter() - started
            with self._lock:
                self.loads += 1
                self.load_seconds += elapsed
        return self._local.tokens

    def facade(self):
        self._get()
        return TokenizerFacade(self)


@dataclass(frozen=True)
class TokenizerFacade:
    _pool: TokenizerPool

    def count(self, text):
        return self._pool._get().count(text)

    def spans(self, text, size=768, overlap=96):
        return self._pool._get().spans(text, size, overlap)


class ReportView(Report):
    """Core report methods over a sealed snapshot; no mutable shared lazy state."""
    def __init__(self, cache, entry, snapshot):
        self._cache, self._entry = cache, entry
        self.name, self.sha256 = snapshot.name, snapshot.sha256
        self.frozen_entry, self.data = snapshot.frozen_entry, snapshot.data
        self.contexts, self.order, self.tables = snapshot.contexts, snapshot.order, snapshot.tables
        self.vector_dir = VECTORS
        self._vectors = None  # Only a temporary builder uses Report.dense below.

    def dense(self):
        return self._cache._dense(self._entry, self)

    def dense_norms(self):
        return self._cache._dense_norms(self._entry, self)


class CachedRetriever(Retriever):
    def __init__(self, cache, entry, snapshot, tokens, r, child=None):
        # Deliberately bypass the core constructor's unconditional child build.
        self.report = ReportView(cache, entry, snapshot)
        self.tokens, self.parent = tokens, snapshot.parent
        self.dense = MappedDense(self.report)
        self.fragments = child.fragments if child is not None else FrozenDict()
        self.child = child.index if child is not None else None
        self.window_cache = {}  # Always a fresh, mutable worker-local view.
        self._window_indexes = OrderedDict()
        self._window_lock = threading.RLock()
        self.r_condition = r

    def _window_data(self, cid):
        with self._window_lock:
            if cid not in self.window_cache:
                prepared = self.report._cache._window(self.report._entry, self, cid)
                self.window_cache[cid] = thaw(prepared.units)
                projection = tuple(unit["text"] for unit in self.window_cache[cid])
                self._window_indexes[cid] = projection, prepared.index
            return super()._window_data(cid)

    def retrieve(self, query, embedding, r):
        if r != self.r_condition:
            raise ValueError("prepared_retriever_R_condition_changed")
        return super().retrieve(query, embedding, r)


class PreparationLease:
    def __init__(self, cache, entry, retriever, diagnostics):
        self._cache, self._entry = cache, entry
        self.retriever, self.diagnostics = retriever, diagnostics
        self._closed = False

    def __enter__(self):
        return self.retriever

    def close(self):
        if not self._closed:
            self._closed = True
            self._cache._release(self._entry)

    def __exit__(self, *args):
        self.close()


class PreparationCache:
    def __init__(self, max_reports=8, token_factory=CachedReferenceTokens, *, cache_dir=DEFAULT_CACHE_DIR):
        if type(max_reports) is not int or not 1 <= max_reports <= 8:
            raise ValueError("cache_capacity_must_be_1_through_8")
        self.max_reports = max_reports
        self.tokens = TokenizerPool(token_factory)
        # Configured callables, partials and closures do not expose a verifiable
        # tokenizer identity. Keep injection useful without persisting their
        # potentially different segmentation under the same disk key.
        supported_factory = token_factory is CachedReferenceTokens or token_factory is ReferenceTokens
        self.store = IndexStore(cache_dir if supported_factory else False)
        self._persistent_disabled_reason = ("unsupported_token_factory" if not supported_factory
                                            else "explicitly_disabled" if cache_dir is False else None)
        source_files = {"preparation": Path(__file__), "retrieval": Path(retrieval_v9.__file__),
                        "data": Path(core_data.__file__), "store": Path(index_store.__file__)}
        try:
            factory_path = inspect.getsourcefile(token_factory) if supported_factory else None
        except (OSError, TypeError):
            factory_path = None
        if factory_path:
            source_files["token_factory"] = Path(factory_path)
        self._implementation_identity = {
            "source_sha256": {key: digest(path.read_bytes()) for key, path in source_files.items()},
            "tokenizer_sha256": ReferenceTokens.SHA256,
            "token_factory": {"module": getattr(token_factory, "__module__", ""),
                              "qualname": getattr(token_factory, "__qualname__", ""),
                              "declared_sha256": getattr(token_factory, "SHA256", None)},
            "child_parameters": CHILD_PARAMETERS,
            "runtime_versions": runtime_identity(),
        }
        self._condition = threading.Condition(threading.RLock())
        self._entries = OrderedDict()
        self._statistics = {"base_builds": 0, "child_builds": 0, "dense_builds": 0,
                            "dense_norm_builds": 0, "dense_norm_hits": 0,
                            "window_builds": 0, "window_hits": 0,
                            "window_evictions": 0, "window_uncached_builds": 0,
                            "base_hits": 0, "base_waiters": 0, "evictions": 0,
                            "peak_entries": 0, "persistent_parent_hits": 0,
                            "persistent_child_hits": 0, "persistent_misses": 0,
                            "persistent_writes": 0}

    @staticmethod
    def _signature(name):
        path = REPORTS / name
        if Path(name).name != name or path.resolve().parent != REPORTS.resolve():
            raise ValueError("report_outside_frozen_directory")
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def _key(self, name):
        expected = next((row for row in frozen_data_manifest()["reports"] if row["report"] == name), None)
        if expected is None:
            raise ValueError("report_outside_frozen_scope")
        return name, digest(canonical(expected)), digest(canonical(self._implementation_identity))

    def _persistent_identity(self, report):
        return {"report_name": report.name, "actual_report_sha256": report.sha256,
                "frozen_entry": report.frozen_entry, **self._implementation_identity}

    def _load(self, identity, kind, decode, entry, deadline, stop_check):
        self._check_wait(deadline, stop_check)
        started = time.perf_counter()
        payload, status = self.store.load(identity, kind) if identity else (None, "no_identity")
        result = None
        if payload is not None:
            try:
                result = decode(payload)
            except (ValueError, TypeError, KeyError, IndexError, OverflowError,
                    RecursionError, AttributeError):
                status = "invalid_payload"
        self._check_wait(deadline, stop_check)
        with self._condition:
            entry.phases[kind + "_persistent_load_seconds"] = time.perf_counter() - started
            entry.phases[kind + "_persistent_status"] = status
            if result is not None:
                self._statistics["persistent_" + kind + "_hits"] += 1
            elif status not in ("disabled", "no_identity"):
                self._statistics["persistent_misses"] += 1
        return result

    def _save(self, identity, kind, payload, entry, deadline, stop_check):
        self._check_wait(deadline, stop_check)
        started = time.perf_counter()
        status = self.store.save(identity, kind, payload) if identity else "no_identity"
        self._check_wait(deadline, stop_check)
        with self._condition:
            entry.phases[kind + "_persistent_save_seconds"] = time.perf_counter() - started
            entry.phases[kind + "_persistent_write_status"] = status
            self._statistics["persistent_writes"] += int(status == "written")

    @staticmethod
    def _check_wait(deadline, stop_check):
        if stop_check is not None:
            stop_check()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("preparation_cache_wait_timeout")
        return remaining

    def _wait_future(self, future, deadline, stop_check):
        while True:
            remaining = self._check_wait(deadline, stop_check)
            try:
                return future.result(timeout=min(.2, remaining))
            except FutureTimeout:
                if future.done():
                    return future.result()

    def prepare(self, name, r, *, timeout=900, stop_check=None):
        if (type(r) is not int or r not in (0, 1) or type(timeout) not in (float, int)
                or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("invalid_preparation_scope")
        started = time.perf_counter()
        deadline = time.monotonic() + timeout
        key = self._key(name)
        owner, entry = False, None
        with self._condition:
            while key not in self._entries and len(self._entries) >= self.max_reports:
                evictable = next((old for old, value in self._entries.items()
                                  if value.pins == 0 and value.base.done()), None)
                if evictable is not None:
                    del self._entries[evictable]
                    self._statistics["evictions"] += 1
                    break
                remaining = self._check_wait(deadline, stop_check)
                self._condition.wait(timeout=min(.2, remaining))
            if key not in self._entries:
                entry, owner = _Entry(key), True
                entry.deadline, entry.stop_check = deadline, stop_check
                self._entries[key] = entry
                self._statistics["peak_entries"] = max(self._statistics["peak_entries"], len(self._entries))
            else:
                entry = self._entries[key]
                self._statistics["base_hits"] += 1
                self._statistics["base_waiters"] += int(not entry.base.done())
                self._entries.move_to_end(key)
            entry.pins += 1
        try:
            tokens = self.tokens.facade()
            if owner:
                try:
                    snapshot = self._build_base(name, entry)
                    entry.base.set_result(snapshot)
                except BaseException as exc:
                    entry.base.set_exception(exc)
                    raise
            snapshot = self._wait_future(entry.base, deadline, stop_check)
            if self._signature(name) != snapshot.source_signature:
                raise ValueError("cached_report_source_signature_changed")
            child = self._child(entry, snapshot, tokens, deadline, stop_check) if r else None
            retriever = CachedRetriever(self, entry, snapshot, tokens, r, child)
            # Publish dense mapping before handing a view to concurrent users.
            self._dense(entry, retriever.report, deadline, stop_check)
            self._check_wait(deadline, stop_check)
            diagnostics = {"cache_key_sha256": digest(canonical(key)), "base_owner": owner,
                           "R": r, "setup_seconds": time.perf_counter() - started,
                           "report_sha256": snapshot.sha256,
                           "source_identity_sha256": snapshot.source_identity_sha256,
                           "child_prepared": child is not None,
                           "phases": dict(entry.phases)}
            return PreparationLease(self, entry, retriever, diagnostics)
        except BaseException as exc:
            if owner and not entry.base.done():
                entry.base.set_exception(exc)
            self._release(entry)
            raise

    def _build_base(self, name, entry):
        deadline, stop_check = entry.deadline, entry.stop_check
        self._check_wait(deadline, stop_check)
        start = time.perf_counter()
        signature = self._signature(name)
        report = Report(name)
        phases = {"report_read_hash_parse_seconds": time.perf_counter() - start}
        start = time.perf_counter()
        data = freeze(report.data)
        contexts = FrozenDict({str(row["id"]): row for row in data["context"]})
        tables = freeze(report.tables)
        source_identity = digest(canonical({"contexts": contexts, "tables": tables}))
        persistent_identity = self._persistent_identity(report)
        phases["seal_report_seconds"] = time.perf_counter() - start
        start = time.perf_counter()
        docs = [Document(id=cid, content=row["context"]) for cid, row in contexts.items() if row["context"].strip()]
        def decode(payload):
            if not isinstance(payload, dict) or set(payload) != {"index"}:
                raise ValueError("invalid_parent_cache_schema")
            return PreparedBM25.restore(payload["index"], docs)
        parent = self._load(persistent_identity, "parent", decode, entry, deadline, stop_check)
        built = parent is None
        if built:
            parent = PreparedBM25.build(docs)
            self._check_wait(deadline, stop_check)
            self._save(persistent_identity, "parent", {"index": parent.payload()},
                       entry, deadline, stop_check)
        phases["parent_bm25_seconds"] = time.perf_counter() - start
        if self._signature(name) != signature:
            raise ValueError("source_changed_during_preparation")
        snapshot = ReportSnapshot(name, report.sha256, freeze(report.frozen_entry), data,
                                  contexts, tuple(report.order), tables, signature, parent, source_identity,
                                  freeze(persistent_identity))
        with self._condition:
            entry.phases.update(phases)
            self._statistics["base_builds"] += int(built)
        return snapshot

    def _child(self, entry, snapshot, tokens, deadline, stop_check):
        with self._condition:
            owner = entry.child is None
            if owner:
                entry.child = Future()
            future = entry.child
        if owner:
            try:
                start = time.perf_counter()
                temporary = CachedRetriever(self, entry, snapshot, tokens, 0)
                def decode(payload):
                    if (not isinstance(payload, dict) or set(payload) != {"index", "fragments"}
                            or not isinstance(payload["fragments"], dict)
                            or set(payload["fragments"]) != set(snapshot.contexts)):
                        raise ValueError("invalid_child_cache_schema")
                    docs = []
                    for cid, units in payload["fragments"].items():
                        self._check_wait(deadline, stop_check)
                        if not isinstance(units, list):
                            raise ValueError("invalid_cached_fragments")
                        for index, source in enumerate(units):
                            if not isinstance(source, dict) or source.get("context_id") != cid:
                                raise ValueError("invalid_cached_source_context")
                            loc = source["locator"]
                            if "table_index" in loc:
                                expected = temporary.report.table_source(cid, loc["table_index"], loc["rows"])
                            else:
                                expected = temporary.report.paragraph(cid, loc["start"], loc["end"])
                            if canonical(expected) != canonical(source):
                                raise ValueError("cached_source_projection_mismatch")
                    # Restore original context insertion order, not JSON key order.
                    fragments = {cid: payload["fragments"][cid] for cid in snapshot.contexts}
                    for cid, units in fragments.items():
                        for index, source in enumerate(units):
                            docs.append(Document(id=f"{cid}/{index}", content=source["text"],
                                                 meta={"parent": cid, "source": source}))
                    return ChildSnapshot(PreparedBM25.restore(payload["index"], docs), freeze(fragments))
                child = self._load(snapshot.persistent_identity, "child", decode,
                                   entry, deadline, stop_check)
                if child is not None:
                    future.set_result(child)
                    return child
                fragments, docs = {}, []
                for cid in snapshot.contexts:
                    self._check_wait(deadline, stop_check)
                    units = freeze(temporary.units(cid, 768, 96, 8))
                    fragments[cid] = units
                    for index, source in enumerate(units):
                        docs.append(Document(id=f"{cid}/{index}", content=source["text"],
                                             meta={"parent": cid, "source": source}))
                units_seconds = time.perf_counter() - start
                start = time.perf_counter()
                child = ChildSnapshot(PreparedBM25.build(docs), freeze(fragments))
                self._save(snapshot.persistent_identity, "child",
                           {"index": child.index.payload(), "fragments": child.fragments},
                           entry, deadline, stop_check)
                with self._condition:
                    entry.phases.update(child_units_seconds=units_seconds,
                                        child_bm25_seconds=time.perf_counter() - start)
                    self._statistics["child_builds"] += 1
                future.set_result(child)
            except BaseException as exc:
                future.set_exception(exc)
                raise
        return self._wait_future(future, deadline, stop_check)

    def _dense(self, entry, view, deadline=None, stop_check=None):
        deadline = deadline if deadline is not None else time.monotonic() + 900
        with self._condition:
            owner = entry.dense is None
            if owner:
                entry.dense = Future()
            future = entry.dense
        if owner:
            try:
                started = time.perf_counter()
                # This private temporary view alone receives core's lazy writes.
                temporary = ReportView(self, entry, entry.base.result())
                vectors, ids = Report.dense(temporary)
                vectors.setflags(write=False)
                result = vectors, tuple(ids)
                with self._condition:
                    entry.phases["dense_map_seconds"] = time.perf_counter() - started
                    self._statistics["dense_builds"] += 1
                future.set_result(result)
            except BaseException as exc:
                future.set_exception(exc)
                raise
        return self._wait_future(future, deadline, stop_check)

    def _dense_norms(self, entry, view):
        deadline = time.monotonic() + 900
        with self._condition:
            owner = entry.dense_norms is None
            if owner:
                entry.dense_norms = Future()
            else:
                self._statistics["dense_norm_hits"] += 1
            future = entry.dense_norms
        if owner:
            try:
                started = time.perf_counter()
                vectors, _ = self._dense(entry, view, deadline)
                # Identical float32 reduction and validation, computed once for
                # this entry's verified read-only mapping; no normalization or
                # changed matmul/division/argsort in query scoring.
                norms = numpy.sqrt(numpy.einsum("ij,ij->i", vectors, vectors))
                if not numpy.isfinite(norms).all() or (norms == 0).any():
                    raise ValueError("invalid loaded report vector norms")
                # Immutable bytes backing also prevents callers re-enabling
                # writes with setflags, unlike an owning ndarray's flag alone.
                norms = numpy.frombuffer(norms.tobytes(), dtype=norms.dtype)
                with self._condition:
                    entry.phases["dense_norm_seconds"] = time.perf_counter() - started
                    self._statistics["dense_norm_builds"] += 1
                future.set_result(norms)
            except BaseException as exc:
                future.set_exception(exc)
                with self._condition:
                    if entry.dense_norms is future:
                        entry.dense_norms = None
                raise
        return self._wait_future(future, deadline, None)

    def _window(self, entry, retriever, cid):
        deadline = time.monotonic() + 900
        cached = True
        with self._condition:
            future = entry.windows.get(cid)
            owner = future is None
            if owner:
                if len(entry.windows) >= 64:
                    evictable = next((key for key, value in entry.windows.items() if value.done()), None)
                    if evictable is not None:
                        del entry.windows[evictable]
                        self._statistics["window_evictions"] += 1
                    else:
                        # Never grow past the bound or block behind unrelated
                        # contexts. Uncached computation has identical results.
                        cached = False
                future = Future()
                if cached:
                    entry.windows[cid] = future
            else:
                entry.windows.move_to_end(cid)
                self._statistics["window_hits"] += 1
        if owner:
            try:
                units = retriever.units(cid, 1024, 128)
                docs = [Document(id=str(i), content=unit["text"]) for i, unit in enumerate(units)]
                result = WindowSnapshot(freeze(units), PreparedBM25.build(docs))
                with self._condition:
                    self._statistics["window_builds"] += 1
                    self._statistics["window_uncached_builds"] += int(not cached)
                future.set_result(result)
            except BaseException as exc:
                future.set_exception(exc)
                with self._condition:
                    if entry.windows.get(cid) is future:
                        del entry.windows[cid]
                raise
        return self._wait_future(future, deadline, None)

    def _release(self, entry):
        with self._condition:
            if entry.pins <= 0:
                raise RuntimeError("preparation_lease_pin_underflow")
            entry.pins -= 1
            self._condition.notify_all()

    def snapshot(self):
        with self._condition:
            return {**self._statistics, "entries": len(self._entries), "capacity": self.max_reports,
                    "persistent_disabled_reason": self._persistent_disabled_reason,
                    "active_leases": sum(entry.pins for entry in self._entries.values()),
                    "tokenizer_loads": self.tokens.loads,
                    "tokenizer_load_seconds": self.tokens.load_seconds,
                    "entries_status": [{"key_sha256": digest(canonical(key)), "pins": entry.pins,
                                        "base_ready": entry.base.done(),
                                        "child_created": entry.child is not None,
                                        "dense_created": entry.dense is not None,
                                        "dense_norm_created": entry.dense_norms is not None,
                                        "window_entries": len(entry.windows)}
                                       for key, entry in self._entries.items()]}
