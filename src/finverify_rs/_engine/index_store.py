"""Optional, disposable JSON indexes. This module never opens reports or vectors."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile


FORMAT = "finverify-exact-bm25-json-v1"
MAX_BYTES = 256 * 1024 * 1024


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_json_key")
        result[key] = value
    return result


def _constant(value):
    raise ValueError("nonfinite_json_number")


class IndexStore:
    """Identity-bound, checksum-verified blobs, atomically replaced per index.

    Bad or unavailable cache data is a reported miss, never an input fallback.
    Concurrent processes may build the same deterministic index; readers only
    observe complete old or new files. In-process singleflight lives upstream.
    """

    def __init__(self, directory):
        self.directory = Path(directory) if directory is not False else None

    def path(self, identity, kind):
        if kind not in ("parent", "child"):
            raise ValueError("invalid_persistent_index_kind")
        if self.directory is None:
            return None
        key = {"format": FORMAT, "kind": kind, "identity": identity}
        return self.directory / (_sha(_canonical(key)) + "." + kind + ".json")

    def load(self, identity, kind):
        path = self.path(identity, kind)
        if path is None:
            return None, "disabled"
        try:
            with path.open("rb") as handle:
                if os.fstat(handle.fileno()).st_size > MAX_BYTES:
                    return None, "oversize"
                raw = handle.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                return None, "oversize"
            value = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant)
            if not isinstance(value, dict) or set(value) != {
                    "format", "kind", "identity", "payload", "payload_sha256"}:
                return None, "invalid_envelope"
            if value["format"] != FORMAT:
                return None, "format_mismatch"
            if value["kind"] != kind or _canonical(value["identity"]) != _canonical(identity):
                return None, "identity_mismatch"
            if value["payload_sha256"] != _sha(_canonical(value["payload"])):
                return None, "checksum_mismatch"
            return value["payload"], "hit"
        except FileNotFoundError:
            return None, "absent"
        except (OSError, UnicodeError, ValueError, TypeError, RecursionError):
            return None, "invalid_json_or_unreadable"

    def save(self, identity, kind, payload):
        path = self.path(identity, kind)
        if path is None:
            return "disabled"
        value = {"format": FORMAT, "kind": kind, "identity": identity,
                 "payload": payload, "payload_sha256": _sha(_canonical(payload))}
        raw = (_canonical(value) + "\n").encode("utf-8")
        if len(raw) > MAX_BYTES:
            return "oversize"
        temporary = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent,
                                             prefix=".index-", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            temporary = None
            descriptor = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            return "written"
        except OSError:
            return "unavailable"
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
