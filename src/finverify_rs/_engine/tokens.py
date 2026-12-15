"""Bounded, exact token counts for the verified reference tokenizer.

The factory is intentionally zero-argument compatible with TokenizerPool.  Each
thread receives its own tokenizer and cache; there is no shared cache or disk
state.  Only complete input strings and integer counts are retained.  In
particular, concatenated strings are encoded as a whole, never estimated by
adding counts for their pieces.
"""
from __future__ import annotations

from collections import OrderedDict
import sys
import threading

from finverify_rs.core.data import ReferenceTokens


class _FixedEncoder:
    """Expose encoding, without exposing mutable tokenizer configuration."""

    __slots__ = ("_native", "_lock", "_statistics")

    def __init__(self, native, lock, statistics):
        self._native, self._lock, self._statistics = native, lock, statistics

    def encode(self, text, *, add_special_tokens=True):
        with self._lock:
            # This includes the offset-only encode performed by inherited spans.
            self._statistics["encodes"] += 1
            # The singleton batch path releases the GIL during native encoding.
            # Encode the same complete string with the same special-token flag;
            # do not split text, estimate counts, or change cache/budget order.
            return self._native.encode_batch(
                [text], add_special_tokens=add_special_tokens)[0]


class CachedReferenceTokens(ReferenceTokens):
    """ReferenceTokens with an exact whole-string LRU count cache.

    SHA verification, truncation/padding settings, special tokens and the spans
    algorithm all come from ReferenceTokens.  A read-only encoding view prevents
    callers from changing the native tokenizer configuration underneath cached
    counts.  A lock also keeps a deliberately shared instance safe, although the
    normal integration creates one instance per thread through TokenizerPool.

    max_bytes bounds the sum of sys.getsizeof(text) for retained keys, including
    Python's Unicode string storage/header and any UTF-8 storage populated during
    encoding.  max_chars independently bounds code points.  Container and integer overhead is bounded by max_entries, but these
    limits do not claim to bound the native tokenizer or total process RSS.
    """

    SHA256 = ReferenceTokens.SHA256

    def __init__(self, *, max_entries=2048, max_chars=2_000_000,
                 max_bytes=8_000_000):
        for name, value in (("max_entries", max_entries), ("max_chars", max_chars),
                            ("max_bytes", max_bytes)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name}_must_be_nonnegative_integer")
        self._max_entries, self._max_chars, self._max_bytes = max_entries, max_chars, max_bytes
        self._lock = threading.RLock()
        self._counts = OrderedDict()
        self._chars = self._text_bytes = 0
        self._statistics = {"hits": 0, "misses": 0, "encodes": 0,
                            "evictions": 0, "skips": 0}
        # Use the original initializer to preserve exact on-disk SHA verification
        # and native configuration.  The native tokenizer remains instance-local.
        reference = ReferenceTokens()
        self._encoder = _FixedEncoder(reference.tokenizer, self._lock, self._statistics)

    @property
    def tokenizer(self):
        return self._encoder

    def count(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError("token_count_requires_complete_string")
        with self._lock:
            if text in self._counts:
                self._counts.move_to_end(text)
                self._statistics["hits"] += 1
                return self._counts[text]
            self._statistics["misses"] += 1
            # Keep add_special_tokens=True in the inherited implementation, and
            # retain only its integer result, never a native Encoding or IDs.
            count = super().count(text)
            chars, text_bytes = len(text), sys.getsizeof(text)
            if (not self._max_entries or chars > self._max_chars
                    or text_bytes > self._max_bytes):
                self._statistics["skips"] += 1
                return count
            while self._counts and (
                    len(self._counts) >= self._max_entries
                    or self._chars + chars > self._max_chars
                    or self._text_bytes + text_bytes > self._max_bytes):
                key, _ = self._counts.popitem(last=False)
                self._chars -= len(key)
                self._text_bytes -= sys.getsizeof(key)
                self._statistics["evictions"] += 1
            self._counts[text] = count
            self._chars += chars
            self._text_bytes += text_bytes
            return count

    def snapshot(self):
        """Return detached diagnostics; encodes counts actual native encode calls."""
        with self._lock:
            return {"tokenizer_sha256": self.SHA256,
                    "entries": len(self._counts), "chars": self._chars,
                    "text_bytes": self._text_bytes,
                    "max_entries": self._max_entries, "max_chars": self._max_chars,
                    "max_bytes": self._max_bytes, **self._statistics}

    def clear(self, *, reset_statistics=False):
        """Drop retained text/counts; optionally start fresh diagnostics."""
        if type(reset_statistics) is not bool:
            raise TypeError("reset_statistics_must_be_boolean")
        with self._lock:
            self._counts.clear()
            self._chars = self._text_bytes = 0
            if reset_statistics:
                for key in self._statistics:
                    self._statistics[key] = 0
