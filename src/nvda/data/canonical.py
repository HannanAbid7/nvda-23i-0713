"""Track A. Canonical snapshot serialisation and hashes (spec: Prediction submission)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _date_key(bar: Any) -> tuple[int, str]:
    """Sort key: string dates first (lexicographic == chronological for ISO), malformed after."""
    d = bar.get("date") if isinstance(bar, dict) else None
    return (0, d) if isinstance(d, str) else (1, repr(d))


def canonical_bytes(bars: list[dict[str, Any]]) -> bytes:
    """Bars stable-sorted by date, then
    json.dumps(bars, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    encoded UTF-8. Raises ValueError if not serialisable (e.g. NaN)."""
    ordered = sorted(bars, key=_date_key)  # sorted() is stable: duplicate dates keep order
    try:
        text = json.dumps(ordered, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)
    except TypeError as exc:  # e.g. un-JSON-able value types
        raise ValueError(f"snapshot not serialisable: {exc}") from exc
    return text.encode("utf-8")


def data_sha256(bars: list[dict[str, Any]]) -> str | None:
    """Lowercase SHA-256 hex of canonical_bytes, or None if serialisation fails."""
    try:
        return hashlib.sha256(canonical_bytes(bars)).hexdigest()
    except ValueError:
        return None


def file_sha256(path: Path) -> str:
    """Lowercase SHA-256 hex of a file's bytes (model artifacts)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
