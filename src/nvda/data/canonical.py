"""Track A. Canonical snapshot serialisation and hashes (spec: Prediction submission)."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def canonical_bytes(bars: list[dict[str, Any]]) -> bytes:
    """Bars stable-sorted by date, then
    json.dumps(bars, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    encoded UTF-8. Raises ValueError if not serialisable (e.g. NaN)."""
    raise NotImplementedError


def data_sha256(bars: list[dict[str, Any]]) -> str | None:
    """Lowercase SHA-256 hex of canonical_bytes, or None if serialisation fails."""
    raise NotImplementedError


def file_sha256(path: Path) -> str:
    """Lowercase SHA-256 hex of a file's bytes (model artifacts)."""
    raise NotImplementedError
