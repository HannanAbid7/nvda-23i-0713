"""Track A. Bar validation per spec §4 (dates, OHLC consistency, positivity, volume)."""
from __future__ import annotations

from typing import Any

from nvda.contracts import ValidationResult


def validate_bars(raw: list[dict[str, Any]]) -> ValidationResult:
    """Validate raw bars without mutating them.

    Rules: required keys present; ISO YYYY-MM-DD date; open/high/low/close finite and > 0;
    low <= min(open, close); high >= max(open, close); high >= low; volume a non-negative
    integer (int or integral float); duplicate dates (all copies rejected unless identical,
    identical copies collapse to one); non-chronological order tolerated but recorded.
    `valid` holds clean rows sorted by date with unique dates, numeric dtypes.
    """
    raise NotImplementedError
