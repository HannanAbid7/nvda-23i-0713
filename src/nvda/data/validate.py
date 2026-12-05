"""Track A. Bar validation per spec §4 (dates, OHLC consistency, positivity, volume)."""
from __future__ import annotations

import math
import re
from datetime import date as _date
from typing import Any

import pandas as pd

from nvda.contracts import ValidationResult
from nvda.data.ingest import REQUIRED_COLUMNS

PRICE_FIELDS = ("open", "high", "low", "close")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Rule names recorded in ValidationResult.failures[*]["rule"]
RULE_MISSING_KEY = "missing_key"
RULE_NOT_OBJECT = "not_an_object"
RULE_BAD_DATE = "invalid_date"
RULE_NULL = "null_value"
RULE_NON_NUMERIC = "non_numeric"
RULE_NON_FINITE = "non_finite"
RULE_NON_POSITIVE = "non_positive_price"
RULE_LOW_GT_OPEN_CLOSE = "low_above_open_or_close"
RULE_HIGH_LT_OPEN_CLOSE = "high_below_open_or_close"
RULE_HIGH_LT_LOW = "high_below_low"
RULE_NEGATIVE_VOLUME = "negative_volume"
RULE_FRACTIONAL_VOLUME = "fractional_volume"
RULE_DUPLICATE_CONFLICT = "duplicate_date_conflict"     # all copies rejected
RULE_DUPLICATE_IDENTICAL = "duplicate_date_identical"   # extra copy dropped, first kept
RULE_NON_CHRONOLOGICAL = "non_chronological"            # tolerated (rows re-sorted), recorded


def _parse_date(value: Any) -> str | None:
    if not isinstance(value, str) or not _ISO_DATE.match(value):
        return None
    try:
        _date.fromisoformat(value)
    except ValueError:
        return None
    return value


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _row_failures(bar: dict[str, Any]) -> list[tuple[str, str | None, Any]]:
    """Per-row rule violations as (rule, field, value)."""
    out: list[tuple[str, str | None, Any]] = []
    for key in REQUIRED_COLUMNS:
        if key not in bar:
            out.append((RULE_MISSING_KEY, key, None))
    if "date" in bar and _parse_date(bar["date"]) is None:
        out.append((RULE_BAD_DATE, "date", bar["date"]))

    prices: dict[str, float] = {}
    for f in PRICE_FIELDS:
        if f not in bar:
            continue
        v = bar[f]
        if v is None:
            out.append((RULE_NULL, f, v))
        elif not _is_number(v):
            out.append((RULE_NON_NUMERIC, f, v))
        elif not math.isfinite(v):
            out.append((RULE_NON_FINITE, f, v))
        elif v <= 0:
            out.append((RULE_NON_POSITIVE, f, v))
        else:
            prices[f] = float(v)

    if len(prices) == 4:
        o, h, lo, c = prices["open"], prices["high"], prices["low"], prices["close"]
        if lo > min(o, c):
            out.append((RULE_LOW_GT_OPEN_CLOSE, "low", lo))
        if h < max(o, c):
            out.append((RULE_HIGH_LT_OPEN_CLOSE, "high", h))
        if h < lo:
            out.append((RULE_HIGH_LT_LOW, "high", h))

    if "volume" in bar:
        v = bar["volume"]
        if v is None:
            out.append((RULE_NULL, "volume", v))
        elif not _is_number(v):
            out.append((RULE_NON_NUMERIC, "volume", v))
        elif not math.isfinite(v):
            out.append((RULE_NON_FINITE, "volume", v))
        else:
            if v < 0:
                out.append((RULE_NEGATIVE_VOLUME, "volume", v))
            if float(v) != math.floor(v):
                out.append((RULE_FRACTIONAL_VOLUME, "volume", v))
    return out


def _fingerprint(bar: dict[str, Any]) -> tuple:
    """Identity of a bar's required fields (repr so NaN compares equal to NaN)."""
    return tuple((k, type(bar.get(k)).__name__, repr(bar.get(k))) for k in REQUIRED_COLUMNS)


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame({"date": pd.Series(dtype="object"),
                         **{f: pd.Series(dtype="float64") for f in PRICE_FIELDS},
                         "volume": pd.Series(dtype="int64")})


def validate_bars(raw: list[dict[str, Any]]) -> ValidationResult:
    """Validate raw bars without mutating them.

    Rules: required keys present; ISO YYYY-MM-DD date; open/high/low/close finite and > 0;
    low <= min(open, close); high >= max(open, close); high >= low; volume a non-negative
    integer (int or integral float); duplicate dates (all copies rejected unless identical,
    identical copies collapse to one); non-chronological order tolerated but recorded.
    `valid` holds clean rows sorted by date with unique dates, numeric dtypes.

    Failures are dicts {"index", "date", "rule", "value"} (+ "field" where relevant), one per
    violation, with `index` the position in `raw` and `value` the offending raw value.
    `latest_date` is the max well-formed date in the snapshot. `latest_valid` is True iff a
    clean row exists for `latest_date` and the snapshot does not end (by position) with a row
    whose date is unreadable (that row might be the newest session).
    """
    failures: list[dict[str, Any]] = []

    def fail(i: int, d: Any, rule: str, value: Any, field: str | None = None) -> None:
        rec = {"index": i, "date": d, "rule": rule, "value": value}
        if field is not None:
            rec["field"] = field
        failures.append(rec)

    bars = list(raw or [])
    dates: list[str | None] = []
    row_ok: list[bool] = []
    for i, bar in enumerate(bars):
        if not isinstance(bar, dict):
            fail(i, None, RULE_NOT_OBJECT, bar)
            dates.append(None)
            row_ok.append(False)
            continue
        d = _parse_date(bar.get("date"))
        dates.append(d)
        problems = _row_failures(bar)
        for rule, field, value in problems:
            fail(i, bar.get("date"), rule, value, field)
        row_ok.append(not problems)

    # chronological order (recorded only; equal dates are handled as duplicates)
    prev: str | None = None
    for i, d in enumerate(dates):
        if d is None:
            continue
        if prev is not None and d < prev:
            fail(i, d, RULE_NON_CHRONOLOGICAL, {"previous_date": prev})
        prev = d if prev is None or d > prev else prev

    # duplicate dates
    by_date: dict[str, list[int]] = {}
    for i, d in enumerate(dates):
        if d is not None:
            by_date.setdefault(d, []).append(i)
    keep: list[int] = []
    for d, idxs in by_date.items():
        if len(idxs) == 1:
            if row_ok[idxs[0]]:
                keep.append(idxs[0])
            continue
        if len({_fingerprint(bars[i]) for i in idxs}) == 1:
            for i in idxs[1:]:
                fail(i, d, RULE_DUPLICATE_IDENTICAL, {"first_index": idxs[0]})
            if row_ok[idxs[0]]:
                keep.append(idxs[0])
        else:
            for i in idxs:
                fail(i, d, RULE_DUPLICATE_CONFLICT, {"copies": len(idxs)})

    if keep:
        valid = pd.DataFrame([{k: bars[i][k] for k in REQUIRED_COLUMNS} for i in keep])
        for f in PRICE_FIELDS:
            valid[f] = valid[f].astype("float64")
        valid["volume"] = valid["volume"].astype("float64").astype("int64")
        valid = valid.sort_values("date", kind="mergesort").reset_index(drop=True)
    else:
        valid = _empty_frame()

    failures.sort(key=lambda r: r["index"])  # stable: per-row order of rules kept
    good_dates = [d for d in dates if d is not None]
    latest_date = max(good_dates) if good_dates else None
    latest_valid = bool(latest_date is not None and latest_date in set(valid["date"])
                        and dates[-1] is not None)
    return ValidationResult(valid=valid, failures=failures, n_raw=len(bars),
                            latest_date=latest_date, latest_valid=latest_valid)
