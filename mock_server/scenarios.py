"""Track C. Data and fault scenarios for the mock instructor API (development only).

Series scenarios (applied once to the replay tail when the mock starts):
  none     - bars as in the CSV
  drift    - from the middle of the replay tail: daily returns x3 and volume x3 (regime change)
  concept  - from the middle of the replay tail: daily returns sign-flipped
Release scenarios (applied per release to the *latest* visible bar only, so the next release
naturally serves the repaired bar):
  malformed - cycle of null close, duplicate date, negative volume, invalid OHLC
  repair    - latest bar carries a wrong (but well-formed) close, corrected on the next release
"""
from __future__ import annotations

import copy
import csv
import math
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any

SERIES_SCENARIOS = {"none", "drift", "concept"}
RELEASE_SCENARIOS = {"malformed", "repair"}
SCENARIOS = SERIES_SCENARIOS | RELEASE_SCENARIOS

Bar = dict[str, Any]


def load_csv(path: Path, symbol: str = "NVDA") -> list[Bar]:
    """Load date,open,high,low,close,volume rows (filters Name==symbol if a Name column exists)."""
    out: list[Bar] = []
    with Path(path).open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            name = row.get("Name") or row.get("name")
            if name is not None and name != symbol:
                continue
            out.append({"date": row["date"], "open": float(row["open"]), "high": float(row["high"]),
                        "low": float(row["low"]), "close": float(row["close"]),
                        "volume": int(float(row["volume"]))})
    out.sort(key=lambda b: b["date"])
    return out


def synthetic_bars(n: int = 900, start: str = "2014-01-02", seed: int = 7) -> list[Bar]:
    """Valid weekday random-walk bars, used when no CSV is configured."""
    rng = random.Random(seed)
    d = date.fromisoformat(start)
    close = 30.0
    out: list[Bar] = []
    while len(out) < n:
        if d.weekday() < 5:
            open_ = close
            close = max(1.0, close * math.exp(rng.gauss(0.0008, 0.02)))
            high = max(open_, close) * (1 + abs(rng.gauss(0, 0.008)))
            low = min(open_, close) * (1 - abs(rng.gauss(0, 0.008)))
            out.append({"date": d.isoformat(), "open": round(open_, 4), "high": round(high, 4),
                        "low": round(low, 4), "close": round(close, 4),
                        "volume": int(rng.uniform(5e6, 2e7))})
        d += timedelta(days=1)
    return out


def transform_series(bars: list[Bar], start: int, return_power: float,
                     volume_mult: float = 1.0) -> list[Bar]:
    """Rewrite bars[start:] so each daily close ratio r becomes r**return_power.
    OHLC are scaled by the same factor, so every rewritten bar stays well-formed."""
    out = copy.deepcopy(bars)
    for i in range(max(start, 1), len(out)):
        ratio = bars[i]["close"] / bars[i - 1]["close"]
        new_close = out[i - 1]["close"] * ratio ** return_power
        k = new_close / bars[i]["close"]
        for f in ("open", "high", "low", "close"):
            out[i][f] = round(bars[i][f] * k, 4)
        out[i]["volume"] = int(bars[i]["volume"] * volume_mult)
    return out


def apply_series_scenario(name: str, bars: list[Bar], replay_start: int) -> list[Bar]:
    """Apply a series scenario to the replay tail (bars[replay_start:])."""
    mid = replay_start + max(1, (len(bars) - replay_start) // 2)
    if name == "drift":
        return transform_series(bars, mid, return_power=3.0, volume_mult=3.0)
    if name == "concept":
        return transform_series(bars, mid, return_power=-1.0)
    return bars


def malformation_for(release_idx: int | None) -> str | None:
    """Which defect the 'malformed' scenario injects in a given release (None = clean)."""
    if release_idx is None:
        return None
    return {1: "null_close", 2: "duplicate_date", 3: "negative_volume", 4: "invalid_ohlc"}.get(
        release_idx % 6)


def apply_release_scenario(name: str, visible: list[Bar], release_idx: int | None) -> list[Bar]:
    """Return the snapshot served for one release. Only the latest bar is ever damaged, so the
    following release serves it repaired (snapshot authoritative for its dates)."""
    bars = copy.deepcopy(visible)
    if not bars or release_idx is None:
        return bars
    last = bars[-1]
    if name == "malformed":
        defect = malformation_for(release_idx)
        if defect == "null_close":
            last["close"] = None
        elif defect == "duplicate_date":
            dup = dict(last)
            dup["close"] = round(last["close"] * 1.01, 4)
            dup["high"] = max(dup["high"], dup["close"])
            bars.append(dup)
        elif defect == "negative_volume":
            last["volume"] = -abs(int(last["volume"]) or 1)
        elif defect == "invalid_ohlc":
            last["high"], last["low"] = last["low"] * 0.9, last["high"] * 1.1
    elif name == "repair" and release_idx % 2 == 1:
        last["close"] = round(last["close"] * 1.5, 4)
        last["high"] = max(last["high"], last["close"])
    return bars
