"""Track A. Maintain the local valid-bar history across snapshots."""
from __future__ import annotations

import pandas as pd

from nvda.data.ingest import REQUIRED_COLUMNS


def _normalise(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame({c: pd.Series(dtype="object" if c == "date" else "float64")
                             for c in REQUIRED_COLUMNS})
    out = df.loc[:, REQUIRED_COLUMNS].copy()
    out["date"] = out["date"].map(lambda d: d if isinstance(d, str) else pd.Timestamp(d).strftime("%Y-%m-%d"))
    return out


def merge_history(history: pd.DataFrame, snapshot_valid: pd.DataFrame,
                  snapshot_dates: set[str]) -> pd.DataFrame:
    """Merge a validated snapshot into history.

    The snapshot is authoritative for every date it covers (`snapshot_dates`, i.e. all dates
    present in the raw snapshot): those dates are replaced by the snapshot's valid rows (a date
    that is invalid in the snapshot is dropped, not kept from history). Dates outside the
    snapshot are kept from history. Result sorted, unique dates.
    """
    hist = _normalise(history)
    snap = _normalise(snapshot_valid)
    covered = set(snapshot_dates) | set(snap["date"])
    kept = hist[~hist["date"].isin(covered)]
    frames = [f for f in (kept, snap) if not f.empty]
    if not frames:
        return _normalise(None)
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(subset="date", keep="last")
    merged = merged.sort_values("date", kind="mergesort").reset_index(drop=True)
    for c in ("open", "high", "low", "close"):
        merged[c] = merged[c].astype("float64")
    merged["volume"] = merged["volume"].astype("int64")
    return merged
