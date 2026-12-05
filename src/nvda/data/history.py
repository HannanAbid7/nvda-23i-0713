"""Track A. Maintain the local valid-bar history across snapshots."""
from __future__ import annotations

import pandas as pd


def merge_history(history: pd.DataFrame, snapshot_valid: pd.DataFrame,
                  snapshot_dates: set[str]) -> pd.DataFrame:
    """Merge a validated snapshot into history.

    The snapshot is authoritative for every date it covers (`snapshot_dates`, i.e. all dates
    present in the raw snapshot): those dates are replaced by the snapshot's valid rows (a date
    that is invalid in the snapshot is dropped, not kept from history). Dates outside the
    snapshot are kept from history. Result sorted, unique dates.
    """
    raise NotImplementedError
