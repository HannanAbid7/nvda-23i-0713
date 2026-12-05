"""Track B. Next-session direction labels."""
from __future__ import annotations

import pandas as pd


def add_labels(bars: pd.DataFrame) -> pd.DataFrame:
    """Add `label` = 1 if close[t+1] > close[t] else 0 (ties 0), and `label_date` = date[t+1].
    The last row gets label NaN (unknown future)."""
    raise NotImplementedError


def training_frame(bars: pd.DataFrame) -> pd.DataFrame:
    """features + labels, warm-up and unlabelled rows dropped. `label_date` max is the
    training cutoff (trained_through)."""
    raise NotImplementedError
