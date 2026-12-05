"""Track B. Causal, scale-free features. Row t uses only rows <= t."""
from __future__ import annotations

import pandas as pd

FEATURE_COLUMNS = [
    "ret_1", "ret_2", "ret_3", "ret_5", "mom_5", "mom_10", "mom_20",
    "vol_10", "vol_20", "range_hl", "body_oc", "logvol_z", "rsi_14",
]


def build_features(bars: pd.DataFrame) -> pd.DataFrame:
    """bars: valid bars (date, open, high, low, close, volume) sorted, unique dates.
    Returns a frame indexed like `bars` with `date` + FEATURE_COLUMNS; the first
    policy.FEATURE_WARMUP_BARS-1 rows contain NaN and must be dropped by callers."""
    raise NotImplementedError
