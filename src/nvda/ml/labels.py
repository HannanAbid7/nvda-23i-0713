"""Track B. Next-session direction labels."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nvda.ml.features import FEATURE_COLUMNS, build_features


def add_labels(bars: pd.DataFrame) -> pd.DataFrame:
    """Add `label` = 1 if close[t+1] > close[t] else 0 (ties 0), and `label_date` = date[t+1].
    The last row gets label NaN (unknown future)."""
    out = bars.copy()
    close = out["close"].astype(float)
    nxt = close.shift(-1)
    label = (nxt > close).astype(float)
    label[nxt.isna()] = np.nan
    out["label"] = label
    out["label_date"] = out["date"].shift(-1)
    return out


def training_frame(bars: pd.DataFrame) -> pd.DataFrame:
    """features + labels, warm-up and unlabelled rows dropped. `label_date` max is the
    training cutoff (trained_through)."""
    feats = build_features(bars)
    lab = add_labels(bars)
    frame = feats.copy()
    frame["label"] = lab["label"]
    frame["label_date"] = lab["label_date"]
    frame = frame.dropna(subset=FEATURE_COLUMNS + ["label"]).copy()
    frame["label"] = frame["label"].astype(int)
    return frame.reset_index(drop=True)
