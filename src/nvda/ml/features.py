"""Track B. Causal, scale-free features. Row t uses only rows <= t.

Every feature is built from backward-looking operations only (``shift(k)`` with k >= 0
and trailing ``rolling`` windows), so appending, changing or removing rows after t can
never change the features of row t. All features are returns, ratios or z-scores, so
they are invariant to the price level (survive replay price shifts).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "ret_1", "ret_2", "ret_3", "ret_5", "mom_5", "mom_10", "mom_20",
    "vol_10", "vol_20", "range_hl", "body_oc", "logvol_z", "rsi_14",
]


def build_features(bars: pd.DataFrame) -> pd.DataFrame:
    """bars: valid bars (date, open, high, low, close, volume) sorted, unique dates.
    Returns a frame indexed like `bars` with `date` + FEATURE_COLUMNS; the first
    policy.FEATURE_WARMUP_BARS-1 rows contain NaN and must be dropped by callers."""
    close = bars["close"].astype(float)
    open_ = bars["open"].astype(float)
    high = bars["high"].astype(float)
    low = bars["low"].astype(float)
    volume = bars["volume"].astype(float)

    log_close = np.log(close)
    r = log_close.diff()                                   # 1-day log return at t

    out = pd.DataFrame(index=bars.index)
    out["date"] = bars["date"]
    # lagged 1-day log returns (lag 1 = today's return)
    out["ret_1"] = r
    out["ret_2"] = r.shift(1)
    out["ret_3"] = r.shift(2)
    out["ret_5"] = r.shift(4)
    # k-day momentum = k-day log return
    for k in (5, 10, 20):
        out[f"mom_{k}"] = log_close - log_close.shift(k)
    # realised volatility of daily log returns
    for k in (10, 20):
        out[f"vol_{k}"] = r.rolling(k, min_periods=k).std()
    # intraday shape
    out["range_hl"] = (high - low) / close
    out["body_oc"] = (close - open_) / open_
    # log-volume z-score vs trailing 20 sessions (incl. today)
    lv = np.log1p(volume)
    m = lv.rolling(20, min_periods=20).mean()
    s = lv.rolling(20, min_periods=20).std()
    z = (lv - m) / s.where(s > 0)
    out["logvol_z"] = z.where(~(s == 0), 0.0)
    # RSI-like ratio in [0, 1]: mean gain / (mean gain + mean loss) over 14 returns
    gain = r.clip(lower=0).rolling(14, min_periods=14).mean()
    loss = (-r).clip(lower=0).rolling(14, min_periods=14).mean()
    tot = gain + loss
    rsi = gain / tot.where(tot > 0)
    out["rsi_14"] = rsi.where(~(tot == 0), 0.5)

    out[FEATURE_COLUMNS] = out[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    return out
