"""Track B. Grader-equivalent baseline and the fallback baseline model."""
from __future__ import annotations

import math

import pandas as pd

from nvda import policy


def _clean(labels: list[int] | pd.Series) -> list[int]:
    vals = labels.tolist() if isinstance(labels, pd.Series) else list(labels)
    return [int(v) for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]


def baseline_probability(labels: list[int] | pd.Series) -> float:
    """UP fraction of the last policy.BASELINE_LOOKBACK labels, clipped to BASELINE_CLIP.
    0.5 if no labels."""
    vals = _clean(labels)[-policy.BASELINE_LOOKBACK:]
    if not vals:
        return 0.5
    lo, hi = policy.BASELINE_CLIP
    return float(min(hi, max(lo, sum(vals) / len(vals))))


class BaselineModel:
    """LoadedModel implementation returning the baseline probability for every row."""

    version = "baseline"
    sha256 = None
    trained_through = None
    path = None

    def __init__(self, labels: list[int] | pd.Series):
        self.probability = baseline_probability(labels)

    def predict_proba_up(self, features: pd.DataFrame) -> list[float]:
        return [self.probability] * len(features)
