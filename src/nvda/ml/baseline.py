"""Track B. Grader-equivalent baseline and the fallback baseline model."""
from __future__ import annotations

import pandas as pd


def baseline_probability(labels: list[int] | pd.Series) -> float:
    """UP fraction of the last policy.BASELINE_LOOKBACK labels, clipped to BASELINE_CLIP.
    0.5 if no labels."""
    raise NotImplementedError


class BaselineModel:
    """LoadedModel implementation returning the baseline probability for every row."""

    version = "baseline"
    sha256 = None
    trained_through = None
    path = None

    def __init__(self, labels: list[int] | pd.Series):
        raise NotImplementedError

    def predict_proba_up(self, features: pd.DataFrame) -> list[float]:
        raise NotImplementedError
