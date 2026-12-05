"""Track B. Metrics and rolling fixed-window evaluation."""
from __future__ import annotations

from typing import Any

import pandas as pd


def classification_metrics(labels: list[int], probs: list[float]) -> dict[str, float]:
    """brier, log_loss, accuracy, balanced_accuracy (NaN if one class), coverage, up_rate_pred."""
    raise NotImplementedError


def rolling_window_eval(frame: pd.DataFrame, c: float, shrink_weight: float) -> dict[str, Any]:
    """Train EVAL_TRAIN_WINDOW rows, test next EVAL_TEST_WINDOW, step EVAL_STEP, to the end.
    Returns pooled metrics for model and baseline plus per-fold list."""
    raise NotImplementedError


def select_hyperparams(frame: pd.DataFrame) -> tuple[dict[str, float], dict[str, Any]]:
    """Grid policy.LOGREG_C_GRID x policy.SHRINK_WEIGHTS; pick lowest pooled rolling-window
    Brier (ties -> smaller C, then smaller weight). Returns ({"C", "shrink_weight"}, report)."""
    raise NotImplementedError
