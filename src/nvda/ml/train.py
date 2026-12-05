"""Track B. Train a candidate (never promotes) and log it to MLflow."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from nvda.contracts import Candidate


def train_candidate(bars: pd.DataFrame, strategy: str, trigger: dict[str, Any],
                    version: str, out_dir: Path, data_sha256: str,
                    mlflow_tracking_uri: str = "") -> Candidate:
    """Select C and shrink weight with evaluate.select_hyperparams, then fit the
    LogisticRegression pipeline with base-rate shrinkage on valid bars.

    strategy ALL_DATA -> all labelled rows; RECENT_WINDOW -> last CONCEPT_RECENT_WINDOW rows.
    Raises InsufficientDataError if fewer than MIN_LABELLED_ROWS_TO_RETRAIN labelled rows.
    The newest GATE_EVAL_WINDOW labelled rows are held out from the candidate passed to the
    gate (candidate.model is fitted WITHOUT them); after gate pass, `refit_full` is used.
    Saves joblib to out_dir/<version>/model.joblib, logs params/metrics/data hash/artifact to
    MLflow (if URI set and reachable; else mlflow_run_id=None).
    """
    raise NotImplementedError


def refit_full(candidate: Candidate, bars: pd.DataFrame) -> Candidate:
    """Refit the same configuration on all rows of the strategy (incl. gate window), overwrite
    artifact, recompute sha256 and trained_through."""
    raise NotImplementedError


class InsufficientDataError(RuntimeError):
    pass
