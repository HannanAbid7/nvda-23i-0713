"""Track A. Drift statistics and cause diagnosis (thresholds from nvda.policy)."""
from __future__ import annotations

from typing import Any

import pandas as pd

from nvda.contracts import Diagnosis, DriftResult


def psi(reference: pd.Series, current: pd.Series) -> float:
    """Population Stability Index with PSI_BINS quantile bins from reference, PSI_EPSILON floor."""
    raise NotImplementedError


def data_drift(reference_features: pd.DataFrame, current_features: pd.DataFrame) -> DriftResult:
    """PSI on policy.DRIFT_FEATURES. Uses last DRIFT_REFERENCE_BARS / DRIFT_CURRENT_BARS rows.
    detected iff sufficient and any PSI > PSI_ACTIONABLE; severe iff any PSI > PSI_SEVERE.
    statistics keys: psi_<feature>, ks_<feature> (informational), max_psi."""
    raise NotImplementedError


def performance_drift(matured: list[dict[str, Any]]) -> DriftResult:
    """matured: [{"as_of", "probability_up", "label", "baseline_probability"}] oldest->newest.
    Over last PERF_WINDOW: detected iff model Brier > baseline Brier + PERF_BRIER_MARGIN."""
    raise NotImplementedError


def label_shift(reference_labels: pd.Series, recent_labels: list[int]) -> DriftResult:
    """detected iff len(recent) >= LABEL_SHIFT_MIN and |mean(recent[-LABEL_SHIFT_WINDOW:]) -
    mean(reference)| > LABEL_SHIFT_DELTA."""
    raise NotImplementedError


def diagnose(data: DriftResult, performance: DriftResult, label: DriftResult,
             n_validation_failures: int) -> Diagnosis:
    """Map results to causes (PLAN.md §2 'Drift diagnosis'):
    DATA_QUALITY if n_validation_failures > 0 (never actionable on its own);
    COVARIATE if data.detected; LABEL_SHIFT if label.detected;
    CONCEPT if performance.detected and not data.detected and not label.detected.
    strategy: RECENT_WINDOW if CONCEPT else ALL_DATA if COVARIATE/LABEL_SHIFT else None.
    severe = data.severe."""
    raise NotImplementedError
