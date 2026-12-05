"""Track A. Drift statistics and cause diagnosis (thresholds from nvda.policy).

Decisions: DECISIONS.md D7 (PSI data drift), D8 (performance / bias), D9 (cause diagnosis).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from nvda import policy
from nvda.contracts import Diagnosis, DriftResult


def _finite(values: pd.Series | list | np.ndarray) -> np.ndarray:
    arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    return arr[np.isfinite(arr)]


def _bin_edges(ref: np.ndarray, bins: int) -> np.ndarray:
    """Interior quantile cut points of the reference (duplicates from ties collapsed)."""
    qs = np.quantile(ref, np.linspace(0.0, 1.0, bins + 1)[1:-1])
    return np.unique(qs)


def _proportions(values: np.ndarray, edges: np.ndarray, n_bins: int) -> np.ndarray:
    # bin i holds edges[i-1] < x <= edges[i]; outer bins are open-ended, so current values
    # outside the reference range fall into the first / last bin.
    idx = np.searchsorted(edges, values, side="left")
    counts = np.bincount(idx, minlength=n_bins).astype(float)
    return np.maximum(counts / max(len(values), 1), policy.PSI_EPSILON)


def psi(reference: pd.Series, current: pd.Series) -> float:
    """Population Stability Index with PSI_BINS quantile bins from reference, PSI_EPSILON floor.

    PSI = sum_i (c_i - r_i) * ln(c_i / r_i) over bin proportions. Non-finite values are
    ignored. Tied reference values collapse duplicate edges (fewer, wider bins); a constant
    reference yields two bins (<= value, > value). Raises ValueError if either side is empty.
    """
    ref = _finite(reference)
    cur = _finite(current)
    if len(ref) == 0 or len(cur) == 0:
        raise ValueError("psi needs at least one finite value on each side")
    edges = _bin_edges(ref, policy.PSI_BINS)
    n_bins = len(edges) + 1
    r = _proportions(ref, edges, n_bins)
    c = _proportions(cur, edges, n_bins)
    return float(np.sum((c - r) * np.log(c / r)))


def data_drift(reference_features: pd.DataFrame, current_features: pd.DataFrame) -> DriftResult:
    """PSI on policy.DRIFT_FEATURES. Uses last DRIFT_REFERENCE_BARS / DRIFT_CURRENT_BARS rows.
    detected iff sufficient and any PSI > PSI_ACTIONABLE; severe iff any PSI > PSI_SEVERE.
    statistics keys: psi_<feature>, ks_<feature> (informational), max_psi.

    Rows with a NaN in any drift feature (feature warm-up) are dropped before windowing.
    sufficient iff both windows hold >= DRIFT_MIN_CURRENT rows.
    """
    feats = list(policy.DRIFT_FEATURES)
    ref = reference_features[feats].replace([np.inf, -np.inf], np.nan).dropna()
    cur = current_features[feats].replace([np.inf, -np.inf], np.nan).dropna()
    ref = ref.tail(policy.DRIFT_REFERENCE_BARS)
    cur = cur.tail(policy.DRIFT_CURRENT_BARS)
    n_ref, n_cur = len(ref), len(cur)
    sufficient = n_cur >= policy.DRIFT_MIN_CURRENT and n_ref >= policy.DRIFT_MIN_CURRENT

    stats: dict[str, float] = {}
    if n_ref and n_cur:
        for f in feats:
            stats[f"psi_{f}"] = psi(ref[f], cur[f])
            stats[f"ks_{f}"] = float(ks_2samp(ref[f].to_numpy(), cur[f].to_numpy()).statistic)
        stats["max_psi"] = max(stats[f"psi_{f}"] for f in feats)
    max_psi = stats.get("max_psi", 0.0)
    return DriftResult(
        kind="data",
        detected=bool(sufficient and max_psi > policy.PSI_ACTIONABLE),
        statistics=stats,
        threshold=policy.PSI_ACTIONABLE,
        n_reference=n_ref,
        n_current=n_cur,
        sufficient=bool(sufficient),
        severe=bool(sufficient and max_psi > policy.PSI_SEVERE),
    )


def _num(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def performance_drift(matured: list[dict[str, Any]]) -> DriftResult:
    """matured: [{"as_of", "probability_up", "label", "baseline_probability"}] oldest->newest.
    Over last PERF_WINDOW: detected iff model Brier > baseline Brier + PERF_BRIER_MARGIN.

    Records without a numeric probability_up, label or baseline_probability (e.g. abstentions)
    are skipped. sufficient iff the window holds >= PERF_MIN_MATURED usable records.
    """
    usable = []
    for m in matured or []:
        p, y, b = _num(m.get("probability_up")), _num(m.get("label")), _num(m.get("baseline_probability"))
        if p is not None and y is not None and b is not None:
            usable.append((p, y, b))
    window = usable[-policy.PERF_WINDOW:]
    n = len(window)
    sufficient = n >= policy.PERF_MIN_MATURED
    stats: dict[str, float] = {"n_matured": float(len(usable))}
    detected = False
    if n:
        brier = float(np.mean([(p - y) ** 2 for p, y, _ in window]))
        base = float(np.mean([(b - y) ** 2 for _, y, b in window]))
        stats.update(brier=brier, baseline_brier=base, brier_gap=brier - base)
        detected = sufficient and brier > base + policy.PERF_BRIER_MARGIN
    return DriftResult(kind="performance", detected=bool(detected), statistics=stats,
                       threshold=policy.PERF_BRIER_MARGIN, n_reference=n, n_current=n,
                       sufficient=bool(sufficient))


def label_shift(reference_labels: pd.Series, recent_labels: list[int]) -> DriftResult:
    """detected iff len(recent) >= LABEL_SHIFT_MIN and |mean(recent[-LABEL_SHIFT_WINDOW:]) -
    mean(reference)| > LABEL_SHIFT_DELTA."""
    ref = _finite(reference_labels)
    recent = _finite(list(recent_labels or []))
    window = recent[-policy.LABEL_SHIFT_WINDOW:]
    sufficient = len(recent) >= policy.LABEL_SHIFT_MIN and len(ref) > 0
    stats: dict[str, float] = {}
    detected = False
    if len(ref) and len(window):
        ref_rate, rec_rate = float(ref.mean()), float(window.mean())
        delta = abs(rec_rate - ref_rate)
        stats = {"reference_up_rate": ref_rate, "recent_up_rate": rec_rate, "delta": delta}
        detected = sufficient and delta > policy.LABEL_SHIFT_DELTA
    return DriftResult(kind="label", detected=bool(detected), statistics=stats,
                       threshold=policy.LABEL_SHIFT_DELTA, n_reference=len(ref),
                       n_current=len(window), sufficient=bool(sufficient))


def _summary(r: DriftResult) -> dict[str, Any]:
    return {"detected": r.detected, "sufficient": r.sufficient, "severe": r.severe,
            "threshold": r.threshold, "n_reference": r.n_reference, "n_current": r.n_current,
            "statistics": dict(r.statistics)}


def diagnose(data: DriftResult, performance: DriftResult, label: DriftResult,
             n_validation_failures: int) -> Diagnosis:
    """Map results to causes (PLAN.md §2 'Drift diagnosis'):
    DATA_QUALITY if n_validation_failures > 0 (never actionable on its own);
    COVARIATE if data.detected; LABEL_SHIFT if label.detected;
    CONCEPT if performance.detected and not data.detected and not label.detected.
    strategy: RECENT_WINDOW if CONCEPT else ALL_DATA if COVARIATE/LABEL_SHIFT else None.
    severe = data.severe."""
    causes: list[str] = []
    if n_validation_failures > 0:
        causes.append(policy.CAUSE_DATA_QUALITY)
    if data.detected:
        causes.append(policy.CAUSE_COVARIATE)
    if label.detected:
        causes.append(policy.CAUSE_LABEL_SHIFT)
    if performance.detected and not data.detected and not label.detected:
        causes.append(policy.CAUSE_CONCEPT)

    if policy.CAUSE_CONCEPT in causes:
        strategy: str | None = policy.STRATEGY_RECENT_WINDOW
    elif policy.CAUSE_COVARIATE in causes or policy.CAUSE_LABEL_SHIFT in causes:
        strategy = policy.STRATEGY_ALL_DATA
    else:
        strategy = None

    details = {
        "n_validation_failures": int(n_validation_failures),
        "data": _summary(data),
        "performance": _summary(performance),
        "label": _summary(label),
        "thresholds": {
            "psi_watch": policy.PSI_WATCH, "psi_actionable": policy.PSI_ACTIONABLE,
            "psi_severe": policy.PSI_SEVERE, "perf_brier_margin": policy.PERF_BRIER_MARGIN,
            "label_shift_delta": policy.LABEL_SHIFT_DELTA,
        },
        "windows": {
            "drift_reference_bars": policy.DRIFT_REFERENCE_BARS,
            "drift_current_bars": policy.DRIFT_CURRENT_BARS,
            "drift_min_current": policy.DRIFT_MIN_CURRENT,
            "perf_window": policy.PERF_WINDOW, "perf_min_matured": policy.PERF_MIN_MATURED,
            "label_shift_window": policy.LABEL_SHIFT_WINDOW, "label_shift_min": policy.LABEL_SHIFT_MIN,
            "concept_recent_window": policy.CONCEPT_RECENT_WINDOW,
        },
        "psi_watch": bool(data.sufficient and data.statistics.get("max_psi", 0.0) > policy.PSI_WATCH),
    }
    return Diagnosis(causes=causes, actionable=strategy is not None, strategy=strategy,
                     severe=bool(data.severe), results=[data, performance, label], details=details)
