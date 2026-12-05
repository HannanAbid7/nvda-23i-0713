"""Track B. Frozen quality gate (policy.GATE_*; DECISIONS D12 amended by C2)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from nvda import policy
from nvda.contracts import Candidate, GateResult, LoadedModel
from nvda.ml.baseline import baseline_probability
from nvda.ml.evaluate import classification_metrics
from nvda.ml.features import FEATURE_COLUMNS
from nvda.ml.labels import training_frame


def _probs(model, x: pd.DataFrame) -> np.ndarray:
    try:
        return np.asarray(model.predict_proba_up(x), dtype=float)
    except Exception:
        return np.full(len(x), np.nan)


def _le(value: float, threshold: float) -> bool:
    return bool(math.isfinite(value) and math.isfinite(threshold) and value <= threshold)


def quality_gate(candidate: Candidate, incumbent: LoadedModel | None, bars: pd.DataFrame) -> GateResult:
    """Score candidate, incumbent and baseline on the newest GATE_EVAL_WINDOW labelled rows.
    Criteria: finite_probs, brier_vs_baseline (<= baseline*GATE_BASELINE_FACTOR),
    brier_vs_incumbent (<= incumbent+GATE_INCUMBENT_MARGIN; passes if no incumbent),
    prob_spread (std of P(UP) >= GATE_MIN_PROB_STD), mean_prob_range (mean P(UP) within
    GATE_MEAN_PROB_RANGE).

    The baseline is the grader's rule evaluated per window row from labels visible at that
    session (UP fraction of the previous <= 60 labels, clipped)."""
    b = bars.sort_values("date", kind="mergesort").drop_duplicates("date", keep="last")
    frame = training_frame(b.reset_index(drop=True))
    labels = frame["label"].astype(int).tolist()
    start = max(0, len(frame) - policy.GATE_EVAL_WINDOW)
    window = frame.iloc[start:]
    y = labels[start:]
    x = window[FEATURE_COLUMNS]

    p = _probs(candidate.model, x)
    base = [baseline_probability(labels[:j]) for j in range(start, len(frame))]
    finite = bool(len(p) > 0 and np.all(np.isfinite(p)) and np.all((p >= 0) & (p <= 1)))
    cm = classification_metrics(y, p.tolist()) if finite else {"brier": float("nan")}
    bm = classification_metrics(y, base)
    cand_brier = float(cm["brier"])
    base_brier = float(bm["brier"])

    inc_brier = None
    if incumbent is not None:
        ip = _probs(incumbent, x)
        if len(ip) and np.all(np.isfinite(ip)):
            inc_brier = float(np.mean((ip - np.asarray(y)) ** 2))

    std = float(np.std(p)) if finite else float("nan")
    mean = float(np.mean(p)) if finite else float("nan")
    lo, hi = policy.GATE_MEAN_PROB_RANGE
    base_thr = base_brier * policy.GATE_BASELINE_FACTOR
    criteria = {
        "finite_probs": {"value": finite, "threshold": "all finite and in [0, 1]", "passed": finite},
        "brier_vs_baseline": {"value": cand_brier, "threshold": base_thr,
                              "passed": _le(cand_brier, base_thr)},
        "brier_vs_incumbent": (
            {"value": cand_brier, "threshold": None, "passed": True, "note": "no incumbent"}
            if inc_brier is None else
            {"value": cand_brier, "threshold": inc_brier + policy.GATE_INCUMBENT_MARGIN,
             "passed": _le(cand_brier, inc_brier + policy.GATE_INCUMBENT_MARGIN)}),
        "prob_spread": {"value": std, "threshold": policy.GATE_MIN_PROB_STD,
                        "passed": bool(math.isfinite(std) and std >= policy.GATE_MIN_PROB_STD)},
        "mean_prob_range": {"value": mean, "threshold": [lo, hi],
                            "passed": bool(math.isfinite(mean) and lo <= mean <= hi)},
    }
    metrics = {
        "candidate_brier": cand_brier, "baseline_brier": base_brier,
        "incumbent_brier": inc_brier if inc_brier is not None else float("nan"),
        "candidate_accuracy": float(cm.get("accuracy", float("nan"))),
        "candidate_balanced_accuracy": float(cm.get("balanced_accuracy", float("nan"))),
        "candidate_log_loss": float(cm.get("log_loss", float("nan"))),
        "candidate_mean_prob": mean, "candidate_prob_std": std,
        "n_window": float(len(window)),
    }
    eval_window = (str(window["date"].iloc[0]), str(window["date"].iloc[-1])) if len(window) else None
    return GateResult(passed=all(c["passed"] for c in criteria.values()),
                      criteria=criteria, metrics=metrics, eval_window=eval_window)
