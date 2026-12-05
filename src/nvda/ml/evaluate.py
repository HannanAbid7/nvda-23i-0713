"""Track B. Metrics and rolling fixed-window evaluation.

Fold k trains on frame rows [s, s+TRAIN) and tests on [s+TRAIN, s+TRAIN+TEST), s = k*STEP.
Frame row i holds features of session i and label "close[i+1] > close[i]", which becomes
known at session i+1. The last training row's label is therefore known at the first test
session, i.e. the setup is exactly "fit on everything known at as_of, predict as_of".

* Model probability: LR (StandardScaler -> LogisticRegression) fitted on the training
  window only, then shrunk: p = w * p_model + (1 - w) * base_rate, where base_rate is the
  grader-style baseline computed from the training-window labels only (frozen for the fold).
* Baseline probability (what the grader compares against): for each test row j, the
  UP fraction of the last <= 60 labels visible at that session (frame rows < j), clipped.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nvda import policy
from nvda.ml.baseline import baseline_probability
from nvda.ml.features import FEATURE_COLUMNS

_EPS = 1e-15


def make_pipeline(c: float) -> Pipeline:
    """The single model family (DECISIONS D3): standardise, then L2 logistic regression."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(C=c, max_iter=1000, random_state=policy.RANDOM_SEED)),
    ])


def fit_predict_shrunk(train: pd.DataFrame, test: pd.DataFrame, c: float,
                       shrink_weight: float) -> tuple[np.ndarray, float]:
    """Fit on `train` only; return shrunk P(UP) for `test` and the base rate used."""
    y = train["label"].astype(int).to_numpy()
    base_rate = baseline_probability(y.tolist())
    if len(np.unique(y)) < 2:                      # LR undefined: fall back to base rate
        return np.full(len(test), base_rate), base_rate
    model = make_pipeline(c).fit(train[FEATURE_COLUMNS].to_numpy(), y)
    p_model = model.predict_proba(test[FEATURE_COLUMNS].to_numpy())[:, 1]
    p = shrink_weight * p_model + (1.0 - shrink_weight) * base_rate
    return np.clip(p, 0.0, 1.0), base_rate


def classification_metrics(labels: list[int], probs: list[float]) -> dict[str, float]:
    """brier, log_loss, accuracy, balanced_accuracy (NaN if one class), coverage, up_rate_pred."""
    y_all = np.asarray(list(labels), dtype=float)
    p_all = np.asarray([np.nan if v is None else v for v in probs], dtype=float)
    n_total = len(y_all)
    ok = np.isfinite(p_all)
    y, p = y_all[ok].astype(int), p_all[ok]
    n = len(y)
    nan = float("nan")
    if n == 0:
        return {"n": 0, "brier": nan, "log_loss": nan, "accuracy": nan,
                "balanced_accuracy": nan, "coverage": 0.0 if n_total else nan, "up_rate_pred": nan}
    pred = (p > 0.5).astype(int)                   # spec: UP iff probability_up > 0.5
    pc = np.clip(p, _EPS, 1 - _EPS)
    if (y == 1).any() and (y == 0).any():
        bal = float(((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean()) / 2)
    else:
        bal = nan
    return {
        "n": int(n),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
        "accuracy": float(np.mean(pred == y)),
        "balanced_accuracy": bal,
        "coverage": float(n / n_total),
        "up_rate_pred": float(pred.mean()),
    }


def rolling_window_eval(frame: pd.DataFrame, c: float, shrink_weight: float) -> dict[str, Any]:
    """Train EVAL_TRAIN_WINDOW rows, test next EVAL_TEST_WINDOW, step EVAL_STEP, to the end.
    Returns pooled metrics for model and baseline plus per-fold list."""
    frame = frame.reset_index(drop=True)
    labels = frame["label"].astype(int).tolist()
    n = len(frame)
    tr, te, step = policy.EVAL_TRAIN_WINDOW, policy.EVAL_TEST_WINDOW, policy.EVAL_STEP
    all_y: list[int] = []
    all_p: list[float] = []
    all_b: list[float] = []
    folds: list[dict[str, Any]] = []
    start = 0
    while start + tr < n:                          # last fold may be shorter than TEST
        tr_end, te_end = start + tr, min(start + tr + te, n)
        train, test = frame.iloc[start:tr_end], frame.iloc[tr_end:te_end]
        p, base_rate = fit_predict_shrunk(train, test, c, shrink_weight)
        b = [baseline_probability(labels[:j]) for j in range(tr_end, te_end)]
        y = labels[tr_end:te_end]
        fm, fb = classification_metrics(y, p.tolist()), classification_metrics(y, b)
        folds.append({
            "fold": len(folds),
            "train_rows": [start, tr_end - 1],
            "test_rows": [tr_end, te_end - 1],
            "train_first_date": str(train["date"].iloc[0]),
            "train_last_date": str(train["date"].iloc[-1]),
            "train_label_cutoff": str(train["label_date"].iloc[-1]),
            "test_first_date": str(test["date"].iloc[0]),
            "test_last_date": str(test["date"].iloc[-1]),
            "base_rate": base_rate,
            "brier": fm["brier"], "baseline_brier": fb["brier"],
        })
        all_y += y
        all_p += p.tolist()
        all_b += b
        start += step
    model = classification_metrics(all_y, all_p)
    base = classification_metrics(all_y, all_b)
    skill = (1 - model["brier"] / base["brier"]) if base["brier"] and not math.isnan(base["brier"]) else float("nan")
    return {
        "C": c, "shrink_weight": shrink_weight, "n_folds": len(folds), "n_test": len(all_y),
        "model": model, "baseline": base, "brier_skill_vs_baseline": skill,
        "folds": folds,
    }


def select_hyperparams(frame: pd.DataFrame) -> tuple[dict[str, float], dict[str, Any]]:
    """Grid policy.LOGREG_C_GRID x policy.SHRINK_WEIGHTS; pick lowest pooled rolling-window
    Brier (ties -> smaller C, then smaller weight). Returns ({"C", "shrink_weight"}, report)."""
    grid: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for c in sorted(policy.LOGREG_C_GRID):
        for w in sorted(policy.SHRINK_WEIGHTS):
            res = rolling_window_eval(frame, c, w)
            row = {"C": c, "shrink_weight": w, "brier": res["model"]["brier"],
                   "baseline_brier": res["baseline"]["brier"]}
            grid.append(row)
            # strict improvement (beyond float noise) needed: earlier = smaller C / weight wins ties
            if best is None or (not math.isnan(row["brier"]) and
                                (math.isnan(best["row"]["brier"]) or row["brier"] < best["row"]["brier"] - 1e-12)):
                best = {"row": row, "result": res}
    assert best is not None
    chosen = {"C": float(best["row"]["C"]), "shrink_weight": float(best["row"]["shrink_weight"])}
    return chosen, {"chosen": chosen, "grid": grid, "best": best["result"]}
