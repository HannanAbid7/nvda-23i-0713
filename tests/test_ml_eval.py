"""Metric correctness, baseline rule, rolling-window structure, determinism."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from nvda import policy
from nvda.ml.baseline import BaselineModel, baseline_probability
from nvda.ml.evaluate import classification_metrics, rolling_window_eval, select_hyperparams
from nvda.ml.labels import training_frame
from tests.conftest import make_bars


# ------------------------------------------------------------------ metrics
def test_metrics_hand_computed():
    y = [1, 0, 1, 0]
    p = [0.8, 0.4, 0.3, 0.5]
    m = classification_metrics(y, p)
    assert m["brier"] == pytest.approx((0.04 + 0.16 + 0.49 + 0.25) / 4)       # 0.235
    ll = -(math.log(0.8) + math.log(0.6) + math.log(0.3) + math.log(0.5)) / 4
    assert m["log_loss"] == pytest.approx(ll)
    # preds (p > 0.5 -> UP): [1, 0, 0, 0]; 0.5 is DOWN per spec
    assert m["accuracy"] == pytest.approx(3 / 4)
    assert m["balanced_accuracy"] == pytest.approx((1 / 2 + 2 / 2) / 2)
    assert m["coverage"] == 1.0
    assert m["up_rate_pred"] == pytest.approx(1 / 4)
    assert m["n"] == 4


def test_metrics_single_class_balanced_nan_and_coverage():
    m = classification_metrics([1, 1, 1], [0.9, float("nan"), 0.6])
    assert math.isnan(m["balanced_accuracy"])
    assert m["coverage"] == pytest.approx(2 / 3)
    assert m["brier"] == pytest.approx((0.01 + 0.16) / 2)
    assert m["accuracy"] == 1.0


def test_metrics_perfect_and_extreme_probabilities_finite():
    m = classification_metrics([1, 0], [1.0, 0.0])
    assert m["brier"] == 0.0 and math.isfinite(m["log_loss"])
    m = classification_metrics([0, 1], [1.0, 0.0])
    assert m["brier"] == 1.0 and math.isfinite(m["log_loss"])


# ------------------------------------------------------------------ baseline
def test_baseline_empty_and_lookback():
    assert baseline_probability([]) == 0.5
    labels = [0] * 100 + [1] * 30 + [0] * 30            # last 60: 30 up / 30 down
    assert baseline_probability(labels) == pytest.approx(0.5)
    assert baseline_probability([1, 1, 0]) == pytest.approx(2 / 3)   # fewer than 60 -> all


def test_baseline_clipping():
    lo, hi = policy.BASELINE_CLIP
    assert baseline_probability([1] * 60) == hi
    assert baseline_probability([0] * 80) == lo
    assert baseline_probability([1] * 59 + [0]) == pytest.approx(min(hi, 59 / 60))
    assert baseline_probability(pd.Series([1.0, 0.0, float("nan")])) == pytest.approx(0.5)


def test_baseline_model():
    m = BaselineModel([1, 0, 1, 1])
    assert m.version == policy.BASELINE_MODEL_VERSION
    out = m.predict_proba_up(pd.DataFrame({"x": [1, 2, 3]}))
    assert out == [pytest.approx(0.75)] * 3


# ------------------------------------------------------------------ rolling eval
def _frame(n=600, seed=5):
    return training_frame(pd.DataFrame(make_bars(n=n, seed=seed)))


def test_rolling_window_structure():
    fr = _frame()
    res = rolling_window_eval(fr, 0.1, 0.5)
    n, tr, te, st = len(fr), policy.EVAL_TRAIN_WINDOW, policy.EVAL_TEST_WINDOW, policy.EVAL_STEP
    expected_folds = math.ceil((n - tr) / st)
    assert res["n_folds"] == expected_folds
    assert res["n_test"] == n - tr                       # every post-window row tested exactly once
    for k, f in enumerate(res["folds"]):
        assert f["train_rows"] == [k * st, k * st + tr - 1]
        assert f["test_rows"][0] == k * st + tr
        assert f["test_rows"][1] - f["test_rows"][0] + 1 <= te
    for key in ("brier", "log_loss", "accuracy", "balanced_accuracy", "coverage", "up_rate_pred"):
        assert key in res["model"] and key in res["baseline"]
    assert 0 <= res["model"]["brier"] <= 1


def test_shrink_weight_zero_equals_frozen_base_rate():
    fr = _frame()
    res = rolling_window_eval(fr, 1.0, 0.0)
    tr = policy.EVAL_TRAIN_WINDOW
    labels = fr["label"].tolist()
    expected = []
    for f in res["folds"]:
        a, b = f["test_rows"]
        br = baseline_probability(labels[f["train_rows"][0]: f["train_rows"][1] + 1])
        expected += [(br - y) ** 2 for y in labels[a: b + 1]]
    assert res["model"]["brier"] == pytest.approx(np.mean(expected))
    assert res["n_test"] == len(fr) - tr


def test_too_short_frame_has_no_folds():
    fr = _frame(n=400)
    res = rolling_window_eval(fr, 0.1, 0.5)
    assert res["n_folds"] == 0 and res["n_test"] == 0


# ------------------------------------------------------------------ selection
def test_select_hyperparams_grid_and_determinism():
    fr = _frame()
    p1, r1 = select_hyperparams(fr)
    p2, r2 = select_hyperparams(fr)
    assert p1 == p2
    assert r1["grid"] == r2["grid"]
    assert len(r1["grid"]) == len(policy.LOGREG_C_GRID) * len(policy.SHRINK_WEIGHTS)
    assert p1["C"] in policy.LOGREG_C_GRID and p1["shrink_weight"] in policy.SHRINK_WEIGHTS
    best = min(g["brier"] for g in r1["grid"])
    chosen = next(g for g in r1["grid"] if g["C"] == p1["C"] and g["shrink_weight"] == p1["shrink_weight"])
    assert chosen["brier"] == pytest.approx(best)


def test_select_hyperparams_tie_break_smaller_c_then_weight(monkeypatch):
    from nvda.ml import evaluate

    def flat(frame, c, w):                            # every config equally good
        return {"model": {"brier": 0.25}, "baseline": {"brier": 0.25}}

    monkeypatch.setattr(evaluate, "rolling_window_eval", flat)
    chosen, _ = evaluate.select_hyperparams(_frame(n=100))
    assert chosen == {"C": min(policy.LOGREG_C_GRID), "shrink_weight": min(policy.SHRINK_WEIGHTS)}
