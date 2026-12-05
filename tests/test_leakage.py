"""No date/label leakage: features are causal, last row unlabelled, folds are past-only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nvda import policy
from nvda.ml import evaluate
from nvda.ml.features import FEATURE_COLUMNS, build_features
from nvda.ml.labels import add_labels, training_frame
from tests.conftest import make_bars


def _df(n=300, seed=0):
    return pd.DataFrame(make_bars(n=n, seed=seed))


def test_feature_columns_and_warmup():
    f = build_features(_df())
    assert list(f.columns) == ["date"] + FEATURE_COLUMNS
    w = policy.FEATURE_WARMUP_BARS
    assert f[FEATURE_COLUMNS].iloc[: w - 1].isna().any(axis=1).all()
    assert f[FEATURE_COLUMNS].iloc[w - 1:].notna().all().all()


def test_perturbing_future_rows_never_changes_past_features():
    df = _df()
    base = build_features(df)
    t = 150
    pert = df.copy()
    rng = np.random.default_rng(1)
    for col in ("open", "high", "low", "close"):
        pert.loc[t + 1:, col] = pert.loc[t + 1:, col] * rng.uniform(0.5, 2.0, len(pert) - t - 1)
    pert.loc[t + 1:, "volume"] = pert.loc[t + 1:, "volume"] * 10
    after = build_features(pert)
    pd.testing.assert_frame_equal(base.iloc[: t + 1], after.iloc[: t + 1])


def test_removing_future_rows_never_changes_past_features():
    df = _df()
    full = build_features(df)
    for t in (30, 100, 250):
        trunc = build_features(df.iloc[: t + 1])
        pd.testing.assert_frame_equal(full.iloc[: t + 1], trunc)


def test_features_scale_free():
    df = _df()
    scaled = df.copy()
    for col in ("open", "high", "low", "close"):
        scaled[col] = scaled[col] * 7.3
    a, b = build_features(df), build_features(scaled)
    np.testing.assert_allclose(a[FEATURE_COLUMNS].to_numpy(), b[FEATURE_COLUMNS].to_numpy(),
                               rtol=1e-9, atol=1e-12, equal_nan=True)


def test_labels_ties_down_and_last_row_unlabelled():
    df = pd.DataFrame({"date": ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-06"],
                       "open": [1, 1, 1, 1], "high": [2, 2, 2, 2], "low": [.5, .5, .5, .5],
                       "close": [10.0, 11.0, 11.0, 9.0], "volume": [1, 1, 1, 1]})
    lab = add_labels(df)
    assert lab["label"].iloc[:3].tolist() == [1.0, 0.0, 0.0]          # up, tie->0, down
    assert np.isnan(lab["label"].iloc[-1])
    assert lab["label_date"].iloc[:3].tolist() == ["2020-01-02", "2020-01-03", "2020-01-06"]
    assert pd.isna(lab["label_date"].iloc[-1])


def test_training_frame_excludes_last_row_and_cutoff_le_as_of():
    df = _df()
    fr = training_frame(df)
    as_of = df["date"].iloc[-1]
    assert as_of not in set(fr["date"])                 # final visible row never trained on
    assert fr["label_date"].max() == as_of              # trained_through <= as_of
    assert len(fr) == len(df) - (policy.FEATURE_WARMUP_BARS - 1) - 1
    assert set(fr["label"].unique()) <= {0, 1}


def test_labels_unchanged_by_later_rows():
    df = _df()
    fr_full = training_frame(df)
    fr_trunc = training_frame(df.iloc[:200])
    merged = fr_trunc.merge(fr_full, on="date", suffixes=("_t", "_f"))
    assert len(merged) == len(fr_trunc)
    assert (merged["label_t"] == merged["label_f"]).all()


def _frame(n=600, seed=3):
    return training_frame(pd.DataFrame(make_bars(n=n, seed=seed)))


def test_fold_training_never_sees_test_period(monkeypatch):
    fr = _frame()
    seen = []
    orig = evaluate.fit_predict_shrunk

    def spy(train, test, c, w):
        seen.append((train.copy(), test.copy()))
        return orig(train, test, c, w)

    monkeypatch.setattr(evaluate, "fit_predict_shrunk", spy)
    res = evaluate.rolling_window_eval(fr, 0.1, 0.5)
    assert res["n_folds"] == len(seen) > 0
    for train, test in seen:
        assert len(train) == policy.EVAL_TRAIN_WINDOW
        assert 0 < len(test) <= policy.EVAL_TEST_WINDOW
        assert train["date"].max() < test["date"].min()
        # labels used in fitting matured no later than the first test session
        assert train["label_date"].max() <= test["date"].min()
        assert not set(train.index) & set(test.index)
    for f in res["folds"]:
        assert f["train_label_cutoff"] <= f["test_first_date"]


def test_fold_predictions_independent_of_test_labels():
    fr = _frame()
    a = evaluate.rolling_window_eval(fr, 0.1, 0.75)
    # flip every label in the first test fold; fold 0's predictions/base rate must not move
    tr = policy.EVAL_TRAIN_WINDOW
    flipped = fr.copy()
    sl = slice(tr, tr + policy.EVAL_TEST_WINDOW)
    flipped.loc[flipped.index[sl], "label"] = 1 - flipped["label"].iloc[sl]
    train, test = fr.iloc[:tr], fr.iloc[sl]
    p1, b1 = evaluate.fit_predict_shrunk(train, test, 0.1, 0.75)
    p2, b2 = evaluate.fit_predict_shrunk(flipped.iloc[:tr], flipped.iloc[sl], 0.1, 0.75)
    np.testing.assert_array_equal(p1, p2)
    assert b1 == b2 == a["folds"][0]["base_rate"]


def test_base_rate_uses_training_labels_only():
    fr = _frame()
    tr = policy.EVAL_TRAIN_WINDOW
    train = fr.iloc[:tr].copy()
    test = fr.iloc[tr:tr + 20].copy()
    expected = float(np.clip(train["label"].iloc[-policy.BASELINE_LOOKBACK:].mean(), *policy.BASELINE_CLIP))
    test_all_up = test.assign(label=1)
    test_all_down = test.assign(label=0)
    _, b_up = evaluate.fit_predict_shrunk(train, test_all_up, 0.1, 0.5)
    _, b_down = evaluate.fit_predict_shrunk(train, test_all_down, 0.1, 0.5)
    assert b_up == b_down == pytest.approx(expected)
    # w = 0 -> prediction is exactly the past base rate
    p0, _ = evaluate.fit_predict_shrunk(train, test, 0.1, 0.0)
    np.testing.assert_allclose(p0, expected)


def test_baseline_per_test_row_uses_only_earlier_labels():
    fr = _frame()
    res = evaluate.rolling_window_eval(fr, 0.1, 0.5)
    tr = policy.EVAL_TRAIN_WINDOW
    # changing the label of the very last row cannot change any baseline prob before it,
    # so only the final test row's own outcome changes the baseline Brier
    fr2 = fr.copy()
    fr2.loc[fr2.index[-1], "label"] = 1 - fr2["label"].iloc[-1]
    res2 = evaluate.rolling_window_eval(fr2, 0.1, 0.5)
    n = res["n_test"]
    from nvda.ml.baseline import baseline_probability
    p_last_b = baseline_probability(fr["label"].iloc[:-1].tolist())
    y_old, y_new = fr["label"].iloc[-1], fr2["label"].iloc[-1]
    diff = ((p_last_b - y_new) ** 2 - (p_last_b - y_old) ** 2) / n
    assert res2["baseline"]["brier"] - res["baseline"]["brier"] == pytest.approx(diff)
    assert res["n_test"] == len(fr) - tr
