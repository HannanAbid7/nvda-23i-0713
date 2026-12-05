"""Track A: PSI data drift, performance drift, label shift and cause diagnosis."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nvda import policy
from nvda.contracts import DriftResult
from nvda.data.validate import validate_bars
from nvda.drift.detect import data_drift, diagnose, label_shift, performance_drift, psi
from nvda.ml.features import build_features
from tests.conftest import make_bars

FEATS = list(policy.DRIFT_FEATURES)
N_CUR = policy.DRIFT_CURRENT_BARS
N_REF = policy.DRIFT_REFERENCE_BARS


def _frame(n, seed, loc=0.0, scale=1.0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({f: rng.normal(loc, scale, n) for f in FEATS})


def _features(bars):
    return build_features(validate_bars(bars).valid)


# ------------------------------------------------------------------ psi
def test_psi_identical_is_zero():
    s = pd.Series(np.random.default_rng(0).normal(size=500))
    assert psi(s, s) == pytest.approx(0.0, abs=1e-12)


def test_psi_same_distribution_small():
    rng = np.random.default_rng(1)
    assert psi(pd.Series(rng.normal(size=250)), pd.Series(rng.normal(size=250))) < policy.PSI_WATCH


def test_psi_mean_shift_large():
    rng = np.random.default_rng(2)
    assert psi(pd.Series(rng.normal(size=N_REF)), pd.Series(rng.normal(2, 1, size=N_CUR))) > policy.PSI_SEVERE


def test_null_false_alarm_rate_is_low():
    rng = np.random.default_rng(policy.RANDOM_SEED)
    alarms = [data_drift(pd.DataFrame({f: rng.normal(size=N_REF) for f in FEATS}),
                         pd.DataFrame({f: rng.normal(size=N_CUR) for f in FEATS})).detected
              for _ in range(200)]
    assert np.mean(alarms) < 0.15


def test_psi_out_of_range_current_and_epsilon_floor():
    ref = pd.Series(np.linspace(0, 1, 100))
    cur = pd.Series([5.0] * 30)  # entirely above the reference range -> last bin
    v = psi(ref, cur)
    assert np.isfinite(v) and v > policy.PSI_SEVERE


def test_psi_ties_and_constant_reference():
    ref = pd.Series([1.0] * 80 + [2.0] * 20)          # heavy ties -> duplicate quantile edges
    assert psi(ref, ref.sample(frac=1, random_state=0)) == pytest.approx(0.0, abs=1e-12)
    const = pd.Series([3.0] * 50)
    assert psi(const, const) == pytest.approx(0.0, abs=1e-12)
    assert psi(const, pd.Series([4.0] * 30)) > policy.PSI_SEVERE


def test_psi_ignores_nonfinite_and_rejects_empty():
    ref = pd.Series([np.nan, np.inf, *range(50)], dtype=float)
    assert np.isfinite(psi(ref, pd.Series(range(50), dtype=float)))
    with pytest.raises(ValueError):
        psi(pd.Series([np.nan]), pd.Series([1.0]))


# ------------------------------------------------------------------ data drift
def test_identical_distribution_no_drift():
    res = data_drift(_frame(N_REF, 0), _frame(N_CUR, 1))
    assert res.sufficient and not res.detected and not res.severe
    assert res.threshold == policy.PSI_ACTIONABLE
    assert set(res.statistics) == {f"psi_{f}" for f in FEATS} | {f"ks_{f}" for f in FEATS} | {"max_psi"}
    assert res.n_reference == policy.DRIFT_REFERENCE_BARS and res.n_current == policy.DRIFT_CURRENT_BARS


def test_windows_use_last_rows():
    ref = pd.concat([_frame(300, 0, loc=10), _frame(N_REF, 1)], ignore_index=True)
    cur = pd.concat([_frame(100, 2, loc=-10), _frame(N_CUR, 3)], ignore_index=True)
    res = data_drift(ref, cur)
    assert res.n_reference == N_REF and res.n_current == N_CUR and not res.detected


def test_shifted_mean_and_volatility_detected_and_severe():
    res = data_drift(_frame(N_REF, 0), _frame(N_CUR, 1, loc=1.5, scale=3.0))
    assert res.detected and res.severe and res.statistics["max_psi"] > policy.PSI_SEVERE


def test_insufficient_current_not_detected():
    res = data_drift(_frame(N_REF, 0), _frame(policy.DRIFT_MIN_CURRENT - 1, 1, loc=5))
    assert not res.sufficient and not res.detected and not res.severe
    assert res.statistics["max_psi"] > policy.PSI_SEVERE  # still measured, just not acted on


def test_nan_warmup_rows_dropped():
    cur = _frame(N_CUR, 1)
    cur.iloc[:15] = np.nan
    res = data_drift(_frame(N_REF, 0), cur)
    assert res.n_current == N_CUR - 15 and not res.sufficient


def test_severe_flag_boundary():
    # actionable but not severe: modest shift on one feature
    rng = np.random.default_rng(5)
    for loc in np.linspace(0.3, 1.5, 25):
        cur = _frame(N_CUR, 6)
        cur["ret_1"] = rng.normal(loc, 1, N_CUR)
        r = data_drift(_frame(N_REF, 0), cur)
        assert r.severe == (r.statistics["max_psi"] > policy.PSI_SEVERE)
        assert r.detected == (r.statistics["max_psi"] > policy.PSI_ACTIONABLE)


def test_real_features_volatility_regime_is_covariate():
    calm = make_bars(400, seed=3, vol=0.01)
    wild = make_bars(N_CUR + 20, start="2017-08-01", seed=4, vol=0.05)
    ref = _features(calm)
    cur = _features(calm + wild).tail(N_CUR)
    res = data_drift(ref, cur)
    assert res.sufficient and res.detected
    assert res.statistics["psi_ret_1"] > policy.PSI_ACTIONABLE
    assert res.statistics["psi_range_hl"] > policy.PSI_ACTIONABLE


def test_real_features_same_process_no_drift():
    bars = make_bars(600, seed=7, vol=0.02)
    feats = _features(bars)
    res = data_drift(feats.iloc[:400], feats.iloc[-120:])
    assert res.sufficient and not res.detected


# ------------------------------------------------------------------ performance drift
def _matured(n, p_model, p_base, labels):
    return [{"as_of": f"d{i}", "probability_up": p_model, "label": labels[i % len(labels)],
             "baseline_probability": p_base} for i in range(n)]


def test_performance_drift_detected_with_enough_labels():
    # model confidently wrong-ish (0.9 on 50/50 labels) vs baseline 0.5
    res = performance_drift(_matured(25, 0.9, 0.5, [0, 1]))
    assert res.sufficient and res.detected and res.n_current == policy.PERF_WINDOW
    assert res.statistics["brier"] > res.statistics["baseline_brier"] + policy.PERF_BRIER_MARGIN
    assert res.threshold == policy.PERF_BRIER_MARGIN


def test_performance_drift_not_detected_with_few_labels():
    res = performance_drift(_matured(policy.PERF_MIN_MATURED - 1, 0.9, 0.5, [0, 1]))
    assert not res.sufficient and not res.detected


def test_performance_ok_model_not_detected():
    assert not performance_drift(_matured(30, 0.52, 0.5, [0, 1])).detected


def test_performance_uses_last_window_and_skips_abstentions():
    good = _matured(40, 0.5, 0.5, [0, 1])
    bad = _matured(20, 0.95, 0.5, [0])
    abst = [{"as_of": "x", "probability_up": None, "label": 1, "baseline_probability": 0.5}] * 5
    res = performance_drift(good + bad + abst)
    assert res.detected and res.n_current == 20 and res.statistics["n_matured"] == 60
    assert not performance_drift(bad + good).detected


# ------------------------------------------------------------------ label shift
def test_label_shift_detected():
    ref = pd.Series([1, 0] * 125)                     # 0.50
    res = label_shift(ref, [1] * 25 + [0] * 5)        # 0.833
    assert res.sufficient and res.detected
    assert res.statistics["delta"] == pytest.approx(1 / 3)
    assert res.threshold == policy.LABEL_SHIFT_DELTA


def test_label_shift_not_detected_small_change_or_few_labels():
    ref = pd.Series([1, 0] * 125)
    assert not label_shift(ref, [1] * 17 + [0] * 13).detected   # 0.567, delta .067
    few = label_shift(ref, [1] * (policy.LABEL_SHIFT_MIN - 1))
    assert not few.sufficient and not few.detected


def test_label_shift_uses_last_window():
    ref = pd.Series([1, 0] * 125)
    recent = [1] * 40 + [1, 0] * 15                    # last 30 = 0.5
    assert not label_shift(ref, recent).detected


# ------------------------------------------------------------------ diagnose
def _r(kind, detected, severe=False, max_psi=0.0):
    stats = {"max_psi": max_psi} if kind == "data" else {}
    return DriftResult(kind=kind, detected=detected, statistics=stats, threshold=0.0,
                       n_reference=N_REF, n_current=N_CUR, sufficient=True, severe=severe)


def test_diagnose_nothing():
    d = diagnose(_r("data", False), _r("performance", False), _r("label", False), 0)
    assert d.causes == [] and not d.actionable and d.strategy is None and not d.severe


def test_data_quality_alone_not_actionable():
    d = diagnose(_r("data", False), _r("performance", False), _r("label", False), 3)
    assert d.causes == [policy.CAUSE_DATA_QUALITY] and not d.actionable and d.strategy is None
    assert d.details["n_validation_failures"] == 3


def test_covariate_all_data():
    d = diagnose(_r("data", True, max_psi=0.3), _r("performance", False), _r("label", False), 0)
    assert d.causes == [policy.CAUSE_COVARIATE] and d.actionable
    assert d.strategy == policy.STRATEGY_ALL_DATA


def test_label_shift_all_data_with_data_quality():
    d = diagnose(_r("data", False), _r("performance", False), _r("label", True), 2)
    assert d.causes == [policy.CAUSE_DATA_QUALITY, policy.CAUSE_LABEL_SHIFT]
    assert d.actionable and d.strategy == policy.STRATEGY_ALL_DATA


def test_concept_only_when_inputs_and_labels_stable():
    d = diagnose(_r("data", False), _r("performance", True), _r("label", False), 0)
    assert d.causes == [policy.CAUSE_CONCEPT] and d.strategy == policy.STRATEGY_RECENT_WINDOW
    d2 = diagnose(_r("data", True, max_psi=0.3), _r("performance", True), _r("label", False), 0)
    assert policy.CAUSE_CONCEPT not in d2.causes and d2.strategy == policy.STRATEGY_ALL_DATA
    d3 = diagnose(_r("data", False), _r("performance", True), _r("label", True), 0)
    assert policy.CAUSE_CONCEPT not in d3.causes


def test_concept_priority_with_data_quality():
    d = diagnose(_r("data", False), _r("performance", True), _r("label", False), 1)
    assert d.causes == [policy.CAUSE_DATA_QUALITY, policy.CAUSE_CONCEPT]
    assert d.strategy == policy.STRATEGY_RECENT_WINDOW and d.actionable


def test_diagnose_severe_passthrough_and_details():
    d = diagnose(_r("data", True, severe=True, max_psi=0.7), _r("performance", False),
                 _r("label", False), 0)
    assert d.severe and len(d.results) == 3
    assert d.details["thresholds"]["psi_severe"] == policy.PSI_SEVERE
    assert d.details["windows"]["drift_reference_bars"] == policy.DRIFT_REFERENCE_BARS
    assert d.details["data"]["statistics"]["max_psi"] == 0.7
