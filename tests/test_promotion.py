"""Training, frozen quality gate, registry promotion / rejection / fallback (no MLflow server)."""
from __future__ import annotations

import dataclasses
import math
import random
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from nvda import policy
from nvda.ml import train as train_mod
from nvda.ml.baseline import BaselineModel
from nvda.ml.gate import quality_gate
from nvda.ml.registry import Registry
from nvda.ml.train import InsufficientDataError, ShrunkLogReg, refit_full, train_candidate
from tests.conftest import make_bars

CRITERIA = {"finite_probs", "brier_vs_baseline", "brier_vs_incumbent", "prob_spread", "mean_prob_range"}


def signal_bars(n: int = 650, seed: int = 0, phi: float = 0.7) -> pd.DataFrame:
    """Bars whose daily returns are strongly autocorrelated -> learnable next-day direction."""
    rng = random.Random(seed)
    d, close, r, out = date(2015, 1, 5), 100.0, 0.0, []
    while len(out) < n:
        if d.weekday() < 5:
            r = phi * r + rng.gauss(0, 0.01)
            open_ = close
            close = close * math.exp(r)
            out.append({"date": d.isoformat(), "open": open_, "high": max(open_, close) * 1.004,
                        "low": min(open_, close) * 0.996, "close": close,
                        "volume": int(rng.uniform(5e6, 2e7))})
        d += timedelta(days=1)
    return pd.DataFrame(out)


class Flipped:
    """Deliberately bad model: 1 - P(UP) of a good one."""

    def __init__(self, inner):
        self.inner = inner

    def predict_proba_up(self, x):
        return [1 - p for p in self.inner.predict_proba_up(x)]


@pytest.fixture(scope="module")
def bars():
    return signal_bars()


@pytest.fixture(scope="module")
def good(bars, tmp_path_factory):
    out = tmp_path_factory.mktemp("cand")
    return train_candidate(bars, policy.STRATEGY_ALL_DATA, {"reason": "test"}, "nvda-v1", out, "d" * 64)


def _copy_candidate(cand, reg: Registry, version: str, bars):
    """Retrain the same config into the registry folder under a new version."""
    return train_candidate(bars, cand.strategy, {"reason": "test"}, version, reg.root, "d" * 64)


# ------------------------------------------------------------------ training
def test_candidate_holds_out_gate_window(good, bars):
    p = good.params
    assert p["n_gate_rows"] == policy.GATE_EVAL_WINDOW
    assert p["n_fit_rows"] == p["n_labelled_rows"] - policy.GATE_EVAL_WINDOW
    # last fit label matures at the first gate session; no gate-window label is used
    assert good.trained_through <= p["gate_first_date"]
    assert good.trained_through < bars["date"].iloc[-2]
    assert good.artifact_path.exists() and len(good.sha256) == 64
    assert good.mlflow_run_id is None                           # no URI -> no MLflow, no failure
    assert p["C"] in policy.LOGREG_C_GRID and p["shrink_weight"] in policy.SHRINK_WEIGHTS


def test_refit_full_includes_gate_window_and_rehashes(good, bars, tmp_path):
    cand = dataclasses.replace(good, artifact_path=tmp_path / "nvda-v1" / "model.joblib")
    full = refit_full(cand, bars)
    assert full.trained_through == bars["date"].iloc[-1]      # last label date = as_of
    assert full.trained_through > good.trained_through
    assert full.sha256 != good.sha256 and full.artifact_path.exists()


def test_insufficient_data_raises(tmp_path):
    small = pd.DataFrame(make_bars(n=200))
    with pytest.raises(InsufficientDataError):
        train_candidate(small, policy.STRATEGY_ALL_DATA, {}, "nvda-v1", tmp_path, "x")


def test_recent_window_strategy_uses_last_250(bars, tmp_path):
    cand = train_candidate(bars, policy.STRATEGY_RECENT_WINDOW, {"reason": "concept"},
                           "nvda-v1", tmp_path, "x")
    assert cand.params["n_labelled_rows"] == policy.CONCEPT_RECENT_WINDOW
    assert cand.params["n_fit_rows"] == policy.CONCEPT_RECENT_WINDOW - policy.GATE_EVAL_WINDOW


# ------------------------------------------------------------------ gate
def test_gate_records_every_criterion(good, bars):
    g = quality_gate(good, None, bars)
    assert set(g.criteria) == CRITERIA
    for c in g.criteria.values():
        assert {"value", "threshold", "passed"} <= set(c)
    assert g.metrics["n_window"] == policy.GATE_EVAL_WINDOW
    assert g.eval_window == (str(bars["date"].iloc[-61]), str(bars["date"].iloc[-2]))
    assert g.criteria["brier_vs_incumbent"]["passed"] and g.criteria["brier_vs_incumbent"]["threshold"] is None


def test_good_candidate_passes_vs_baseline(good, bars):
    g = quality_gate(good, None, bars)
    assert g.passed, g.criteria
    assert g.metrics["candidate_brier"] < g.metrics["baseline_brier"]


def test_constant_candidate_fails_prob_spread(good, bars):
    const = dataclasses.replace(good, model=ShrunkLogReg(None, 1.0, 0.55, 0.1, None))
    g = quality_gate(const, None, bars)
    assert not g.passed
    assert not g.criteria["prob_spread"]["passed"]
    assert g.criteria["prob_spread"]["value"] == pytest.approx(0.0)


def test_worse_candidate_fails_brier_criteria(good, bars):
    bad = dataclasses.replace(good, model=Flipped(good.model))
    g = quality_gate(bad, good.model, bars)
    assert not g.passed
    assert not g.criteria["brier_vs_baseline"]["passed"]
    assert not g.criteria["brier_vs_incumbent"]["passed"]


def test_nan_probabilities_fail(good, bars):
    class NaNModel:
        def predict_proba_up(self, x):
            return [float("nan")] * len(x)

    g = quality_gate(dataclasses.replace(good, model=NaNModel()), None, bars)
    assert not g.passed and not g.criteria["finite_probs"]["passed"]


# ------------------------------------------------------------------ registry
def _promote_good(reg, bars, version):
    cand = train_candidate(bars, policy.STRATEGY_ALL_DATA, {"reason": "test"}, version, reg.root, "d" * 64)
    gate = quality_gate(cand, reg.current(), bars)
    assert gate.passed, gate.criteria
    full = refit_full(cand, bars)
    reg.promote(full, dataclasses.asdict(gate))
    return full


def test_good_candidate_promoted_and_served(bars, tmp_path):
    reg = Registry(tmp_path / "models")
    assert reg.current() is None and reg.next_version() == "nvda-v1"
    full = _promote_good(reg, bars, reg.next_version())
    served = reg.current()
    assert served.version == "nvda-v1" and served.sha256 == full.sha256
    assert served.trained_through == full.trained_through
    x = pd.DataFrame(np.zeros((3, len(full.model.features))), columns=full.model.features)
    assert served.predict_proba_up(x) == full.model.predict_proba_up(x)
    man = reg.manifest("nvda-v1")
    for key in ("version", "sha256", "trained_through", "data_sha256", "dvc", "mlflow_run_id",
                "metrics", "gate", "strategy", "trigger", "promoted_at"):
        assert key in man
    assert set(man["gate"]["criteria"]) == CRITERIA
    assert reg.next_version() == "nvda-v2"


def test_bad_candidate_rejected_incumbent_keeps_serving(bars, tmp_path):
    reg = Registry(tmp_path / "models")
    _promote_good(reg, bars, "nvda-v1")
    cand = train_candidate(bars, policy.STRATEGY_ALL_DATA, {"reason": "drift"}, "nvda-v2", reg.root, "e" * 64)
    bad = dataclasses.replace(cand, model=Flipped(cand.model))
    gate = quality_gate(bad, reg.current(), bars)
    assert not gate.passed
    reg.record_rejection(bad, dataclasses.asdict(gate))
    assert reg.current().version == "nvda-v1"
    assert reg.manifest("nvda-v2")["status"] == "rejected"
    ptr = (reg.root / "current.json").read_text()
    assert '"REJECT"' in ptr and '"current": "nvda-v1"' in ptr
    assert reg.next_version() == "nvda-v3"                      # rejected versions are not reused


def test_corrupt_current_falls_back_to_previous(bars, tmp_path):
    reg = Registry(tmp_path / "models")
    _promote_good(reg, bars.iloc[:-80].reset_index(drop=True), "nvda-v1")
    _promote_good(reg, bars, "nvda-v2")
    assert reg.current().version == "nvda-v2"
    (reg.root / "nvda-v2" / "model.joblib").write_bytes(b"corrupted")
    assert reg.current().version == "nvda-v1"
    (reg.root / "nvda-v1" / "model.joblib").write_bytes(b"also corrupted")
    assert reg.current() is None                                # caller falls back to BaselineModel
    assert BaselineModel([1, 0, 1]).predict_proba_up(pd.DataFrame({"a": [0]})) == [pytest.approx(2 / 3)]


def test_rollback(bars, tmp_path):
    reg = Registry(tmp_path / "models")
    _promote_good(reg, bars.iloc[:-80].reset_index(drop=True), "nvda-v1")
    _promote_good(reg, bars, "nvda-v2")
    assert reg.rollback().version == "nvda-v1"
    assert reg.current().version == "nvda-v1"
    assert reg.rollback() is None and reg.current() is None


def test_missing_pointer_or_garbage_pointer_is_safe(tmp_path):
    reg = Registry(tmp_path / "models")
    (reg.root / "current.json").write_text("{not json")
    assert reg.current() is None


# ------------------------------------------------------------------ MLflow (no server)
def test_mlflow_local_store_logs_registers_and_sets_champion(bars, tmp_path):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    reg = Registry(tmp_path / "models", uri)
    cand = train_candidate(bars, policy.STRATEGY_ALL_DATA, {"reason": "test"}, "nvda-v1",
                           reg.root, "d" * 64, mlflow_tracking_uri=uri, extra_tags={"dvc_md5": "abc"})
    assert cand.mlflow_run_id
    full = refit_full(cand, bars)
    reg.promote(full, dataclasses.asdict(quality_gate(cand, None, bars)))
    from mlflow.tracking import MlflowClient
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    run = client.get_run(cand.mlflow_run_id)
    assert run.data.tags["dvc_md5"] == "abc" and run.data.tags["strategy"] == policy.STRATEGY_ALL_DATA
    assert "cv_brier" in run.data.metrics and "C" in run.data.params
    mv = client.get_model_version_by_alias(train_mod.REGISTERED_MODEL_NAME, "champion")
    assert mv.run_id == cand.mlflow_run_id
    assert reg.manifest("nvda-v1")["mlflow_run_id"] == cand.mlflow_run_id


def test_unreachable_mlflow_server_never_breaks_training(bars, tmp_path, monkeypatch):
    monkeypatch.setattr(train_mod, "LOCAL_MLFLOW_DIR", tmp_path)
    cand = train_candidate(bars, policy.STRATEGY_ALL_DATA, {}, "nvda-v1", tmp_path / "m", "x",
                           mlflow_tracking_uri="http://127.0.0.1:9")
    assert cand.artifact_path.exists()
    assert cand.params["mlflow_tracking_uri"].startswith("sqlite:///")   # local fallback store
    assert (tmp_path / "mlflow.db").exists()


def test_broken_mlflow_gives_none_run_id(bars, tmp_path):
    cand = train_candidate(bars, policy.STRATEGY_ALL_DATA, {}, "nvda-v1", tmp_path, "x",
                           mlflow_tracking_uri="bogus-scheme://nowhere")
    assert cand.mlflow_run_id is None and cand.artifact_path.exists()
