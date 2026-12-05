"""Track B. Train a candidate (never promotes) and log it to MLflow.

Flow (DECISIONS D3, D6, D11, D12, C1):
1. labelled training frame from valid bars; strategy picks all rows (ALL_DATA) or the last
   CONCEPT_RECENT_WINDOW rows (RECENT_WINDOW); < MIN_LABELLED_ROWS_TO_RETRAIN -> InsufficientDataError.
2. The newest GATE_EVAL_WINDOW rows are held out. C and shrink weight are selected by
   rolling-window Brier on the remaining rows only, and the candidate model is fitted on them.
3. The artifact (joblib of a `ShrunkLogReg`) is saved and hashed; the run is logged to MLflow.
4. After the gate passes, `refit_full` refits the same configuration including the gate window.

MLflow is best effort: an empty URI disables it; an unreachable HTTP server falls back to a
local SQLite store (``./mlflow.db`` + ``./mlruns`` artifacts); any MLflow error leaves
``mlflow_run_id = None`` and training continues. Only the explicit `MlflowClient` API is used
(no global fluent state), so background retrains are safe.
"""
from __future__ import annotations

import dataclasses
import logging
import os
import urllib.request
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from nvda import policy
from nvda.contracts import Candidate
from nvda.data.canonical import file_sha256
from nvda.ml.evaluate import make_pipeline, select_hyperparams
from nvda.ml.baseline import baseline_probability
from nvda.ml.features import FEATURE_COLUMNS
from nvda.ml.labels import training_frame

log = logging.getLogger(__name__)

EXPERIMENT_NAME = "nvda-direction"
REGISTERED_MODEL_NAME = "nvda-direction"
LOCAL_MLFLOW_DIR = Path(".")          # fallback store: <dir>/mlflow.db + <dir>/mlruns

# keep an unreachable server from stalling training for minutes
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


class InsufficientDataError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- model
class ShrunkLogReg:
    """Serving object: LR pipeline + shrinkage toward the training base rate.
    Satisfies contracts.LoadedModel (registry fills version/sha256/trained_through/path)."""

    def __init__(self, pipeline: Any, shrink_weight: float, base_rate: float, c: float,
                 trained_through: str | None, features: list[str] | None = None):
        self.pipeline = pipeline
        self.shrink_weight = float(shrink_weight)
        self.base_rate = float(base_rate)
        self.C = float(c)
        self.features = list(features or FEATURE_COLUMNS)
        self.trained_through = trained_through
        self.version: str = ""
        self.sha256: str | None = None
        self.path: Path | None = None

    def predict_proba_up(self, features: pd.DataFrame) -> list[float]:
        if len(features) == 0:
            return []
        if self.pipeline is None:
            p = np.full(len(features), self.base_rate)
        else:
            x = features[self.features].to_numpy(dtype=float)
            p_model = self.pipeline.predict_proba(x)[:, 1]
            p = self.shrink_weight * p_model + (1.0 - self.shrink_weight) * self.base_rate
        return [float(v) for v in np.clip(p, 0.0, 1.0)]


def _fit(rows: pd.DataFrame, c: float, w: float) -> ShrunkLogReg:
    y = rows["label"].astype(int).to_numpy()
    base_rate = baseline_probability(y.tolist())
    pipe = None
    if len(np.unique(y)) == 2:
        pipe = make_pipeline(c).fit(rows[FEATURE_COLUMNS].to_numpy(dtype=float), y)
    return ShrunkLogReg(pipe, w, base_rate, c, str(rows["label_date"].max()))


def _save(model: ShrunkLogReg, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".joblib.tmp")
    joblib.dump(model, tmp)
    with open(tmp, "rb") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return file_sha256(path)


def _strategy_rows(frame: pd.DataFrame, strategy: str) -> pd.DataFrame:
    if strategy == policy.STRATEGY_RECENT_WINDOW:
        return frame.iloc[-policy.CONCEPT_RECENT_WINDOW:].reset_index(drop=True)
    if strategy == policy.STRATEGY_ALL_DATA:
        return frame
    raise ValueError(f"unknown strategy {strategy!r}")


def _prepare(bars: pd.DataFrame) -> pd.DataFrame:
    b = bars.sort_values("date", kind="mergesort").drop_duplicates("date", keep="last")
    return training_frame(b.reset_index(drop=True))


# ----------------------------------------------------------------------------- MLflow
def _reachable(uri: str) -> bool:
    try:
        with urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def resolve_tracking_uri(uri: str) -> tuple[str, str | None] | None:
    """(tracking_uri, artifact_location for a new experiment) or None if MLflow is disabled."""
    uri = (uri or "").strip()
    if not uri:
        return None
    if uri.startswith(("http://", "https://")):
        if _reachable(uri):
            return uri, None
        log.warning("MLflow at %s unreachable; using local SQLite store", uri)
        d = LOCAL_MLFLOW_DIR.resolve()
        return f"sqlite:///{d / 'mlflow.db'}", str(d / "mlruns")
    if uri.startswith("sqlite:///"):
        return uri, str(Path(uri[len("sqlite:///"):]).resolve().parent / "mlruns")
    return uri, None


def mlflow_client(uri: str):
    """(MlflowClient, resolved_uri, experiment_id) or None. Never raises."""
    try:
        resolved = resolve_tracking_uri(uri)
        if resolved is None:
            return None
        tracking, artifact_location = resolved
        from mlflow.tracking import MlflowClient
        client = MlflowClient(tracking_uri=tracking, registry_uri=tracking)
        exp = client.get_experiment_by_name(EXPERIMENT_NAME)
        exp_id = exp.experiment_id if exp else client.create_experiment(
            EXPERIMENT_NAME, artifact_location=artifact_location)
        return client, tracking, exp_id
    except Exception as exc:  # MLflow must never break training
        log.warning("MLflow unavailable (%s); continuing without tracking", exc)
        return None


def _log_run(uri: str, cand: Candidate, extra_tags: dict[str, Any]) -> tuple[str | None, str | None]:
    got = mlflow_client(uri)
    if got is None:
        return None, None
    client, tracking, exp_id = got
    try:
        run = client.create_run(exp_id, run_name=cand.version, tags={
            "version": cand.version, "strategy": cand.strategy, "data_sha256": cand.data_sha256,
            "trigger": str(cand.trigger.get("reason", "")), "trigger_detail": str(cand.trigger)[:5000],
            **{k: str(v) for k, v in extra_tags.items() if v is not None},
        })
        rid = run.info.run_id
        for k, v in cand.params.items():
            if isinstance(v, (int, float, str, bool)):
                client.log_param(rid, k, v)
        for k, v in cand.metrics.items():
            if isinstance(v, (int, float)) and np.isfinite(v):
                client.log_metric(rid, k, float(v))
        client.log_artifact(rid, str(cand.artifact_path), "candidate")
        client.set_terminated(rid)
        return rid, tracking
    except Exception as exc:
        log.warning("MLflow logging failed (%s); continuing", exc)
        return None, None


# ----------------------------------------------------------------------------- public
def train_candidate(bars: pd.DataFrame, strategy: str, trigger: dict[str, Any],
                    version: str, out_dir: Path, data_sha256: str,
                    mlflow_tracking_uri: str = "",
                    extra_tags: dict[str, Any] | None = None) -> Candidate:
    """Select C and shrink weight with evaluate.select_hyperparams, then fit the
    LogisticRegression pipeline with base-rate shrinkage on valid bars.

    strategy ALL_DATA -> all labelled rows; RECENT_WINDOW -> last CONCEPT_RECENT_WINDOW rows.
    Raises InsufficientDataError if fewer than MIN_LABELLED_ROWS_TO_RETRAIN labelled rows.
    The newest GATE_EVAL_WINDOW labelled rows are held out from the candidate passed to the
    gate (candidate.model is fitted WITHOUT them); after gate pass, `refit_full` is used.
    Saves joblib to out_dir/<version>/model.joblib, logs params/metrics/data hash/artifact to
    MLflow (if URI set and reachable; else mlflow_run_id=None).
    `extra_tags` (e.g. dvc_md5, data_path, git_commit) are logged as MLflow tags and kept in
    candidate.params["provenance"].
    """
    rows = _strategy_rows(_prepare(bars), strategy)
    if len(rows) < policy.MIN_LABELLED_ROWS_TO_RETRAIN:
        raise InsufficientDataError(
            f"{len(rows)} labelled rows for {strategy} < {policy.MIN_LABELLED_ROWS_TO_RETRAIN}")
    fit_rows = rows.iloc[: -policy.GATE_EVAL_WINDOW]
    gate_rows = rows.iloc[-policy.GATE_EVAL_WINDOW:]

    chosen, report = select_hyperparams(fit_rows)
    c, w = chosen["C"], chosen["shrink_weight"]
    model = _fit(fit_rows, c, w)
    artifact = Path(out_dir) / version / "model.joblib"
    sha = _save(model, artifact)

    best = report["best"]
    metrics = {
        "cv_brier": best["model"]["brier"], "cv_baseline_brier": best["baseline"]["brier"],
        "cv_brier_skill": best["brier_skill_vs_baseline"], "cv_log_loss": best["model"]["log_loss"],
        "cv_accuracy": best["model"]["accuracy"], "cv_balanced_accuracy": best["model"]["balanced_accuracy"],
        "cv_n_folds": float(best["n_folds"]), "cv_n_test": float(best["n_test"]),
    }
    params = {
        "C": c, "shrink_weight": w, "base_rate": model.base_rate, "strategy": strategy,
        "n_labelled_rows": len(rows), "n_fit_rows": len(fit_rows), "n_gate_rows": len(gate_rows),
        "fit_first_date": str(fit_rows["date"].iloc[0]), "fit_last_date": str(fit_rows["date"].iloc[-1]),
        "gate_first_date": str(gate_rows["date"].iloc[0]), "gate_last_date": str(gate_rows["date"].iloc[-1]),
        "features": ",".join(FEATURE_COLUMNS), "random_seed": policy.RANDOM_SEED,
        "provenance": dict(extra_tags or {}),
    }
    cand = Candidate(version=version, artifact_path=artifact, sha256=sha,
                     trained_through=model.trained_through, data_sha256=data_sha256,
                     strategy=strategy, trigger=dict(trigger), metrics=metrics, params=params,
                     mlflow_run_id=None, model=model)
    model.version, model.sha256, model.path = version, sha, artifact
    rid, tracking = _log_run(mlflow_tracking_uri, cand, {**(extra_tags or {}), "stage": "candidate"})
    cand.mlflow_run_id = rid
    cand.params["mlflow_tracking_uri"] = tracking
    return cand


def refit_full(candidate: Candidate, bars: pd.DataFrame) -> Candidate:
    """Refit the same configuration on all rows of the strategy (incl. gate window), overwrite
    artifact, recompute sha256 and trained_through. Logs the refit artifact to the candidate's
    MLflow run and registers it as a version of REGISTERED_MODEL_NAME (best effort)."""
    rows = _strategy_rows(_prepare(bars), candidate.strategy)
    if len(rows) < policy.MIN_LABELLED_ROWS_TO_RETRAIN:
        raise InsufficientDataError(f"{len(rows)} labelled rows < {policy.MIN_LABELLED_ROWS_TO_RETRAIN}")
    model = _fit(rows, candidate.params["C"], candidate.params["shrink_weight"])
    sha = _save(model, candidate.artifact_path)
    model.version, model.sha256, model.path = candidate.version, sha, candidate.artifact_path
    params = {**candidate.params, "refit_rows": len(rows), "refit_base_rate": model.base_rate,
              "refit_last_date": str(rows["date"].iloc[-1])}
    out = dataclasses.replace(candidate, sha256=sha, trained_through=model.trained_through,
                              params=params, model=model)
    uri = candidate.params.get("mlflow_tracking_uri")
    if candidate.mlflow_run_id and uri:
        got = mlflow_client(uri)
        if got is not None:
            client, _, _ = got
            try:
                rid = candidate.mlflow_run_id
                client.log_artifact(rid, str(candidate.artifact_path), "model")
                client.set_tag(rid, "trained_through", model.trained_through)
                client.set_tag(rid, "model_sha256", sha)
                client.log_param(rid, "refit_rows", len(rows))
                try:
                    client.create_registered_model(REGISTERED_MODEL_NAME)
                except Exception:
                    pass  # already exists
                run = client.get_run(rid)
                mv = client.create_model_version(REGISTERED_MODEL_NAME,
                                                 f"{run.info.artifact_uri}/model", rid,
                                                 tags={"version": candidate.version, "sha256": sha})
                out.params["mlflow_model_version"] = str(mv.version)
            except Exception as exc:
                log.warning("MLflow refit logging failed (%s)", exc)
    return out
