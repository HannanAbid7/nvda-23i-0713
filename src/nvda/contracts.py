"""Shared data contracts. Wire formats (pydantic) follow the instructor spec v1/v2;
internal results (dataclasses) are the interfaces between tracks. Integrator-owned.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

Phase = Literal["WAITING", "OPEN", "CLOSED", "FINISHED"]
AgentAction = Literal[
    "FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK",
    "PROMOTE", "REJECT", "PREDICT", "SUBMIT", "ABSTAIN", "ERROR",
]
ReasonCode = Literal["OK", "INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"]


# ---------------------------------------------------------------- wire: instructor API
class SessionInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")
    session_id: str
    symbol: str
    mode: str
    phase: Phase
    as_of: str | None = None
    next_session: str | None = None
    event_id: str | None = None
    deadline_utc: str | None = None
    poll_seconds: int | None = None
    evidence_deadline_utc: str | None = None


class BarsResponse(BaseModel):
    """Bars are kept as raw dicts: malformed rows must survive to validation and archiving."""
    model_config = ConfigDict(extra="ignore")
    session_id: str
    event_id: str | None = None
    as_of: str | None = None
    bars: list[dict[str, Any]]


class PredictionEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str = "1.0"
    roll_no: str
    session_id: str
    event_id: str
    symbol: str = "NVDA"
    as_of: str
    target_date: str
    status: Literal["PREDICTED", "ABSTAINED"]
    direction: Literal["UP", "DOWN"] | None
    probability_up: float | None = Field(default=None, ge=0.0, le=1.0)
    model_version: str | None
    model_sha256: str | None
    trained_through: str | None
    data_sha256: str | None
    drift_detected: bool
    reason_code: ReasonCode


class AgentEventEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str = "1.0"
    roll_no: str
    session_id: str
    event_id: str | None
    evidence_id: str = Field(min_length=1, max_length=128)
    timestamp_utc: str
    action: AgentAction
    outcome: str = Field(min_length=1)
    model_version: str | None
    details: dict[str, Any]


class Receipt(BaseModel):
    model_config = ConfigDict(extra="ignore")
    receipt_id: str
    accepted_at: str
    status: str


# ---------------------------------------------------------------- internal results
@dataclass
class ValidationResult:
    valid: pd.DataFrame                    # clean bars, columns date..volume, sorted, unique dates
    failures: list[dict[str, Any]]         # {"index", "date", "rule", "value"} per violation
    n_raw: int
    latest_date: str | None                # max date seen in the raw snapshot (as received)
    latest_valid: bool                     # True iff the latest raw bar passed every rule

    @property
    def n_failures(self) -> int:
        return len(self.failures)


@dataclass
class DriftResult:
    kind: Literal["data", "performance", "label"]
    detected: bool
    statistics: dict[str, float]           # e.g. {"psi_ret_1": 0.31, ...} or {"brier": .., "baseline_brier": ..}
    threshold: float
    n_reference: int
    n_current: int
    sufficient: bool                       # False -> not enough samples, detected is False
    severe: bool = False                   # data drift only: any PSI > PSI_SEVERE


@dataclass
class Diagnosis:
    causes: list[str]                      # subset of policy.CAUSE_*
    actionable: bool                       # True iff a retrain-worthy drift cause exists
    strategy: str | None                   # policy.STRATEGY_* or None
    severe: bool
    results: list[DriftResult] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


class LoadedModel(Protocol):
    version: str
    sha256: str | None
    trained_through: str | None
    path: Path | None

    def predict_proba_up(self, features: pd.DataFrame) -> list[float]:
        """Return P(UP) for each feature row (finite, in [0,1])."""
        ...


@dataclass
class Candidate:
    version: str
    artifact_path: Path                    # model.joblib (not yet serving)
    sha256: str
    trained_through: str
    data_sha256: str
    strategy: str
    trigger: dict[str, Any]
    metrics: dict[str, float]              # rolling-window eval metrics
    params: dict[str, Any]
    mlflow_run_id: str | None
    model: Any = None                      # in-memory LoadedModel-compatible object


@dataclass
class GateResult:
    passed: bool
    criteria: dict[str, dict[str, Any]]    # name -> {"value", "threshold", "passed"}
    metrics: dict[str, float]              # candidate/incumbent/baseline Brier etc.
    eval_window: tuple[str, str] | None    # (first_date, last_date)
