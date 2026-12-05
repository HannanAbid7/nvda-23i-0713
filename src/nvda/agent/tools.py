"""Track C. Agent tools. Each tool performs one real action and traces it
(EvidenceLog.log_agent_event + nvda.metrics). Integrates Track A/B functions."""
from __future__ import annotations

from typing import Any

from nvda.contracts import Diagnosis, ValidationResult


class Toolbox:
    def __init__(self, settings, store, evidence, market, registry):
        raise NotImplementedError

    def fetch(self, session) -> Any:                                    # FETCH
        raise NotImplementedError

    def validate(self, event_id: str, bars) -> ValidationResult:        # VALIDATE
        raise NotImplementedError

    def drift_check(self, event_id: str, history) -> Diagnosis:         # DRIFT_CHECK
        raise NotImplementedError

    def predict(self, event_id: str, session, validation, diagnosis) -> dict[str, Any]:
        """PREDICT or ABSTAIN; returns a PredictionEnvelope dict."""
        raise NotImplementedError

    def submit(self, event_id: str, envelope: dict[str, Any],
               deadline_utc: str | None) -> dict[str, Any] | None:     # SUBMIT
        raise NotImplementedError

    def request_retrain(self, event_id: str, diagnosis: Diagnosis) -> None:
        """RETRAIN_REQUESTED, then in a background thread TRAIN -> QUALITY_CHECK ->
        PROMOTE | REJECT (or BLOCKED when data is insufficient)."""
        raise NotImplementedError

    def flush_evidence(self, deadline_utc: str | None = None) -> None:
        raise NotImplementedError
