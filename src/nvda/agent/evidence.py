"""Track C. Append-only JSONL evidence logs (UTF-8, one object per line, never tokens):
predictions.jsonl, agent_events.jsonl, agent_receipts.jsonl under EVIDENCE_PATH."""
from __future__ import annotations

from pathlib import Path
from typing import Any


class EvidenceLog:
    def __init__(self, evidence_path: Path, roll_no: str, session_id: str):
        raise NotImplementedError

    def log_prediction_attempt(self, event_id: str, attempt_no: int, payload: dict[str, Any],
                               http_status: int | None, receipt: dict[str, Any] | None,
                               error: str | None) -> None:
        raise NotImplementedError

    def log_agent_event(self, event_id: str | None, action: str, outcome: str,
                        model_version: str | None, details: dict[str, Any]) -> dict[str, Any]:
        """Append to agent_events.jsonl and return the central AgentEventEnvelope dict
        (unique evidence_id) for the caller to enqueue in replay mode."""
        raise NotImplementedError

    def log_agent_receipt(self, payload: dict[str, Any], http_status: int | None,
                          receipt: dict[str, Any] | None, error: str | None) -> None:
        raise NotImplementedError
