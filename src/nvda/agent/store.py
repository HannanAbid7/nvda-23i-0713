"""Track C. Durable JSON-file state (DECISIONS D16). Every write: temp file + fsync +
os.replace. Layout under settings.state_path:
  events/<event_id>.json             {"event_id","as_of","target_date","payload","receipt","status"}
  history.json                       valid bar history (list of bar dicts)
  agent_state.json                   drift episode, last retrain event, last action, matured outcomes
  evidence_queue/<evidence_id>.json  central evidence awaiting receipt
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


class StateStore:
    def __init__(self, root: Path):
        raise NotImplementedError

    # events / exactly-once
    def get_event(self, event_id: str) -> dict[str, Any] | None: raise NotImplementedError
    def save_pending(self, event_id: str, record: dict[str, Any]) -> None: raise NotImplementedError
    def save_receipt(self, event_id: str, receipt: dict[str, Any]) -> None: raise NotImplementedError
    def is_accepted(self, event_id: str) -> bool: raise NotImplementedError
    def pending_events(self) -> list[dict[str, Any]]: raise NotImplementedError
    def latest_prediction(self) -> dict[str, Any] | None: raise NotImplementedError

    # history
    def load_history(self) -> list[dict[str, Any]]: raise NotImplementedError
    def save_history(self, bars: list[dict[str, Any]]) -> None: raise NotImplementedError

    # agent state
    def load_agent_state(self) -> dict[str, Any]: raise NotImplementedError
    def save_agent_state(self, state: dict[str, Any]) -> None: raise NotImplementedError

    # central evidence queue
    def enqueue_evidence(self, envelope: dict[str, Any]) -> None: raise NotImplementedError
    def pending_evidence(self) -> list[dict[str, Any]]: raise NotImplementedError
    def mark_evidence_sent(self, evidence_id: str, receipt: dict[str, Any]) -> None: raise NotImplementedError
