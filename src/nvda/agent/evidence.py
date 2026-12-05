"""Track C. Append-only JSONL evidence logs (UTF-8, one object per line, never tokens):
predictions.jsonl, agent_events.jsonl, agent_receipts.jsonl under EVIDENCE_PATH.

Record fields follow the spec exactly:
  predictions.jsonl     timestamp_utc, roll_no, session_id, event_id, attempt_no, payload,
                        http_status, receipt, error
  agent_events.jsonl    timestamp_utc, roll_no, session_id, event_id, action, outcome,
                        model_version, details  (+ evidence_id linking to the central copy)
  agent_receipts.jsonl  timestamp_utc, payload, http_status, receipt, error
Every line is flushed and fsynced. Keys that look like secrets are redacted from details.
"""
from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nvda.contracts import AgentEventEnvelope

MAX_ENVELOPE_BYTES = 60 * 1024        # stay under the server's 64 KiB limit
_SECRET_KEY = re.compile(r"token|authorization|secret|password|webhook|api[_-]?key", re.I)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _jsonable(obj: Any) -> Any:
    """Round-trip through JSON (non-finite floats -> None, unknown types -> str), redacting
    secret-looking keys."""
    def clean(o: Any) -> Any:
        if isinstance(o, dict):
            return {str(k): ("[REDACTED]" if _SECRET_KEY.search(str(k)) else clean(v))
                    for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
            return None
        if hasattr(o, "item") and callable(o.item):           # numpy scalars
            try:
                return clean(o.item())
            except (TypeError, ValueError):
                pass
        return o
    return json.loads(json.dumps(clean(obj), default=str, allow_nan=False))


class EvidenceLog:
    def __init__(self, evidence_path: Path, roll_no: str, session_id: str):
        self.root = Path(evidence_path)
        self.root.mkdir(parents=True, exist_ok=True)
        self.roll_no, self.session_id = roll_no, session_id
        self.predictions_file = self.root / "predictions.jsonl"
        self.events_file = self.root / "agent_events.jsonl"
        self.receipts_file = self.root / "agent_receipts.jsonl"
        self._lock = threading.Lock()

    def _append(self, path: Path, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        with self._lock:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()
                os.fsync(fh.fileno())

    def new_evidence_id(self, event_id: str | None, action: str) -> str:
        """Unique across restarts (random suffix), readable, <= 128 chars."""
        prefix = (event_id or "session")[:80]
        return f"{prefix}-{action.lower()}-{uuid.uuid4().hex[:12]}"

    def log_prediction_attempt(self, event_id: str, attempt_no: int, payload: dict[str, Any],
                               http_status: int | None, receipt: dict[str, Any] | None,
                               error: str | None) -> None:
        self._append(self.predictions_file, {
            "timestamp_utc": utc_now(), "roll_no": self.roll_no,
            "session_id": payload.get("session_id", self.session_id), "event_id": event_id,
            "attempt_no": int(attempt_no), "payload": payload, "http_status": http_status,
            "receipt": receipt, "error": error})

    def log_agent_event(self, event_id: str | None, action: str, outcome: str,
                        model_version: str | None, details: dict[str, Any]) -> dict[str, Any]:
        """Append to agent_events.jsonl and return the central AgentEventEnvelope dict
        (unique evidence_id) for the caller to enqueue in replay mode."""
        ts = utc_now()
        clean = _jsonable(details or {})
        envelope = {"schema_version": "1.0", "roll_no": self.roll_no,
                    "session_id": self.session_id, "event_id": event_id,
                    "evidence_id": self.new_evidence_id(event_id, action), "timestamp_utc": ts,
                    "action": action, "outcome": str(outcome) or "UNKNOWN",
                    "model_version": model_version, "details": clean}
        if len(json.dumps(envelope, separators=(",", ":")).encode()) > MAX_ENVELOPE_BYTES:
            envelope["details"] = {"truncated": True, "keys": sorted(clean)[:50],
                                   "note": "details exceeded 60 KiB; full record in agent_events.jsonl"}
        envelope = AgentEventEnvelope.model_validate(envelope).model_dump()
        self._append(self.events_file, {
            "timestamp_utc": ts, "roll_no": self.roll_no, "session_id": self.session_id,
            "event_id": event_id, "action": action, "outcome": envelope["outcome"],
            "model_version": model_version, "details": clean,
            "evidence_id": envelope["evidence_id"]})
        return envelope

    def log_agent_receipt(self, payload: dict[str, Any], http_status: int | None,
                          receipt: dict[str, Any] | None, error: str | None) -> None:
        self._append(self.receipts_file, {"timestamp_utc": utc_now(), "payload": payload,
                                          "http_status": http_status, "receipt": receipt,
                                          "error": error})
