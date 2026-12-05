"""Track C. Durable JSON-file state (DECISIONS D16). Every write: temp file + fsync +
os.replace (+ directory fsync). Layout under settings.state_path:
  events/<event_id>.json             {"event_id","as_of","target_date","payload","receipt","status",
                                      "attempts","last_error","created_at","updated_at"}
  latest_event.json                  {"event_id"} pointer to the most recent attempted envelope
  history.json                       valid bar history (list of bar dicts)
  agent_state.json                   drift episode, last retrain event, last action, matured outcomes
  evidence_queue/<evidence_id>.json  {"envelope","status","receipt","seq",...} central evidence

Event status: PENDING (persisted, no receipt yet) -> ACCEPTED (receipt attached) | FAILED
(non-retryable 401/403/409/413/422; payload kept). A payload, once persisted, never changes.
Evidence status: PENDING -> SENT | FAILED.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SAFE = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9._-]{0,99}$")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def safe_name(key: str) -> str:
    """Filesystem-safe, collision-free file stem for an id (path separators never pass)."""
    if _SAFE.match(key):
        return key
    return "x-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:40]


def atomic_write_json(path: Path, obj: Any) -> None:
    """Write JSON so readers see either the old file or the complete new one, never a torn file:
    write to a unique temp file in the same directory, flush + fsync, os.replace, fsync dir."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise
    try:
        dfd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:          # directory fsync unsupported on some filesystems
        pass


def read_json(path: Path, default: Any = None) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return default


class StateStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.events_dir = self.root / "events"
        self.queue_dir = self.root / "evidence_queue"
        for d in (self.root, self.events_dir, self.queue_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _event_path(self, event_id: str) -> Path:
        return self.events_dir / f"{safe_name(event_id)}.json"

    def _evidence_path(self, evidence_id: str) -> Path:
        return self.queue_dir / f"{safe_name(evidence_id)}.json"

    @staticmethod
    def _records(directory: Path) -> list[dict[str, Any]]:
        out = []
        for p in directory.glob("*.json"):          # temp files start with "." and end in .tmp
            rec = read_json(p)
            if isinstance(rec, dict):
                out.append(rec)
        return out

    # ---------------------------------------------------------------- events / exactly-once
    def get_event(self, event_id: str) -> dict[str, Any] | None:
        return read_json(self._event_path(event_id))

    def save_pending(self, event_id: str, record: dict[str, Any]) -> None:
        """Persist the exact envelope before it is sent. Idempotent for an identical payload;
        refuses to replace a different payload (an event's decision never changes)."""
        if "payload" not in record:
            raise ValueError("record must contain the exact payload")
        with self._lock:
            existing = self.get_event(event_id)
            if existing is not None:
                if existing.get("payload") != record["payload"]:
                    raise ValueError(f"event {event_id} already has a different persisted payload")
                return
            now = _now()
            rec = {"event_id": event_id, "as_of": record.get("as_of"),
                   "target_date": record.get("target_date"), "payload": record["payload"],
                   "receipt": None, "status": "PENDING", "attempts": 0, "last_error": None,
                   "created_at": now, "updated_at": now}
            atomic_write_json(self._event_path(event_id), rec)
            atomic_write_json(self.root / "latest_event.json", {"event_id": event_id})

    def _update(self, event_id: str, **changes: Any) -> dict[str, Any]:
        with self._lock:
            rec = self.get_event(event_id)
            if rec is None:
                raise KeyError(f"no persisted event {event_id}")
            rec.update(changes, updated_at=_now())
            atomic_write_json(self._event_path(event_id), rec)
            return rec

    def next_attempt(self, event_id: str) -> int:
        """Increment and return the durable attempt counter (monotonic across restarts)."""
        with self._lock:
            rec = self.get_event(event_id)
            if rec is None:
                raise KeyError(f"no persisted event {event_id}")
            return self._update(event_id, attempts=int(rec.get("attempts", 0)) + 1)["attempts"]

    def note_error(self, event_id: str, http_status: int | None, error: str) -> None:
        self._update(event_id, last_error={"http_status": http_status, "error": error})

    def save_receipt(self, event_id: str, receipt: dict[str, Any]) -> bool:
        """Attach the receipt and mark ACCEPTED. Returns True only on the first acceptance."""
        with self._lock:
            rec = self.get_event(event_id)
            if rec is None:
                raise KeyError(f"no persisted event {event_id}")
            if rec.get("status") == "ACCEPTED":
                return False
            self._update(event_id, receipt=receipt, status="ACCEPTED", last_error=None)
            return True

    def mark_failed(self, event_id: str, http_status: int | None, error: str) -> None:
        with self._lock:
            rec = self.get_event(event_id)
            if rec is not None and rec.get("status") != "ACCEPTED":
                self._update(event_id, status="FAILED",
                             last_error={"http_status": http_status, "error": error})

    def is_accepted(self, event_id: str) -> bool:
        rec = self.get_event(event_id)
        return bool(rec and rec.get("status") == "ACCEPTED" and rec.get("receipt"))

    def pending_events(self) -> list[dict[str, Any]]:
        """Persisted envelopes without a receipt that may still be (re)sent, oldest first."""
        recs = [r for r in self._records(self.events_dir) if r.get("status") == "PENDING"]
        return sorted(recs, key=lambda r: r.get("created_at", ""))

    def latest_prediction(self) -> dict[str, Any] | None:
        """Event record of the most recently attempted envelope (for GET /prediction/latest)."""
        ptr = read_json(self.root / "latest_event.json")
        return self.get_event(ptr["event_id"]) if ptr else None

    # ---------------------------------------------------------------- history
    def load_history(self) -> list[dict[str, Any]]:
        return read_json(self.root / "history.json", [])

    def save_history(self, bars: list[dict[str, Any]]) -> None:
        atomic_write_json(self.root / "history.json", list(bars))

    # ---------------------------------------------------------------- agent state
    def load_agent_state(self) -> dict[str, Any]:
        return read_json(self.root / "agent_state.json", {})

    def save_agent_state(self, state: dict[str, Any]) -> None:
        atomic_write_json(self.root / "agent_state.json", dict(state))

    # ---------------------------------------------------------------- central evidence queue
    def enqueue_evidence(self, envelope: dict[str, Any]) -> None:
        eid = envelope["evidence_id"]
        with self._lock:
            path = self._evidence_path(eid)
            existing = read_json(path)
            if existing is not None:
                if existing["envelope"] != envelope:
                    raise ValueError(f"evidence_id {eid} already queued with a different payload")
                return
            atomic_write_json(path, {"evidence_id": eid, "envelope": envelope, "status": "PENDING",
                                     "receipt": None, "last_error": None, "seq": time.time_ns(),
                                     "enqueued_at": _now()})

    def pending_evidence(self) -> list[dict[str, Any]]:
        recs = [r for r in self._records(self.queue_dir) if r.get("status") == "PENDING"]
        return [r["envelope"] for r in sorted(recs, key=lambda r: r.get("seq", 0))]

    def mark_evidence_sent(self, evidence_id: str, receipt: dict[str, Any]) -> None:
        with self._lock:
            path = self._evidence_path(evidence_id)
            rec = read_json(path)
            if rec is None:
                raise KeyError(f"no queued evidence {evidence_id}")
            rec.update(status="SENT", receipt=receipt, last_error=None, sent_at=_now())
            atomic_write_json(path, rec)

    def mark_evidence_failed(self, evidence_id: str, http_status: int | None, error: str) -> None:
        with self._lock:
            path = self._evidence_path(evidence_id)
            rec = read_json(path)
            if rec is not None and rec.get("status") != "SENT":
                rec.update(status="FAILED", last_error={"http_status": http_status, "error": error})
                atomic_write_json(path, rec)

    def get_evidence(self, evidence_id: str) -> dict[str, Any] | None:
        return read_json(self._evidence_path(evidence_id))
