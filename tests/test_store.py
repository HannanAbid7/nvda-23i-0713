"""Durable JSON-file store (D16) and JSONL evidence logs."""
from __future__ import annotations

import json
import os

import pytest

from nvda.agent import store as store_mod
from nvda.agent.evidence import EvidenceLog
from nvda.agent.store import StateStore, atomic_write_json, safe_name
from nvda.contracts import AgentEventEnvelope

PAYLOAD = {"event_id": "evt-0001", "status": "PREDICTED", "probability_up": 0.6}


def test_atomic_write_crash_keeps_old_file(tmp_path, monkeypatch):
    path = tmp_path / "state" / "agent_state.json"
    atomic_write_json(path, {"v": 1})

    def boom(src, dst):
        raise OSError("simulated crash during rename")
    monkeypatch.setattr(store_mod.os, "replace", boom)
    with pytest.raises(OSError):
        atomic_write_json(path, {"v": 2, "big": "x" * 100_000})
    monkeypatch.undo()
    assert json.loads(path.read_text()) == {"v": 1}              # old content intact
    assert [p.name for p in path.parent.iterdir()] == ["agent_state.json"]   # no temp left


def test_atomic_write_crash_mid_write_keeps_old_file(tmp_path, monkeypatch):
    path = tmp_path / "h.json"
    atomic_write_json(path, [1, 2, 3])
    real_fsync = os.fsync

    def die(fd):
        raise KeyboardInterrupt("power cut")
    monkeypatch.setattr(store_mod.os, "fsync", die)
    with pytest.raises(KeyboardInterrupt):
        atomic_write_json(path, [4, 5, 6])
    monkeypatch.setattr(store_mod.os, "fsync", real_fsync)
    assert json.loads(path.read_text()) == [1, 2, 3]


def test_leftover_temp_file_ignored(tmp_path):
    s = StateStore(tmp_path)
    s.save_pending("evt-0001", {"payload": PAYLOAD})
    (s.events_dir / ".evt-0002.json.123.tmp").write_text('{"torn": ')   # crash debris
    assert [r["event_id"] for r in s.pending_events()] == ["evt-0001"]


def test_event_lifecycle_persists_across_instances(tmp_path):
    s = StateStore(tmp_path)
    s.save_pending("evt-0001", {"payload": PAYLOAD, "as_of": "2025-03-06", "target_date": "2025-03-07"})
    s.save_pending("evt-0001", {"payload": PAYLOAD})             # identical: no-op
    with pytest.raises(ValueError):
        s.save_pending("evt-0001", {"payload": dict(PAYLOAD, probability_up=0.4)})
    assert s.next_attempt("evt-0001") == 1
    s2 = StateStore(tmp_path)
    assert s2.next_attempt("evt-0001") == 2                      # counter is durable
    assert not s2.is_accepted("evt-0001")
    assert s2.latest_prediction()["payload"] == PAYLOAD
    receipt = {"receipt_id": "r1", "accepted_at": "t", "status": "ACCEPTED"}
    assert s2.save_receipt("evt-0001", receipt) is True
    assert s2.save_receipt("evt-0001", receipt) is False         # first acceptance only
    s3 = StateStore(tmp_path)
    assert s3.is_accepted("evt-0001") and s3.pending_events() == []
    assert s3.get_event("evt-0001")["receipt"] == receipt
    s3.mark_failed("evt-0001", 409, "late")                      # never downgrades ACCEPTED
    assert s3.is_accepted("evt-0001")


def test_failed_events_are_not_pending(tmp_path):
    s = StateStore(tmp_path)
    s.save_pending("e1", {"payload": PAYLOAD})
    s.mark_failed("e1", 422, "bad")
    assert s.pending_events() == [] and s.get_event("e1")["status"] == "FAILED"


def test_history_and_agent_state(tmp_path):
    s = StateStore(tmp_path)
    assert s.load_history() == [] and s.load_agent_state() == {}
    s.save_history([{"date": "2025-03-06", "close": 1.0}])
    s.save_agent_state({"drift_active": True, "last_retrain_event": "evt-0003"})
    s2 = StateStore(tmp_path)
    assert s2.load_history()[0]["date"] == "2025-03-06"
    assert s2.load_agent_state()["last_retrain_event"] == "evt-0003"


def test_evidence_queue(tmp_path):
    s = StateStore(tmp_path)
    a = {"evidence_id": "a", "x": 1}
    b = {"evidence_id": "b/../../etc", "x": 2}                   # unsafe id -> hashed filename
    s.enqueue_evidence(a)
    s.enqueue_evidence(b)
    s.enqueue_evidence(a)                                        # idempotent
    with pytest.raises(ValueError):
        s.enqueue_evidence({"evidence_id": "a", "x": 9})
    assert [e["evidence_id"] for e in s.pending_evidence()] == ["a", "b/../../etc"]
    assert all(p.parent == s.queue_dir for p in s.queue_dir.iterdir())
    s.mark_evidence_sent("a", {"receipt_id": "r"})
    s.mark_evidence_failed("b/../../etc", 422, "bad")
    assert StateStore(tmp_path).pending_evidence() == []


def test_safe_name():
    assert safe_name("evt-0007") == "evt-0007"
    assert "/" not in safe_name("../x") and safe_name("../x") != safe_name("../y")
    assert not safe_name(".hidden").startswith(".")


def test_evidence_log_fields_and_unique_ids(tmp_path):
    log = EvidenceLog(tmp_path, "0071", "s-1")
    ids = set()
    for i in range(50):
        env = log.log_agent_event("evt-0001", "DRIFT_CHECK", "DETECTED", "nvda-v1",
                                  {"statistic": 0.31, "threshold": 0.25, "nan": float("nan")})
        AgentEventEnvelope.model_validate(env)
        assert len(env["evidence_id"]) <= 128
        ids.add(env["evidence_id"])
    assert len(ids) == 50
    rows = [json.loads(x) for x in (tmp_path / "agent_events.jsonl").read_text().splitlines()]
    assert set(rows[0]) >= {"timestamp_utc", "roll_no", "session_id", "event_id", "action",
                            "outcome", "model_version", "details"}
    assert rows[0]["roll_no"] == "0071" and rows[0]["details"]["nan"] is None
    assert rows[0]["timestamp_utc"].endswith("Z")
    assert set(env) == {"schema_version", "roll_no", "session_id", "event_id", "evidence_id",
                        "timestamp_utc", "action", "outcome", "model_version", "details"}


def test_evidence_log_redacts_and_truncates(tmp_path):
    log = EvidenceLog(tmp_path, "23i-0713", "s")
    env = log.log_agent_event(None, "ERROR", "X", None,
                              {"api_token": "abc", "nested": {"Authorization": "Bearer abc"},
                               "big": "y" * 70_000})
    assert env["details"]["truncated"] is True
    assert len(json.dumps(env).encode()) < 64 * 1024
    text = (tmp_path / "agent_events.jsonl").read_text()
    assert "Bearer abc" not in text and '"abc"' not in text


def test_prediction_and_receipt_logs(tmp_path):
    log = EvidenceLog(tmp_path, "23i-0713", "s")
    log.log_prediction_attempt("evt-1", 1, {"session_id": "s", "event_id": "evt-1"}, None, None,
                               "TRANSPORT")
    log.log_agent_receipt({"evidence_id": "e"}, 201, {"receipt_id": "r"}, None)
    p = json.loads((tmp_path / "predictions.jsonl").read_text())
    assert set(p) == {"timestamp_utc", "roll_no", "session_id", "event_id", "attempt_no", "payload",
                      "http_status", "receipt", "error"} and p["http_status"] is None
    r = json.loads((tmp_path / "agent_receipts.jsonl").read_text())
    assert set(r) == {"timestamp_utc", "payload", "http_status", "receipt", "error"}
