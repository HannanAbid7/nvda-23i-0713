"""Exactly-once submission: persist-before-POST, identical retries, no blind retry on 4xx,
restart recovery, evidence queue delivery, and no token in any log."""
from __future__ import annotations

import json
import logging

import pytest

from mock_server.testing import ROLL, SESSION, TOKEN, FakeClock, make_mock, payload_for
from nvda.agent.client import MarketClient, deliver_evidence, submit_prediction
from nvda.agent.evidence import EvidenceLog
from nvda.agent.store import StateStore

PRED_FIELDS = {"timestamp_utc", "roll_no", "session_id", "event_id", "attempt_no", "payload",
               "http_status", "receipt", "error"}


class Counting:
    """Wraps a market and counts POST calls."""

    def __init__(self, inner):
        self.inner, self.posts, self.evidence_posts = inner, 0, 0

    def post_prediction(self, payload):
        self.posts += 1
        return self.inner.post_prediction(payload)

    def post_agent_event(self, payload):
        self.evidence_posts += 1
        return self.inner.post_agent_event(payload)


@pytest.fixture
def env(tmp_path):
    clock = FakeClock()
    app, http = make_mock(clock)
    client = MarketClient("http://testserver", TOKEN, http=http, clock=clock, sleep=clock.sleep)
    session = http.post("/admin/advance").json()
    store = StateStore(tmp_path / "evidence" / "state")
    ev = EvidenceLog(tmp_path / "evidence", ROLL, SESSION)
    return {"clock": clock, "http": http, "client": client, "market": Counting(client),
            "session": session, "store": store, "ev": ev, "root": tmp_path / "evidence"}


def submit(e, payload, market=None, store=None, ev=None):
    return submit_prediction(market or e["market"], store or e["store"], ev or e["ev"], payload,
                             e["session"]["deadline_utc"], clock=e["clock"], sleep=e["clock"].sleep)


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def server_records(e):
    return e["http"].get("/admin/records").json()["predictions"]


def test_happy_path_persists_then_attaches_receipt(env):
    p = payload_for(env["session"])
    res = submit(env, p)
    assert res.accepted and res.http_status == 201 and res.attempts == 1
    rec = env["store"].get_event(p["event_id"])
    assert rec["status"] == "ACCEPTED" and rec["payload"] == p and rec["receipt"] == res.receipt
    log = lines(env["root"] / "predictions.jsonl")
    assert len(log) == 1 and set(log[0]) == PRED_FIELDS
    assert log[0]["payload"] == p and log[0]["attempt_no"] == 1 and log[0]["http_status"] == 201
    assert log[0]["receipt"] == res.receipt and log[0]["error"] is None


def test_already_accepted_makes_no_request(env):
    p = payload_for(env["session"])
    first = submit(env, p)
    again = submit(env, payload_for(env["session"], prob=0.2))   # a "new decision" is ignored
    assert env["market"].posts == 1 and again.attempts == 0
    assert again.receipt == first.receipt and again.payload == p


def test_transient_errors_retry_identical_payload(env):
    env["http"].post("/admin/faults", json={"path": "/v1/predictions", "status": 503, "count": 2})
    p = payload_for(env["session"])
    res = submit(env, p)
    assert res.accepted and res.attempts == 3 and env["clock"].sleeps == [0.5, 1.0]
    log = lines(env["root"] / "predictions.jsonl")
    assert [r["http_status"] for r in log] == [503, 503, 201]
    assert [r["attempt_no"] for r in log] == [1, 2, 3]
    assert all(r["payload"] == p for r in log)
    assert log[0]["receipt"] is None and "503" in log[0]["error"]
    assert len(server_records(env)) == 1


def test_429_retry_after_honoured(env):
    env["http"].post("/admin/faults", json={"path": "/v1/predictions", "status": 429,
                                            "count": 1, "retry_after": 7})
    assert submit(env, payload_for(env["session"])).accepted
    assert env["clock"].sleeps == [7.0]


def test_conflict_409_not_retried(env):
    s = env["session"]
    env["client"].post_prediction(payload_for(s, prob=0.9))      # someone else's decision won
    res = submit(env, payload_for(s, prob=0.3))
    assert not res.accepted and res.http_status == 409 and env["market"].posts == 1
    assert env["store"].get_event(s["event_id"])["status"] == "FAILED"
    assert env["clock"].sleeps == []


def test_contract_422_not_retried(env):
    res = submit(env, payload_for(env["session"], probability_up=0.6, direction="DOWN"))
    assert not res.accepted and res.http_status == 422 and env["market"].posts == 1
    assert lines(env["root"] / "predictions.jsonl")[0]["http_status"] == 422


def test_auth_401_not_retried(env):
    bad = Counting(MarketClient("http://testserver", "wrong-token", http=env["http"]))
    res = submit(env, payload_for(env["session"]), market=bad)
    assert not res.accepted and res.http_status == 401 and bad.posts == 1


def test_restart_after_accept_before_receipt_recovers_original(env, tmp_path):
    """Crash window: server accepted the POST, process died before the receipt was stored."""
    s = env["session"]
    p = payload_for(s)
    env["store"].save_pending(s["event_id"], {"payload": p, "as_of": p["as_of"],
                                              "target_date": p["target_date"]})
    _, original = env["client"].post_prediction(p)              # accepted; receipt "lost"
    # --- restart: fresh objects over the same directory
    store2 = StateStore(env["root"] / "state")
    ev2 = EvidenceLog(env["root"], ROLL, SESSION)
    assert [r["event_id"] for r in store2.pending_events()] == [s["event_id"]]
    res = submit(env, payload_for(s, prob=0.1), store=store2, ev=ev2)   # new decision ignored
    assert res.accepted and res.http_status == 200 and res.receipt == original
    assert res.payload == p
    assert store2.is_accepted(s["event_id"]) and store2.pending_events() == []
    assert len(server_records(env)) == 1


def test_restart_before_first_post_sends_stored_payload(env):
    s = env["session"]
    p = payload_for(s)
    env["store"].save_pending(s["event_id"], {"payload": p})
    store2 = StateStore(env["root"] / "state")
    pending = store2.pending_events()[0]
    res = submit(env, pending["payload"], store=store2)
    assert res.accepted and res.http_status == 201


def test_deadline_exhausted_stays_pending_then_resends_identical(env):
    env["http"].post("/admin/faults", json={"path": "/v1/predictions", "status": 503,
                                            "count": 1000, "retry_after": 20})
    p = payload_for(env["session"])
    res = submit(env, p)
    assert not res.accepted and res.http_status == 503
    assert env["store"].get_event(p["event_id"])["status"] == "PENDING"
    assert sum(env["clock"].sleeps) < 90                         # never slept past the deadline
    env["http"].delete("/admin/faults")
    env["clock"].t -= sum(env["clock"].sleeps)                   # back inside the window
    res2 = submit(env, payload_for(env["session"], prob=0.2))
    assert res2.accepted and res2.payload == p
    attempts = [r["attempt_no"] for r in lines(env["root"] / "predictions.jsonl")]
    assert attempts == list(range(1, len(attempts) + 1))         # monotonic across calls


def test_evidence_queue_delivery_and_restart(env):
    s = env["session"]
    e1 = env["ev"].log_agent_event(s["event_id"], "DRIFT_CHECK", "NOT_DETECTED", "nvda-v1",
                                   {"statistic": 0.05, "threshold": 0.25, "window": 30})
    e2 = env["ev"].log_agent_event(None, "TRAIN", "OK", None, {"rows": 500})
    for e in (e1, e2):
        env["store"].enqueue_evidence(e)
    env["http"].post("/admin/faults", json={"path": "/v1/agent-events", "status": 503, "count": 1})
    counts = deliver_evidence(env["market"], env["store"], env["ev"], clock=env["clock"],
                              sleep=env["clock"].sleep)
    assert counts == {"sent": 2, "failed": 0, "pending": 0}
    assert env["store"].pending_evidence() == []
    receipts = lines(env["root"] / "agent_receipts.jsonl")
    assert set(receipts[0]) == {"timestamp_utc", "payload", "http_status", "receipt", "error"}
    assert [r["http_status"] for r in receipts] == [503, 201, 201]
    # crash after server accepted but before mark_evidence_sent: re-flush recovers via 200
    e3 = env["ev"].log_agent_event(s["event_id"], "VALIDATE", "OK", "nvda-v1", {"n": 1})
    env["store"].enqueue_evidence(e3)
    env["client"].post_agent_event(e3)
    store2 = StateStore(env["root"] / "state")
    assert deliver_evidence(env["client"], store2, env["ev"])["sent"] == 1
    assert lines(env["root"] / "agent_receipts.jsonl")[-1]["http_status"] == 200
    assert store2.get_evidence(e3["evidence_id"])["status"] == "SENT"


def test_evidence_conflict_marked_failed(env):
    s = env["session"]
    e1 = env["ev"].log_agent_event(s["event_id"], "DRIFT_CHECK", "OK", None, {"x": 1})
    env["client"].post_agent_event(dict(e1, outcome="DIFFERENT"))
    env["store"].enqueue_evidence(e1)
    counts = deliver_evidence(env["market"], env["store"], env["ev"], clock=env["clock"],
                              sleep=env["clock"].sleep)
    assert counts["failed"] == 1 and env["market"].evidence_posts == 1
    assert env["store"].get_evidence(e1["evidence_id"])["status"] == "FAILED"


def test_token_never_logged(env, caplog):
    caplog.set_level(logging.DEBUG)
    s = env["session"]
    env["http"].post("/admin/faults", json={"path": "*", "status": 503, "count": 2})
    submit(env, payload_for(s))
    submit(env, payload_for(s, event_id="evt-0002"))             # 409 stale
    bad = MarketClient("http://testserver", "wrong-token", http=env["http"])
    submit(env, payload_for(s, event_id="evt-0003"), market=bad)
    ev = env["ev"].log_agent_event(s["event_id"], "ERROR", "AUTH", None,
                                   {"authorization": f"Bearer {TOKEN}", "market_api_token": TOKEN})
    env["store"].enqueue_evidence(ev)
    deliver_evidence(env["client"], env["store"], env["ev"])
    files = [p for p in env["root"].rglob("*") if p.is_file()]
    assert files
    for p in files:
        assert TOKEN not in p.read_text(encoding="utf-8"), p
    assert TOKEN not in caplog.text
