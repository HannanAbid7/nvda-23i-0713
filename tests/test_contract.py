"""Instructor contract: mock API behaviour and MarketClient against it (in-process, no network)."""
from __future__ import annotations

import json
import socket

import pytest

from mock_server.testing import ROLL, SESSION, TOKEN, FakeClock, auth, make_mock, payload_for
from nvda.agent.client import (AuthError, ConflictError, ContractError, MarketClient,
                               TransientError, parse_retry_after)
from nvda.contracts import AgentEventEnvelope, BarsResponse, PredictionEnvelope, SessionInfo


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def mock(clock):
    return make_mock(clock)


@pytest.fixture
def client(mock, clock):
    _, http = mock
    return MarketClient("http://testserver", TOKEN, http=http, clock=clock, sleep=clock.sleep)


def advance(http, n=1):
    for _ in range(n):
        r = http.post("/admin/advance")
    return r.json()


def evidence(session, evidence_id="e-1", event_id=None, **kw):
    ev = {"schema_version": "1.0", "roll_no": ROLL, "session_id": session["session_id"],
          "event_id": event_id, "evidence_id": evidence_id, "timestamp_utc": "2026-12-05T10:00:15Z",
          "action": "DRIFT_CHECK", "outcome": "DETECTED", "model_version": "nvda-v1",
          "details": {"statistic": 0.31, "threshold": 0.25}}
    ev.update(kw)
    return ev


# ---------------------------------------------------------------- auth
def test_auth_required(mock):
    _, http = mock
    assert http.get("/v1/session").status_code == 401
    r = http.get("/v1/session", headers=auth("wrong"))
    assert r.status_code == 401 and set(r.json()) == {"error_code", "message"}


def test_client_maps_401_to_auth_error(mock, clock):
    _, http = mock
    bad = MarketClient("http://testserver", "wrong", http=http, clock=clock, sleep=clock.sleep)
    with pytest.raises(AuthError) as ei:
        bad.get_session()
    assert ei.value.status == 401 and clock.sleeps == []          # never retried


def test_identity_mismatch_is_403(mock, client):
    _, http = mock
    s = advance(http)
    r = http.post("/v1/predictions", json=payload_for(s, roll_no="99X-0001"), headers=auth())
    assert r.status_code == 403


# ---------------------------------------------------------------- session phases and bars
def test_session_phases_and_shapes(mock, client):
    _, http = mock
    s = client.get_session()
    assert isinstance(s, SessionInfo)
    assert s.phase == "WAITING" and s.event_id is None and s.as_of is None and s.deadline_utc is None
    assert s.mode == "REPLAY" and s.poll_seconds == 5 and s.session_id == SESSION
    warm = client.get_bars(750)
    assert isinstance(warm, BarsResponse) and warm.event_id is None and warm.as_of is None
    assert len(warm.bars) > 0

    advance(http)
    s1 = client.get_session()
    assert s1.phase == "OPEN" and s1.event_id == "evt-0001" and s1.deadline_utc.endswith("Z")
    assert s1.next_session > s1.as_of
    b1 = client.get_bars(750)
    assert (b1.session_id, b1.event_id, b1.as_of) == (s1.session_id, s1.event_id, s1.as_of)
    assert b1.bars[-1]["date"] == s1.as_of                       # visible only through as_of
    assert all(b["date"] <= s1.as_of for b in b1.bars)
    assert set(b1.bars[-1]) == {"date", "open", "high", "low", "close", "volume"}
    assert len(b1.bars) == len(warm.bars) + 1

    advance(http)
    assert client.get_session().phase == "CLOSED"
    advance(http)
    s2 = client.get_session()
    assert s2.phase == "OPEN" and s2.event_id == "evt-0002" and s2.as_of == s1.next_session

    advance(http, 8)                                             # 5 events total
    fin = client.get_session()
    assert fin.phase == "FINISHED" and fin.event_id is None and fin.next_session is None
    assert fin.deadline_utc is None and fin.evidence_deadline_utc is not None
    assert client.get_bars(1500).bars[-1]["date"] == fin.as_of   # final target bar visible


def test_bars_limit_bounds(mock, client):
    _, http = mock
    assert http.get("/v1/bars?limit=0", headers=auth()).status_code == 422
    assert http.get("/v1/bars?limit=1501", headers=auth()).status_code == 422
    assert len(client.get_bars(3).bars) == 3
    with pytest.raises(ValueError):
        client.get_bars(0)


def test_open_event_closes_at_deadline(mock, client, clock):
    _, http = mock
    advance(http)
    clock.t += 91
    assert client.get_session().phase == "CLOSED"


def test_timer_mode_auto_advances(clock):
    _, http = make_mock(clock, phase_seconds=10, window=5)
    c = MarketClient("http://testserver", TOKEN, http=http, clock=clock, sleep=clock.sleep)
    assert c.get_session().phase == "WAITING"
    clock.t += 10
    assert c.get_session().phase == "OPEN"
    clock.t += 5
    assert c.get_session().phase == "CLOSED"
    clock.t += 10
    assert c.get_session().event_id == "evt-0002"


# ---------------------------------------------------------------- predictions
def test_prediction_201_then_identical_200_same_receipt(mock, client):
    _, http = mock
    s = advance(http)
    p = payload_for(s)
    PredictionEnvelope.model_validate(p)                         # our contract model agrees
    st1, r1 = client.post_prediction(p)
    st2, r2 = client.post_prediction(p)
    assert (st1, st2) == (201, 200) and r1 == r2
    assert set(r1) == {"receipt_id", "accepted_at", "status"} and r1["status"] == "ACCEPTED"
    assert len(r1["receipt_id"]) == 32


def test_conflicting_resubmit_409(mock, client):
    _, http = mock
    s = advance(http)
    client.post_prediction(payload_for(s, prob=0.6))
    with pytest.raises(ConflictError) as ei:
        client.post_prediction(payload_for(s, prob=0.4))
    assert ei.value.status == 409


def test_closed_event_rejects_new_but_returns_identical(mock, client):
    _, http = mock
    s = advance(http)
    p = payload_for(s)
    client.post_prediction(p)
    advance(http)                                                # CLOSED
    assert client.post_prediction(p)[0] == 200                   # receipt recovery allowed
    s_new = advance(http)                                        # evt-0002 OPEN
    with pytest.raises(ConflictError):                           # stale evt-0001 new record
        client.post_prediction(payload_for(s, event_id="evt-0001", prob=0.3))
    assert client.post_prediction(payload_for(s_new))[0] == 201


def test_after_deadline_409(mock, client, clock):
    _, http = mock
    s = advance(http)
    clock.t += 120
    with pytest.raises(ConflictError):
        client.post_prediction(payload_for(s))


@pytest.mark.parametrize("bad", [
    {"probability_up": 1.2},
    {"direction": "DOWN"},                                       # inconsistent with 0.6
    {"extra_field": 1},
    {"roll_no": 230713},                                         # roll number must be a string
    {"status": "ABSTAINED"},                                     # abstain needs null prob/direction
    {"model_sha256": "ABC"},
])
def test_schema_violations_422(mock, client, bad):
    _, http = mock
    s = advance(http)
    with pytest.raises(ContractError) as ei:
        client.post_prediction(payload_for(s, **bad))
    assert ei.value.status == 422


def test_abstention_accepted(mock, client):
    _, http = mock
    s = advance(http)
    p = payload_for(s, status="ABSTAINED", direction=None, probability_up=None,
                    reason_code="INVALID_DATA", data_sha256=None)
    assert client.post_prediction(p)[0] == 201


def test_missing_key_422(mock, client):
    _, http = mock
    s = advance(http)
    p = payload_for(s)
    del p["drift_detected"]
    with pytest.raises(ContractError):
        client.post_prediction(p)


# ---------------------------------------------------------------- agent events
def test_agent_event_idempotency_and_limits(mock, client):
    _, http = mock
    s = advance(http)
    ev = evidence(s, event_id=s["event_id"])
    AgentEventEnvelope.model_validate(ev)
    assert client.post_agent_event(ev)[0] == 201
    st, rec = client.post_agent_event(ev)
    assert st == 200 and rec["status"] == "ACCEPTED"
    with pytest.raises(ConflictError):
        client.post_agent_event(dict(ev, outcome="NOT_DETECTED"))
    with pytest.raises(ConflictError):                           # never released event
        client.post_agent_event(evidence(s, "e-2", event_id="evt-9999"))
    with pytest.raises(ContractError) as ei:
        client.post_agent_event(evidence(s, "e-3", details={"blob": "x" * 70_000}))
    assert ei.value.status == 413
    with pytest.raises(ContractError):
        client.post_agent_event(evidence(s, "e-4", action="DANCE"))
    with pytest.raises(ContractError):
        client.post_agent_event(evidence(s, "e-5", timestamp_utc="2026-12-05 10:00"))
    with pytest.raises(ContractError):
        client.post_agent_event(evidence(s, "x" * 129))
    assert client.post_agent_event(evidence(s, "e-6"))[0] == 201  # session-level (null event)


def test_evidence_accepted_after_close_until_cutoff(mock, client, clock):
    _, http = mock
    s = advance(http)
    advance(http, 10)                                            # FINISHED
    assert client.get_session().phase == "FINISHED"
    assert client.post_agent_event(evidence(s, "late-1", event_id="evt-0001"))[0] == 201
    clock.t += 601
    with pytest.raises(ConflictError):
        client.post_agent_event(evidence(s, "late-2", event_id="evt-0001"))


# ---------------------------------------------------------------- transient errors
def test_429_retry_after_honoured(mock, client, clock):
    _, http = mock
    http.post("/admin/faults", json={"path": "/v1/session", "status": 429, "count": 2,
                                     "retry_after": 3})
    assert client.get_session().phase == "WAITING"
    assert clock.sleeps == [3.0, 3.0]


def test_503_retried_with_backoff(mock, client, clock):
    _, http = mock
    http.post("/admin/faults", json={"path": "/v1/bars", "status": 503, "count": 2})
    assert client.get_bars(10).bars
    assert clock.sleeps == [0.5, 1.0]


def test_transient_gives_up_at_deadline(mock, client, clock):
    _, http = mock
    http.post("/admin/faults", json={"path": "*", "status": 503, "count": 100, "retry_after": 4})
    with pytest.raises(TransientError) as ei:
        client.get_session(deadline=clock() + 10)
    assert ei.value.status == 503 and sum(clock.sleeps) <= 10


def test_post_is_single_attempt(mock, client):
    _, http = mock
    s = advance(http)
    http.post("/admin/faults", json={"path": "/v1/predictions", "status": 503, "count": 1})
    with pytest.raises(TransientError):
        client.post_prediction(payload_for(s))
    assert client.post_prediction(payload_for(s))[0] == 201


def test_transport_error_is_transient():
    with socket.socket() as sock:                                # find a closed local port
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    c = MarketClient(f"http://127.0.0.1:{port}", TOKEN, timeout=0.5, sleep=lambda s: None)
    with pytest.raises(TransientError) as ei:
        c.get_session(deadline=0)                                # no retry budget
    assert ei.value.status is None and TOKEN not in str(ei.value)


def test_retry_after_parsing():
    assert parse_retry_after("2") == 2.0
    assert parse_retry_after(None) is None and parse_retry_after("soon") is None
    assert parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT", now=1445412470.0) == 10.0


def test_invalid_session_response_is_contract_error(clock):
    import httpx
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"phase": "OPEN"}))
    c = MarketClient("http://x", TOKEN, http=httpx.Client(transport=transport), clock=clock,
                     sleep=clock.sleep)
    with pytest.raises(ContractError):
        c.get_session()


def test_client_sends_bearer_and_json_content_type(clock):
    import httpx
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(201, json={"receipt_id": "r", "accepted_at": "t", "status": "ACCEPTED"})
    c = MarketClient("http://x/", TOKEN, http=httpx.Client(transport=httpx.MockTransport(handler)))
    c.post_prediction({"a": 1})
    assert seen[0].headers["authorization"] == f"Bearer {TOKEN}"
    assert seen[0].headers["content-type"] == "application/json"
    assert str(seen[0].url) == "http://x/v1/predictions"
    assert TOKEN not in repr(c)


# ---------------------------------------------------------------- scenarios
def test_malformed_scenario_and_repair_on_next_release(clock):
    _, http = make_mock(clock, scenario="malformed", events=6)
    c = MarketClient("http://testserver", TOKEN, http=http, clock=clock, sleep=clock.sleep)
    seen = {}
    for k in range(5):                                           # releases 0..4
        http.post("/admin/advance")
        if k:
            http.post("/admin/advance")                          # CLOSED -> next OPEN
        seen[k] = c.get_bars(1500).bars
    assert all(b["close"] is not None for b in seen[0])          # release 0 clean
    assert seen[1][-1]["close"] is None                          # null close
    repaired = [b for b in seen[2] if b["date"] == seen[1][-1]["date"]]
    assert len(repaired) == 1 and repaired[0]["close"] is not None   # repaired next release
    assert seen[2][-1]["date"] == seen[2][-2]["date"]            # duplicate date
    assert seen[3][-1]["volume"] < 0                             # negative volume
    assert seen[4][-1]["high"] < seen[4][-1]["low"]              # invalid OHLC
    assert seen[4][-2]["volume"] >= 0                            # neg volume repaired


def test_repair_scenario_corrects_previous_value(clock):
    _, http = make_mock(clock, scenario="repair", events=4)
    c = MarketClient("http://testserver", TOKEN, http=http, clock=clock, sleep=clock.sleep)
    http.post("/admin/advance")
    http.post("/admin/advance")
    http.post("/admin/advance")                                  # release 1 (wrong close)
    wrong = c.get_bars(5).bars[-1]
    http.post("/admin/advance")
    http.post("/admin/advance")                                  # release 2
    fixed = [b for b in c.get_bars(5).bars if b["date"] == wrong["date"]][0]
    assert fixed["close"] != wrong["close"]


def test_drift_scenario_changes_regime(clock):
    from mock_server import scenarios
    base = scenarios.synthetic_bars(200)
    drifted = scenarios.apply_series_scenario("drift", base, 100)
    assert drifted[:150] == base[:150]
    r = lambda bs: [abs(bs[i]["close"] / bs[i - 1]["close"] - 1) for i in range(151, 200)]
    assert sum(r(drifted)) > 2 * sum(r(base))
    assert all(b["high"] >= max(b["open"], b["close"]) - 1e-6 and b["low"] <= min(b["open"], b["close"]) + 1e-6
               for b in drifted)
