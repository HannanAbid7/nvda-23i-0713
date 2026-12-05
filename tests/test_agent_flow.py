"""Agent loop end to end: OfflineMarket and the CP4 mock server, with fakes for the model
registry, training, quality gate and drift statistics (real ones are wired at CP10)."""
from __future__ import annotations

import csv
import json
import math
import threading
from pathlib import Path

import pytest

from mock_server.testing import SESSION, TOKEN, FakeClock, make_mock
from nvda import metrics, policy
from nvda.agent import client as client_mod
from nvda.agent.client import ConflictError, ContractError, MarketClient
from nvda.agent.loop import build_agent, build_market
from nvda.agent.offline import OfflineMarket
from nvda.config import load_settings
from nvda.contracts import Candidate, Diagnosis, DriftResult, GateResult
from nvda.ml.train import InsufficientDataError
from tests.conftest import make_bars


# ---------------------------------------------------------------- fakes
class FakeModel:
    def __init__(self, version, trained_through=None, sha256="c" * 64, prob=0.56):
        self.version, self.trained_through, self.sha256, self.path = version, trained_through, sha256, None
        self.prob = prob

    def predict_proba_up(self, features):
        assert list(features.columns)[0] == "ret_1"            # feature frame, not raw bars
        return [self.prob] * len(features)


class FakeRegistry:
    def __init__(self, trained_through=None):
        self.models = [FakeModel("nvda-v1", trained_through)]
        self.rejected = []

    def current(self):
        return self.models[-1]

    def next_version(self):
        return f"nvda-v{len(self.models) + 1}"

    def promote(self, candidate, gate_details):
        m = FakeModel(candidate.version, candidate.trained_through, candidate.sha256, prob=0.61)
        self.models.append(m)
        return m

    def record_rejection(self, candidate, gate_details):
        self.rejected.append(candidate.version)


def fake_train(bars, strategy, trigger, version, out_dir, data_sha256, mlflow_uri=""):
    return Candidate(version=version, artifact_path=Path(out_dir) / version / "model.joblib",
                     sha256="d" * 64, trained_through=bars["date"].iloc[-1],
                     data_sha256=data_sha256 or "e" * 64, strategy=strategy, trigger=trigger,
                     metrics={"brier": 0.247}, params={"C": 0.01, "w": 0.5}, mlflow_run_id=None)


def gate(passed):
    def fn(candidate, incumbent, bars):
        return GateResult(passed=passed, criteria={"brier_vs_baseline": {
            "value": 0.247, "threshold": 0.255, "passed": passed}},
            metrics={"candidate_brier": 0.247}, eval_window=("2016-01-01", "2016-03-31"))
    return fn


class FakeDrift:
    """force=None: |log(vol ratio)| of ret_1 as a PSI stand-in; True/False forces the result."""

    def __init__(self, force=None, severe=False):
        self.force, self.severe = force, severe

    def data_drift(self, ref, cur):
        sufficient = len(cur) >= policy.DRIFT_MIN_CURRENT and len(ref) >= policy.DRIFT_MIN_CURRENT
        if self.force is not None:
            stat = 0.6 if self.severe else (0.3 if self.force else 0.02)
            det = bool(self.force)
        else:
            stat = abs(math.log(cur["ret_1"].std() / ref["ret_1"].std())) if sufficient else 0.0
            det = sufficient and stat > policy.PSI_ACTIONABLE
        return DriftResult("data", det, {"psi_ret_1": stat, "max_psi": stat},
                           policy.PSI_ACTIONABLE, len(ref), len(cur), sufficient,
                           severe=det and (self.severe or stat > policy.PSI_SEVERE))

    def performance_drift(self, matured):
        return DriftResult("performance", False, {}, policy.PERF_BRIER_MARGIN, 0, len(matured),
                           len(matured) >= policy.PERF_MIN_MATURED)

    def label_shift(self, ref, recent):
        return DriftResult("label", False, {}, policy.LABEL_SHIFT_DELTA, len(ref), len(recent), False)

    def diagnose(self, data, perf, label, n_failures):
        causes = ([policy.CAUSE_DATA_QUALITY] if n_failures else []) + \
            ([policy.CAUSE_COVARIATE] if data.detected else [])
        actionable = data.detected
        return Diagnosis(causes=causes, actionable=actionable,
                         strategy=policy.STRATEGY_ALL_DATA if actionable else None,
                         severe=data.severe, results=[data, perf, label])


# ---------------------------------------------------------------- helpers
def write_csv(path, bars):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["date", "open", "high", "low", "close", "volume"])
        w.writeheader()
        w.writerows(bars)


def offline_settings(offline_env, tmp_path, n_bars=400, events=5, scenario="none", **extra):
    write_csv(tmp_path / "nvda.csv", make_bars(n_bars))
    env = dict(offline_env, OFFLINE_REPLAY_EVENTS=str(events), OFFLINE_EVENT_SECONDS="20",
               OFFLINE_SCENARIO=scenario, **extra)
    return load_settings(env)


def agent(settings, clock, registry=None, drift=None, train=fake_train, gate_fn=None,
          market=None, async_retrain=False):
    return build_agent(settings, registry=registry or FakeRegistry(), market=market, clock=clock,
                       train_fn=train, gate_fn=gate_fn or gate(True), drift=drift or FakeDrift(False),
                       async_retrain=async_retrain, sleep=clock.sleep)


def offline_agent(settings, clock, **kw):
    return agent(settings, clock, market=OfflineMarket(settings, clock=clock), **kw)


def run(loop, clock, max_ticks=500, on_tick=None):
    for _ in range(max_ticks):
        wait = loop.tick()
        if on_tick:
            on_tick(loop)
        if wait is None:
            return
        clock.t += wait
    raise AssertionError("loop did not finish")


def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()] if Path(path).exists() else []


def events_of(settings, action=None):
    rows = jsonl(settings.evidence_path / "agent_events.jsonl")
    return [r for r in rows if action is None or r["action"] == action]


def event_records(settings):
    d = settings.state_path / "events"
    return {p.stem: json.loads(p.read_text()) for p in d.glob("*.json")}


@pytest.fixture
def clock():
    return FakeClock()


# ---------------------------------------------------------------- full offline run
def test_offline_full_run_one_submission_per_event(offline_env, tmp_path, clock):
    s = offline_settings(offline_env, tmp_path, events=5)
    loop = offline_agent(s, clock)
    phases = []
    run(loop, clock, on_tick=lambda lp: phases.append(lp.state))
    assert phases[0] == "WAITING" and phases[-1] == "FINISHED"
    recs = event_records(s)
    assert sorted(recs) == [f"off-{i:04d}" for i in range(1, 6)]
    assert all(r["status"] == "ACCEPTED" and r["receipt"]["status"] == "ACCEPTED" for r in recs.values())
    assert all(r["payload"]["status"] == "PREDICTED" for r in recs.values())
    preds = jsonl(s.evidence_path / "predictions.jsonl")
    assert len(preds) == 5 and {p["http_status"] for p in preds} == {201}
    # repeated polls of the same OPEN event never produced a second decision
    drift_checks = events_of(s, "DRIFT_CHECK")
    assert [d["event_id"] for d in drift_checks] == sorted(recs)
    assert len(events_of(s, "PREDICT")) == 5
    # matured labels settled, including the final target bar shown at FINISHED
    assert len(loop.tb.state["matured"]) == 5
    assert all(m["label"] in (0, 1) for m in loop.tb.state["matured"])
    st = loop.status()
    assert set(st) == {"roll_no", "last_event_id", "state", "last_action", "model_version",
                       "drift_detected", "last_receipt_id"}
    assert st["last_event_id"] == "off-0005" and st["model_version"] == "nvda-v1"
    assert st["last_receipt_id"] == recs["off-0005"]["receipt"]["receipt_id"]
    assert st["state"] == "FINISHED" and st["drift_detected"] is False
    # raw snapshots archived untouched
    snap = json.loads((s.snapshots_path / "off-0003.json").read_text())
    assert snap["event_id"] == "off-0003" and snap["bars"][-1]["date"] == recs["off-0003"]["as_of"]
    # offline: nothing queued for central delivery
    assert not list((s.state_path / "evidence_queue").glob("*.json"))


def test_envelope_follows_spec(offline_env, tmp_path, clock):
    s = offline_settings(offline_env, tmp_path, events=2)
    run(offline_agent(s, clock), clock)
    p = event_records(s)["off-0001"]["payload"]
    assert p["direction"] == ("UP" if p["probability_up"] > 0.5 else "DOWN")
    assert p["model_version"] == "nvda-v1" and p["model_sha256"] == "c" * 64
    assert len(p["data_sha256"]) == 64 and p["reason_code"] == "OK" and p["roll_no"] == "23i-0713"
    assert p["target_date"] > p["as_of"]


def test_baseline_fallback_when_registry_empty(offline_env, tmp_path, clock):
    class Empty(FakeRegistry):
        def current(self):
            return None
    s = offline_settings(offline_env, tmp_path, events=2)
    run(offline_agent(s, clock, registry=Empty()), clock)
    p = event_records(s)["off-0001"]["payload"]
    assert p["status"] == "PREDICTED" and p["model_version"] == "baseline"
    assert 0.05 <= p["probability_up"] <= 0.95 and p["trained_through"] <= p["as_of"]


def test_broken_model_falls_back_to_baseline(offline_env, tmp_path, clock):
    reg = FakeRegistry()
    reg.models[-1].prob = float("nan")
    s = offline_settings(offline_env, tmp_path, events=1)
    run(offline_agent(s, clock, registry=reg), clock)
    assert event_records(s)["off-0001"]["payload"]["model_version"] == "baseline"


# ---------------------------------------------------------------- restart
def test_restart_mid_event_resends_identical_payload(offline_env, tmp_path, clock):
    s = offline_settings(offline_env, tmp_path, events=3)
    market = OfflineMarket(s, clock=clock)

    class CrashBeforePost:
        def __getattr__(self, name):
            return getattr(market, name)

        def post_prediction(self, payload):
            raise RuntimeError("power cut before the request left")
    loop = agent(s, clock, market=CrashBeforePost())
    loop.tick()                                   # WAITING warm-up
    clock.t += 20
    loop.tick()                                   # off-0001: decided, persisted, crash
    rec = event_records(s)["off-0001"]
    assert rec["status"] == "PENDING" and rec["receipt"] is None
    # restart: new objects, a new OfflineMarket resumes the same timeline from disk
    loop2 = offline_agent(s, clock)
    loop2.tick()
    rec2 = event_records(s)["off-0001"]
    assert rec2["status"] == "ACCEPTED" and rec2["payload"] == rec["payload"]
    assert len([d for d in events_of(s, "DRIFT_CHECK") if d["event_id"] == "off-0001"]) == 1
    run(loop2, clock)
    assert len(event_records(s)) == 3


def test_replay_restart_after_server_accept_recovers_receipt(tmp_path, clock, offline_env):
    _, http = make_mock(clock, events=3, n_bars=120)
    env = dict(offline_env, DATA_MODE="replay", MARKET_API_URL="http://testserver",
               MARKET_API_TOKEN=TOKEN, SESSION_ID=SESSION)
    s = load_settings(env)
    real = MarketClient("http://testserver", TOKEN, http=http, clock=clock, sleep=clock.sleep)

    class CrashAfterPost:
        def __getattr__(self, name):
            return getattr(real, name)

        def post_prediction(self, payload):
            real.post_prediction(payload)
            raise RuntimeError("crash after the server accepted")
    loop = agent(s, clock, market=CrashAfterPost())
    loop.tick()
    http.post("/admin/advance")
    loop.tick()
    assert event_records(s)["evt-0001"]["status"] == "PENDING"
    original = http.get("/admin/records").json()["predictions"][0]["receipt"]
    loop2 = agent(s, clock, market=real)
    loop2.tick()
    rec = event_records(s)["evt-0001"]
    assert rec["status"] == "ACCEPTED" and rec["receipt"] == original
    assert jsonl(s.evidence_path / "predictions.jsonl")[-1]["http_status"] == 200
    assert len(http.get("/admin/records").json()["predictions"]) == 1


# ---------------------------------------------------------------- replay against the mock server
def test_replay_full_session_against_mock(tmp_path, clock, offline_env):
    _, http = make_mock(clock, events=4, n_bars=120)
    env = dict(offline_env, DATA_MODE="replay", MARKET_API_URL="http://testserver",
               MARKET_API_TOKEN=TOKEN, SESSION_ID=SESSION)
    s = load_settings(env)
    client = MarketClient("http://testserver", TOKEN, http=http, clock=clock, sleep=clock.sleep)
    loop = agent(s, clock, market=client)
    assert loop.tick() == 5.0 and loop.state == "WAITING"
    for _ in range(4):
        http.post("/admin/advance")              # OPEN
        loop.tick()
        loop.tick()                               # same event polled again: no new decision
        http.post("/admin/advance")              # CLOSED
        loop.tick()
    http.post("/admin/advance")
    assert http.get("/v1/session", headers={"Authorization": f"Bearer {TOKEN}"}).json()["phase"] == "FINISHED"
    run(loop, clock)
    server = http.get("/admin/records").json()
    assert len(server["predictions"]) == 4
    assert len(server["evidence"]) == len(events_of(s))        # every trace delivered
    assert not list(s.state_path.glob("evidence_queue/*.json")) or \
        all(json.loads(p.read_text())["status"] == "SENT"
            for p in (s.state_path / "evidence_queue").glob("*.json"))
    receipts = jsonl(s.evidence_path / "agent_receipts.jsonl")
    assert {r["http_status"] for r in receipts} == {201}
    assert len(events_of(s, "DRIFT_CHECK")) == 4
    assert TOKEN not in "".join(p.read_text() for p in s.evidence_path.rglob("*") if p.is_file())


# ---------------------------------------------------------------- data quality
def test_malformed_latest_bar_abstains_and_is_not_drift(offline_env, tmp_path, clock):
    s = offline_settings(offline_env, tmp_path, events=6, scenario="malformed")
    before = metrics.DATA_VALIDATION_FAILURES_TOTAL._value.get()
    run(offline_agent(s, clock), clock)
    recs = event_records(s)
    p = {k: r["payload"] for k, r in recs.items()}
    assert p["off-0001"]["status"] == "PREDICTED"
    for eid in ("off-0002", "off-0003", "off-0004", "off-0005"):   # null/dup/neg vol/OHLC
        assert p[eid]["status"] == "ABSTAINED" and p[eid]["reason_code"] == "INVALID_DATA"
        assert p[eid]["direction"] is None and p[eid]["probability_up"] is None
        assert recs[eid]["status"] == "ACCEPTED"
    assert p["off-0006"]["status"] == "PREDICTED"                 # repaired next release
    checks = {d["event_id"]: d for d in events_of(s, "DRIFT_CHECK")}
    assert policy.CAUSE_DATA_QUALITY in checks["off-0002"]["details"]["causes"]
    assert checks["off-0002"]["details"]["actionable"] is False
    assert checks["off-0002"]["outcome"] == "DATA_QUALITY_ONLY"
    assert not events_of(s, "RETRAIN_REQUESTED")
    assert metrics.DRIFT_DETECTED._value.get() == 0
    assert metrics.DATA_VALIDATION_FAILURES_TOTAL._value.get() > before
    # the null-close bar was replaced by its repaired version in history
    hist = json.loads((s.state_path / "history.json").read_text())
    assert all(b["close"] is not None for b in hist)


# ---------------------------------------------------------------- drift -> retrain
def test_drift_retrain_promote_with_drift_unsafe_until_promotion(offline_env, tmp_path, clock):
    s = offline_settings(offline_env, tmp_path, events=5)
    release = threading.Event()

    def slow_train(*a, **k):
        assert release.wait(10)
        return fake_train(*a, **k)
    drift = FakeDrift(False)
    reg = FakeRegistry()
    loop = offline_agent(s, clock, registry=reg, drift=drift, train=slow_train, async_retrain=True)

    def on_tick(lp):
        recs = event_records(s)
        if "off-0001" in recs:
            drift.force, drift.severe = True, True          # severe covariate shift from evt 2
        if "off-0002" in recs and not release.is_set():
            assert lp.tb.retrain_running                    # polling continued meanwhile
            release.set()
            lp.tb.wait_retrain(10)
    run(loop, clock, on_tick=on_tick)
    p = {k: r["payload"] for k, r in event_records(s).items()}
    assert p["off-0001"]["status"] == "PREDICTED"
    assert p["off-0002"]["reason_code"] == "DRIFT_UNSAFE" and p["off-0002"]["drift_detected"]
    assert p["off-0003"]["status"] == "PREDICTED" and p["off-0003"]["model_version"] == "nvda-v2"
    actions = [e["action"] for e in events_of(s) if e["action"] in
               ("RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE", "REJECT")]
    assert actions[:4] == ["RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE"]
    req = events_of(s, "RETRAIN_REQUESTED")[0]["details"]
    assert req["causes"] == ["COVARIATE"] and req["strategy"] == "ALL_DATA"
    assert req["trigger_evidence_id"] and req["data_sha256"] and req["label_cutoff"]
    promote = events_of(s, "PROMOTE")[0]
    assert promote["details"]["old_version"] == "nvda-v1"
    assert promote["details"]["new_version"] == "nvda-v2" and promote["details"]["serving_verified"]
    assert loop.status()["model_version"] == "nvda-v2"


def test_drift_retrain_reject_keeps_incumbent(offline_env, tmp_path, clock):
    s = offline_settings(offline_env, tmp_path, events=3)
    reg = FakeRegistry()
    before = metrics.MODEL_RETRAINS_TOTAL.labels(outcome="rejected")._value.get()
    run(offline_agent(s, clock, registry=reg, drift=FakeDrift(True, severe=True),
                      gate_fn=gate(False)), clock)
    assert reg.rejected == ["nvda-v2"] and reg.current().version == "nvda-v1"
    assert events_of(s, "QUALITY_CHECK")[0]["outcome"] == "FAIL"
    rej = events_of(s, "REJECT")[0]
    assert rej["details"]["serving_version"] == "nvda-v1"
    assert metrics.MODEL_RETRAINS_TOTAL.labels(outcome="rejected")._value.get() == before + 1
    p = event_records(s)
    assert all(r["payload"]["reason_code"] == "DRIFT_UNSAFE" for r in p.values())
    # same cause, cooldown not elapsed -> no retrain storm
    assert len(events_of(s, "RETRAIN_REQUESTED")) == 3
    assert [e["outcome"] for e in events_of(s, "RETRAIN_REQUESTED")] == ["STARTED", "SKIPPED", "SKIPPED"]


def test_blocked_training_retries_next_event(offline_env, tmp_path, clock):
    s = offline_settings(offline_env, tmp_path, events=3)
    calls = []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise InsufficientDataError("only 120 labelled rows")
        return fake_train(*a, **k)
    reg = FakeRegistry()
    run(offline_agent(s, clock, registry=reg, drift=FakeDrift(True), train=flaky), clock)
    outcomes = [(e["action"], e["outcome"]) for e in events_of(s)
                if e["action"] in ("RETRAIN_REQUESTED", "TRAIN", "PROMOTE")]
    assert outcomes[:2] == [("RETRAIN_REQUESTED", "STARTED"), ("TRAIN", "BLOCKED")]
    assert ("RETRAIN_REQUESTED", "STARTED") in outcomes[2:] and ("PROMOTE", "SERVING") in outcomes
    assert events_of(s, "RETRAIN_REQUESTED")[1]["details"]["reason"] == "retry_blocked"
    assert reg.current().version == "nvda-v2"


def test_insufficient_history_blocks_before_training(offline_env, tmp_path, clock):
    s = offline_settings(offline_env, tmp_path, n_bars=150, events=3)
    calls = []
    run(offline_agent(s, clock, drift=FakeDrift(True),
                      train=lambda *a, **k: calls.append(1)), clock)
    req = events_of(s, "RETRAIN_REQUESTED")
    assert [r["outcome"] for r in req] == ["BLOCKED"] * 3            # retried each event
    assert req[0]["details"]["labelled_rows"] < policy.MIN_LABELLED_ROWS_TO_RETRAIN
    assert calls == []
    assert all(r["payload"]["status"] == "PREDICTED" for r in event_records(s).values())


def test_retrigger_rule_d10(offline_env, tmp_path, clock):
    s = offline_settings(offline_env, tmp_path, events=1)
    tb = offline_agent(s, clock).tb

    def diag(causes, on=False, actionable=True):
        return Diagnosis(causes=causes, actionable=actionable, strategy="ALL_DATA", severe=False,
                         details={"drift_turned_on": on})
    assert tb.should_retrain(diag([], actionable=False)) == (False, "no_actionable_alert")
    assert tb.should_retrain(diag(["COVARIATE"], on=True)) == (True, "drift_turned_on")
    tb.state.update(last_retrain_at=3, last_alert_causes=["COVARIATE"], events_processed=4)
    assert tb.should_retrain(diag(["COVARIATE"])) == (False, "cooldown_active")
    assert tb.should_retrain(diag(["COVARIATE", "DATA_QUALITY"])) == (False, "cooldown_active")
    assert tb.should_retrain(diag(["CONCEPT"])) == (True, "cause_changed")
    tb.state["events_processed"] = 3 + policy.RETRAIN_COOLDOWN_EVENTS
    assert tb.should_retrain(diag(["COVARIATE"])) == (True, "cooldown_elapsed")
    tb.state.update(events_processed=4, retrain_blocked=True)
    assert tb.should_retrain(diag(["COVARIATE"])) == (True, "retry_blocked")


# ---------------------------------------------------------------- offline isolation
def test_offline_never_constructs_market_client(offline_env, tmp_path, clock, monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("offline mode must not create a MarketClient / network client")
    monkeypatch.setattr(client_mod.MarketClient, "__init__", forbidden)
    import httpx
    monkeypatch.setattr(httpx.Client, "send", forbidden)
    s = offline_settings(offline_env, tmp_path, events=2)
    market = build_market(s, clock=clock)
    assert isinstance(market, OfflineMarket)
    loop = agent(s, clock, market=market)
    run(loop, clock)
    assert loop.tb.flush_evidence() is None
    assert len(event_records(s)) == 2


def test_offline_market_idempotency_rules(offline_env, tmp_path, clock):
    s = offline_settings(offline_env, tmp_path, events=3)
    m = OfflineMarket(s, clock=clock)
    assert m.get_session().phase == "WAITING" and m.get_bars(750).event_id is None
    clock.t += 20
    sess = m.get_session()
    assert sess.phase == "OPEN" and m.get_bars(5).bars[-1]["date"] == sess.as_of
    p = {"schema_version": "1.0", "roll_no": "23i-0713", "session_id": sess.session_id,
         "event_id": sess.event_id, "symbol": "NVDA", "as_of": sess.as_of,
         "target_date": sess.next_session, "status": "PREDICTED", "direction": "UP",
         "probability_up": 0.6, "model_version": "nvda-v1", "model_sha256": None,
         "trained_through": None, "data_sha256": "b" * 64, "drift_detected": False,
         "reason_code": "OK"}
    st, r1 = m.post_prediction(p)
    st2, r2 = m.post_prediction(p)
    assert (st, st2) == (201, 200) and r1 == r2
    with pytest.raises(ConflictError):
        m.post_prediction(dict(p, probability_up=0.7))
    with pytest.raises(ContractError):
        m.post_prediction(dict(p, direction="DOWN"))
    clock.t += 17                                                  # past the 80 % deadline
    assert m.get_session().phase == "CLOSED"
    with pytest.raises(ConflictError):
        m.post_prediction(dict(p, event_id="off-9999"))
    assert m.post_prediction(p)[0] == 200                          # receipt recovery
    assert OfflineMarket(s, clock=clock).post_prediction(p) == (200, r1)   # survives restart
    clock.t += 1000
    assert m.get_session().phase == "FINISHED"


def test_offline_drift_scenario_changes_regime(offline_env, tmp_path, clock):
    s = offline_settings(offline_env, tmp_path, events=40, scenario="drift")
    base = offline_settings(offline_env, tmp_path, events=40, scenario="none")
    d, n = OfflineMarket(s, clock=clock).bars, OfflineMarket(base, clock=clock).bars
    tail = lambda bs: [abs(bs[i]["close"] / bs[i - 1]["close"] - 1) for i in range(len(bs) - 15, len(bs))]
    assert sum(tail(d)) > 2 * sum(tail(n))
