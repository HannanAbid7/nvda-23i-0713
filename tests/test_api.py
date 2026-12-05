"""Track D. REST API contract tests (offline, no network)."""
from __future__ import annotations

import threading

import pytest
from fastapi.testclient import TestClient

from nvda.api.app import STATUS_KEYS, Components, create_app
from nvda.config import ConfigError, load_settings

REQUIRED_METRICS = ("nvda_predictions_total", "nvda_data_validation_failures_total",
                    "nvda_drift_detected", "nvda_model_retrains_total",
                    "nvda_prediction_latency_seconds", "nvda_submission_failures_total")


@pytest.fixture
def settings(offline_env):
    return load_settings(offline_env)


@pytest.fixture
def client(settings):
    """Real component wiring; whatever tracks are still stubs must not break the API."""
    with TestClient(create_app(settings)) as c:
        yield c


# ---------------------------------------------------------------- degraded start (stubs / no model)
def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "roll_no": "23i-0713"}


def test_ready_503_without_model(client):
    r = client.get("/ready")
    assert r.status_code == 503
    assert r.json() == {"ready": False, "model_version": None}


def test_prediction_latest_404_before_first_attempt(client):
    assert client.get("/prediction/latest").status_code == 404


def test_agent_status_fields_nullable_before_first_event(client):
    r = client.get("/agent/status")
    assert r.status_code == 200
    body = r.json()
    assert set(STATUS_KEYS) <= set(body)
    assert body["roll_no"] == "23i-0713"


def test_metrics_exposes_required_names(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    for name in REQUIRED_METRICS:
        assert name in r.text, name
    assert 'nvda_predictions_total{status="PREDICTED"}' in r.text
    assert 'nvda_model_retrains_total{outcome="rejected"}' in r.text


def test_roll_no_string_preserved(offline_env):
    s = load_settings(dict(offline_env, ROLL_NO="0071"))
    with TestClient(create_app(s)) as c:
        assert c.get("/health").json()["roll_no"] == "0071"


# ---------------------------------------------------------------- config / network safety
def test_offline_never_builds_network_client(settings, monkeypatch):
    import nvda.agent.client as client_mod

    built = []

    class Spy:
        def __init__(self, *a, **k):
            built.append((a, k))

    monkeypatch.setattr(client_mod, "MarketClient", Spy)
    with TestClient(create_app(settings)) as c:
        assert c.get("/health").status_code == 200
    assert built == []


def test_replay_missing_credentials_fails_startup(offline_env, monkeypatch):
    for k, v in dict(offline_env, DATA_MODE="replay").items():
        monkeypatch.setenv(k, v)
    for k in ("MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(ConfigError, match="replay mode requires"):
        with TestClient(create_app()):
            pass


def test_module_app_import_safe():
    import nvda.api.app as mod
    assert mod.app.state.components is None  # nothing built until startup


# ---------------------------------------------------------------- healthy path with fakes
ENVELOPE = {"schema_version": "1.0", "roll_no": "23i-0713", "session_id": "s", "event_id": "e1",
            "symbol": "NVDA", "as_of": "2018-02-07", "target_date": "2018-02-08",
            "status": "PREDICTED", "direction": "UP", "probability_up": 0.56,
            "model_version": "nvda-v1", "model_sha256": "a" * 64,
            "trained_through": "2018-02-06", "data_sha256": "b" * 64,
            "drift_detected": False, "reason_code": "OK"}


class FakeModel:
    version, sha256, trained_through, path = "nvda-v1", "a" * 64, "2018-02-06", None


class FakeRegistry:
    def current(self):
        return FakeModel()


class FakeStore:
    def latest_prediction(self):
        return {"event_id": "e1", "payload": ENVELOPE, "receipt": None, "status": "PENDING"}


class FakeLoop:
    def __init__(self):
        self.ran = threading.Event()

    def run(self, stop):
        self.ran.set()
        stop.wait(5)

    def status(self):
        return {"roll_no": "23i-0713", "last_event_id": "e1", "state": "SUBMITTED",
                "last_action": "SUBMIT", "model_version": "nvda-v1", "drift_detected": False,
                "last_receipt_id": "r1", "market_api_token": "must-not-leak"}


@pytest.fixture
def healthy(settings):
    loop = FakeLoop()

    def build(s):
        return Components(settings=s, store=FakeStore(), registry=FakeRegistry(),
                          market=object(), loop=loop)

    with TestClient(create_app(settings, build=build)) as c:
        yield c, loop


def test_ready_200_with_model(healthy):
    c, _ = healthy
    r = c.get("/ready")
    assert r.status_code == 200
    assert r.json() == {"ready": True, "model_version": "nvda-v1"}


def test_prediction_latest_returns_envelope(healthy):
    c, _ = healthy
    r = c.get("/prediction/latest")
    assert r.status_code == 200
    assert r.json() == ENVELOPE


def test_agent_loop_started_and_status_scrubbed(healthy):
    c, loop = healthy
    assert loop.ran.wait(2), "lifespan must start AgentLoop.run in a background thread"
    body = c.get("/agent/status").json()
    assert body["state"] == "SUBMITTED" and body["last_receipt_id"] == "r1"
    assert "market_api_token" not in body
