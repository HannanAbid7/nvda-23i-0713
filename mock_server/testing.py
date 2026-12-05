"""Test helpers for the mock instructor API (fake clock, in-process client, payload builder)."""
from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from mock_server import scenarios
from mock_server.app import MockConfig, create_app

TOKEN = "tok-SECRET-9f8e7d6c5b4a"
ROLL = "23i-0713"
SESSION = "mock-test"


class FakeClock:
    """Deterministic server/client clock; sleep() advances time and is recorded."""

    def __init__(self, t: float = 1_800_000_000.0):
        self.t = t
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


def make_mock(clock: FakeClock, scenario: str = "none", events: int = 5, n_bars: int = 80,
              window: float = 90.0, **kw: Any):
    cfg = MockConfig(session_id=SESSION, tokens={TOKEN: ROLL, "other-token": "99X-0001"},
                     replay_events=events, scenario=scenario, event_window=window, **kw)
    app = create_app(cfg, clock=clock, bars=scenarios.synthetic_bars(n_bars))
    return app, TestClient(app, base_url="http://testserver")


def auth(token: str = TOKEN) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def payload_for(session: dict[str, Any], prob: float = 0.6, **overrides: Any) -> dict[str, Any]:
    p = {"schema_version": "1.0", "roll_no": ROLL, "session_id": session["session_id"],
         "event_id": session["event_id"], "symbol": "NVDA", "as_of": session["as_of"],
         "target_date": session["next_session"], "status": "PREDICTED",
         "direction": "UP" if prob > 0.5 else "DOWN", "probability_up": prob,
         "model_version": "nvda-v1", "model_sha256": "a" * 64, "trained_through": session["as_of"],
         "data_sha256": "b" * 64, "drift_detected": False, "reason_code": "OK"}
    p.update(overrides)
    return p
