import pytest

from nvda import metrics, policy
from nvda.config import ConfigError, load_settings
from nvda.contracts import PredictionEnvelope


def test_offline_starts_without_credentials(offline_env):
    s = load_settings(offline_env)
    assert s.data_mode == "offline" and not s.is_replay
    assert s.roll_no == "23i-0713"


def test_replay_rejects_missing_credentials(offline_env):
    env = dict(offline_env, DATA_MODE="replay")
    with pytest.raises(ConfigError, match="MARKET_API_TOKEN"):
        load_settings(env)


def test_replay_rejects_v1_suffix(offline_env):
    env = dict(offline_env, DATA_MODE="replay", MARKET_API_URL="https://x/v1",
               MARKET_API_TOKEN="t", SESSION_ID="s")
    with pytest.raises(ConfigError, match="/v1"):
        load_settings(env)


def test_roll_no_preserves_leading_zeros(offline_env):
    assert load_settings(dict(offline_env, ROLL_NO="0071")).roll_no == "0071"


def test_policy_not_env_overridable(monkeypatch):
    monkeypatch.setenv("PSI_ACTIONABLE", "9")
    import importlib
    assert importlib.reload(policy).PSI_ACTIONABLE == 0.25


def test_envelope_rejects_out_of_range_probability():
    base = dict(roll_no="23i-0713", session_id="s", event_id="e", as_of="2025-03-06",
                target_date="2025-03-07", status="PREDICTED", direction="UP",
                model_version="nvda-v1", model_sha256="a" * 64, trained_through="2025-03-05",
                data_sha256="b" * 64, drift_detected=False, reason_code="OK")
    PredictionEnvelope(**base, probability_up=0.63)
    with pytest.raises(ValueError):
        PredictionEnvelope(**base, probability_up=1.2)


def test_required_metric_names_exist():
    from prometheus_client import generate_latest
    text = generate_latest().decode()
    for name in ("nvda_predictions_total", "nvda_data_validation_failures_total", "nvda_drift_detected",
                 "nvda_model_retrains_total", "nvda_prediction_latency_seconds",
                 "nvda_submission_failures_total"):
        assert name in text
    assert metrics.DRIFT_DETECTED is not None
