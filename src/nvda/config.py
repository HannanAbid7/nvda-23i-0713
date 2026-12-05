"""Runtime configuration from environment variables.

Runtime settings only (connection, paths, polling). Decision criteria live in
``nvda.policy`` and are intentionally NOT configurable from the environment.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class ConfigError(ValueError):
    pass


def _int(name: str, default: int, lo: int | None = None, hi: int | None = None) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        value = int(raw) if raw else default
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        raise ConfigError(f"{name}={value} outside [{lo}, {hi}]")
    return value


@dataclass(frozen=True)
class Settings:
    roll_no: str
    data_mode: str  # "offline" | "replay"
    dataset_path: Path
    market_api_url: str
    market_api_token: str
    session_id: str
    poll_seconds: int
    bars_limit: int
    evidence_path: Path
    models_path: Path
    mlflow_tracking_uri: str
    offline_event_seconds: int
    offline_replay_events: int
    offline_scenario: str  # "none" | "drift" | "malformed" | "concept"

    @property
    def is_replay(self) -> bool:
        return self.data_mode == "replay"

    @property
    def state_path(self) -> Path:
        return self.evidence_path / "state"

    @property
    def snapshots_path(self) -> Path:
        return self.evidence_path / "snapshots"


def load_settings(env: dict[str, str] | None = None) -> Settings:
    """Read and validate settings. Replay mode without credentials fails loudly."""
    if env is not None:
        saved = dict(os.environ)
        os.environ.clear()
        os.environ.update(env)
    try:
        roll_no = os.environ.get("ROLL_NO", "").strip()
        if not roll_no:
            raise ConfigError("ROLL_NO is required")
        data_mode = os.environ.get("DATA_MODE", "offline").strip().lower()
        if data_mode not in {"offline", "replay"}:
            raise ConfigError(f"DATA_MODE must be offline or replay, got {data_mode!r}")
        url = os.environ.get("MARKET_API_URL", "").strip().rstrip("/")
        token = os.environ.get("MARKET_API_TOKEN", "").strip()
        session_id = os.environ.get("SESSION_ID", "").strip()
        if data_mode == "replay":
            missing = [n for n, v in (("MARKET_API_URL", url), ("MARKET_API_TOKEN", token),
                                      ("SESSION_ID", session_id)) if not v]
            if missing:
                raise ConfigError(f"replay mode requires {', '.join(missing)}")
            if url.endswith("/v1"):
                raise ConfigError("MARKET_API_URL must be the base URL without /v1")
        scenario = os.environ.get("OFFLINE_SCENARIO", "none").strip().lower()
        if scenario not in {"none", "drift", "malformed", "concept"}:
            raise ConfigError(f"OFFLINE_SCENARIO invalid: {scenario!r}")
        return Settings(
            roll_no=roll_no,
            data_mode=data_mode,
            dataset_path=Path(os.environ.get("DATASET_PATH", "/data/nvda.csv")),
            market_api_url=url,
            market_api_token=token,
            session_id=session_id,
            poll_seconds=_int("POLL_SECONDS", 5, lo=1),
            bars_limit=_int("BARS_LIMIT", 750, lo=1, hi=1500),
            evidence_path=Path(os.environ.get("EVIDENCE_PATH", "/evidence")),
            models_path=Path(os.environ.get("MODELS_PATH", "/models")),
            mlflow_tracking_uri=os.environ.get("MLFLOW_TRACKING_URI", "").strip(),
            offline_event_seconds=_int("OFFLINE_EVENT_SECONDS", 10, lo=1),
            offline_replay_events=_int("OFFLINE_REPLAY_EVENTS", 120, lo=1),
            offline_scenario=scenario,
        )
    finally:
        if env is not None:
            os.environ.clear()
            os.environ.update(saved)
