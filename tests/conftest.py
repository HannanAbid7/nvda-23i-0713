"""Shared fixtures. Fabricated bars only (no real NVDA prices needed for unit tests)."""
from __future__ import annotations

import math
import random
from datetime import date, timedelta

import pytest


def make_bars(n: int = 300, start: str = "2016-01-04", seed: int = 0,
              drift: float = 0.0005, vol: float = 0.02) -> list[dict]:
    """Valid synthetic OHLCV bars on weekdays (random walk, positive prices)."""
    rng = random.Random(seed)
    d = date.fromisoformat(start)
    close = 100.0
    out = []
    while len(out) < n:
        if d.weekday() < 5:
            ret = rng.gauss(drift, vol)
            open_ = close
            close = max(1.0, close * math.exp(ret))
            high = max(open_, close) * (1 + abs(rng.gauss(0, vol / 2)))
            low = min(open_, close) * (1 - abs(rng.gauss(0, vol / 2)))
            out.append({"date": d.isoformat(), "open": round(open_, 4), "high": round(high, 4),
                        "low": round(low, 4), "close": round(close, 4),
                        "volume": int(rng.uniform(5e6, 2e7))})
        d += timedelta(days=1)
    return out


@pytest.fixture
def bars() -> list[dict]:
    return make_bars()


@pytest.fixture
def offline_env(tmp_path) -> dict[str, str]:
    return {"ROLL_NO": "23i-0713", "DATA_MODE": "offline", "DATASET_PATH": str(tmp_path / "nvda.csv"),
            "EVIDENCE_PATH": str(tmp_path / "evidence"), "MODELS_PATH": str(tmp_path / "models")}
