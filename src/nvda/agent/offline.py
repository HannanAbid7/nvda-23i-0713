"""Track C. In-process simulated market for DATA_MODE=offline (never touches the network).

Replays the last OFFLINE_REPLAY_EVENTS rows of the local CSV as OPEN events, one every
OFFLINE_EVENT_SECONDS, with the same interface as MarketClient. OFFLINE_SCENARIO injects
"drift" (volatility/volume regime change), "malformed" (null close, duplicate date, negative
volume, invalid OHLC) or "concept" (sign-flipped returns) into the replayed tail.
Submissions get locally generated receipts with the real API's idempotency rules.
"""
from __future__ import annotations

from typing import Any

from nvda.config import Settings
from nvda.contracts import BarsResponse, SessionInfo


class OfflineMarket:
    def __init__(self, settings: Settings):
        raise NotImplementedError

    def get_session(self) -> SessionInfo:
        raise NotImplementedError

    def get_bars(self, limit: int) -> BarsResponse:
        raise NotImplementedError

    def post_prediction(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raise NotImplementedError

    def post_agent_event(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raise NotImplementedError
