"""Track C. Authenticated client for the instructor market API (replay mode only)."""
from __future__ import annotations

from typing import Any

from nvda.contracts import BarsResponse, SessionInfo


class MarketAPIError(RuntimeError):
    def __init__(self, status: int | None, error_code: str | None, message: str,
                 retry_after: float | None = None):
        super().__init__(f"{status} {error_code}: {message}")
        self.status, self.error_code, self.retry_after = status, error_code, retry_after


class AuthError(MarketAPIError): ...        # 401/403 - configuration, do not retry
class ContractError(MarketAPIError): ...    # 413/422 - do not retry
class ConflictError(MarketAPIError): ...    # 409 - closed/stale/conflicting, do not retry
class TransientError(MarketAPIError): ...   # transport error, 429 (retry_after), 5xx


class MarketClient:
    """Bearer token on every request; Content-Type JSON on POST. Never logs the token.
    Shares its interface with agent.offline.OfflineMarket."""

    def __init__(self, base_url: str, token: str, timeout: float = 10.0):
        raise NotImplementedError

    def get_session(self) -> SessionInfo:
        raise NotImplementedError

    def get_bars(self, limit: int) -> BarsResponse:
        raise NotImplementedError

    def post_prediction(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Return (http_status, body) for 200/201; raise MarketAPIError subclasses otherwise."""
        raise NotImplementedError

    def post_agent_event(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raise NotImplementedError
