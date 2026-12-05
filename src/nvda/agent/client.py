"""Track C. Authenticated client for the instructor market API (replay mode only),
plus the exactly-once submission helpers shared by replay and offline markets.

Retry policy (spec "Prediction logging and receipts"):
  * transient = transport error/timeout, 429, 5xx -> retried until the deadline, honouring
    Retry-After when the server sends it, otherwise exponential backoff (0.5 s .. 8 s);
  * 401/403 (AuthError), 409 (ConflictError), 413/422 (ContractError) -> never retried blindly.
GET helpers retry internally; POST methods make ONE attempt so the caller can log every
attempt (predictions.jsonl needs one record per attempted request). ``submit_prediction`` and
``deliver_evidence`` wrap the POSTs with persistence + retries.

The bearer token is only ever placed in the Authorization header. It is never logged, never
part of an exception message and hidden from ``repr``.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Protocol

import httpx
from pydantic import ValidationError

from nvda import metrics
from nvda.contracts import BarsResponse, Receipt, SessionInfo

log = logging.getLogger(__name__)

BACKOFF_START = 0.5
BACKOFF_MAX = 8.0
DEFAULT_GET_BUDGET = 30.0          # seconds of retrying for GETs without an explicit deadline
DEFAULT_SUBMIT_BUDGET = 60.0       # used only when the session advertises no deadline


class MarketAPIError(RuntimeError):
    def __init__(self, status: int | None, error_code: str | None, message: str,
                 retry_after: float | None = None):
        super().__init__(f"{status} {error_code}: {message}")
        self.status, self.error_code, self.retry_after = status, error_code, retry_after


class AuthError(MarketAPIError): ...        # 401/403 - configuration, do not retry
class ContractError(MarketAPIError): ...    # 413/422 - do not retry
class ConflictError(MarketAPIError): ...    # 409 - closed/stale/conflicting, do not retry
class TransientError(MarketAPIError): ...   # transport error, 429 (retry_after), 5xx


def parse_retry_after(value: str | None, now: float | None = None) -> float | None:
    """Retry-After as delta-seconds or HTTP-date -> seconds (>= 0), None if absent/invalid."""
    if not value:
        return None
    value = value.strip()
    try:
        secs = float(value)
        return max(0.0, secs) if math.isfinite(secs) else None
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, when.timestamp() - (time.time() if now is None else now))


def parse_utc(ts: str | None) -> float | None:
    """RFC 3339 UTC timestamp -> epoch seconds (None passes through)."""
    if not ts:
        return None
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def error_from_response(resp: httpx.Response) -> MarketAPIError:
    try:
        body = resp.json()
        code, message = body.get("error_code"), str(body.get("message", ""))[:500]
    except (ValueError, AttributeError):
        code, message = None, resp.text[:200]
    s = resp.status_code
    if s in (401, 403):
        return AuthError(s, code, message)
    if s == 409:
        return ConflictError(s, code, message)
    if s == 429 or s >= 500:
        return TransientError(s, code, message, parse_retry_after(resp.headers.get("retry-after")))
    return ContractError(s, code, message)       # 400/404/413/422 and anything else


class Market(Protocol):
    """Interface shared by MarketClient and agent.offline.OfflineMarket."""
    def get_session(self) -> SessionInfo: ...
    def get_bars(self, limit: int) -> BarsResponse: ...
    def post_prediction(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]: ...
    def post_agent_event(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]: ...


def wait_for_retry(exc: TransientError, attempt: int, deadline: float,
                   clock: Callable[[], float], sleep: Callable[[float], None]) -> bool:
    """Sleep before the next attempt. False if the next attempt would miss the deadline."""
    wait = exc.retry_after if exc.retry_after is not None else \
        min(BACKOFF_MAX, BACKOFF_START * 2 ** (attempt - 1))
    if clock() + wait >= deadline:
        return False
    sleep(wait)
    return True


class MarketClient:
    """Bearer token on every request; Content-Type JSON on POST. Never logs the token.
    Shares its interface with agent.offline.OfflineMarket."""

    def __init__(self, base_url: str, token: str, timeout: float = 10.0, *,
                 http: httpx.Client | None = None,
                 clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep):
        if not token:
            raise ValueError("MarketClient requires a bearer token")
        self.base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        self._http = http or httpx.Client(timeout=timeout)   # an injected client keeps its own
        self.clock, self.sleep = clock, sleep

    def __repr__(self) -> str:                                # never expose the token
        return f"MarketClient(base_url={self.base_url!r}, token=***)"

    def close(self) -> None:
        self._http.close()

    # ---- single attempt
    def _request(self, method: str, path: str, *, params: dict[str, Any] | None = None,
                 json_body: dict[str, Any] | None = None) -> tuple[int, Any]:
        url = f"{self.base_url}{path}"
        headers = dict(self._headers)
        if json_body is not None:
            headers["Content-Type"] = "application/json"
        try:
            resp = self._http.request(method, url, params=params, json=json_body,
                                      headers=headers)
        except httpx.TransportError as exc:      # timeouts, connection errors
            metrics.POLL_ERRORS_TOTAL.labels(code="transport").inc()
            raise TransientError(None, "TRANSPORT", type(exc).__name__) from None
        if resp.status_code not in (200, 201):
            metrics.POLL_ERRORS_TOTAL.labels(code=str(resp.status_code)).inc()
            err = error_from_response(resp)
            log.warning("market API %s %s -> %s %s", method, path, resp.status_code, err.error_code)
            raise err
        try:
            return resp.status_code, resp.json()
        except ValueError:
            raise ContractError(resp.status_code, "INVALID_RESPONSE", "response is not JSON") from None

    def _get_with_retry(self, path: str, params: dict[str, Any] | None,
                        deadline: float | None) -> Any:
        deadline = deadline if deadline is not None else self.clock() + DEFAULT_GET_BUDGET
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._request("GET", path, params=params)[1]
            except TransientError as exc:
                if not wait_for_retry(exc, attempt, deadline, self.clock, self.sleep):
                    raise

    # ---- public interface
    def get_session(self, deadline: float | None = None) -> SessionInfo:
        body = self._get_with_retry("/v1/session", None, deadline)
        try:
            return SessionInfo.model_validate(body)
        except ValidationError as exc:
            raise ContractError(200, "INVALID_RESPONSE", f"session: {exc.errors()[0]['msg']}") from None

    def get_bars(self, limit: int, deadline: float | None = None) -> BarsResponse:
        if not 1 <= int(limit) <= 1500:
            raise ValueError("limit must be in 1..1500")
        body = self._get_with_retry("/v1/bars", {"limit": int(limit)}, deadline)
        try:
            return BarsResponse.model_validate(body)
        except ValidationError as exc:
            raise ContractError(200, "INVALID_RESPONSE", f"bars: {exc.errors()[0]['msg']}") from None

    def post_prediction(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Return (http_status, body) for 200/201; raise MarketAPIError subclasses otherwise."""
        return self._request("POST", "/v1/predictions", json_body=payload)

    def post_agent_event(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return self._request("POST", "/v1/agent-events", json_body=payload)


# ---------------------------------------------------------------- exactly-once submission
@dataclass
class SubmitResult:
    accepted: bool
    receipt: dict[str, Any] | None
    http_status: int | None
    error: str | None
    attempts: int                 # attempts made by THIS call (0 = already accepted earlier)
    payload: dict[str, Any]       # the payload actually sent (stored one wins over a new one)


def _validated_receipt(status: int, body: dict[str, Any]) -> dict[str, Any]:
    try:
        return Receipt.model_validate(body).model_dump()
    except ValidationError:
        raise ContractError(status, "INVALID_RECEIPT", "success response without a receipt") from None


def submit_prediction(market: Market, store, evidence, payload: dict[str, Any],
                      deadline_utc: str | None, *, clock: Callable[[], float] = time.time,
                      sleep: Callable[[float], None] = time.sleep) -> SubmitResult:
    """Exactly-once POST /v1/predictions for one event.

    1. Already ACCEPTED locally -> return the stored receipt, no request, no new decision.
    2. Persist the exact envelope (status PENDING) BEFORE the first POST. If a record already
       exists (restart mid-submit) the STORED payload is re-sent unchanged.
    3. Transient failure -> retry the identical payload until the deadline (Retry-After honoured);
       the record stays PENDING so a restart or the next poll can resend it.
    4. 401/403/409/413/422 -> logged, record marked FAILED, no blind retry.
    5. 200/201 -> receipt validated and attached; only then is the event ACCEPTED.
    Every attempt is appended to predictions.jsonl.
    """
    event_id = payload["event_id"]
    existing = store.get_event(event_id)
    if existing and existing.get("status") == "ACCEPTED":
        return SubmitResult(True, existing["receipt"], None, None, 0, existing["payload"])
    if existing is None:
        store.save_pending(event_id, {"event_id": event_id, "as_of": payload.get("as_of"),
                                      "target_date": payload.get("target_date"),
                                      "payload": payload})
        existing = store.get_event(event_id)
    elif existing["payload"] != payload:
        log.warning("event %s: stored payload differs from new decision; resending stored one",
                    event_id)
    sent = existing["payload"]
    deadline = parse_utc(deadline_utc) or (clock() + DEFAULT_SUBMIT_BUDGET)

    attempts = 0
    while True:
        attempts += 1
        attempt_no = store.next_attempt(event_id)
        try:
            status, body = market.post_prediction(sent)
            receipt = _validated_receipt(status, body)
        except MarketAPIError as exc:
            metrics.SUBMISSION_FAILURES_TOTAL.inc()
            evidence.log_prediction_attempt(event_id, attempt_no, sent, exc.status, None, str(exc))
            if isinstance(exc, TransientError):
                store.note_error(event_id, exc.status, str(exc))
                if wait_for_retry(exc, attempts, deadline, clock, sleep):
                    continue
                return SubmitResult(False, None, exc.status, str(exc), attempts, sent)
            store.mark_failed(event_id, exc.status, str(exc))
            return SubmitResult(False, None, exc.status, str(exc), attempts, sent)
        evidence.log_prediction_attempt(event_id, attempt_no, sent, status, receipt, None)
        if store.save_receipt(event_id, receipt):
            metrics.PREDICTIONS_TOTAL.labels(status=sent.get("status", "PREDICTED")).inc()
        return SubmitResult(True, receipt, status, None, attempts, sent)


def deliver_evidence(market: Market, store, evidence, deadline_utc: str | None = None, *,
                     clock: Callable[[], float] = time.time,
                     sleep: Callable[[float], None] = time.sleep,
                     max_items: int | None = None,
                     deadline: float | None = None) -> dict[str, int]:
    """Flush the durable central-evidence queue (oldest first). Identical payloads are resent
    after restarts; the server's 200 returns the original receipt. Transient errors are retried
    until ``deadline_utc`` (evidence cutoff) and otherwise left queued for the next flush;
    409/413/422/401/403 are logged and marked FAILED (no blind retry)."""
    if deadline is None:            # explicit epoch deadline wins over deadline_utc
        deadline = parse_utc(deadline_utc) or (clock() + DEFAULT_GET_BUDGET)
    counts = {"sent": 0, "failed": 0, "pending": 0}
    queue = store.pending_evidence()
    if max_items is not None:
        queue = queue[:max_items]
    for i, env in enumerate(queue):
        attempts = 0
        while True:
            attempts += 1
            try:
                status, body = market.post_agent_event(env)
                receipt = _validated_receipt(status, body)
            except MarketAPIError as exc:
                evidence.log_agent_receipt(env, exc.status, None, str(exc))
                if isinstance(exc, TransientError):
                    if wait_for_retry(exc, attempts, deadline, clock, sleep):
                        continue
                    counts["pending"] += len(queue) - i
                    metrics.EVIDENCE_PENDING.set(len(store.pending_evidence()))
                    return counts
                store.mark_evidence_failed(env["evidence_id"], exc.status, str(exc))
                counts["failed"] += 1
                break
            evidence.log_agent_receipt(env, status, receipt, None)
            store.mark_evidence_sent(env["evidence_id"], receipt)
            counts["sent"] += 1
            break
    metrics.EVIDENCE_PENDING.set(len(store.pending_evidence()))
    return counts
