"""Track C. Rule-based state machine over session phases (DECISIONS D15).

WAITING  -> load model/history, warm-up bars optional, no prediction
OPEN     -> new event: fetch, verify identity, validate, drift_check (+retrain if new
            actionable alert per D10), predict/abstain, persist, submit, receipt.
            Already-accepted event: no new decision; pending unreceipted event: resend identical payload.
CLOSED   -> no submission; wait
FINISHED -> settle matured labels, flush evidence until evidence cutoff, stop polling
Agent state strings (for /agent/status): STARTING, WAITING, PROCESSING, SUBMITTED, IDLE,
RETRAINING, FINISHED, ERROR.
  STARTING    process started, no session seen yet
  WAITING     session WAITING (warm-up done or in progress)
  PROCESSING  handling an OPEN event (fetch .. submit)
  SUBMITTED   current event has a central/local receipt
  IDLE        between events (CLOSED, or OPEN event already decided)
  RETRAINING  idle while a background retrain runs (polling continues)
  FINISHED    session finished and evidence delivered (or cutoff passed); polling stopped
  ERROR       last poll/decision failed (auth/config error, event rejected); polling continues
`last_action` is the last agent action enum value traced (FETCH, VALIDATE, DRIFT_CHECK, ...).
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable

from nvda import metrics
from nvda.agent.client import AuthError, MarketAPIError, parse_utc
from nvda.agent.evidence import EvidenceLog
from nvda.agent.offline import OfflineMarket, effective_session_id
from nvda.agent.store import StateStore
from nvda.agent.tools import Toolbox

log = logging.getLogger(__name__)

RESEND_BUDGET_SECONDS = 10.0


def _utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class AgentLoop:
    def __init__(self, settings, store, toolbox, market, *,
                 clock: Callable[[], float] = time.time):
        self.settings, self.store, self.tb, self.market = settings, store, toolbox, market
        self.clock = clock
        self.state = "STARTING"
        self._warmed = False
        self._final_settled = False
        self._last_error: str | None = None

    # ---------------------------------------------------------------- public
    def run(self, stop: threading.Event) -> None:
        """Poll at the server's poll_seconds (fallback settings.poll_seconds) until stop or FINISHED."""
        log.info("agent loop started (mode=%s)", self.settings.data_mode)
        while not stop.is_set():
            try:
                wait = self.tick()
            except Exception:                         # never let the listener die
                log.exception("agent tick failed")
                self.state = "ERROR"
                wait = self.settings.poll_seconds
            if wait is None:
                break
            stop.wait(wait)
        log.info("agent loop stopped in state %s", self.state)

    def status(self) -> dict[str, Any]:
        """{roll_no, last_event_id, state, last_action, model_version, drift_detected, last_receipt_id}"""
        st = self.tb.state
        return {"roll_no": self.settings.roll_no, "last_event_id": st.get("last_event_id"),
                "state": self.state, "last_action": st.get("last_action"),
                "model_version": st.get("model_version"),
                "drift_detected": bool(st.get("drift_active")),
                "last_receipt_id": st.get("last_receipt_id")}

    # ---------------------------------------------------------------- one poll
    def tick(self) -> float | None:
        """One poll. Returns seconds until the next poll, or None to stop polling."""
        fallback = float(self.settings.poll_seconds)
        try:
            session = self.market.get_session()
        except AuthError as exc:
            self._error(None, "AUTH", exc)
            return fallback * 2
        except MarketAPIError as exc:
            self.state = "ERROR"
            self._last_error = str(exc)
            return fallback
        if self.settings.is_replay and session.session_id != self.settings.session_id:
            self._error(None, "SESSION_MISMATCH",
                        f"server session {session.session_id!r} != SESSION_ID")
            return fallback
        poll = float(session.poll_seconds or fallback)
        self._resend_stale_pending(session)

        if session.phase == "WAITING":
            self._waiting(session)
        elif session.phase == "OPEN":
            self._open(session)
        elif session.phase == "CLOSED":
            self.state = "RETRAINING" if self.tb.retrain_running else "IDLE"
        elif session.phase == "FINISHED":
            return self._finished(session, poll)

        if self.settings.is_replay and self.store.pending_evidence():
            self.tb.flush_evidence()
        return poll

    # ---------------------------------------------------------------- phases
    def _waiting(self, session) -> None:
        self.state = "WAITING"
        if self._warmed:
            return
        model = self.tb.serving_model()
        self.tb.state["model_version"] = getattr(model, "version", None) or "baseline"
        try:
            bars = self.market.get_bars(self.settings.bars_limit)
        except MarketAPIError as exc:
            self.tb.trace(None, "FETCH", "FAILED", {"phase": "WAITING", "error": str(exc)})
            return
        self.tb.trace(None, "FETCH", "OK", {"phase": "WAITING", "n_bars": len(bars.bars),
                                            "limit": self.settings.bars_limit})
        self.tb.validate(None, bars)
        self._warmed = True

    def _open(self, session) -> None:
        eid = session.event_id
        rec = self.store.get_event(eid)
        if rec is not None:
            if rec.get("status") == "PENDING":           # restart mid-submit: identical resend
                self.state = "PROCESSING"
                receipt = self.tb.submit(eid, rec["payload"], session.deadline_utc)
                self.state = "SUBMITTED" if receipt else "ERROR"
            elif rec.get("status") == "ACCEPTED":
                self.state = "RETRAINING" if self.tb.retrain_running else "SUBMITTED"
            else:                                         # FAILED: logged, no blind retry
                self.state = "ERROR"
            return
        self._process_event(session)

    def _process_event(self, session) -> None:
        eid = session.event_id
        started = time.perf_counter()                     # latency excludes polling
        self.state = "PROCESSING"
        try:
            got = self.tb.fetch(session)
            if got is None:                               # mismatched/failed: re-poll
                self.state = "IDLE"
                return
            session, bars = got
            vr = self.tb.validate(eid, bars)
            history = self.tb.load_history()
            self.tb.settle(history)
            diag = self.tb.drift_check(eid, history, n_validation_failures=vr.n_failures)
            ok, why = self.tb.should_retrain(diag)
            if ok:
                self.tb.request_retrain(eid, diag, why)   # background; never blocks polling
            elif diag.actionable:
                self.tb.trace(eid, "RETRAIN_REQUESTED", "SKIPPED", {"reason": why,
                                                                    "causes": diag.causes})
            envelope = self.tb.predict(eid, session, vr, diag)
            receipt = self.tb.submit(eid, envelope, session.deadline_utc)
            self.state = "SUBMITTED" if receipt else "ERROR"
        except Exception as exc:
            log.exception("event %s failed", eid)
            self._error(eid, "EVENT_FAILED", exc)
        finally:
            metrics.PREDICTION_LATENCY_SECONDS.observe(time.perf_counter() - started)
            metrics.LAST_EVENT_TIMESTAMP.set(time.time())

    def _finished(self, session, poll: float) -> float | None:
        if not self._final_settled:
            try:
                bars = self.market.get_bars(self.settings.bars_limit)
                if bars.as_of == session.as_of:
                    self.tb.validate(None, bars, name=f"final-{session.session_id}")
                    n = self.tb.settle(self.tb.load_history())
                    self.tb.trace(None, "VALIDATE", "FINAL_SETTLED", {
                        "as_of": session.as_of, "newly_matured": n,
                        "matured_total": len(self.tb.state["matured"])})
                    self._final_settled = True
            except MarketAPIError as exc:
                self._last_error = str(exc)
                return poll
        if self.tb.retrain_running:
            self.state = "RETRAINING"
            return poll
        if self.settings.is_replay and self.store.pending_evidence():
            cutoff = parse_utc(session.evidence_deadline_utc)
            if cutoff is None or self.clock() < cutoff:
                self.state = "IDLE"
                self.tb.flush_evidence(session.evidence_deadline_utc, budget_seconds=poll * 4)
                if self.store.pending_evidence():
                    return poll
        self.state = "FINISHED"
        return None

    # ---------------------------------------------------------------- helpers
    def _resend_stale_pending(self, session) -> None:
        """Pending envelopes of events that are no longer open: one identical retry may
        recover a receipt (200) or confirm the event is closed (409 -> FAILED)."""
        for rec in self.store.pending_events():
            if session.phase == "OPEN" and rec["event_id"] == session.event_id:
                continue
            self.tb.submit(rec["event_id"], rec["payload"],
                           _utc(self.clock() + RESEND_BUDGET_SECONDS))

    def _error(self, event_id: str | None, code: str, exc: Any) -> None:
        msg = str(exc)
        self.state = "ERROR"
        if msg != self._last_error:                       # do not flood the trace
            self.tb.trace(event_id, "ERROR", code, {"error": msg})
        self._last_error = msg


# ---------------------------------------------------------------- wiring
def build_market(settings, **kw):
    """Replay -> authenticated MarketClient; offline -> OfflineMarket (no network, never
    constructs a MarketClient)."""
    if settings.is_replay:
        from nvda.agent.client import MarketClient
        return MarketClient(settings.market_api_url, settings.market_api_token, **kw)
    return OfflineMarket(settings, **kw)


def default_registry(settings):
    try:
        from nvda.ml.registry import Registry
        return Registry(settings.models_path, settings.mlflow_tracking_uri)
    except NotImplementedError:                           # registry not merged yet -> baseline
        log.warning("model registry unavailable; serving the baseline")
        return None


def build_agent(settings, *, registry: Any = "default", market: Any = None,
                clock: Callable[[], float] = time.time, **toolbox_kw) -> AgentLoop:
    store = StateStore(settings.state_path)
    evidence = EvidenceLog(settings.evidence_path, settings.roll_no, effective_session_id(settings))
    market = market if market is not None else build_market(settings)
    reg = default_registry(settings) if registry == "default" else registry
    tb = Toolbox(settings, store, evidence, market, reg, clock=clock, **toolbox_kw)
    return AgentLoop(settings, store, tb, market, clock=clock)
