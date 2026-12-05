"""Track C. Rule-based state machine over session phases (DECISIONS D15).

WAITING  -> load model/history, warm-up bars optional, no prediction
OPEN     -> new event: fetch, verify identity, validate, drift_check (+retrain if new
            actionable alert per D10), predict/abstain, persist, submit, receipt.
            Already-accepted event: no new decision; pending unreceipted event: resend identical payload.
CLOSED   -> no submission; wait
FINISHED -> settle matured labels, flush evidence until evidence cutoff, stop polling
Agent state strings (for /agent/status): STARTING, WAITING, PROCESSING, SUBMITTED, IDLE,
RETRAINING, FINISHED, ERROR.
"""
from __future__ import annotations

import threading
from typing import Any


class AgentLoop:
    def __init__(self, settings, store, toolbox, market):
        raise NotImplementedError

    def run(self, stop: threading.Event) -> None:
        """Poll at the server's poll_seconds (fallback settings.poll_seconds) until stop or FINISHED."""
        raise NotImplementedError

    def status(self) -> dict[str, Any]:
        """{roll_no, last_event_id, state, last_action, model_version, drift_detected, last_receipt_id}"""
        raise NotImplementedError
