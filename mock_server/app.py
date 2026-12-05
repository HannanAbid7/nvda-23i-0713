"""Track C. Student-built mock of the instructor API (development only; never graded traffic).

GET /v1/session, GET /v1/bars?limit=, POST /v1/predictions, POST /v1/agent-events with
bearer auth, phases WAITING->OPEN->CLOSED->...->FINISHED, deadlines, 201/200/409/413/422/401/403
and injectable 429/503, malformed rows and regime shifts (mock_server.scenarios).

Run:  uvicorn mock_server.app:app --port 8080

Environment (all optional):
  MOCK_DATA_PATH       CSV with date,open,high,low,close,volume[,Name]   (default: synthetic bars)
  MOCK_SESSION_ID      session id                                         (default mock-01)
  MOCK_TOKENS          "token:roll,token2:roll2"                          (default dev-token:23i-0713)
  MOCK_REPLAY_EVENTS   number of OPEN events                              (default 20)
  MOCK_SCENARIO        none | drift | concept | malformed | repair        (default none)
  MOCK_PHASE_SECONDS   >0: WAITING and CLOSED auto-advance after N s; 0: only POST /admin/advance
  MOCK_EVENT_WINDOW    seconds an OPEN event accepts predictions          (default 90)
  MOCK_POLL_SECONDS    advertised poll interval                           (default 5)
  MOCK_EVIDENCE_GRACE  evidence cutoff after FINISHED, seconds            (default 600)

Admin endpoints (no auth, local development only):
  POST /admin/advance            next phase now
  POST /admin/faults             inject {"path": "/v1/predictions"|"*", "status": 429|503|500,
                                 "count": 1, "retry_after": 1}  (single object or list)
  DELETE /admin/faults           clear injected faults
  GET  /admin/records            accepted predictions / evidence (for inspection)
  POST /admin/reset              back to WAITING, all records cleared
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictStr, ValidationError

from mock_server import scenarios

MAX_EVIDENCE_BYTES = 64 * 1024
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- server-side schemas
class _Prediction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: StrictStr
    roll_no: StrictStr
    session_id: StrictStr
    event_id: StrictStr
    symbol: StrictStr
    as_of: StrictStr
    target_date: StrictStr
    status: Literal["PREDICTED", "ABSTAINED"]
    direction: Literal["UP", "DOWN"] | None
    probability_up: float | None
    model_version: StrictStr | None
    model_sha256: StrictStr | None
    trained_through: StrictStr | None
    data_sha256: StrictStr | None
    drift_detected: bool
    reason_code: Literal["OK", "INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE",
                         "DRIFT_UNSAFE"]


class _AgentEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: StrictStr
    roll_no: StrictStr
    session_id: StrictStr
    event_id: StrictStr | None
    evidence_id: StrictStr = Field(min_length=1, max_length=128)
    timestamp_utc: StrictStr
    action: Literal["FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN",
                    "QUALITY_CHECK", "PROMOTE", "REJECT", "PREDICT", "SUBMIT", "ABSTAIN", "ERROR"]
    outcome: StrictStr = Field(min_length=1)
    model_version: StrictStr | None
    details: dict[str, Any]


_PRED_KEYS = set(_Prediction.model_fields)
_EVT_KEYS = set(_AgentEvent.model_fields)


def _prediction_problems(p: _Prediction) -> list[str]:
    errs = []
    if p.schema_version != "1.0":
        errs.append("schema_version must be 1.0")
    if p.symbol != "NVDA":
        errs.append("symbol must be NVDA")
    for name in ("as_of", "target_date", "trained_through"):
        v = getattr(p, name)
        if v is not None and not _DATE.match(v):
            errs.append(f"{name} must be YYYY-MM-DD")
    for name in ("model_sha256", "data_sha256"):
        v = getattr(p, name)
        if v is not None and not _HEX64.match(v):
            errs.append(f"{name} must be lowercase sha256 hex")
    if p.trained_through and p.trained_through > p.as_of:
        errs.append("trained_through must not exceed as_of")
    if p.status == "PREDICTED":
        if p.probability_up is None or not math.isfinite(p.probability_up) \
                or not 0.0 <= p.probability_up <= 1.0:
            errs.append("probability_up must be finite in [0,1]")
        elif p.direction != ("UP" if p.probability_up > 0.5 else "DOWN"):
            errs.append("direction inconsistent with probability_up")
        if p.reason_code != "OK":
            errs.append("PREDICTED requires reason_code OK")
        if p.data_sha256 is None:
            errs.append("data_sha256 required for PREDICTED")
    else:
        if p.direction is not None or p.probability_up is not None:
            errs.append("ABSTAINED requires null direction and probability_up")
        if p.reason_code == "OK":
            errs.append("ABSTAINED requires a non-OK reason_code")
        if p.data_sha256 is None and p.reason_code != "INVALID_DATA":
            errs.append("data_sha256 may be null only for INVALID_DATA")
    return errs


def _valid_rfc3339_utc(ts: str) -> bool:
    if not (ts.endswith("Z") or ts.endswith("+00:00")):
        return False
    try:
        datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------- configuration and state
@dataclass
class MockConfig:
    session_id: str = "mock-01"
    tokens: dict[str, str] = field(default_factory=lambda: {"dev-token": "23i-0713"})
    data_path: Path | None = None
    replay_events: int = 20
    scenario: str = "none"
    phase_seconds: float = 0.0
    event_window: float = 90.0
    poll_seconds: int = 5
    evidence_grace: float = 600.0
    symbol: str = "NVDA"

    @classmethod
    def from_env(cls) -> "MockConfig":
        e = os.environ
        tokens = {}
        for part in e.get("MOCK_TOKENS", "dev-token:23i-0713").split(","):
            if ":" in part:
                tok, roll = part.split(":", 1)
                tokens[tok.strip()] = roll.strip()
        scenario = e.get("MOCK_SCENARIO", "none").strip().lower()
        if scenario not in scenarios.SCENARIOS:
            raise ValueError(f"MOCK_SCENARIO must be one of {sorted(scenarios.SCENARIOS)}")
        dp = e.get("MOCK_DATA_PATH", "").strip()
        return cls(session_id=e.get("MOCK_SESSION_ID", "mock-01"), tokens=tokens,
                   data_path=Path(dp) if dp else None,
                   replay_events=int(e.get("MOCK_REPLAY_EVENTS", "20")), scenario=scenario,
                   phase_seconds=float(e.get("MOCK_PHASE_SECONDS", "0")),
                   event_window=float(e.get("MOCK_EVENT_WINDOW", "90")),
                   poll_seconds=int(e.get("MOCK_POLL_SECONDS", "5")),
                   evidence_grace=float(e.get("MOCK_EVIDENCE_GRACE", "600")))


class MockMarket:
    """Session state machine plus accepted-record stores. All mutation under one lock."""

    def __init__(self, cfg: MockConfig, clock: Callable[[], float] = time.time,
                 bars: list[dict[str, Any]] | None = None):
        self.cfg, self.clock = cfg, clock
        if bars is None:
            bars = scenarios.load_csv(cfg.data_path) if cfg.data_path else scenarios.synthetic_bars()
        if len(bars) < 3:
            raise ValueError("mock needs at least 3 bars")
        self.n_events = max(1, min(cfg.replay_events, len(bars) - 2))
        self.replay_start = len(bars) - self.n_events - 1      # index of first released bar
        self.bars = scenarios.apply_series_scenario(cfg.scenario, bars, self.replay_start)
        self.lock = threading.RLock()
        self.reset()

    def reset(self) -> None:
        with self.lock:
            self.phase = "WAITING"
            self.k: int | None = None
            self.phase_started = self.clock()
            self.deadline: float | None = None
            self.finished_at: float | None = None
            self.released: set[str] = set()
            self.predictions: dict[tuple[str, str, str], dict[str, Any]] = {}
            self.evidence: dict[tuple[str, str, str], dict[str, Any]] = {}
            self.faults: list[dict[str, Any]] = []

    # ---- phases
    @staticmethod
    def event_id(k: int) -> str:
        return f"evt-{k + 1:04d}"

    def _open(self, k: int) -> None:
        now = self.clock()
        self.phase, self.k, self.phase_started = "OPEN", k, now
        self.deadline = now + self.cfg.event_window
        self.released.add(self.event_id(k))

    def advance(self) -> None:
        with self.lock:
            now = self.clock()
            if self.phase == "WAITING":
                self._open(0)
            elif self.phase == "OPEN":
                self.phase, self.phase_started = "CLOSED", now
            elif self.phase == "CLOSED":
                assert self.k is not None
                if self.k + 1 < self.n_events:
                    self._open(self.k + 1)
                else:
                    self.phase, self.phase_started, self.finished_at = "FINISHED", now, now

    def tick(self) -> None:
        """Server-time-driven transitions: OPEN closes at its deadline; with phase_seconds > 0
        WAITING and CLOSED advance automatically."""
        with self.lock:
            for _ in range(2 * self.n_events + 2):
                now = self.clock()
                if self.phase == "OPEN" and self.deadline is not None and now >= self.deadline:
                    self.phase, self.phase_started = "CLOSED", self.deadline
                elif (self.cfg.phase_seconds > 0 and self.phase in ("WAITING", "CLOSED")
                      and now >= self.phase_started + self.cfg.phase_seconds):
                    self.advance()
                else:
                    break

    # ---- views
    def _as_of_index(self) -> int | None:
        if self.phase == "WAITING":
            return None
        if self.phase == "FINISHED":
            return len(self.bars) - 1
        assert self.k is not None
        return self.replay_start + self.k

    def session(self) -> dict[str, Any]:
        with self.lock:
            i = self._as_of_index()
            base = {"session_id": self.cfg.session_id, "symbol": self.cfg.symbol, "mode": "REPLAY",
                    "phase": self.phase, "as_of": None, "next_session": None, "event_id": None,
                    "deadline_utc": None, "poll_seconds": self.cfg.poll_seconds,
                    "evidence_deadline_utc": None}
            if self.phase in ("OPEN", "CLOSED"):
                assert self.k is not None and i is not None and self.deadline is not None
                base.update(as_of=self.bars[i]["date"], next_session=self.bars[i + 1]["date"],
                            event_id=self.event_id(self.k), deadline_utc=_utc(self.deadline))
            elif self.phase == "FINISHED":
                assert i is not None and self.finished_at is not None
                base.update(as_of=self.bars[i]["date"],
                            evidence_deadline_utc=_utc(self.finished_at + self.cfg.evidence_grace))
            return base

    def snapshot(self, limit: int) -> dict[str, Any]:
        with self.lock:
            i = self._as_of_index()
            end = self.replay_start if i is None else i + 1
            visible = self.bars[max(0, end - limit):end]
            release = self.k if self.phase in ("OPEN", "CLOSED") else None
            served = scenarios.apply_release_scenario(self.cfg.scenario, visible, release)
            s = self.session()
            return {"session_id": s["session_id"], "event_id": s["event_id"], "as_of": s["as_of"],
                    "bars": served}

    def take_fault(self, path: str) -> dict[str, Any] | None:
        with self.lock:
            for f in self.faults:
                if f["path"] in ("*", path) and f["count"] > 0:
                    f["count"] -= 1
                    if f["count"] <= 0:
                        self.faults.remove(f)
                    return f
            return None

    def receipt(self) -> dict[str, Any]:
        return {"receipt_id": uuid.uuid4().hex, "accepted_at": _utc(self.clock()),
                "status": "ACCEPTED"}


# ---------------------------------------------------------------- HTTP layer
def _err(status: int, code: str, message: str, headers: dict[str, str] | None = None):
    return JSONResponse({"error_code": code, "message": message}, status_code=status,
                        headers=headers)


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def create_app(cfg: MockConfig | None = None, clock: Callable[[], float] = time.time,
               bars: list[dict[str, Any]] | None = None) -> FastAPI:
    cfg = cfg or MockConfig.from_env()
    market = MockMarket(cfg, clock=clock, bars=bars)
    api = FastAPI(title="mock instructor market API")
    api.state.market = market

    def guard(request: Request, path: str) -> tuple[str | None, JSONResponse | None]:
        """Injected faults first, then bearer auth. Returns (roll_no, error_response)."""
        market.tick()
        fault = market.take_fault(path)
        if fault is not None:
            headers = ({"Retry-After": str(fault["retry_after"])}
                       if fault.get("retry_after") is not None else None)
            code = "RATE_LIMITED" if fault["status"] == 429 else "UNAVAILABLE"
            return None, _err(fault["status"], code, "injected fault", headers)
        auth = request.headers.get("authorization", "")
        scheme, _, token = auth.partition(" ")
        roll = cfg.tokens.get(token.strip()) if scheme.lower() == "bearer" else None
        if roll is None:
            return None, _err(401, "UNAUTHORIZED", "missing or invalid bearer token")
        return roll, None

    async def read_json(request: Request, max_bytes: int | None = None):
        raw = await request.body()
        if max_bytes is not None and len(raw) > max_bytes:
            return None, _err(413, "PAYLOAD_TOO_LARGE", f"body exceeds {max_bytes} bytes")
        try:
            obj = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            return None, _err(422, "INVALID_JSON", "body is not valid JSON")
        if not isinstance(obj, dict):
            return None, _err(422, "INVALID_PAYLOAD", "body must be a JSON object")
        return obj, None

    @api.get("/health")
    def health():
        return {"status": "ok", "mock": True}

    @api.get("/v1/session")
    def get_session(request: Request):
        _, err = guard(request, "/v1/session")
        return err or market.session()

    @api.get("/v1/bars")
    def get_bars(request: Request, limit: str = "750"):
        _, err = guard(request, "/v1/bars")
        if err:
            return err
        try:
            n = int(limit)
        except ValueError:
            return _err(422, "INVALID_LIMIT", "limit must be an integer 1-1500")
        if not 1 <= n <= 1500:
            return _err(422, "INVALID_LIMIT", "limit must be an integer 1-1500")
        return market.snapshot(n)

    @api.post("/v1/predictions")
    async def post_prediction(request: Request):
        roll, err = guard(request, "/v1/predictions")
        if err:
            return err
        body, err = await read_json(request)
        if err:
            return err
        missing = _PRED_KEYS - set(body)
        if missing:
            return _err(422, "INVALID_PAYLOAD", f"missing keys: {sorted(missing)}")
        try:
            p = _Prediction.model_validate(body)
        except ValidationError as exc:
            return _err(422, "INVALID_PAYLOAD", exc.errors()[0]["msg"])
        problems = _prediction_problems(p)
        if problems:
            return _err(422, "INVALID_PAYLOAD", "; ".join(problems))
        if p.roll_no != roll:
            return _err(403, "IDENTITY_MISMATCH", "roll_no does not match credentials")
        if p.session_id != cfg.session_id:
            return _err(409, "SESSION_MISMATCH", "session_id is not the current session")
        key = (p.session_id, roll, p.event_id)
        with market.lock:
            market.tick()
            prev = market.predictions.get(key)
            if prev is not None:
                if _canon(prev["payload"]) == _canon(body):
                    return JSONResponse(prev["receipt"], status_code=200)
                return _err(409, "CONFLICT", "a different record was already accepted")
            s = market.session()
            if s["phase"] != "OPEN" or s["event_id"] != p.event_id:
                return _err(409, "EVENT_CLOSED", "event is not open (closed or stale)")
            if p.as_of != s["as_of"] or p.target_date != s["next_session"]:
                return _err(409, "STALE_EVENT", "as_of/target_date do not match the open event")
            rec = market.receipt()
            market.predictions[key] = {"payload": body, "receipt": rec}
            return JSONResponse(rec, status_code=201)

    @api.post("/v1/agent-events")
    async def post_agent_event(request: Request):
        roll, err = guard(request, "/v1/agent-events")
        if err:
            return err
        body, err = await read_json(request, MAX_EVIDENCE_BYTES)
        if err:
            return err
        missing = _EVT_KEYS - set(body)
        if missing:
            return _err(422, "INVALID_PAYLOAD", f"missing keys: {sorted(missing)}")
        try:
            ev = _AgentEvent.model_validate(body)
        except ValidationError as exc:
            return _err(422, "INVALID_PAYLOAD", exc.errors()[0]["msg"])
        if ev.schema_version != "1.0" or not _valid_rfc3339_utc(ev.timestamp_utc):
            return _err(422, "INVALID_PAYLOAD", "schema_version 1.0 and RFC3339 UTC timestamp required")
        if ev.roll_no != roll:
            return _err(403, "IDENTITY_MISMATCH", "roll_no does not match credentials")
        if ev.session_id != cfg.session_id:
            return _err(409, "SESSION_MISMATCH", "session_id is not the current session")
        key = (ev.session_id, roll, ev.evidence_id)
        with market.lock:
            prev = market.evidence.get(key)
            if prev is not None:
                if _canon(prev["payload"]) == _canon(body):
                    return JSONResponse(prev["receipt"], status_code=200)
                return _err(409, "CONFLICT", "evidence_id reused with a different payload")
            if ev.event_id is not None and ev.event_id not in market.released:
                return _err(409, "UNKNOWN_EVENT", "event_id has not been released")
            if market.finished_at is not None and \
                    market.clock() > market.finished_at + cfg.evidence_grace:
                return _err(409, "EVIDENCE_CLOSED", "evidence cutoff has passed")
            rec = market.receipt()
            market.evidence[key] = {"payload": body, "receipt": rec}
            return JSONResponse(rec, status_code=201)

    # ---- admin (development only)
    @api.post("/admin/advance")
    def admin_advance():
        market.tick()
        market.advance()
        return market.session()

    @api.post("/admin/reset")
    def admin_reset():
        market.reset()
        return market.session()

    @api.post("/admin/faults")
    async def admin_faults(request: Request):
        obj = json.loads(await request.body() or b"[]")
        items = obj if isinstance(obj, list) else [obj]
        with market.lock:
            for it in items:
                market.faults.append({"path": it.get("path", "*"), "status": int(it.get("status", 503)),
                                      "count": int(it.get("count", 1)),
                                      "retry_after": it.get("retry_after")})
            return {"faults": market.faults}

    @api.delete("/admin/faults")
    def admin_clear_faults():
        with market.lock:
            market.faults.clear()
        return {"faults": []}

    @api.get("/admin/records")
    def admin_records():
        with market.lock:
            return {"predictions": [{"key": list(k), **v} for k, v in market.predictions.items()],
                    "evidence": [{"key": list(k), **v} for k, v in market.evidence.items()]}

    return api


app = create_app()
