"""Track C. In-process simulated market for DATA_MODE=offline (never touches the network).

Replays the last OFFLINE_REPLAY_EVENTS rows of the local CSV as OPEN events, one every
OFFLINE_EVENT_SECONDS, with the same interface as MarketClient. OFFLINE_SCENARIO injects
"drift" (volatility/volume regime change), "malformed" (null close, duplicate date, negative
volume, invalid OHLC) or "concept" (sign-flipped returns) into the replayed tail.
Submissions get locally generated receipts with the real API's idempotency rules.

Timeline (server time = injected clock, t0 = first construction, persisted so a restart
resumes the same replay instead of starting over):
  [t0, t0+E)                       WAITING  (warm-up bars = all rows before the replay)
  slot k: [t0+(k+1)E, t0+(k+2)E)   OPEN for the first 80 % of the slot (deadline), then CLOSED
  after the last slot              FINISHED (final target bar visible)
with E = OFFLINE_EVENT_SECONDS. Event k exposes replay row k as `as_of`; `next_session` is the
date of row k+1, so N events need N+1 replay rows.
"""
from __future__ import annotations

import copy
import json
import math
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

from pydantic import ValidationError

from nvda.agent.client import AuthError, ConflictError, ContractError
from nvda.agent.store import atomic_write_json, read_json
from nvda.config import Settings
from nvda.contracts import AgentEventEnvelope, BarsResponse, PredictionEnvelope, SessionInfo
from nvda.data.ingest import load_dataset

OPEN_FRACTION = 0.8
MAX_EVIDENCE_BYTES = 64 * 1024
OFFLINE_SESSION_ID = "offline"


def _utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def effective_session_id(settings: Settings) -> str:
    return settings.session_id or OFFLINE_SESSION_ID


# ---------------------------------------------------------------- scenarios
def _rescale_tail(bars: list[dict[str, Any]], start: int, power: float,
                  volume_mult: float = 1.0) -> list[dict[str, Any]]:
    """Rewrite bars[start:] so each close ratio r becomes r**power (OHLC scaled together,
    so rows stay well-formed). Rows that are not clean numbers are left untouched."""
    out = copy.deepcopy(bars)

    def num(b: dict[str, Any], f: str) -> bool:
        v = b.get(f)
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0

    for i in range(max(start, 1), len(out)):
        src, prev_src, prev_out = bars[i], bars[i - 1], out[i - 1]
        if not (num(src, "close") and num(prev_src, "close") and num(prev_out, "close")):
            continue
        new_close = prev_out["close"] * (src["close"] / prev_src["close"]) ** power
        k = new_close / src["close"]
        for f in ("open", "high", "low", "close"):
            if num(src, f):
                out[i][f] = round(src[f] * k, 4)
        if num(src, "volume"):
            out[i]["volume"] = int(src["volume"] * volume_mult)
    return out


def apply_series_scenario(name: str, bars: list[dict[str, Any]], replay_start: int):
    mid = replay_start + max(1, (len(bars) - replay_start) // 2)
    if name == "drift":
        return _rescale_tail(bars, mid, power=3.0, volume_mult=3.0)
    if name == "concept":
        return _rescale_tail(bars, mid, power=-1.0)
    return bars


def malformation_for(release_idx: int | None) -> str | None:
    if release_idx is None:
        return None
    return {1: "null_close", 2: "duplicate_date", 3: "negative_volume",
            4: "invalid_ohlc"}.get(release_idx % 6)


def apply_release_scenario(name: str, visible: list[dict[str, Any]], release_idx: int | None):
    """Only the newest bar of a release is damaged, so the next release serves it repaired."""
    bars = copy.deepcopy(visible)
    if name != "malformed" or not bars:
        return bars
    last, defect = bars[-1], malformation_for(release_idx)
    if defect == "null_close":
        last["close"] = None
    elif defect == "duplicate_date":
        dup = dict(last)
        if isinstance(dup.get("close"), (int, float)):
            dup["close"] = round(dup["close"] * 1.01, 4)
            dup["high"] = max(dup.get("high") or 0, dup["close"])
        bars.append(dup)
    elif defect == "negative_volume":
        last["volume"] = -abs(int(last.get("volume") or 1))
    elif defect == "invalid_ohlc":
        last["high"], last["low"] = last["low"], last["high"] * 1.1
    return bars


# ---------------------------------------------------------------- market
class OfflineMarket:
    def __init__(self, settings: Settings, *, clock: Callable[[], float] = time.time,
                 bars: list[dict[str, Any]] | None = None):
        self.settings, self.clock = settings, clock
        self.session_id = effective_session_id(settings)
        raw = bars if bars is not None else load_dataset(settings.dataset_path)
        raw = [{k: v for k, v in b.items() if k not in ("Name", "name")} for b in raw
               if b.get("Name", b.get("name", "NVDA")) == "NVDA"]
        if len(raw) < 3:
            raise ValueError("offline dataset needs at least 3 rows")
        self.n_events = max(1, min(settings.offline_replay_events, len(raw) - 2))
        self.replay_start = len(raw) - self.n_events - 1
        self.bars = apply_series_scenario(settings.offline_scenario, raw, self.replay_start)
        self.scenario = settings.offline_scenario
        self.event_seconds = float(settings.offline_event_seconds)
        self._lock = threading.RLock()
        self._state_file = settings.state_path / "offline_market.json"
        saved = read_json(self._state_file) or {}
        same = saved.get("n_events") == self.n_events and saved.get("scenario") == self.scenario
        self.t0 = float(saved["t0"]) if same and "t0" in saved else self.clock()
        self.predictions: dict[str, dict[str, Any]] = saved.get("predictions", {}) if same else {}
        self.evidence: dict[str, dict[str, Any]] = saved.get("evidence", {}) if same else {}
        self._persist()

    def _persist(self) -> None:
        atomic_write_json(self._state_file, {"t0": self.t0, "n_events": self.n_events,
                                             "scenario": self.scenario,
                                             "predictions": self.predictions,
                                             "evidence": self.evidence})

    # ---- timeline
    def _position(self) -> tuple[str, int | None, float | None]:
        """(phase, event index, deadline epoch) at the current server time."""
        elapsed = self.clock() - self.t0
        slot = int(elapsed // self.event_seconds)
        if slot <= 0:
            return "WAITING", None, None
        k = slot - 1
        if k >= self.n_events:
            return "FINISHED", None, None
        start = self.t0 + slot * self.event_seconds
        deadline = start + OPEN_FRACTION * self.event_seconds
        return ("OPEN" if self.clock() < deadline else "CLOSED"), k, deadline

    @staticmethod
    def event_id(k: int) -> str:
        return f"off-{k + 1:04d}"

    def _session_dict(self) -> dict[str, Any]:
        phase, k, deadline = self._position()
        d: dict[str, Any] = {"session_id": self.session_id, "symbol": "NVDA", "mode": "OFFLINE",
                             "phase": phase, "as_of": None, "next_session": None, "event_id": None,
                             "deadline_utc": None,
                             "poll_seconds": max(1, min(self.settings.poll_seconds,
                                                        int(self.event_seconds // 4) or 1)),
                             "evidence_deadline_utc": None}
        if k is not None:
            i = self.replay_start + k
            d.update(as_of=self.bars[i]["date"], next_session=self.bars[i + 1]["date"],
                     event_id=self.event_id(k), deadline_utc=_utc(deadline))
        elif phase == "FINISHED":
            d["as_of"] = self.bars[-1]["date"]
        return d

    def get_session(self) -> SessionInfo:
        return SessionInfo.model_validate(self._session_dict())

    def get_bars(self, limit: int) -> BarsResponse:
        if not 1 <= int(limit) <= 1500:
            raise ValueError("limit must be in 1..1500")
        phase, k, _ = self._position()
        end = (self.replay_start if phase == "WAITING" else
               len(self.bars) if phase == "FINISHED" else self.replay_start + k + 1)
        visible = self.bars[max(0, end - int(limit)):end]
        served = apply_release_scenario(self.scenario, visible, k)
        s = self._session_dict()
        return BarsResponse.model_validate({"session_id": s["session_id"], "event_id": s["event_id"],
                                            "as_of": s["as_of"], "bars": served})

    def _receipt(self) -> dict[str, Any]:
        return {"receipt_id": uuid.uuid4().hex, "accepted_at": _utc(self.clock()),
                "status": "ACCEPTED"}

    # ---- submissions (same rules as the instructor API)
    def post_prediction(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            env = PredictionEnvelope.model_validate(payload)
        except ValidationError as exc:
            raise ContractError(422, "INVALID_PAYLOAD", exc.errors()[0]["msg"]) from None
        if env.status == "PREDICTED" and (env.probability_up is None or env.direction !=
                                          ("UP" if env.probability_up > 0.5 else "DOWN")):
            raise ContractError(422, "INVALID_PAYLOAD", "direction/probability inconsistent")
        if env.roll_no != self.settings.roll_no:
            raise AuthError(403, "IDENTITY_MISMATCH", "roll_no does not match")
        if env.session_id != self.session_id:
            raise ConflictError(409, "SESSION_MISMATCH", "wrong session")
        with self._lock:
            prev = self.predictions.get(env.event_id)
            if prev is not None:
                if _canon(prev["payload"]) == _canon(payload):
                    return 200, dict(prev["receipt"])
                raise ConflictError(409, "CONFLICT", "a different record was already accepted")
            s = self._session_dict()
            if s["phase"] != "OPEN" or s["event_id"] != env.event_id:
                raise ConflictError(409, "EVENT_CLOSED", "event is not open")
            if env.as_of != s["as_of"] or env.target_date != s["next_session"]:
                raise ConflictError(409, "STALE_EVENT", "as_of/target_date mismatch")
            rec = self._receipt()
            self.predictions[env.event_id] = {"payload": payload, "receipt": rec}
            self._persist()
            return 201, dict(rec)

    def post_agent_event(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if len(_canon(payload).encode()) > MAX_EVIDENCE_BYTES:
            raise ContractError(413, "PAYLOAD_TOO_LARGE", "evidence exceeds 64 KiB")
        try:
            env = AgentEventEnvelope.model_validate(payload)
        except ValidationError as exc:
            raise ContractError(422, "INVALID_PAYLOAD", exc.errors()[0]["msg"]) from None
        if env.roll_no != self.settings.roll_no:
            raise AuthError(403, "IDENTITY_MISMATCH", "roll_no does not match")
        with self._lock:
            prev = self.evidence.get(env.evidence_id)
            if prev is not None:
                if _canon(prev["payload"]) == _canon(payload):
                    return 200, dict(prev["receipt"])
                raise ConflictError(409, "CONFLICT", "evidence_id reused")
            rec = self._receipt()
            self.evidence[env.evidence_id] = {"payload": payload, "receipt": rec}
            self._persist()
            return 201, dict(rec)
