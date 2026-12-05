"""Track C. Agent tools. Each tool performs one real action and traces it
(EvidenceLog.log_agent_event + nvda.metrics). Integrates Track A/B functions.

Collaborators are injected so the agent can be tested (and run) before every track is merged:
  registry   nvda.ml.registry.Registry-compatible: current(), next_version(), promote(), record_rejection()
  train_fn   nvda.ml.train.train_candidate signature
  refit_fn   nvda.ml.train.refit_full signature (None -> promote the gated candidate as is)
  gate_fn    nvda.ml.gate.quality_gate signature
  drift      object/module with data_drift, performance_drift, label_shift, diagnose
             (nvda.drift.detect signatures)
Defaults are the real modules, imported lazily.

Persistent agent state (store.agent_state.json):
  events_processed, drift_active, episode {start_event, promoted}, last_alert_causes,
  last_retrain_at (events_processed when the last retrain started), retrain_blocked,
  predictions {as_of: {event_id, target_date, probability_up, baseline_probability, settled}},
  matured [{as_of, probability_up, label, baseline_probability, event_id}], last_receipt_id,
  last_event_id, last_action, model_version
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Callable

import pandas as pd

from nvda import metrics, policy
from nvda.agent.client import (MarketAPIError, deliver_evidence, submit_prediction)
from nvda.agent.store import safe_name
from nvda.contracts import Diagnosis, DriftResult, PredictionEnvelope, ValidationResult
from nvda.data.canonical import data_sha256
from nvda.data.history import merge_history
from nvda.data.ingest import REQUIRED_COLUMNS
from nvda.data.validate import validate_bars
from nvda.ml.baseline import BaselineModel, baseline_probability
from nvda.ml.features import FEATURE_COLUMNS, build_features
from nvda.ml.labels import add_labels, training_frame

log = logging.getLogger(__name__)

FETCH_MAX_TRIES = 3
FLUSH_BUDGET_SECONDS = 5.0       # evidence upload never delays an on-time prediction
MAX_FAILURES_IN_DETAILS = 20
MAX_PREDICTIONS_KEPT = 1000
CAUSES = (policy.CAUSE_DATA_QUALITY, policy.CAUSE_COVARIATE, policy.CAUSE_LABEL_SHIFT,
          policy.CAUSE_CONCEPT)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _finite_prob(p: Any) -> bool:
    try:
        return math.isfinite(float(p)) and 0.0 <= float(p) <= 1.0
    except (TypeError, ValueError):
        return False


def history_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame({c: pd.Series(dtype="object" if c == "date" else "float64")
                             for c in REQUIRED_COLUMNS})
    df = pd.DataFrame(rows)[REQUIRED_COLUMNS]
    return df.sort_values("date", kind="mergesort").reset_index(drop=True)


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(df[REQUIRED_COLUMNS].to_json(orient="records"))


def _actionable_causes(diag: Diagnosis) -> list[str]:
    return sorted(c for c in diag.causes if c != policy.CAUSE_DATA_QUALITY)


def _result_details(r: DriftResult | None) -> dict[str, Any] | None:
    if r is None:
        return None
    return {"kind": r.kind, "detected": r.detected, "statistics": r.statistics,
            "threshold": r.threshold, "n_reference": r.n_reference, "n_current": r.n_current,
            "sufficient": r.sufficient, "severe": r.severe}


def _default_drift():
    from nvda.drift import detect
    return detect


def _default_train():
    from nvda.ml.train import train_candidate
    return train_candidate


def _default_refit():
    from nvda.ml.train import refit_full
    return refit_full


def _default_gate():
    from nvda.ml.gate import quality_gate
    return quality_gate


def _insufficient_error() -> type[BaseException]:
    try:
        from nvda.ml.train import InsufficientDataError
        return InsufficientDataError
    except ImportError:            # pragma: no cover
        return RuntimeError


class Toolbox:
    def __init__(self, settings, store, evidence, market, registry, *,
                 train_fn: Callable | None = None, refit_fn: Callable | None = None,
                 gate_fn: Callable | None = None, drift: Any = None,
                 async_retrain: bool = True, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep):
        self.settings, self.store, self.evidence = settings, store, evidence
        self.market, self.registry = market, registry
        self._train_fn, self._refit_fn, self._gate_fn, self._drift = train_fn, refit_fn, gate_fn, drift
        self.async_retrain, self.clock, self.sleep = async_retrain, clock, sleep
        self._lock = threading.RLock()
        self._retrain_thread: threading.Thread | None = None
        self._raw: dict[str, list[dict[str, Any]]] = {}
        self._last_drift_evidence: str | None = None
        self.state: dict[str, Any] = {
            "events_processed": 0, "drift_active": False, "episode": None,
            "last_alert_causes": [], "last_retrain_at": None, "retrain_blocked": False,
            "predictions": {}, "matured": [], "last_receipt_id": None, "last_event_id": None,
            "last_action": None, "model_version": None}
        self.state.update(store.load_agent_state())
        self.state["retrain_running"] = False                # a thread never survives a restart

    # ---------------------------------------------------------------- helpers
    @property
    def drift(self):
        if self._drift is None:
            self._drift = _default_drift()
        return self._drift

    def _save_state(self) -> None:
        with self._lock:
            self.store.save_agent_state({k: v for k, v in self.state.items()
                                         if k != "retrain_running"})

    def trace(self, event_id: str | None, action: str, outcome: str,
              details: dict[str, Any], model_version: str | None = None) -> dict[str, Any]:
        """Local agent_events.jsonl line + (replay) durable central evidence queue."""
        mv = model_version if model_version is not None else self.state.get("model_version")
        env = self.evidence.log_agent_event(event_id, action, outcome, mv, details)
        if self.settings.is_replay:
            self.store.enqueue_evidence(env)
        with self._lock:
            self.state["last_action"] = action
        return env

    def serving_model(self):
        """Fallback chain current -> previous (inside Registry.current) -> None."""
        try:
            model = self.registry.current() if self.registry is not None else None
        except Exception as exc:                      # registry unusable -> baseline
            log.warning("registry.current() failed: %s", exc)
            model = None
        return model

    def load_history(self) -> pd.DataFrame:
        return history_frame(self.store.load_history())

    @property
    def retrain_running(self) -> bool:
        return bool(self._retrain_thread and self._retrain_thread.is_alive()) or \
            bool(self.state.get("retrain_running"))

    def wait_retrain(self, timeout: float | None = None) -> None:
        t = self._retrain_thread
        if t is not None:
            t.join(timeout)

    # ---------------------------------------------------------------- FETCH
    def fetch(self, session) -> Any:                                    # FETCH
        """GET bars and verify session_id/event_id/as_of match the session response. A
        mismatched snapshot is discarded and the session re-polled (up to FETCH_MAX_TRIES).
        Returns (session, BarsResponse) or None when no consistent snapshot was obtained."""
        eid = session.event_id
        for attempt in range(1, FETCH_MAX_TRIES + 1):
            try:
                bars = self.market.get_bars(self.settings.bars_limit)
            except MarketAPIError as exc:
                self.trace(eid, "FETCH", "FAILED", {"attempt": attempt, "error": str(exc),
                                                    "http_status": exc.status})
                return None
            match = (bars.session_id, bars.event_id, bars.as_of) == \
                (session.session_id, session.event_id, session.as_of)
            if match:
                self.trace(eid, "FETCH", "OK", {"attempt": attempt, "n_bars": len(bars.bars),
                                                "as_of": bars.as_of,
                                                "limit": self.settings.bars_limit})
                return session, bars
            self.trace(eid, "FETCH", "MISMATCH_DISCARDED", {
                "attempt": attempt, "session": [session.session_id, session.event_id, session.as_of],
                "bars": [bars.session_id, bars.event_id, bars.as_of]})
            try:
                new = self.market.get_session()
            except MarketAPIError:
                return None
            if new.event_id != eid or new.phase not in ("OPEN", "WAITING", "FINISHED"):
                return None                       # event changed: let the loop re-poll
            session = new
        return None

    # ---------------------------------------------------------------- VALIDATE
    def archive_snapshot(self, name: str, bars_resp) -> str:
        """Store the received snapshot untouched (values and order as received)."""
        path = self.settings.snapshots_path / f"{safe_name(name)}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = {"session_id": bars_resp.session_id, "event_id": bars_resp.event_id,
               "as_of": bars_resp.as_of, "received_at": _utc_now(), "bars": bars_resp.bars}
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(json.dumps(doc, ensure_ascii=False, allow_nan=True), encoding="utf-8")
        tmp.replace(path)
        return str(path)

    def validate(self, event_id: str | None, bars, name: str | None = None) -> ValidationResult:  # VALIDATE
        """Validate the raw snapshot, archive it, merge the valid rows into history
        (snapshot authoritative for its dates), count failures. `bars` is a BarsResponse."""
        raw = list(bars.bars)
        name = name or event_id or f"warmup-{bars.session_id}"
        snap_path = self.archive_snapshot(name, bars)
        vr = validate_bars(raw)
        self._raw[name] = raw
        failed_rows = len({f["index"] for f in vr.failures})
        if failed_rows:
            metrics.DATA_VALIDATION_FAILURES_TOTAL.inc(failed_rows)
        snapshot_dates = {b.get("date") for b in raw if isinstance(b, dict)
                          and isinstance(b.get("date"), str)}
        merged = merge_history(self.load_history(), vr.valid, snapshot_dates)
        self.store.save_history(_records(merged))
        outcome = "OK" if not vr.failures else ("LATEST_INVALID" if not vr.latest_valid
                                                else "FAILURES_EXCLUDED")
        self.trace(event_id, "VALIDATE", outcome, {
            "n_raw": vr.n_raw, "n_valid": len(vr.valid), "n_failures": vr.n_failures,
            "failed_rows": failed_rows, "failures": vr.failures[:MAX_FAILURES_IN_DETAILS],
            "latest_date": vr.latest_date, "latest_valid": vr.latest_valid,
            "history_rows": len(merged), "snapshot": snap_path,
            "data_sha256": data_sha256(raw)})
        metrics.DRIFT_CAUSE.labels(cause=policy.CAUSE_DATA_QUALITY).set(1 if vr.failures else 0)
        return vr

    def raw_snapshot(self, event_id: str) -> list[dict[str, Any]] | None:
        return self._raw.get(event_id)

    # ---------------------------------------------------------------- settle labels
    def settle(self, history: pd.DataFrame) -> int:
        """Mature past predictions whose target_date bar is now valid in history:
        label = close[target_date] > close[as_of] (ties DOWN)."""
        closes = dict(zip(history["date"], history["close"].astype(float)))
        n = 0
        with self._lock:
            for as_of, p in sorted(self.state["predictions"].items()):
                if p.get("settled") or p.get("probability_up") is None:
                    continue
                c0, c1 = closes.get(as_of), closes.get(p.get("target_date"))
                if c0 is None or c1 is None:
                    continue
                label = int(c1 > c0)
                self.state["matured"].append({"as_of": as_of, "event_id": p.get("event_id"),
                                              "probability_up": p["probability_up"], "label": label,
                                              "baseline_probability": p["baseline_probability"]})
                p["settled"] = True
                n += 1
            self.state["matured"] = self.state["matured"][-MAX_PREDICTIONS_KEPT:]
            if len(self.state["predictions"]) > MAX_PREDICTIONS_KEPT:
                keep = sorted(self.state["predictions"])[-MAX_PREDICTIONS_KEPT:]
                self.state["predictions"] = {k: self.state["predictions"][k] for k in keep}
        metrics.MATURED_LABELS.set(len(self.state["matured"]))
        if n:
            self._save_state()
        return n

    # ---------------------------------------------------------------- DRIFT_CHECK
    def _reference_cut(self, feats: pd.DataFrame, model) -> pd.DataFrame:
        tt = getattr(model, "trained_through", None) if model is not None else None
        if tt:
            ref = feats[feats["date"] <= tt]
            if len(ref) >= policy.DRIFT_MIN_CURRENT:
                return ref.tail(policy.DRIFT_REFERENCE_BARS)
        return feats.iloc[:-policy.DRIFT_CURRENT_BARS].tail(policy.DRIFT_REFERENCE_BARS)

    def drift_check(self, event_id: str, history, n_validation_failures: int = 0) -> Diagnosis:
        """Data drift (PSI) + label shift + performance drift on matured outcomes -> diagnosis.
        Malformed rows are DATA_QUALITY, never drift. Updates the drift episode and gauges."""
        model = self.serving_model()
        feats = build_features(history).dropna(subset=FEATURE_COLUMNS) if len(history) else \
            pd.DataFrame(columns=["date"] + FEATURE_COLUMNS)
        reference = self._reference_cut(feats, model)
        current = feats.tail(policy.DRIFT_CURRENT_BARS)
        matured = list(self.state["matured"])
        labelled = add_labels(history) if len(history) else pd.DataFrame(columns=["date", "label"])
        tt = getattr(model, "trained_through", None) if model is not None else None
        ref_labels = labelled[labelled["date"] <= tt]["label"] if tt else labelled["label"]
        ref_labels = ref_labels.dropna().tail(policy.DRIFT_REFERENCE_BARS)
        try:
            data = self.drift.data_drift(reference, current)
            perf = self.drift.performance_drift(matured)
            label = self.drift.label_shift(ref_labels, [m["label"] for m in matured])
            diag = self.drift.diagnose(data, perf, label, n_validation_failures)
        except Exception as exc:
            self.trace(event_id, "ERROR", "DRIFT_CHECK_FAILED", {"error": f"{type(exc).__name__}: {exc}"})
            diag = Diagnosis(causes=[policy.CAUSE_DATA_QUALITY] if n_validation_failures else [],
                             actionable=False, strategy=None, severe=False,
                             details={"error": str(exc)})
            data = perf = label = None
        causes = _actionable_causes(diag)
        with self._lock:
            was_active = bool(self.state["drift_active"])
            self.state["drift_active"] = bool(diag.actionable)
            if diag.actionable and not was_active:
                self.state["episode"] = {"start_event": event_id, "promoted": False}
            elif not diag.actionable:
                self.state["episode"] = None
            self.state["events_processed"] = int(self.state["events_processed"]) + 1
        diag.details.update(drift_turned_on=bool(diag.actionable and not was_active),
                            previous_causes=list(self.state.get("last_alert_causes") or []))
        metrics.DRIFT_DETECTED.set(1 if diag.actionable else 0)
        for c in CAUSES:
            metrics.DRIFT_CAUSE.labels(cause=c).set(1 if c in diag.causes else 0)
        if data is not None:
            for f in policy.DRIFT_FEATURES:
                v = data.statistics.get(f"psi_{f}")
                if v is not None and math.isfinite(v):
                    metrics.DRIFT_PSI.labels(feature=f).set(v)
        if perf is not None:
            for key, name in (("brier", "serving"), ("baseline_brier", "baseline")):
                v = perf.statistics.get(key)
                if v is not None and math.isfinite(v):
                    metrics.ROLLING_BRIER.labels(model=name).set(v)
        outcome = "DETECTED" if diag.actionable else (
            "DATA_QUALITY_ONLY" if policy.CAUSE_DATA_QUALITY in diag.causes else "NOT_DETECTED")
        env = self.trace(event_id, "DRIFT_CHECK", outcome, {
            "causes": diag.causes, "actionable": diag.actionable, "strategy": diag.strategy,
            "severe": diag.severe, "drift_turned_on": diag.details["drift_turned_on"],
            "n_validation_failures": n_validation_failures,
            "data": _result_details(data), "performance": _result_details(perf),
            "label": _result_details(label),
            "window": {"reference": len(reference), "current": len(current),
                       "matured": len(matured)},
            "policy": {"psi_actionable": policy.PSI_ACTIONABLE, "psi_severe": policy.PSI_SEVERE,
                       "perf_brier_margin": policy.PERF_BRIER_MARGIN,
                       "label_shift_delta": policy.LABEL_SHIFT_DELTA},
            "reference_model": getattr(model, "version", None)})
        self._last_drift_evidence = env["evidence_id"]
        self._save_state()
        return diag

    # ---------------------------------------------------------------- PREDICT / ABSTAIN
    def predict(self, event_id: str, session, validation, diagnosis) -> dict[str, Any]:
        """PREDICT or ABSTAIN; returns a PredictionEnvelope dict.
        D14: INVALID_DATA (latest bar invalid / snapshot unusable / as_of bar missing),
        INSUFFICIENT_DATA (< MIN_VALID_BARS_TO_PREDICT valid bars or no complete feature row),
        DRIFT_UNSAFE (severe PSI and no promotion since the episode began),
        MODEL_UNAVAILABLE (not even the baseline). Chain: registry current -> previous -> baseline."""
        history = self.load_history()
        raw = self._raw.get(event_id, [])
        dsha = data_sha256(raw)
        model = self.serving_model()
        labels = add_labels(history)["label"].dropna() if len(history) else pd.Series(dtype=float)
        base_p = baseline_probability(labels)
        env: dict[str, Any] = {
            "schema_version": policy.SCHEMA_VERSION, "roll_no": self.settings.roll_no,
            "session_id": session.session_id, "event_id": event_id, "symbol": policy.SYMBOL,
            "as_of": session.as_of, "target_date": session.next_session,
            "status": policy.STATUS_ABSTAINED, "direction": None, "probability_up": None,
            "model_version": getattr(model, "version", None),
            "model_sha256": getattr(model, "sha256", None),
            "trained_through": getattr(model, "trained_through", None),
            "data_sha256": dsha, "drift_detected": bool(diagnosis.actionable),
            "reason_code": policy.REASON_OK}
        details: dict[str, Any] = {"history_rows": len(history), "baseline_probability": base_p}

        reason = None
        if (not validation.latest_valid or validation.latest_date != session.as_of
                or dsha is None or session.as_of not in set(history["date"])):
            reason = policy.REASON_INVALID_DATA
            details.update(latest_valid=validation.latest_valid,
                           latest_date=validation.latest_date)
        elif len(history) < policy.MIN_VALID_BARS_TO_PREDICT:
            reason = policy.REASON_INSUFFICIENT_DATA
        else:
            hist_to = history[history["date"] <= session.as_of]
            feats = build_features(hist_to)
            row = feats.tail(1)
            if row.empty or row[FEATURE_COLUMNS].isna().any(axis=None):
                reason = policy.REASON_INSUFFICIENT_DATA
            elif diagnosis.severe and self.state.get("episode") and \
                    not self.state["episode"].get("promoted"):
                reason = policy.REASON_DRIFT_UNSAFE
                details["episode"] = self.state["episode"]
            else:
                p, used, tried = None, None, []
                for cand in ([model] if model is not None else []) + [BaselineModel(labels)]:
                    try:
                        out = cand.predict_proba_up(row[FEATURE_COLUMNS].reset_index(drop=True))
                        val = float(out[0])
                    except Exception as exc:
                        tried.append({"model": getattr(cand, "version", None), "error": str(exc)})
                        continue
                    if _finite_prob(val):
                        p, used = val, cand
                        break
                    tried.append({"model": getattr(cand, "version", None), "invalid": repr(val)})
                details["fallback_attempts"] = tried
                if used is None:
                    reason = policy.REASON_MODEL_UNAVAILABLE
                else:
                    p = round(p, 6)
                    is_base = getattr(used, "version", None) == policy.BASELINE_MODEL_VERSION
                    env.update(status=policy.STATUS_PREDICTED, probability_up=p,
                               direction="UP" if p > 0.5 else "DOWN",
                               model_version=used.version,
                               model_sha256=getattr(used, "sha256", None),
                               trained_through=(hist_to["date"].iloc[-1] if is_base
                                                else getattr(used, "trained_through", None)))
                    details.update(probability_up=p, model_version=used.version,
                                   fallback_used=used is not model)
        if reason is not None:
            env["reason_code"] = reason
            if reason == policy.REASON_MODEL_UNAVAILABLE:
                env.update(model_version=None, model_sha256=None, trained_through=None)
        env = PredictionEnvelope.model_validate(env).model_dump()
        with self._lock:
            if env["model_version"]:
                self.state["model_version"] = env["model_version"]
            self.state["predictions"][session.as_of] = {
                "event_id": event_id, "target_date": session.next_session,
                "probability_up": env["probability_up"], "baseline_probability": base_p,
                "settled": False}
            self.state["last_event_id"] = event_id
        if env["status"] == policy.STATUS_PREDICTED:
            self.trace(event_id, "PREDICT", "PREDICTED", details, env["model_version"])
        else:
            metrics.ABSTENTIONS_TOTAL.labels(reason=env["reason_code"]).inc()
            self.trace(event_id, "ABSTAIN", env["reason_code"], details, env["model_version"])
        self._save_state()
        return env

    # ---------------------------------------------------------------- SUBMIT
    def submit(self, event_id: str, envelope: dict[str, Any],
               deadline_utc: str | None) -> dict[str, Any] | None:     # SUBMIT
        """Exactly-once (client.submit_prediction): persisted before POST, identical retries
        within the deadline, receipt attached, 401/403/409/422 not retried."""
        res = submit_prediction(self.market, self.store, self.evidence, envelope, deadline_utc,
                                clock=self.clock, sleep=self.sleep)
        outcome = "ACCEPTED" if res.accepted else "FAILED"
        with self._lock:
            self.state["last_event_id"] = event_id
            if res.receipt:
                self.state["last_receipt_id"] = res.receipt.get("receipt_id")
        self.trace(event_id, "SUBMIT", outcome, {
            "http_status": res.http_status, "attempts": res.attempts,
            "receipt_id": (res.receipt or {}).get("receipt_id"), "error": res.error,
            "status": res.payload.get("status"), "reason_code": res.payload.get("reason_code")},
            res.payload.get("model_version"))
        self._save_state()
        return res.receipt

    # ---------------------------------------------------------------- RETRAIN
    def should_retrain(self, diagnosis: Diagnosis) -> tuple[bool, str]:
        """D10/D11: retrain when drift turns on, when the diagnosed cause changes, when drift is
        still active RETRAIN_COOLDOWN_EVENTS after the last retrain, or (D11) to retry a
        BLOCKED attempt. Never while a retrain is already running."""
        if not diagnosis.actionable:
            return False, "no_actionable_alert"
        if self.retrain_running:
            return False, "retrain_in_progress"
        causes = _actionable_causes(diagnosis)
        st = self.state
        if st.get("retrain_blocked"):
            return True, "retry_blocked"
        if diagnosis.details.get("drift_turned_on") or st.get("last_retrain_at") is None:
            return True, "drift_turned_on"
        if causes != sorted(st.get("last_alert_causes") or []):
            return True, "cause_changed"
        if int(st["events_processed"]) - int(st["last_retrain_at"]) >= policy.RETRAIN_COOLDOWN_EVENTS:
            return True, "cooldown_elapsed"
        return False, "cooldown_active"

    def labelled_rows(self, history: pd.DataFrame, strategy: str | None) -> int:
        n = len(training_frame(history)) if len(history) > policy.FEATURE_WARMUP_BARS else 0
        if strategy == policy.STRATEGY_RECENT_WINDOW:
            n = min(n, policy.CONCEPT_RECENT_WINDOW)
        return n

    def request_retrain(self, event_id: str, diagnosis: Diagnosis, reason: str = "") -> None:
        """RETRAIN_REQUESTED, then in a background thread TRAIN -> QUALITY_CHECK ->
        PROMOTE | REJECT (or BLOCKED when data is insufficient)."""
        history = self.load_history()
        strategy = diagnosis.strategy or policy.STRATEGY_ALL_DATA
        causes = _actionable_causes(diagnosis)
        n_rows = self.labelled_rows(history, strategy)
        trigger = {"event_id": event_id, "trigger_evidence_id": self._last_drift_evidence,
                   "reason": reason, "causes": causes, "strategy": strategy,
                   "severe": diagnosis.severe, "data_sha256": data_sha256(_records(history)),
                   "label_cutoff": history["date"].iloc[-1] if len(history) else None,
                   "labelled_rows": n_rows,
                   "min_labelled_rows": policy.MIN_LABELLED_ROWS_TO_RETRAIN}
        cause_label = "+".join(causes) or "NONE"
        with self._lock:
            self.state["last_alert_causes"] = causes
            self.state["last_retrain_at"] = int(self.state["events_processed"])
        if n_rows < policy.MIN_LABELLED_ROWS_TO_RETRAIN:
            with self._lock:
                self.state["retrain_blocked"] = True
            metrics.RETRAIN_REQUESTS_TOTAL.labels(cause=cause_label, outcome="blocked").inc()
            self.trace(event_id, "RETRAIN_REQUESTED", "BLOCKED", dict(trigger,
                       note="insufficient labelled rows; retried automatically next event"))
            self._save_state()
            return
        metrics.RETRAIN_REQUESTS_TOTAL.labels(cause=cause_label, outcome="started").inc()
        self.trace(event_id, "RETRAIN_REQUESTED", "STARTED", trigger)
        with self._lock:
            self.state["retrain_blocked"] = False
            self.state["retrain_running"] = True
        self._save_state()
        args = (event_id, history.copy(), strategy, trigger)
        if self.async_retrain:
            self._retrain_thread = threading.Thread(target=self._retrain_job, args=args,
                                                    name="nvda-retrain", daemon=True)
            self._retrain_thread.start()
        else:
            self._retrain_job(*args)

    def _retrain_job(self, event_id: str, history: pd.DataFrame, strategy: str,
                     trigger: dict[str, Any]) -> None:
        insufficient = _insufficient_error()
        try:
            incumbent = self.serving_model()
            version = self.registry.next_version()
            train_fn = self._train_fn or _default_train()
            try:
                cand = train_fn(history, strategy, trigger, version, self.settings.models_path,
                                trigger["data_sha256"], self.settings.mlflow_tracking_uri)
            except insufficient as exc:
                with self._lock:
                    self.state["retrain_blocked"] = True
                self.trace(event_id, "TRAIN", "BLOCKED", {"error": str(exc), **trigger})
                return
            self.trace(event_id, "TRAIN", "OK", {
                "candidate_version": cand.version, "candidate_sha256": cand.sha256,
                "trained_through": cand.trained_through, "data_sha256": cand.data_sha256,
                "strategy": cand.strategy, "metrics": cand.metrics, "params": cand.params,
                "mlflow_run_id": cand.mlflow_run_id, "artifact": str(cand.artifact_path),
                "trigger_evidence_id": trigger["trigger_evidence_id"], "diagnosis": trigger["causes"]},
                getattr(incumbent, "version", None))
            gate = (self._gate_fn or _default_gate())(cand, incumbent, history)
            gate_details = {"passed": gate.passed, "criteria": gate.criteria, "metrics": gate.metrics,
                            "eval_window": list(gate.eval_window) if gate.eval_window else None,
                            "candidate_version": cand.version,
                            "incumbent_version": getattr(incumbent, "version", None)}
            self.trace(event_id, "QUALITY_CHECK", "PASS" if gate.passed else "FAIL", gate_details,
                       getattr(incumbent, "version", None))
            if not gate.passed:
                self.registry.record_rejection(cand, gate_details)
                metrics.MODEL_RETRAINS_TOTAL.labels(outcome="rejected").inc()
                self.trace(event_id, "REJECT", "INCUMBENT_KEPT", dict(
                    gate_details, serving_version=getattr(incumbent, "version", None)),
                    getattr(incumbent, "version", None))
                return
            final = self._refit_fn(cand, history) if self._refit_fn else cand
            new = self.registry.promote(final, gate_details)
            serving = self.serving_model()
            verified = getattr(serving, "version", None) == new.version
            metrics.MODEL_RETRAINS_TOTAL.labels(outcome="promoted").inc()
            metrics.MODEL_PROMOTIONS_TOTAL.inc()
            metrics.SERVING_MODEL.info({"version": str(new.version),
                                        "sha256": str(getattr(new, "sha256", "") or "")})
            with self._lock:
                self.state["model_version"] = new.version
                if self.state.get("episode"):
                    self.state["episode"]["promoted"] = True
            self.trace(event_id, "PROMOTE", "SERVING" if verified else "PROMOTED_UNVERIFIED", {
                "old_version": getattr(incumbent, "version", None),
                "old_sha256": getattr(incumbent, "sha256", None),
                "new_version": new.version, "new_sha256": getattr(new, "sha256", None),
                "trained_through": getattr(new, "trained_through", None),
                "serving_version_after": getattr(serving, "version", None),
                "serving_verified": verified, "gate": gate_details}, new.version)
        except Exception as exc:
            metrics.MODEL_RETRAINS_TOTAL.labels(outcome="failed").inc()
            log.exception("retraining failed")
            self.trace(event_id, "ERROR", "RETRAIN_FAILED", {"error": f"{type(exc).__name__}: {exc}",
                                                              **trigger})
        finally:
            with self._lock:
                self.state["retrain_running"] = False
            self._save_state()

    # ---------------------------------------------------------------- evidence delivery
    def flush_evidence(self, deadline_utc: str | None = None,
                       budget_seconds: float | None = FLUSH_BUDGET_SECONDS) -> dict[str, int] | None:
        """Replay only: deliver the durable evidence queue. Retries transient errors until the
        earlier of deadline_utc and now+budget_seconds (so uploads never delay predictions)."""
        if not self.settings.is_replay:
            return None
        from nvda.agent.client import parse_utc
        limits = [x for x in (parse_utc(deadline_utc),
                              self.clock() + budget_seconds if budget_seconds else None) if x]
        deadline = min(limits) if limits else None
        return deliver_evidence(self.market, self.store, self.evidence, clock=self.clock,
                                sleep=self.sleep, deadline=deadline)


def as_namespace(**fns) -> SimpleNamespace:
    """Bundle drift functions (data_drift, performance_drift, label_shift, diagnose)."""
    return SimpleNamespace(**fns)
