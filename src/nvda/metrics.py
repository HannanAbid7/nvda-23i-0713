"""Prometheus metrics. Required names from the spec plus student additions.
Declared once here so every track increments the same objects.
"""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram, Info

# ---- required by the spec
PREDICTIONS_TOTAL = Counter(
    "nvda_predictions_total", "Accepted prediction records", ["status"])
DATA_VALIDATION_FAILURES_TOTAL = Counter(
    "nvda_data_validation_failures_total", "Bars that failed validation")
DRIFT_DETECTED = Gauge(
    "nvda_drift_detected", "1 if an actionable drift/bias alert is active")
MODEL_RETRAINS_TOTAL = Counter(
    "nvda_model_retrains_total", "Retraining attempts by outcome", ["outcome"])
PREDICTION_LATENCY_SECONDS = Histogram(
    "nvda_prediction_latency_seconds", "Event processing duration excluding polling",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 90))
SUBMISSION_FAILURES_TOTAL = Counter(
    "nvda_submission_failures_total", "Failed prediction submission attempts")

# ---- student additions
DRIFT_PSI = Gauge("nvda_drift_psi", "Latest PSI per monitored feature", ["feature"])
DRIFT_CAUSE = Gauge("nvda_drift_cause_active", "1 if diagnosed cause active", ["cause"])
ROLLING_BRIER = Gauge("nvda_rolling_brier", "Rolling Brier on matured labels", ["model"])
MATURED_LABELS = Gauge("nvda_matured_labels", "Number of matured prediction outcomes")
RETRAIN_REQUESTS_TOTAL = Counter(
    "nvda_retrain_requests_total", "Retrain requests by trigger cause / outcome", ["cause", "outcome"])
SERVING_MODEL = Info("nvda_serving_model", "Currently serving model")
MODEL_PROMOTIONS_TOTAL = Counter("nvda_model_promotions_total", "Promotions to serving")
LAST_EVENT_TIMESTAMP = Gauge("nvda_last_event_timestamp_seconds", "Unix time of last processed event")
EVIDENCE_PENDING = Gauge("nvda_evidence_pending", "Agent evidence records awaiting central receipt")
POLL_ERRORS_TOTAL = Counter("nvda_poll_errors_total", "Market API polling errors", ["code"])
ABSTENTIONS_TOTAL = Counter("nvda_abstentions_total", "Abstentions by reason", ["reason"])

# Pre-create label sets so series exist before the first event.
for _s in ("PREDICTED", "ABSTAINED"):
    PREDICTIONS_TOTAL.labels(status=_s)
for _o in ("promoted", "rejected", "failed"):
    MODEL_RETRAINS_TOTAL.labels(outcome=_o)
for _f in ("ret_1", "range_hl", "logvol_z"):
    DRIFT_PSI.labels(feature=_f)
for _c in ("DATA_QUALITY", "COVARIATE", "LABEL_SHIFT", "CONCEPT"):
    DRIFT_CAUSE.labels(cause=_c)
DRIFT_DETECTED.set(0)
