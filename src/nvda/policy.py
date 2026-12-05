"""FROZEN decision policy. Approved by the student 2026-12-05 (PLAN.md §2).

Every drift, bias, retraining, quality-gate and abstention threshold lives here.
These values are part of the frozen source and must not be read from the
environment. Justification: DECISIONS.md.
"""
from __future__ import annotations

SCHEMA_VERSION = "1.0"
SYMBOL = "NVDA"

# --- features / data -------------------------------------------------------
FEATURE_WARMUP_BARS = 21          # longest rolling window (20) + 1 return
MIN_VALID_BARS_TO_PREDICT = 30    # fewer -> ABSTAIN INSUFFICIENT_DATA

# --- evaluation (rolling fixed window) --------------------------------------
EVAL_TRAIN_WINDOW = 500
EVAL_TEST_WINDOW = 20
EVAL_STEP = 20
SHRINK_WEIGHTS = (0.25, 0.5, 0.75, 1.0)
LOGREG_C_GRID = (0.01, 0.1, 1.0)  # L2 inverse strength, tuned jointly with SHRINK_WEIGHTS
RANDOM_SEED = 42

# --- baseline (identical to the grader's rule) -------------------------------
BASELINE_LOOKBACK = 60
BASELINE_CLIP = (0.05, 0.95)

# --- data drift: PSI -----------------------------------------------------------
DRIFT_FEATURES = ("ret_1", "range_hl", "logvol_z")   # C3: range_hl replaces autocorrelated vol_20
PSI_BINS = 5                      # C3: was 10 (sampling noise too high for the current window)
PSI_EPSILON = 1e-4
PSI_WATCH = 0.10                  # logged only
PSI_ACTIONABLE = 0.25             # covariate shift
PSI_SEVERE = 0.50                 # DRIFT_UNSAFE abstention candidate
DRIFT_REFERENCE_BARS = 250
DRIFT_CURRENT_BARS = 60          # C3: was 30
DRIFT_MIN_CURRENT = 60            # C3: was 30

# --- bias / performance drift (matured labels only) ---------------------------
PERF_WINDOW = 20
PERF_MIN_MATURED = 20
PERF_BRIER_MARGIN = 0.05          # model Brier > baseline Brier + margin

# --- label shift -----------------------------------------------------------------
LABEL_SHIFT_WINDOW = 30
LABEL_SHIFT_MIN = 30
LABEL_SHIFT_DELTA = 0.15          # |recent UP-rate - reference UP-rate|

# --- diagnosis causes and retrain strategies --------------------------------------
CAUSE_DATA_QUALITY = "DATA_QUALITY"
CAUSE_COVARIATE = "COVARIATE"
CAUSE_LABEL_SHIFT = "LABEL_SHIFT"
CAUSE_CONCEPT = "CONCEPT"
STRATEGY_ALL_DATA = "ALL_DATA"            # covariate / label shift
STRATEGY_RECENT_WINDOW = "RECENT_WINDOW"  # concept drift (priority)
CONCEPT_RECENT_WINDOW = 250

# --- retraining triggers ------------------------------------------------------------
RETRAIN_COOLDOWN_EVENTS = 10
MIN_LABELLED_ROWS_TO_RETRAIN = 250

# --- quality gate -----------------------------------------------------------------
GATE_EVAL_WINDOW = 60             # most recent labelled sessions, not used for fitting
GATE_BASELINE_FACTOR = 1.02       # Brier <= baseline Brier * factor
GATE_INCUMBENT_MARGIN = 0.01      # Brier <= incumbent Brier + margin
GATE_MIN_PROB_STD = 0.005         # P(UP) must not be constant (degenerate model)
GATE_MEAN_PROB_RANGE = (0.2, 0.8) # mean P(UP) must stay plausible (DECISIONS C2)

# --- reason / status codes -------------------------------------------------------
STATUS_PREDICTED = "PREDICTED"
STATUS_ABSTAINED = "ABSTAINED"
REASON_OK = "OK"
REASON_INVALID_DATA = "INVALID_DATA"
REASON_INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
REASON_MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
REASON_DRIFT_UNSAFE = "DRIFT_UNSAFE"

BASELINE_MODEL_VERSION = "baseline"
MODEL_VERSION_PREFIX = "nvda-v"
