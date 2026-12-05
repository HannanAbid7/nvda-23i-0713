# DECISIONS.md — NVDA Market Intelligence

Decisions were made by the student (roll 23i-0713) on 2026-12-05 after reviewing the
alternatives listed for each item. The AI assistant proposed the options and numeric
details; the student selected and approved them. Thresholds are frozen in
`src/nvda/policy.py` and are not overridable at runtime. Later entries (debugging,
changes) are appended — earlier entries are never rewritten.

---

## D1 — Development dataset
**Decision:** filter `all_stocks_5yr.csv` to `Name == "NVDA"` and drop `Name`, giving the
required `date,open,high,low,close,volume` schema (1,259 sessions, 2013-02-08 → 2018-02-07,
no empty fields, no stock split inside the window).
**Why:** the spec defines exactly six columns and NVDA only. Prices are used as supplied —
no second adjustment.

## D2 — Prediction target
**Decision:** `label_t = 1` if `close_{t+1} > close_t`, else 0 (ties = DOWN). The last visible
row is unlabelled and never used for fitting. `trained_through` = latest label date used,
always ≤ `as_of`.
**Why:** exact spec definition; prevents label leakage.

## D3 — Model family
**Options considered:** Logistic Regression · HistGradientBoosting · Random Forest · train LR+HGB and pick best.
**Decision:** regularised **Logistic Regression** in a scikit-learn `Pipeline` with standardisation.
**Why:** next-day direction is close to a coin flip; LR yields naturally calibrated
probabilities (graded by Brier score), trains in seconds on CPU, is reproducible and
explainable. Tree ensembles overfit noisy daily returns and need extra calibration.
**Risk:** limited capacity for nonlinear signal — accepted; the goal is calibrated probability, not maximum accuracy.

## D4 — Features
**Options considered:** returns+volatility+volume (~12) · minimal 5 lagged returns · extended technical set (MACD, Bollinger, 200-day MA…).
**Decision:** ~12 scale-free, past-only features: log returns lag 1/2/3/5, 5/10/20-day
momentum, 10/20-day realised volatility, (high−low)/close, (close−open)/open, log-volume
z-score vs 20 days, 14-day RSI-like ratio. Warm-up 21 bars.
**Why:** returns and ratios survive price-level shifts introduced during replay; every feature
for row t uses only rows ≤ t. The extended set needs 200 warm-up bars and adds overfit risk.

## D5 — Evaluation
**Options considered:** walk-forward + holdout · single chronological split · rolling fixed window.
**Decision:** **rolling fixed window** — train on 500 sessions, test on the next 20, slide by 20,
repeat to the end. Metrics: Brier (primary), log-loss, accuracy, balanced accuracy, coverage,
and the grader-equivalent baseline Brier.
**Why:** mimics how the deployed system retrains on recent data; strictly past-only; many
test folds give a less noisy estimate than one split.

## D6 — Probability calibration
**Options considered:** shrink toward base rate · isotonic/Platt · raw probabilities.
**Decision:** `p = w·p_model + (1−w)·base_rate`, base_rate = UP fraction of the last 60 labelled
transitions clipped to [0.05, 0.95] (same rule as the grader's baseline); `w` selected from
{0.25, 0.5, 0.75, 1.0} by lowest rolling-window Brier.
**Why:** directly protects against scoring worse than the grading baseline; isotonic
calibration overfits with ~1k rows.

## D7 — Data drift statistic
**Options considered:** PSI · KS test · Wasserstein distance · domain-classifier AUC.
**Decision:** **PSI** with 10 quantile bins (from the reference), ε = 1e-4 for empty bins, on
`ret_1`, `vol_20`, `logvol_z`. Reference = last 250 valid training bars; current = last 30 valid
bars; minimum 30 current samples. PSI 0.10–0.25 = watch (logged); > 0.25 = covariate shift.
KS statistic logged for information only.
**Why:** industry-standard thresholds; KS produces "significant" results for practically
irrelevant changes on large samples (lecture notes); Wasserstein has no standard threshold.

## D8 — Bias (performance) detection
**Options considered:** rolling Brier vs baseline · rolling accuracy · calibration gap.
**Decision:** on matured labels only, over the last 20 matured predictions: alert if model
Brier > baseline Brier + 0.05. Minimum 20 matured labels.
**Why:** the spec defines bias as systematic error on matured outcomes; Brier is the grading metric.

## D9 — Drift diagnosis and cause-specific retraining
**Options considered:** cause-specific retrain · retrain only on performance hit · diagnose but same retrain.
**Decision:** every check classifies the cause before acting:

| Cause | Detection | Action |
|---|---|---|
| DATA_QUALITY | validation failures (malformed rows) | Not drift. Data-quality alert, rows excluded, **no retrain** |
| COVARIATE | any input PSI > 0.25 | Retrain on all valid labelled data incl. recent bars |
| LABEL_SHIFT | UP-rate of last 30 matured labels differs from reference by > 0.15 | Retrain on all data + refresh base-rate shrinkage |
| CONCEPT | bias alert while input PSI ≤ 0.25 and no label shift | Retrain on the most recent 250 labelled sessions only |

Several causes at once → CONCEPT strategy has priority. The diagnosis is recorded in every
RETRAIN_REQUESTED / TRAIN evidence event.
**Why:** the response should match why the distribution changed (P(X), P(Y) or P(Y|X), per
lecture notes); malformed data is a quality problem, not statistical drift (spec).

## D10 — Re-trigger rule
**Options considered:** cause change or cooldown · every drifted event · once per episode.
**Decision:** a diagnosed alert starts retraining when drift turns on, when the diagnosed
cause changes, or when drift is still active 10 events after the last retrain.
**Why:** meets "every new actionable alert initiates retraining" without retrain storms,
while a rejected candidate is still retried later.

## D11 — Insufficient data
**Decision:** retraining needs ≥ 250 labelled valid rows for the chosen strategy; otherwise the
attempt is recorded as BLOCKED and retried automatically on every new event.
**Why:** spec requires recording blocked attempts and resuming automatically.

## D12 — Quality gate (promotion criteria)
**Options considered:** Brier vs baseline + incumbent · strictly beat incumbent · Brier + ROC-AUC > 0.5.
**Decision:** evaluated on the newest 60 labelled sessions held out from fitting. The
candidate passes only if **all** hold:
1. every probability finite and in [0, 1];
2. Brier ≤ baseline Brier × 1.02;
3. Brier ≤ incumbent Brier + 0.01 (same window);
4. predicted UP-rate within [0.2, 0.8].
A passing candidate is refit on all data up to the cutoff and automatically becomes the
serving model; a failing one is recorded as REJECT and the incumbent keeps serving.
**Why:** measurable, targets the grading metric, blocks degenerate always-UP/always-DOWN
models. AUC on 60 noisy samples is too unstable to gate on.

## D13 — Model registry and fallback
**Options considered:** local store + MLflow alias · MLflow registry only · local store only.
**Decision:** versioned local store `models/nvda-vN/{model.joblib, manifest.json}` with an
atomic `current.json` pointer, mirrored to the MLflow Model Registry alias `champion`.
Fallback chain: current → previous promoted version → built-in baseline (`model_version: "baseline"`).
**Why:** serving never depends on the MLflow container being up; MLflow keeps the promotion record.

## D14 — Abstention policy
**Options considered:** only unsafe data / no model · also on severe drift · predict baseline instead.
**Decision:** abstain with `INVALID_DATA` (latest bar invalid / snapshot unusable),
`INSUFFICIENT_DATA` (< 30 valid bars), `MODEL_UNAVAILABLE` (not even the baseline can be
produced), and **`DRIFT_UNSAFE` when any input PSI > 0.5 and no candidate has been promoted
since that drift episode began**. Ordinary uncertainty never causes abstention.
**Why:** avoid serving a stale model through a regime break.
**Accepted trade-off:** each abstention on a clean scored event counts as Brier loss 1 in grading.

## D15 — Operational agent
**Options considered:** rule-based state machine · local LLM planner · Airflow DAG per event.
**Decision:** deterministic **rule-based state machine** over the session phases with explicit
tools (fetch, validate, drift_check, predict, submit, retrain, quality_check, promote/reject);
every tool call is traced to `agent_events.jsonl` and, in replay, to the central evidence API.
**Why:** allowed by the spec, reproducible, no API keys, comfortably within the 90 s deadline.
Airflow adds minutes of latency and several containers; Airflow is not required.

## D16 — State persistence
**Options considered:** SQLite · JSON files · Postgres.
**Decision:** **JSON files** on the evidence volume (per-event decision/payload/receipt files,
bar history, agent state, evidence queue), each written via temp file + fsync + atomic rename.
**Why:** human-readable for the evaluator; atomic rename makes crash-mid-write safe; no extra container.

## D17 — Data versioning
**Options considered:** in-repo DVC folder · Google Drive · DagsHub/S3.
**Decision:** DVC with an in-repo directory remote (`dvcstore/`, the spec's "packaged cache").
Snapshot v1 = sessions through 2017-02-07; snapshot v2 = full 1,259 sessions (changed snapshot).
**Why:** data is ~60 KB; `dvc pull` works on any clone without credentials.

## D18 — Infrastructure
| Item | Options | Decision | Why |
|---|---|---|---|
| Container registry | GHCR · Docker Hub | **GHCR** via built-in `GITHUB_TOKEN` | no registry secrets in source |
| MLflow | Compose service from app image · official image · file store | **Compose service, same image**, SQLite backend + artifact volume | no extra image pull |
| Slack webhook | Compose secret · entrypoint templating | **Compose secret from `SLACK_WEBHOOK_URL`** → Alertmanager `api_url_file` | webhook never in Git or config files |
| Kubernetes bonus | if time · planned · skip | **only if time remains** | protect the 100 core marks |
| Parallel development | 4 worktree sessions · subagents · 2 tracks | **4 sessions in separate git worktrees**, strict file ownership; the student reviews and makes every commit | speed with traceable, student-owned history |

---

## Debugging and change log
*(appended during development)*

### C1 — 2026-12-05 — Regularisation strength (extends D3/D5/D6)
**Options considered:** fixed C = 0.1 · tune C in rolling evaluation · fixed C = 1.0.
**Decision:** tune C from {0.01, 0.1, 1.0} jointly with the shrink weight {0.25, 0.5, 0.75, 1.0}
by lowest pooled rolling-window Brier (ties → smaller C, then smaller weight). The grid is
frozen in `policy.py`; only the selection runs on each (re)training.
**Why:** lets each retrain adapt regularisation to the current regime.
**Accepted trade-off:** 12 rolling evaluations per training (still seconds on CPU) and some
risk of overfitting the validation folds; the quality gate's untouched 60-session window guards against that.

### C2 — 2026-12-05 — Quality-gate rule 4 replaced (amends D12)
**Evidence:** CP3 rolling-window evaluation on NVDA 2013–2018 (37 folds, 738 test days): model
Brier 0.2487 vs baseline 0.2507; chosen C = 0.01, w = 0.5; the model predicts UP on 92% of days
because NVDA rose on most sessions and shrinkage pulls P(UP) toward that base rate.
The original rule 4 (predicted UP-rate in [0.2, 0.8]) would therefore reject every candidate.
**Options considered:** check probability spread · keep [0.2, 0.8] · widen to [0.05, 0.95] · drop rule 4.
**Decision:** rule 4 becomes two checks: std of P(UP) on the gate window ≥ 0.005 (not a
constant/degenerate model) and mean P(UP) within [0.2, 0.8].
**Why:** still blocks degenerate models while allowing a calibrated model that leans UP in an
up-trending stock; direction-rate limits penalise exactly the calibration Brier rewards.

### C3 — 2026-12-05 — PSI drift settings corrected (amends D7)
**Evidence** (`reports/drift_report.json`, `scripts/drift_report.py`): with the original D7 settings
(ret_1/vol_20/logvol_z, 10 bins, 30-bar current window) the null test (same Gaussian on both sides)
raised covariate drift in 98% of trials and "severe" in 82%; on NVDA 2014–2017 rolling windows the
alarm and severe rates were both 100%; every 2017–18 window was severe (vol_20 PSI 3.5–7.0).
Causes: 30 samples in 10 bins gives sampling-noise PSI ≈ 9·(1/30 + 1/250) ≈ 0.34 > 0.25, and one
empty bin alone adds 0.69 > 0.5; vol_20 (20-day rolling std) is so autocorrelated that a 30-bar
window holds only 1–2 independent values.
**Options considered:** approve fix (features ret_1/range_hl/logvol_z, 5 bins, 60-bar window) ·
fix + actionable threshold 0.30 · only window + bins (keep vol_20: in-sample alarm still 100%, severe 83%) ·
keep D7 (drift on ~every event, DRIFT_UNSAFE abstentions at Brier 1 each).
**Decision:** `DRIFT_FEATURES = (ret_1, range_hl, logvol_z)`, `PSI_BINS = 5`,
`DRIFT_CURRENT_BARS = DRIFT_MIN_CURRENT = 60`; ε, reference size and the 0.10/0.25/0.50 thresholds unchanged.
**Why:** null false-alarm rate 98% → 6.6% (severe 82% → 0.2%); NVDA 2014–17 in-sample false-alarm rate 100% → 17% with no severe alarms; 2017–18 real windows
max PSI 0.16/0.38/0.08/0.08 (one covariate window, none severe); a synthetic volatility ×3 +
volume ×5 shift is still detected in every window. range_hl is a per-day volatility proxy, so
volatility shifts remain covered.
**Accepted trade-off:** a 60-bar window reacts more slowly to an abrupt shift (it is flagged once
roughly a quarter to half of the window is in the new regime).


### C4 — 2026-12-05 — End-to-end offline run and fixes
Offline Docker run (drift scenario, 40 events, `evidence/offline_run/`): 40/40 predictions accepted,
40 DRIFT_CHECK traces (21 detected), 3 retrains passed the gate and were promoted, 18 retrain requests
skipped by the D10 cooldown. Debugging: the image had been built before `scripts/` existed (rebuilt),
and `scripts/train.py` resolved the v1 snapshot under `/app/data` instead of the `/data` mount — it now
derives the data folder from `DATASET_PATH`. Slack delivery depends on the student's private webhook
(`evidence/slack_alert_delivery.md`).
