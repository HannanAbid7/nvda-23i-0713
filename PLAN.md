# PLAN.md — NVDA Market Intelligence (MLOps open lab, Fall 26)

> Initial plan, v1.0 (committed before any code). Changes are recorded in the
> **Plan evolution** log at the bottom and in Git history — never rewrite history.
> Spec: https://github.com/hammadmajeed/mlops_fall_26_open_lab (README.md + env.example.txt)

---

## 0. What we are building (one paragraph)

A self-operating Docker Compose service that, for every instructor `OPEN` event, polls the
market API, validates the NVDA bar snapshot, checks drift, predicts
`P(next close > today close)`, and submits a signed-off JSON envelope exactly once per event,
with receipts persisted across restarts. Drift/bias alerts automatically trigger retraining;
candidates pass a frozen quality gate before becoming the serving model, otherwise the
incumbent keeps serving. Everything is tracked (DVC data versions, MLflow runs, JSONL
evidence), monitored (Prometheus → Grafana, Alertmanager → Slack), tested (pytest) and built
by GitHub Actions (image published to GHCR).

**Offline mode** (development, default) uses only the local CSV and a local mock of the
instructor API. **Replay mode** is the later graded session. Same `docker compose up --build -d`,
only `.env` changes.

---

## 1. Facts established before planning

| Item | Finding |
|---|---|
| Provided data | `all_stocks_5yr.csv` — 619,040 rows, ~505 tickers, columns `date,open,high,low,close,volume,Name` |
| NVDA slice | 1,259 rows, 2013-02-08 → 2018-02-07, no empty fields. No NVDA split inside this window. |
| Spec requires | exactly `date,open,high,low,close,volume` → we filter `Name == "NVDA"` and drop `Name` |
| Replay | continues *after* the dataset's last date; may include price/volatility/volume shifts and malformed rows |
| Scoring | Brier vs. baseline = historical UP fraction over ≤60 visible labelled transitions, clipped [0.05, 0.95]. Missing/abstained on clean events = Brier 1. **Optimise Brier, never abstain for mere uncertainty.** |
| Machine | Docker 28 + Compose v2, Swarm active, minikube + kind present, images already pulled: `grafana/grafana`, `prom/prometheus`, `apache/airflow:2.10.3` (Airflow **not** required → not used). `.venv` has mlflow 3.18, scikit-learn, pandas, prometheus_client, fastapi, evidently. DVC installed into `.venv`. `gh` CLI is **not** installed. |
| Repo name | must be `nvda-<ROLL_NO>` → **`nvda-23i-0713`**; instructor needs read access |

---

## 2. Key design decisions (chosen by the student 2026-12-05; justify fully in DECISIONS.md)

Values marked **(confirmed)** were proposed by the assistant inside the student's chosen option and
explicitly approved by the student before coding.

| Area | Decision | Why |
|---|---|---|
| Model | `LogisticRegression` (L2) on standardised causal features in a scikit-learn `Pipeline`. Single model family. C tuned from {0.01, 0.1, 1.0} jointly with the shrink weight by rolling-window Brier (student choice, DECISIONS C1). | Daily direction is near coin-flip; LR gives naturally calibrated probabilities, trains in < 2 s, explainable. |
| Calibration | Shrink toward base rate: `p = w·p_model + (1−w)·base_rate`, base_rate = UP fraction of last 60 labelled transitions (same as grader baseline), `w` chosen by rolling-window evaluation from {0.25, 0.5, 0.75, 1.0} **(confirmed)** | Guards against losing to the grader's Brier baseline. |
| Features | ~12 scale-free, past-only features: log returns lag 1/2/3/5, 5/10/20-day momentum, 10/20-day realised vol, (high−low)/close, (close−open)/open, log-volume z-score vs 20-day, 14-day RSI-like ratio. Warm-up = 21 bars. | Returns/ratios survive price-level shifts; all computed from rows ≤ t. |
| Label | `y_t = 1 if close_{t+1} > close_t else 0` (ties → 0); last visible row has no label and is never trained on | Exactly the spec definition. |
| Evaluation | **Rolling fixed window**: train on 500 sessions, test on the next 20, slide by 20, repeat to the end (~37 test folds) **(confirmed)**. Metrics: Brier, log-loss, accuracy, balanced accuracy, coverage, and **baseline Brier** computed exactly like the instructor's. | Mimics production retraining on a sliding window; strictly past-only. |
| Drift (data) | PSI (5 quantile bins from reference, ε=1e-4 for empty bins) on `ret_1`, `range_hl`, `logvol_z`; reference = last 250 valid training bars, current = last 60 valid bars; min 60 current samples (amended by C3). Covariate shift if any PSI > 0.25 (0.10–0.25 = "watch", logged only). Supplementary KS logged, not gating. | PSI 0.1/0.25 = industry convention (lecture notes); KS over-fires on large n (lecture notes). |
| Bias (performance) | On matured labels only: rolling Brier of the serving model over last 20 matured predictions > baseline Brier + 0.05. Min 20 matured labels. | Spec: bias = systematic prediction error on matured outcomes; same metric as grading. |
| **Drift diagnosis** | Each check classifies cause(s): **DATA_QUALITY** (validation failures — handled before drift, never counted as drift, data-quality alert only, no retrain); **COVARIATE** (input PSI > 0.25); **LABEL_SHIFT** (UP-rate of last 30 matured labels differs from reference UP-rate by > 0.15 **(confirmed)**); **CONCEPT** (bias alert while input PSI ≤ 0.25 and no label shift). | Lecture taxonomy P(X), P(Y), P(Y\|X); malformed data ≠ drift (spec). |
| Cause-specific retrain | COVARIATE → retrain on all valid labelled data incl. recent bars. CONCEPT → retrain on the most recent 250 labelled sessions only **(confirmed)** (old relationship is stale). LABEL_SHIFT → retrain on all data + refresh base-rate shrinkage. Multiple causes → CONCEPT strategy takes priority. Diagnosis recorded in every `RETRAIN_REQUESTED`/`TRAIN` event. | Response matches why drift happened. |
| Re-trigger rule | A diagnosed alert triggers retraining when drift turns on, when the diagnosed cause changes, or when drift is still active 10 events after the last retrain **(confirmed)**. | Satisfies "every new actionable alert retrains" without retrain storms. |
| Retraining data floor | Needs ≥ 250 labelled valid rows for the chosen strategy, else `BLOCKED`; retried automatically on each new event. Training cutoff = date of last label used (≤ as_of). | Spec: record blocked attempt and resume automatically. |
| Quality gate (frozen in `src/nvda/policy.py`) | Candidate passes iff on the most recent 60 labelled sessions (not used for fitting): (1) all probabilities finite in [0,1]; (2) Brier ≤ baseline Brier × 1.02; (3) Brier ≤ incumbent Brier + 0.01 on the same window; (4) std of P(UP) ≥ 0.005 and mean P(UP) in [0.2, 0.8] (amended C2 after CP3 evidence). Then refit on all data up to cutoff and promote. | Measurable, fixed, targets the grading metric, blocks degenerate models. |
| Model registry | Local versioned store `models/nvda-vN/{model.joblib,manifest.json}` + atomic `models/current.json` pointer + MLflow Registry alias `champion`. | Serving works even if MLflow is down; MLflow holds the promotion record. |
| Fallback chain | current version → previous promoted version → built-in baseline (recent UP rate, `model_version: "baseline"`). | Keeps predicting. |
| Abstention | `INVALID_DATA` (latest bar invalid / snapshot unusable), `INSUFFICIENT_DATA` (< 30 valid bars), `MODEL_UNAVAILABLE` (only if even baseline impossible), **`DRIFT_UNSAFE` when any input PSI > 0.5 and no candidate has been promoted since that drift episode began** **(confirmed)**. Ordinary uncertainty never abstains. | Student choice: avoid serving a stale model through a regime break; trade-off = Brier 1 per abstained clean event (documented). |
| Agent | Deterministic rule-based state machine (no LLM) with explicit tools: `fetch`, `validate`, `drift_check`, `predict`, `submit`, `retrain`, `quality_check`, `promote/reject`. Every tool call writes an `agent_events.jsonl` line and (replay) a central evidence POST. | Spec allows a policy with real tool calls; deterministic and fast. |
| Persistence | **JSON files on the evidence volume**: `state/events/<event_id>.json` (decision, pending payload, receipt), `state/history.json` (valid bar history), `state/evidence_queue/`, `state/agent_state.json`; every write = temp file + `fsync` + atomic `os.replace`. JSONL logs append-only; raw snapshots `/evidence/snapshots/<event_id>.json`. Named volumes. | Student choice: human-readable; atomic rename handles crash mid-write. |
| Retrain concurrency | Retraining runs in a background thread; the poll/predict loop never blocks on it. | "Poll even when training is running." |
| Orchestration | In-process agent loop started by FastAPI lifespan. No Airflow. | Not required; fewer moving parts in 4 h. |
| MLflow | `mlflow server` as a Compose service (same app image, SQLite backend + artifacts volume). Agent logs every train/retrain. If MLflow is down, training still works and logs locally (marked `mlflow_run_id: null`). | Availability over completeness. |
| Slack | Alertmanager `slack_configs.api_url_file` fed by a Compose secret from env `SLACK_WEBHOOK_URL`. Never committed. | Secret hygiene. |
| CI | GitHub Actions: pytest → docker build → push `ghcr.io/<user>/nvda-<roll>:{sha,latest}` on `main` using built-in `GITHUB_TOKEN`. | No registry secrets in source. |
| DVC | `data/nvda_v1.csv` (snapshot: rows through 2017-02-07, ~1,007 rows) and `data/nvda_v2.csv` (full 1,259 rows = "changed snapshot"). DVC remote = `dvcstore/` directory committed in-repo ("packaged cache"). `dvc.yaml` stages: `prepare → train`. | Reproducible, no cloud credentials needed. |

---

## 3. Target repository layout

```
nvda-<ROLL_NO>/
├── PLAN.md  DECISIONS.md  README.md  challenge.md  prompts.jsonl  submission.json
├── compose.yaml  Dockerfile  Makefile  pyproject.toml  requirements.txt
├── .env.example  .gitignore  .dockerignore
├── .github/workflows/ci.yml
├── .dvc/  dvc.yaml  dvc.lock  params.yaml  dvcstore/  data/*.csv.dvc
├── src/nvda/
│   ├── config.py          # env settings (runtime, NOT policy)
│   ├── policy.py          # FROZEN thresholds: drift, gate, abstention, retrain
│   ├── contracts.py       # pydantic models: Bar, Session, Envelope, AgentEvent ...
│   ├── data/   ingest.py validate.py canonical.py history.py
│   ├── ml/     features.py labels.py train.py evaluate.py gate.py registry.py baseline.py
│   ├── drift/  detect.py
│   ├── agent/  client.py store.py evidence.py tools.py loop.py offline.py
│   ├── api/    app.py
│   └── metrics.py
├── mock_server/  app.py scenarios.py   # student-built mock of instructor API
├── scripts/  prepare_data.py train.py make_snapshots.py
├── tests/    test_data_quality.py test_leakage.py test_contract.py test_duplicates.py
│             test_promotion.py test_drift.py test_agent_flow.py test_api.py conftest.py
├── monitoring/ prometheus.yml alert_rules.yml alertmanager.yml
│             grafana-provisioning/{datasources,dashboards}/
├── k8s/      (bonus) deployment.yaml service.yaml hpa.yaml
└── evidence/ model_manifest.json mlflow_export/ snapshots/ *.jsonl  (exported copies)
```

---

## 4. Interfaces frozen at Checkpoint 1 (so tracks can work in parallel)

All tracks code against these signatures. Only the **integrator** edits `contracts.py`,
`policy.py`, `config.py`, `pyproject.toml`, `requirements.txt`, `compose.yaml`.

```python
# src/nvda/data/validate.py
def validate_bars(raw: list[dict]) -> ValidationResult  # .valid: pd.DataFrame, .failures: list[dict], .latest_valid: bool
# src/nvda/data/canonical.py
def canonical_bytes(bars: list[dict]) -> bytes; def data_sha256(bars) -> str | None
# src/nvda/data/history.py
def merge_history(store_df, snapshot_valid_df) -> pd.DataFrame   # snapshot authoritative for its dates
# src/nvda/ml/features.py
def build_features(df: pd.DataFrame) -> pd.DataFrame              # row t uses rows <= t only
# src/nvda/ml/labels.py
def add_labels(df) -> pd.DataFrame                                # last row label = NaN
# src/nvda/ml/train.py
def train_candidate(df, trigger: dict) -> Candidate               # fits, evaluates, logs MLflow, saves artifact (not promoted)
# src/nvda/ml/gate.py
def quality_gate(candidate, incumbent, df) -> GateResult          # .passed, .criteria, .metrics
# src/nvda/ml/registry.py
class Registry: current() -> LoadedModel; promote(candidate) -> LoadedModel; rollback(); list_versions()
# LoadedModel: .version .sha256 .trained_through .predict_proba_up(features_row) -> float
# src/nvda/drift/detect.py
def data_drift(reference_df, current_df) -> DriftResult           # .detected .statistics .threshold .n_current
def performance_drift(matured: list[dict]) -> DriftResult
# src/nvda/agent/client.py
class MarketClient: get_session(); get_bars(limit); post_prediction(env); post_agent_event(ev)
# src/nvda/metrics.py  — all required Prometheus metric objects
```

---

## 5. Parallel work tracks (for multiple agents / threads)

Run each track in its **own git worktree + branch** so agents never edit the same file:

```bash
git worktree add ../wt-data  -b track/data
git worktree add ../wt-ml    -b track/ml
git worktree add ../wt-agent -b track/agent
git worktree add ../wt-ops   -b track/ops
```

Merge back to `main` at each checkpoint (`git merge --no-ff track/<x>`), run `make test`, commit.

| Track | Owns (files) | Delivers | Depends on |
|---|---|---|---|
| **A — Data & Drift** | `src/nvda/data/*`, `src/nvda/drift/*`, `scripts/prepare_data.py`, `scripts/make_snapshots.py`, DVC files, `tests/test_data_quality.py`, `tests/test_duplicates.py`, `tests/test_drift.py` | NVDA extraction, validation rules (all spec rules + duplicates/null/non-finite/OHLC/negative or fractional volume/non-chronological), canonical hash, history merge with repairs, PSI/KS + performance drift, DVC v1/v2 snapshots pushed to `dvcstore/` | CP1 |
| **B — ML lifecycle** | `src/nvda/ml/*`, `scripts/train.py`, `params.yaml`, `tests/test_leakage.py`, `tests/test_promotion.py` | Features, labels, rolling-window eval, baseline, train with MLflow logging, gate, registry with atomic promote/rollback/fallback, `make train`, initial model `nvda-v1` + manifest | CP1 (uses `validate_bars` stub until A merges) |
| **C — Agent & mock** | `src/nvda/agent/*`, `mock_server/*`, `tests/test_contract.py`, `tests/test_agent_flow.py` | Mock instructor API (phases, deadlines, 201/200/409/422/429/503, malformed rows, drift scenario), HTTP client with retry/Retry-After, atomic JSON-file store, exactly-once submit, evidence JSONL + central uploader queue, state machine loop, offline driver | CP1 (uses stubs for predict/drift/train until A/B merge) |
| **D — API, Ops, Monitoring, CI** | `src/nvda/api/*`, `src/nvda/metrics.py`, `Dockerfile`, `compose.yaml`*, `monitoring/*`, `.github/workflows/*`, `Makefile`, `k8s/*`, `tests/test_api.py` | 5 endpoints, metrics, Compose stack (app, mlflow, prometheus, grafana, alertmanager, mock profile), Grafana dashboard JSON, alert rules, Slack route, CI + GHCR publish, bonus k8s | CP1 |
| **E — Docs & evidence (integrator / you)** | `PLAN.md`, `DECISIONS.md`, `README.md`, `prompts.jsonl`, `submission.json`, `challenge.md`, `evidence/` | Keeps docs in sync, logs prompts, merges branches, runs end-to-end | continuous |

\* `compose.yaml` is owned by Track D; others request changes via the integrator.

**Suggested agent prompts** (paste into each session, after CP1 is on `main`):

- *Track A:* "Work only in `src/nvda/data`, `src/nvda/drift`, the data scripts, DVC files and the three data/drift test files listed in PLAN.md §5. Implement the signatures in §4 and the rules in README spec §4. Make `pytest tests/test_data_quality.py tests/test_duplicates.py tests/test_drift.py` pass. Leave changes uncommitted on branch `track/data` and report what to stage."
- *Track B:* "Work only in `src/nvda/ml`, `scripts/train.py`, `params.yaml`, `tests/test_leakage.py`, `tests/test_promotion.py`. Implement §4 ML signatures and §2 model/gate decisions using thresholds from `src/nvda/policy.py`. Log runs to MLflow at `MLFLOW_TRACKING_URI` (fallback local `./mlruns`). Produce `models/nvda-v1` from `data/nvda_v1.csv`. Leave changes uncommitted on `track/ml` and report what to stage."
- *Track C:* "Work only in `src/nvda/agent`, `mock_server`, `tests/test_contract.py`, `tests/test_agent_flow.py`. Implement the instructor contract exactly as in the spec (session/bars/predictions/agent-events, phases, idempotency, error codes, JSONL formats). Use the §4 stubs for model/drift. Leave changes uncommitted on `track/agent` and report what to stage."
- *Track D:* "Work only in `src/nvda/api`, `src/nvda/metrics.py`, `Dockerfile`, `compose.yaml`, `monitoring/`, `.github/workflows/`, `Makefile`, `k8s/`, `tests/test_api.py`. Implement the 5 student endpoints and required metric names. Compose must boot in offline mode with no credentials. Leave changes uncommitted on `track/ops` and report what to stage."

---

## 6. Timeline (240 min) and commit checkpoints

Each checkpoint = **one commit on `main` made by the student** (suggested message given), after its verification passes. Agents never commit; they report what to stage.
`make test` must stay green from CP3 onward.

| CP | ~Minute | Who | Work | Verify | Commit message |
|---|---|---|---|---|---|
| **CP0** | 0–15 | you | `PLAN.md` (this file) + `DECISIONS.md` (student-approved decisions) — **only these two files** | `git show --stat HEAD` lists exactly 2 files | `docs: initial plan and design decisions` |
| **CP1** | 15–30 | integrator | Skeleton: `pyproject.toml`, `requirements.txt`, `src/nvda/{config,policy,contracts}.py`, stub modules with §4 signatures raising `NotImplementedError`, `tests/conftest.py`, `Makefile` (`test`, `train`), `.gitignore`, `.env.example` | `python -c "import nvda"`; `pytest` collects | `chore: project skeleton, frozen interfaces and policy constants` |
| — | 30 | all | **Fork tracks A–D** (worktrees) | — | — |
| **CP2** | 30–60 | A | `data/nvda.csv` extracted; validation + canonical hash; DVC init, v1 + v2 snapshots, local remote `dvcstore/` | `dvc status`, `dvc pull` in a fresh clone works; data tests pass | `feat(data): NVDA ingestion, validation, canonical hashing, DVC v1/v2` |
| **CP3** | 30–75 | B | Features/labels/rolling-window eval/baseline; leakage tests | `pytest tests/test_leakage.py`; CV Brier < baseline Brier printed | `feat(ml): causal features, labels, rolling-window evaluation` |
| **CP4** | 30–80 | C | Mock instructor server + client + JSON-file store + exactly-once submit | `pytest tests/test_contract.py tests/test_duplicates.py` | `feat(agent): market client, durable store, mock instructor API` |
| **CP5** | 30–80 | D | FastAPI endpoints + metrics + Dockerfile + compose (app+prometheus+grafana) | `docker compose up --build -d`; `curl localhost:8000/health` | `feat(ops): REST API, Prometheus metrics, Docker Compose stack` |
| **CP6** | 75–100 | B | MLflow logging, quality gate, registry promote/rollback/fallback, `make train` → `nvda-v1` + `evidence/model_manifest.json` | `pytest tests/test_promotion.py` (both promote **and** reject cases); run visible in MLflow UI | `feat(ml): MLflow tracking, quality gate, model registry with fallback` |
| **CP7** | 60–100 | A | PSI/KS data drift + performance drift + history merge with repaired bars | `pytest tests/test_drift.py` (synthetic shift detected, clean data not) | `feat(drift): PSI data drift and matured-label performance drift` |
| **CP8** | 80–120 | C | Agent state machine + tools + evidence JSONL + central evidence queue + offline driver | `pytest tests/test_agent_flow.py` (WAITING→OPEN→CLOSED→FINISHED, restart mid-event) | `feat(agent): autonomous event loop with traces and evidence delivery` |
| **CP9** | 80–120 | D | Alertmanager + Slack secret, alert rules, Grafana dashboard (quality, drift, submissions, latency, lifecycle), GitHub Actions CI + GHCR | Alert fires in Slack (screenshot → `evidence/slack_alert.png`, redacted); CI green on GitHub | `feat(monitoring): Grafana dashboard, alert rules, Slack routing; ci: test/build/publish` |
| **CP10** | 120–165 | integrator | **Merge all tracks**, wire real functions into agent, full offline E2E: compose + mock profile with drift + malformed scenario → retrain → promote; and a scenario → reject | `make test` green; `evidence/agent_events.jsonl` shows DRIFT_CHECK→RETRAIN_REQUESTED→TRAIN→QUALITY_CHECK→PROMOTE and a REJECT; `docker compose restart app` keeps receipts | `feat: end-to-end offline replay with automatic retraining and promotion` |
| **CP11** | 165–200 | E | `DECISIONS.md`, `README.md`, `submission.json`, `prompts.jsonl` (+ reflection), export MLflow runs to `evidence/mlflow_export/`, manifest | Every file in spec "Required logical files" exists; fresh clone → `docker compose up --build -d` works | `docs: decisions, README, submission manifest, prompt log, evidence export` |
| **CP12** | 200–225 | E | `challenge.md` — individualized exercise (issued during lab; reserve this slot!) | Evidence (commands + outputs) inside `challenge.md` | `docs: individualized engineering exercise and evidence` |
| **CP13** | 225–240 | you | Bonus k8s only if core is done (manifests drafted by Track D in spare time); final `make test`; CI green; tag `v1.0.0`; submit URL + SHA | `git log --oneline` shows incremental history; CI badge green | `chore: freeze for submission` |

**Fallback priorities if behind schedule** (marks per minute): CP10 E2E > CP9 Slack/CI > CP6 gate >
docs > k8s bonus. Never skip committing PLAN.md first (3 marks).

---

## 7. Mandatory behaviours checklist (map → test → evidence)

| Requirement | Implemented in | Test | Evidence |
|---|---|---|---|
| Validation of all spec field rules | `data/validate.py` | `test_data_quality.py` | `nvda_data_validation_failures_total`, VALIDATE events |
| No date/label leakage | `ml/features.py`, `ml/labels.py`, `ml/train.py` | `test_leakage.py` (perturbing future rows doesn't change past features; cutoff ≤ as_of; last row unlabelled) | manifest `trained_through` |
| Prediction contract | `contracts.py`, `agent/tools.py` | `test_contract.py` (schema, direction rule, probability bounds, hash format, abstention envelope) | `predictions.jsonl` |
| Duplicates / idempotence | `data/validate.py`, `agent/store.py` | `test_duplicates.py` (duplicate dates; repeated poll ≠ new event; identical retry; 409 handling) | receipts |
| Promotion / fallback | `ml/gate.py`, `ml/registry.py` | `test_promotion.py` (good candidate promoted & serving; bad candidate rejected; corrupt artifact → fallback) | PROMOTE/REJECT events, `nvda_model_retrains_total` |
| Drift → auto retrain | `drift/detect.py`, `agent/loop.py` | `test_drift.py`, `test_agent_flow.py` | DRIFT_CHECK + RETRAIN_REQUESTED events |
| Blocked retrain resumes | `agent/loop.py` | `test_agent_flow.py` | RETRAIN_REQUESTED outcome `BLOCKED` then `STARTED` |
| Restart safety | `agent/store.py` | `test_agent_flow.py` (kill after persist-before-send) | `docker compose restart app` log |
| Offline never calls central API | `config.py`, `agent/client.py` | `test_api.py` asserts no client constructed in offline | — |
| Replay rejects missing creds | `config.py` | `test_api.py` | startup log |
| Slack alert | `monitoring/alertmanager.yml` | manual demo | redacted screenshot / Alertmanager log |
| CI + image publish | `.github/workflows/ci.yml` | GitHub Actions run | run URL + GHCR package |

---

## 8. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Model can't beat baseline Brier (likely — markets are noisy) | Shrinkage toward base rate guarantees ≈ baseline; gate refuses worse candidates; report honestly in DECISIONS.md |
| Event deadline (90 s) missed during retraining | Retrain in background thread; predict path < 1 s; latency histogram + alert |
| Malformed latest bar | Abstain `INVALID_DATA` only when the latest bar (as_of) is invalid; otherwise predict from valid history |
| Repaired bars / duplicates in snapshot | Snapshot authoritative for its dates; raw snapshot archived untouched; dedupe by date before features |
| Restart between persist and send | Pending payload written atomically to `state/events/<event_id>.json` before POST; resend identical payload on boot; 200 → recover receipt |
| Secrets leak | `.env` + `SLACK_WEBHOOK_URL` gitignored; tokens never logged (redaction filter); CI uses `GITHUB_TOKEN` |
| DVC remote inaccessible to grader | In-repo `dvcstore/` local remote ("packaged cache") |
| MLflow service down | Training continues; local manifest is source of truth for serving |
| Python 3.14 locally vs container | Container pinned to `python:3.12-slim`; CI uses the container's Python |
| Parallel agents conflicting | Strict file ownership per track (§5), worktrees, integrator-only shared files |

---

## 9. How to run (filled in as built — see README.md)

```bash
cp .env.example .env          # set ROLL_NO; leave DATA_MODE=offline
make train                    # trains nvda-v1 from data/nvda.csv, logs to MLflow
make test                     # pytest suite
docker compose up --build -d  # app :8000, mlflow :5000, prometheus :9090, grafana :3000, alertmanager :9093
docker compose --profile mock up -d   # optional local mock instructor API for offline E2E
```

---

## 10. Plan evolution log

| Date (UTC) | Change | Reason |
|---|---|---|
| 2026-12-05 | v1.0 initial plan | — |
| 2026-12-05 | v1.1 student decisions applied: rolling-window eval, cause-specific drift diagnosis & retrain, DRIFT_UNSAFE abstention on severe drift, JSON-file state store, student makes all commits | Decision review with student |
| 2026-12-05 | v1.2 all [confirm] values approved by student | Plan approval before coding |
| 2026-12-05 | First commit limited to PLAN.md + DECISIONS.md (student request); .gitignore/.env.example move to CP1 | Student request |
| 2026-12-05 | v1.3 LR C tuned in rolling eval from {0.01, 0.1, 1.0} | Student decision C1 |
| 2026-12-05 | v1.4 gate rule 4 → probability spread + mean range (model predicts UP 92% on NVDA) | Student decision C2 |
| 2026-12-05 | v1.5 PSI settings corrected — student decision C3 (features ret_1/range_hl/logvol_z, 5 bins, 60-bar current window) | Original D7 settings alarmed on ~100% of windows |
