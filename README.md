# NVDA Market Intelligence (roll 23i-0713)

Self-operating Docker Compose service that estimates P(NVDA next close > today close) for every
instructor replay event, submits exactly one auditable prediction per event, detects and diagnoses
drift, retrains automatically behind a frozen quality gate, and is monitored with Prometheus,
Grafana and Alertmanager. Plan: `PLAN.md` · decisions and their evidence: `DECISIONS.md`.

## Start

```bash
cp .env.example .env            # set ROLL_NO=23i-0713; DATA_MODE=offline needs no credentials
.venv/bin/dvc pull              # restores data/nvda.csv, nvda_v1.csv, nvda_v2.csv from dvcstore/
docker compose up -d --build    # app :8000, mlflow :5000, prometheus :9090, alertmanager :9093, grafana :3000
make train-docker               # trains nvda-v1 (v1 snapshot) then a gated candidate on v2
```

Replay mode: set `DATA_MODE=replay`, `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID` in `.env`
and run the same `docker compose up -d --build`. The agent starts automatically and polls; replay
refuses to start with missing credentials. Offline mode never contacts the instructor API
(`OFFLINE_SCENARIO=none|drift|malformed|concept` replays the CSV tail locally).

## Instructor replay: only add the connection details

**Easiest:** open `http://<server>:8000/`. A pop-up asks for the market API base URL, bearer
token and session ID; **Connect** switches the running agent to replay mode against that API
immediately (no restart, no file edits). The connection is saved on the evidence volume, so it
survives restarts; the token is never shown back. Set `CONFIG_PIN` in `.env` to require a PIN.

**Alternative:** the deployed service already contains the trained model, data history, drift policy and quality
gate. To run it against the instructor API, edit four lines of `.env` on the server and restart —
no code or model changes:

```bash
DATA_MODE=replay
MARKET_API_URL=<instructor base URL, without /v1>
MARKET_API_TOKEN=<individual token>
SESSION_ID=<session id>
```
```bash
docker compose up -d     # agent restarts in replay mode, polls, predicts and submits automatically
```

## Kubernetes (bonus, Minikube)

```bash
minikube start && minikube addons enable metrics-server
minikube image load nvda-app:local
kubectl create configmap nvda-data --from-file=data/nvda.csv --from-file=data/nvda_v1.csv --from-file=data/nvda_v2.csv
kubectl apply -f k8s/app.yaml
kubectl get pods -w                                   # 2 replicas Ready (readiness /ready, liveness /health)
curl $(minikube ip):30800/health
kubectl scale deployment nvda-app --replicas=4 && kubectl get pods   # manual scaling; HPA 2-5 on CPU
```

## Test and train

| Command | What |
|---|---|
| `make test` / `make test-docker` | pytest suite (data quality, leakage, contract, duplicates/idempotency, drift, promotion/fallback, agent flow, API, monitoring config) |
| `make train` / `make train-docker` | MLflow-tracked training, quality gate, registry promotion |

## Architecture

```
instructor API ──poll──▶ AgentLoop (rule-based state machine, src/nvda/agent)
                           │ fetch → validate → drift_check/diagnose → predict|abstain → submit (exactly once)
                           │ new actionable alert → background retrain → quality gate → promote | reject
                           ├─ data/      validation, canonical SHA-256, history merge (snapshot authoritative)
                           ├─ ml/        causal features, LogisticRegression + base-rate shrinkage, gate, registry
                           ├─ drift/     PSI, label shift, rolling-Brier bias, cause diagnosis
                           └─ evidence/  predictions.jsonl, agent_events.jsonl, receipts, raw snapshots (volume)
FastAPI :8000  /health /ready /prediction/latest /metrics /agent/status
MLflow (runs, registry alias champion) · DVC (in-repo dvcstore/) · Prometheus → Grafana, Alertmanager → Slack
GitHub Actions: pytest → docker build → GHCR (ghcr.io/hannanabid7/nvda-23i-0713)
```

## Results (honest)

* Rolling-window evaluation (500 train / 20 test, 37 folds): model Brier 0.2487 vs baseline 0.2507
  (accuracy 54.3 %, balanced accuracy 49.3 %). Skill over the base rate is small, as expected for
  daily direction.
* Serving gate window (60 held-out sessions): Brier 0.2424 vs baseline-rule limit 0.2547.
* Offline end-to-end run in Docker (`evidence/offline_run/`, drift scenario, 40 events): 40/40
  predictions accepted with receipts, 40 DRIFT_CHECK traces (21 detected), 3 automatic retrains
  passing the gate and promoted (nvda-v3…v5), 18 retrain requests skipped by the cooldown rule.
  Rejection and fallback are demonstrated in `tests/test_promotion.py` and `tests/test_agent_flow.py`.

## Limitations

* Research signal only, not investment advice; no guarantee of returns; probabilities are close to
  the base rate by design (calibration over confidence).
* NVDA rose on most days in 2013–2018, so the model mostly predicts UP; a regime change will rely on
  drift-triggered retraining.
* The offline demo replays the last CSV rows, which the shipped model has already seen; it shows
  operations, not out-of-sample skill.
* `DRIFT_UNSAFE` abstentions (PSI > 0.5) cost Brier 1 per clean event — an accepted trade-off (D14).
* Slack delivery: see `evidence/slack_alert_delivery.md`.
