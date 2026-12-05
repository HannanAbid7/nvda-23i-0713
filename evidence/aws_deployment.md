# Cloud deployment (AWS EC2)

* Host: EC2 Ubuntu 24.04, t3.small, 20 GB, public IP **16.16.251.250**; Docker enabled at boot,
  Compose restart policies keep the stack up (planned availability: at least one week).
* Deployed from this repository (`git clone` + `dvc pull` + `docker compose up -d --build` +
  `scripts/train.py`), private `.env` on the server only.

| URL | Purpose |
|---|---|
| http://16.16.251.250:8000/ | connect pop-up: enter market API URL, token, session ID (PIN if `CONFIG_PIN` set) |
| http://16.16.251.250:8000/health, /ready, /agent/status, /prediction/latest, /metrics | required endpoints |
| http://16.16.251.250:3000 | Grafana dashboard |
| http://16.16.251.250:9090 | Prometheus (targets, alert rules) |
| http://16.16.251.250:9093 | Alertmanager |
| http://16.16.251.250:5000 | MLflow runs and registry |

Observed from outside (2026-12-05):

```
GET /health        {"status":"ok","roll_no":"23i-0713"}
GET /agent/status  {"roll_no":"23i-0713","last_event_id":"off-0077","state":"FINISHED","last_action":"VALIDATE",
                    "model_version":"nvda-v3","drift_detected":true,"last_receipt_id":"bce58c4764d34157a36e4256a0923f52"}
```

Offline replay on the server completed 77 events autonomously, with drift detected and a retrained
model (nvda-v3) promoted and serving.
