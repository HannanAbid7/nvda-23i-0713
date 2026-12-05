# Alertmanager → Slack delivery

Routing: `monitoring/alertmanager/alertmanager.yml` (Slack receiver, `api_url_file` from the Compose
secret `slack_webhook`, sourced from `SLACK_WEBHOOK_URL` in the private `.env`; never committed).
Rules: `monitoring/prometheus/alert_rules.yml` (drift, data quality, submission failures, latency, app down).

Delivery test (run with the webhook in `.env`):

```bash
docker compose up -d --force-recreate alertmanager
curl -s -XPOST localhost:9093/api/v2/alerts -H 'Content-Type: application/json' \
  -d '[{"labels":{"alertname":"NVDADriftDetected","severity":"warning"},"annotations":{"summary":"Slack delivery test"}}]'
docker compose logs alertmanager | grep -i -E "notify|slack"
```

Result: *(timestamp, alert name, redacted Alertmanager log line; screenshot `evidence/slack_alert.png`)*
