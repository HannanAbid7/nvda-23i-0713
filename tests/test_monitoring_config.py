"""Monitoring config parses; every nvda_* metric it uses exists; no webhook in the repo."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import yaml
from prometheus_client import REGISTRY

import nvda.metrics  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
MON = ROOT / "monitoring"


def _known_names() -> set[str]:
    names = set()
    for m in REGISTRY.collect():
        names |= {s.name for s in m.samples} | {m.name}
    return names


def test_configs_parse_and_metrics_exist():
    prom = yaml.safe_load((MON / "prometheus/prometheus.yml").read_text())
    assert prom["alerting"]["alertmanagers"][0]["static_configs"][0]["targets"] == ["alertmanager:9093"]
    rules = yaml.safe_load((MON / "prometheus/alert_rules.yml").read_text())
    names = {r["alert"] for g in rules["groups"] for r in g["rules"]}
    assert {"NVDADataQualityFailures", "NVDADriftDetected", "NVDAAppDown"} <= names
    am = yaml.safe_load((MON / "alertmanager/alertmanager.yml").read_text())
    assert am["receivers"][0]["slack_configs"][0]["api_url_file"] == "/run/secrets/slack_webhook"
    dash = json.loads((MON / "grafana-provisioning/dashboards/json/nvda-ops.json").read_text())
    exprs = [t["expr"] for p in dash["panels"] for t in p.get("targets", [])]
    exprs += [r["expr"] for g in rules["groups"] for r in g["rules"]]
    known = _known_names()
    used = {n for e in exprs for n in re.findall(r"\bnvda_[a-z0-9_]+", e)}
    assert used and used <= known, used - known


def test_no_slack_webhook_committed():
    files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT,
                           capture_output=True, text=True).stdout.split()
    pat = re.compile(r"hooks\.slack\.com/services/[A-Za-z0-9]")
    for f in files:
        p = ROOT / f
        if p.is_file() and p.suffix not in {".png", ".joblib", ".db"}:
            assert not pat.search(p.read_text(errors="ignore")), f
