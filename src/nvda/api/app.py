"""Track D. Student-hosted REST API on port 8000. The FastAPI lifespan builds the
components and starts AgentLoop.run in a background thread automatically.

GET /health            200 {status:"ok", roll_no}
GET /ready             200/503 {ready, model_version}
GET /prediction/latest last attempted envelope or 404
GET /metrics           Prometheus exposition (nvda.metrics)
GET /agent/status      AgentLoop.status()
"""
from __future__ import annotations

from fastapi import FastAPI


def create_app(settings=None) -> FastAPI:
    raise NotImplementedError
