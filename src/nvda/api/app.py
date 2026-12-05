"""Track D. Student-hosted REST API on port 8000. The FastAPI lifespan builds the
components and starts AgentLoop.run in a background thread automatically.

GET /health            200 {status:"ok", roll_no}
GET /ready             200/503 {ready, model_version}
GET /prediction/latest last attempted envelope or 404
GET /metrics           Prometheus exposition (nvda.metrics)
GET /agent/status      AgentLoop.status()

Startup policy
--------------
* ``ConfigError`` (e.g. replay mode without credentials) aborts startup: the container
  exits with a clear log line instead of running half-configured.
* Any other component failure (not yet implemented, no trained model, MLflow down ...)
  is logged and the API stays up with ``ready=false`` so the evaluator can still inspect
  /health, /metrics and /agent/status.
* Offline mode never constructs ``MarketClient`` (no network client, no central calls).
"""
from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from nvda import __version__
from nvda import metrics as _metrics  # noqa: F401  (registers every metric on import)
from nvda.config import ConfigError, Settings, load_settings

log = logging.getLogger("nvda.api")

STATUS_KEYS = ("roll_no", "last_event_id", "state", "last_action", "model_version",
               "drift_detected", "last_receipt_id")
# Never echo anything that looks like a credential, even if a component put it in a dict.
_SECRET_MARKERS = ("token", "secret", "password", "authorization", "webhook")


@dataclass
class Components:
    """Everything the API serves from. Any member may be None if it failed to build."""
    settings: Settings
    store: Any = None
    registry: Any = None
    market: Any = None
    loop: Any = None
    errors: dict[str, str] = field(default_factory=dict)
    thread: threading.Thread | None = None
    stop: threading.Event = field(default_factory=threading.Event)


def _try(errors: dict[str, str], name: str, fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except ConfigError:
        raise
    except NotImplementedError:
        errors[name] = "not implemented"
        log.warning("component %s unavailable: not implemented yet", name)
    except Exception as exc:  # noqa: BLE001 - keep the API alive, report the cause
        errors[name] = f"{type(exc).__name__}: {exc}"
        log.exception("component %s failed to start", name)
    return None


def build_components(settings: Settings) -> Components:
    """Wire the real Track A/B/C components. Imports are local so a broken track module
    cannot prevent the API from importing."""
    c = Components(settings=settings)

    def store():
        from nvda.agent.store import StateStore
        return StateStore(settings.state_path)

    def registry():
        from nvda.ml.registry import Registry
        return Registry(settings.models_path, settings.mlflow_tracking_uri)

    def market():
        if settings.is_replay:
            from nvda.agent.client import MarketClient
            return MarketClient(settings.market_api_url, settings.market_api_token)
        from nvda.agent.offline import OfflineMarket
        return OfflineMarket(settings)

    c.store = _try(c.errors, "store", store)
    c.registry = _try(c.errors, "registry", registry)
    c.market = _try(c.errors, "market", market)

    def loop():
        if c.store is None or c.registry is None or c.market is None:
            raise RuntimeError("dependencies unavailable: "
                               + ", ".join(k for k in ("store", "registry", "market")
                                           if getattr(c, k) is None))
        from nvda.agent.evidence import EvidenceLog
        from nvda.agent.loop import AgentLoop
        from nvda.agent.tools import Toolbox
        evidence = EvidenceLog(settings.evidence_path, settings.roll_no, settings.session_id)
        toolbox = Toolbox(settings, c.store, evidence, c.market, c.registry)
        return AgentLoop(settings, c.store, toolbox, c.market)

    c.loop = _try(c.errors, "agent", loop)
    return c


def _run_agent(c: Components) -> None:
    try:
        c.loop.run(c.stop)
        log.info("agent loop finished")
    except Exception as exc:  # noqa: BLE001
        c.errors["agent"] = f"{type(exc).__name__}: {exc}"
        log.exception("agent loop crashed")


def _scrub(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items()
                if not any(m in str(k).lower() for m in _SECRET_MARKERS)}
    if isinstance(obj, list):
        return [_scrub(v) for v in obj]
    return obj


def _current_model(c: Components | None) -> Any:
    if c is None or c.registry is None:
        return None
    try:
        return c.registry.current()
    except Exception as exc:  # noqa: BLE001
        log.warning("registry.current() failed: %s", exc)
        return None


def create_app(settings: Settings | None = None,
               build: Callable[[Settings], Components] = build_components,
               start_agent: bool = True) -> FastAPI:
    """Create the API. ``settings`` is loaded from the environment at startup when omitted,
    so importing this module (``uvicorn nvda.api.app:app``) never reads env or touches disk."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO").upper(),
                            format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        try:
            s = settings or load_settings()
        except ConfigError as exc:
            log.critical("configuration error, refusing to start: %s", exc)
            raise
        log.info("starting nvda api v%s roll_no=%s mode=%s", __version__, s.roll_no, s.data_mode)
        c = build(s)
        app.state.components = c
        if start_agent and c.loop is not None:
            c.thread = threading.Thread(target=_run_agent, args=(c,), name="agent-loop",
                                        daemon=True)
            c.thread.start()
            log.info("agent loop started")
        elif c.loop is None:
            log.warning("agent loop not started: %s", c.errors.get("agent", "unavailable"))
        try:
            yield
        finally:
            c.stop.set()
            if c.thread is not None:
                c.thread.join(timeout=5)

    app = FastAPI(title="NVDA market intelligence", version=__version__, lifespan=lifespan)
    app.state.components = None

    def comps() -> Components | None:
        return app.state.components

    @app.get("/health")
    def health() -> dict[str, Any]:
        c = comps()
        return {"status": "ok", "roll_no": c.settings.roll_no if c else None}

    @app.get("/ready")
    def ready() -> JSONResponse:
        c = comps()
        model = _current_model(c)
        ok = model is not None and c is not None and c.store is not None
        body = {"ready": ok, "model_version": getattr(model, "version", None)}
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/prediction/latest")
    def prediction_latest() -> JSONResponse:
        c = comps()
        latest = None
        if c is not None and c.store is not None:
            try:
                latest = c.store.latest_prediction()
            except Exception as exc:  # noqa: BLE001
                log.warning("store.latest_prediction() failed: %s", exc)
        if not latest:
            return JSONResponse({"detail": "no prediction attempted yet"}, status_code=404)
        # The store record wraps the envelope as {"payload": {...}, ...}; serve the envelope.
        envelope = latest.get("payload", latest) if isinstance(latest, dict) else latest
        return JSONResponse(_scrub(envelope))

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/agent/status")
    def agent_status() -> dict[str, Any]:
        c = comps()
        status: dict[str, Any] = dict.fromkeys(STATUS_KEYS)
        if c is not None:
            status["roll_no"] = c.settings.roll_no
            if c.loop is not None:
                try:
                    status.update(_scrub(c.loop.status() or {}))
                except Exception as exc:  # noqa: BLE001
                    log.warning("agent status unavailable: %s", exc)
            status["roll_no"] = c.settings.roll_no
        return status

    return app


app = create_app()
