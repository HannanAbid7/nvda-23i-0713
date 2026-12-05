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

import html
import logging
import os
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, Response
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


CONNECTION_FILE = "connection.json"


def _with_saved_connection(s: Settings) -> Settings:
    """Apply a connection saved from the web form (evidence volume) unless env already sets replay."""
    if s.is_replay:
        return s
    from nvda.agent.store import read_json
    saved = read_json(s.state_path / CONNECTION_FILE) or {}
    if not all(saved.get(k) for k in ("market_api_url", "market_api_token", "session_id")):
        return s
    return replace(s, data_mode="replay", market_api_url=saved["market_api_url"],
                   market_api_token=saved["market_api_token"], session_id=saved["session_id"])


def _start(c: Components, start_agent: bool) -> None:
    if start_agent and c.loop is not None:
        c.thread = threading.Thread(target=_run_agent, args=(c,), name="agent-loop", daemon=True)
        c.thread.start()
        log.info("agent loop started (mode=%s)", c.settings.data_mode)
    elif c.loop is None:
        log.warning("agent loop not started: %s", c.errors.get("agent", "unavailable"))


def _stop(c: Components | None) -> None:
    if c is None:
        return
    c.stop.set()
    if c.thread is not None:
        c.thread.join(timeout=10)


CONNECT_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>NVDA service</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{font-family:sans-serif;margin:2rem;background:#f4f5f7}
#m{position:fixed;inset:0;background:#0008;display:flex;align-items:center;justify-content:center}
form{background:#fff;padding:1.5rem;border-radius:8px;width:min(420px,90vw)}
input{width:100%;padding:.5rem;margin:.3rem 0 .8rem;box-sizing:border-box}
button{padding:.6rem 1rem}pre{background:#fff;padding:1rem;overflow:auto}</style></head><body>
<h2>NVDA market intelligence &mdash; roll __ROLL__</h2><p>Mode: <b id="mode">__MODE__</b>
<button onclick="m.style.display='flex'">Connect market API</button></p>
<pre id="st"></pre>
<div id="m" style="display:__SHOW__"><form id="f"><h3>Connect to the market API</h3>
<label>Market API base URL (without /v1)<input name="market_api_url" required placeholder="https://..."></label>
<label>Bearer token<input name="market_api_token" type="password" required></label>
<label>Session ID<input name="session_id" required></label>
__PIN__<button>Connect</button> <button type="button" onclick="m.style.display='none'">Close</button>
<p id="err" style="color:#b00"></p></form></div>
<script>
const m=document.getElementById('m');
async function st(){document.getElementById('st').textContent=JSON.stringify(await (await fetch('/agent/status')).json(),null,2)}
st();setInterval(st,5000);
document.getElementById('f').onsubmit=async e=>{e.preventDefault();
 const r=await fetch('/connect',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify(Object.fromEntries(new FormData(e.target)))});
 const j=await r.json(); if(r.ok){m.style.display='none';document.getElementById('mode').textContent=j.mode;st()}
 else document.getElementById('err').textContent=j.detail||'failed'};
</script></body></html>"""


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
        s = _with_saved_connection(s)
        log.info("starting nvda api v%s roll_no=%s mode=%s", __version__, s.roll_no, s.data_mode)
        c = build(s)
        app.state.components = c
        _start(c, start_agent)
        try:
            yield
        finally:
            _stop(app.state.components)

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

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        c = comps()
        mode = c.settings.data_mode if c else "starting"
        pin = ('<label>Admin PIN<input name="pin" type="password"></label>'
               if os.environ.get("CONFIG_PIN") else "")
        return (CONNECT_PAGE.replace("__ROLL__", html.escape(c.settings.roll_no if c else ""))
                .replace("__MODE__", html.escape(mode)).replace("__PIN__", pin)
                .replace("__SHOW__", "none" if c and c.settings.is_replay else "flex"))

    @app.get("/connection")
    def connection() -> dict[str, Any]:
        c = comps()
        s = c.settings if c else None
        return {"mode": s.data_mode if s else None, "market_api_url": s.market_api_url if s else None,
                "session_id": s.session_id if s else None}

    @app.post("/connect")
    def connect(body: dict[str, Any]) -> JSONResponse:
        """Switch the running agent to replay mode against the given market API (no restart)."""
        c = comps()
        if c is None:
            return JSONResponse({"detail": "service starting"}, status_code=503)
        pin = os.environ.get("CONFIG_PIN")
        if pin and str(body.get("pin", "")) != pin:
            return JSONResponse({"detail": "invalid PIN"}, status_code=403)
        url = str(body.get("market_api_url", "")).strip().rstrip("/")
        token = str(body.get("market_api_token", "")).strip()
        session_id = str(body.get("session_id", "")).strip()
        if not (url and token and session_id):
            return JSONResponse({"detail": "URL, token and session ID are required"}, status_code=422)
        if not url.startswith(("http://", "https://")) or url.endswith("/v1"):
            return JSONResponse({"detail": "URL must be http(s) and must not end with /v1"},
                                status_code=422)
        from nvda.agent.store import atomic_write_json
        atomic_write_json(c.settings.state_path / CONNECTION_FILE,
                          {"market_api_url": url, "market_api_token": token, "session_id": session_id})
        new = replace(c.settings, data_mode="replay", market_api_url=url,
                      market_api_token=token, session_id=session_id)
        _stop(c)
        nc = build(new)
        app.state.components = nc
        _start(nc, start_agent)
        log.info("switched to replay mode: url=%s session=%s", url, session_id)
        return JSONResponse({"mode": "replay", "market_api_url": url, "session_id": session_id,
                             "agent_started": nc.loop is not None, "errors": nc.errors})

    return app


app = create_app()
