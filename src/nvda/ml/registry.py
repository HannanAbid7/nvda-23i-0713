"""Track B. Versioned local model store with atomic promotion and fallback (DECISIONS D13).

Manifests store paths relative to the version folder and never absolute local paths, so they
can be exported as evidence. A version is served only if its manifest says "promoted" and the
artifact's SHA-256 still matches the manifest (detects corruption / partial writes).
"""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from nvda import policy
from nvda.contracts import Candidate, LoadedModel
from nvda.data.canonical import file_sha256

log = logging.getLogger(__name__)

_VERSION_RE = re.compile(rf"^{re.escape(policy.MODEL_VERSION_PREFIX)}(\d+)$")
STATUS_PROMOTED = "promoted"
STATUS_REJECTED = "rejected"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _jsonable(o: Any) -> Any:
    if is_dataclass(o) and not isinstance(o, type):
        return _jsonable(asdict(o))
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, Path):
        return o.name
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(_jsonable(data), fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _public_uri(uri: str | None) -> str | None:
    """Tracking URI safe to publish: remote URLs as-is, local stores without absolute paths."""
    if not uri:
        return None
    return uri if uri.startswith(("http://", "https://")) else "local:" + uri.split(":", 1)[0]


class Registry:
    """Layout: <root>/<version>/{model.joblib, manifest.json}; <root>/current.json
    {"current": "nvda-v3", "previous": ["nvda-v2", "nvda-v1"], "history": [...]} written via
    temp file + os.replace. Also sets MLflow alias 'champion' when a tracking URI is reachable."""

    def __init__(self, root: Path, mlflow_tracking_uri: str = ""):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.mlflow_tracking_uri = mlflow_tracking_uri

    # ------------------------------------------------------------------ state
    @property
    def pointer_path(self) -> Path:
        return self.root / "current.json"

    def _pointer(self) -> dict[str, Any]:
        try:
            data = json.loads(self.pointer_path.read_text())
            return {"current": data.get("current"), "previous": list(data.get("previous", [])),
                    "history": list(data.get("history", []))}
        except (OSError, ValueError):
            return {"current": None, "previous": [], "history": []}

    def _write_pointer(self, ptr: dict[str, Any]) -> None:
        atomic_write_json(self.pointer_path, ptr)

    def list_versions(self) -> list[str]:
        found = [(int(m.group(1)), p.name) for p in self.root.iterdir()
                 if p.is_dir() and (m := _VERSION_RE.match(p.name))]
        return [name for _, name in sorted(found)]

    def next_version(self) -> str:
        nums = [int(_VERSION_RE.match(v).group(1)) for v in self.list_versions()]
        return f"{policy.MODEL_VERSION_PREFIX}{max(nums, default=0) + 1}"

    def manifest(self, version: str) -> dict[str, Any]:
        return json.loads((self.root / version / "manifest.json").read_text())

    # ------------------------------------------------------------------ loading
    def load(self, version: str) -> LoadedModel:
        """Load one promoted version, verifying its artifact hash. Raises on any problem."""
        man = self.manifest(version)
        if man.get("status") != STATUS_PROMOTED:
            raise ValueError(f"{version} is not promoted ({man.get('status')})")
        path = self.root / version / man.get("artifact", "model.joblib")
        sha = file_sha256(path)
        if sha != man.get("sha256"):
            raise ValueError(f"{version}: artifact sha256 mismatch")
        model = joblib.load(path)
        if not hasattr(model, "predict_proba_up"):
            raise TypeError(f"{version}: artifact is not a model")
        model.version, model.sha256, model.path = version, sha, path
        model.trained_through = man.get("trained_through")
        return model

    def current(self) -> LoadedModel | None:
        """Load current; on failure fall back to previous versions in order; None if none load."""
        ptr = self._pointer()
        for v in [ptr["current"], *ptr["previous"]]:
            if not v:
                continue
            try:
                model = self.load(v)
                if v != ptr["current"]:
                    log.warning("serving fallback %s (current %s failed to load)", v, ptr["current"])
                return model
            except Exception as exc:
                log.warning("model %s unavailable: %s", v, exc)
        return None

    # ------------------------------------------------------------------ transitions
    def _manifest_for(self, candidate: Candidate, gate_details: dict[str, Any], status: str) -> dict:
        p = candidate.params
        return {
            "schema_version": policy.SCHEMA_VERSION,
            "version": candidate.version,
            "status": status,
            "artifact": candidate.artifact_path.name,
            "sha256": candidate.sha256,
            "trained_through": candidate.trained_through,
            "data_sha256": candidate.data_sha256,
            "dvc": {k: v for k, v in p.get("provenance", {}).items()},
            "mlflow_run_id": candidate.mlflow_run_id,
            "mlflow_tracking": _public_uri(p.get("mlflow_tracking_uri")),
            "mlflow_model_name": "nvda-direction" if p.get("mlflow_model_version") else None,
            "mlflow_model_version": p.get("mlflow_model_version"),
            "strategy": candidate.strategy,
            "trigger": candidate.trigger,
            "params": {k: v for k, v in p.items() if k not in ("provenance", "mlflow_tracking_uri")},
            "metrics": candidate.metrics,
            "gate": gate_details,
            "promoted_at" if status == STATUS_PROMOTED else "rejected_at": _now(),
        }

    def promote(self, candidate: Candidate, gate_details: dict[str, Any]) -> LoadedModel:
        """Write manifest, atomically switch current, return the newly serving model."""
        man = self._manifest_for(candidate, gate_details, STATUS_PROMOTED)
        atomic_write_json(self.root / candidate.version / "manifest.json", man)
        model = self.load(candidate.version)          # verify before switching the pointer
        ptr = self._pointer()
        prev = [v for v in [ptr["current"], *ptr["previous"]] if v and v != candidate.version]
        ptr.update(current=candidate.version, previous=prev)
        ptr["history"].append({"event": "PROMOTE", "version": candidate.version, "at": man["promoted_at"]})
        self._write_pointer(ptr)
        self._set_champion(man, candidate.params.get("mlflow_tracking_uri"))
        return model

    def record_rejection(self, candidate: Candidate, gate_details: dict[str, Any]) -> None:
        man = self._manifest_for(candidate, gate_details, STATUS_REJECTED)
        atomic_write_json(self.root / candidate.version / "manifest.json", man)
        ptr = self._pointer()
        ptr["history"].append({"event": "REJECT", "version": candidate.version, "at": man["rejected_at"]})
        self._write_pointer(ptr)

    def rollback(self) -> LoadedModel | None:
        """Retire the current version and serve the newest previous version that loads."""
        ptr = self._pointer()
        old = ptr["current"]
        remaining = list(ptr["previous"])
        while remaining:
            v = remaining.pop(0)
            try:
                model = self.load(v)
            except Exception as exc:
                log.warning("rollback skips %s: %s", v, exc)
                continue
            ptr.update(current=v, previous=remaining)
            ptr["history"].append({"event": "ROLLBACK", "from": old, "version": v, "at": _now()})
            self._write_pointer(ptr)
            self._set_champion(self.manifest(v), None)
            return model
        ptr.update(current=None, previous=[])
        ptr["history"].append({"event": "ROLLBACK", "from": old, "version": None, "at": _now()})
        self._write_pointer(ptr)
        return None

    # ------------------------------------------------------------------ MLflow
    def _set_champion(self, manifest: dict[str, Any], uri: str | None) -> None:
        mv = manifest.get("mlflow_model_version")
        uri = uri or self.mlflow_tracking_uri
        if not mv or not uri:
            return
        from nvda.ml.train import REGISTERED_MODEL_NAME, mlflow_client
        got = mlflow_client(uri)
        if got is None:
            return
        try:
            got[0].set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", mv)
        except Exception as exc:
            log.warning("could not set MLflow champion alias: %s", exc)
