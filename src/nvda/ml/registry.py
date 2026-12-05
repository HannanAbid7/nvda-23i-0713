"""Track B. Versioned local model store with atomic promotion and fallback."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from nvda.contracts import Candidate, LoadedModel


class Registry:
    """Layout: <root>/<version>/{model.joblib, manifest.json}; <root>/current.json
    {"current": "nvda-v3", "previous": ["nvda-v2", "nvda-v1"], "history": [...]} written via
    temp file + os.replace. Also sets MLflow alias 'champion' when a tracking URI is reachable."""

    def __init__(self, root: Path, mlflow_tracking_uri: str = ""):
        raise NotImplementedError

    def next_version(self) -> str:
        raise NotImplementedError

    def current(self) -> LoadedModel | None:
        """Load current; on failure fall back to previous versions in order; None if none load."""
        raise NotImplementedError

    def promote(self, candidate: Candidate, gate_details: dict[str, Any]) -> LoadedModel:
        """Write manifest, atomically switch current, return the newly serving model."""
        raise NotImplementedError

    def record_rejection(self, candidate: Candidate, gate_details: dict[str, Any]) -> None:
        raise NotImplementedError

    def rollback(self) -> LoadedModel | None:
        raise NotImplementedError

    def manifest(self, version: str) -> dict[str, Any]:
        raise NotImplementedError
