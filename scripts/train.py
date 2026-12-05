"""`make train`: bootstrap the model registry from the two DVC snapshots.

1. Train nvda-v1 on the v1 snapshot (no incumbent -> gated against the baseline only);
   promote if it passes the frozen quality gate.
2. Train a candidate on the v2 snapshot (the changed data), gate it against the incumbent;
   promote or reject.
3. Write evidence/model_manifest.json (serving model) and evidence/mlflow_runs.json.

Env (local defaults): DATASET_PATH (v2 snapshot, default data/nvda_v2.csv), MODELS_PATH
(default models), MLFLOW_TRACKING_URI (default: local sqlite:///mlflow.db + ./mlruns; an
unreachable server also falls back to that). The bootstrap starts from an empty registry:
existing nvda-v* folders and current.json under MODELS_PATH are removed unless --keep.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nvda import policy  # noqa: E402
from nvda.data.canonical import data_sha256  # noqa: E402
from nvda.data.ingest import load_dataset  # noqa: E402
from nvda.data.validate import validate_bars  # noqa: E402
from nvda.ml import train as train_mod  # noqa: E402
from nvda.ml.gate import quality_gate  # noqa: E402
from nvda.ml.registry import Registry, _jsonable, atomic_write_json  # noqa: E402
from nvda.ml.train import refit_full, train_candidate  # noqa: E402


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return p.name


def _dvc_md5(path: Path) -> str | None:
    dvc = path.with_name(path.name + ".dvc")
    try:
        for line in dvc.read_text().splitlines():
            line = line.strip().lstrip("- ")
            if line.startswith("md5:"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, timeout=5, check=True).stdout.strip() or None
    except Exception:
        return None


def _load(path: Path):
    raw = load_dataset(path)
    res = validate_bars(raw)
    if res.n_failures:
        print(f"  {path.name}: {res.n_failures} validation failures excluded")
    return res.valid, data_sha256(raw)


def run_one(reg: Registry, path: Path, label: str, reason: str, uri: str) -> dict:
    bars, dsha = _load(path)
    version = reg.next_version()
    incumbent = reg.current()
    trigger = {"reason": reason, "dataset": label, "incumbent": incumbent.version if incumbent else None}
    tags = {"data_path": _rel(path), "dvc_file": _rel(path.with_name(path.name + ".dvc")),
            "dvc_md5": _dvc_md5(path), "git_commit": _git_commit(), "dataset": label}
    print(f"[{version}] training on {_rel(path)} ({len(bars)} valid bars), incumbent={trigger['incumbent']}")
    cand = train_candidate(bars, policy.STRATEGY_ALL_DATA, trigger, version, reg.root, dsha,
                           mlflow_tracking_uri=uri, extra_tags=tags)
    gate = quality_gate(cand, incumbent, bars)
    gate_d = _jsonable(asdict(gate))
    for name, c in gate.criteria.items():
        print(f"    {name:<20} value={c['value']!s:<24} threshold={c['threshold']!s:<26} "
              f"{'PASS' if c['passed'] else 'FAIL'}")
    if gate.passed:
        cand = refit_full(cand, bars)
        reg.promote(cand, gate_d)
        decision = "PROMOTE"
    else:
        reg.record_rejection(cand, gate_d)
        decision = "REJECT"
    print(f"  -> {decision} {version} (trained_through={cand.trained_through}, "
          f"C={cand.params['C']}, w={cand.params['shrink_weight']}, mlflow_run_id={cand.mlflow_run_id})")
    return {
        "version": version, "decision": decision, "dataset": label, "data_path": _rel(path),
        "dvc_md5": tags["dvc_md5"], "data_sha256": dsha, "mlflow_run_id": cand.mlflow_run_id,
        "mlflow_model_version": cand.params.get("mlflow_model_version"),
        "trained_through": cand.trained_through, "sha256": cand.sha256,
        "params": {k: v for k, v in cand.params.items()
                   if k not in ("provenance", "mlflow_tracking_uri")},
        "cv_metrics": cand.metrics, "gate": gate_d, "trigger": trigger,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    data_dir = Path(os.environ["DATASET_PATH"]).parent if os.environ.get("DATASET_PATH") else ROOT / "data"
    ap.add_argument("--v1", type=Path, default=data_dir / "nvda_v1.csv")
    ap.add_argument("--v2", type=Path, default=Path(os.environ.get("DATASET_PATH") or ROOT / "data" / "nvda_v2.csv"))
    ap.add_argument("--models", type=Path, default=Path(os.environ.get("MODELS_PATH") or ROOT / "models"))
    ap.add_argument("--evidence", type=Path, default=ROOT / "evidence")
    ap.add_argument("--keep", action="store_true", help="do not reset the existing registry")
    args = ap.parse_args(argv)

    uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    train_mod.LOCAL_MLFLOW_DIR = ROOT
    if not uri:
        uri = f"sqlite:///{ROOT / 'mlflow.db'}"

    if not args.keep and args.models.exists():
        for p in args.models.glob(f"{policy.MODEL_VERSION_PREFIX}*"):
            if p.is_dir():
                shutil.rmtree(p)
        (args.models / "current.json").unlink(missing_ok=True)
    reg = Registry(args.models, uri)

    runs = [run_one(reg, args.v1, "nvda_v1", "bootstrap", uri),
            run_one(reg, args.v2, "nvda_v2", "new_data_snapshot", uri)]

    serving = reg.current()
    if serving is None:
        print("no model passed the gate; serving falls back to the baseline")
        manifest = {"version": policy.BASELINE_MODEL_VERSION, "status": "baseline-fallback"}
    else:
        manifest = reg.manifest(serving.version)
        print(f"serving: {serving.version} sha256={serving.sha256[:12]}… trained_through={serving.trained_through}")
    atomic_write_json(args.evidence / "model_manifest.json", manifest)
    atomic_write_json(args.evidence / "mlflow_runs.json", {
        "experiment": train_mod.EXPERIMENT_NAME, "registered_model": train_mod.REGISTERED_MODEL_NAME,
        "tracking": "local sqlite mlflow.db + ./mlruns" if uri.startswith("sqlite") else uri,
        "serving": manifest.get("version"), "runs": runs,
    })
    print(f"wrote {_rel(args.evidence / 'model_manifest.json')} and {_rel(args.evidence / 'mlflow_runs.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
