"""Drift evidence on the DVC data -> reports/drift_report.json.

reference = last DRIFT_REFERENCE_BARS feature rows of data/nvda_v1.csv (through 2017-02-07)
current   = consecutive non-overlapping DRIFT_CURRENT_BARS windows of the v2-only period
            (2017-02-08 onward; features computed on the full v2 series so rolling windows are warm)
also      = in-sample false-alarm rate (rolling windows inside v1, reference = preceding bars),
            a synthetic shift (volatility x3, volume x5 injected into a copy of the v2 period),
            and a null calibration (Gaussian reference/current from the same distribution).
Thresholds and window sizes come from nvda.policy only.

Usage: python scripts/drift_report.py [--out reports/drift_report.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from nvda import policy  # noqa: E402
from nvda.data.canonical import file_sha256  # noqa: E402
from nvda.data.ingest import load_dataset  # noqa: E402
from nvda.data.validate import validate_bars  # noqa: E402
from nvda.drift.detect import data_drift  # noqa: E402
from nvda.ml.features import build_features  # noqa: E402

V2_START = "2017-02-08"
FEATS = list(policy.DRIFT_FEATURES)


def valid_bars(path: Path) -> pd.DataFrame:
    res = validate_bars(load_dataset(path))
    if res.n_failures:
        raise SystemExit(f"{path}: {res.n_failures} validation failures")
    return res.valid


def inject_shift(bars: pd.DataFrame, start: str, vol_factor: float, volume_factor: float) -> pd.DataFrame:
    """Copy of bars where, from `start`, daily log returns are multiplied by vol_factor
    (prices rescaled row-wise so OHLC stays consistent) and volume by volume_factor."""
    b = bars.copy().reset_index(drop=True)
    mask = b["date"] >= start
    i0 = int(mask.idxmax())
    r = np.log(b["close"]).diff()
    new_close = b["close"].copy()
    for i in range(i0, len(b)):
        new_close.iloc[i] = new_close.iloc[i - 1] * float(np.exp(vol_factor * r.iloc[i]))
    factor = new_close / b["close"]
    for c in ("open", "high", "low", "close"):
        b[c] = (b[c] * factor).round(6)
    b.loc[mask, "volume"] = (b.loc[mask, "volume"] * volume_factor).astype("int64")
    return b


def windows(ref: pd.DataFrame, period: pd.DataFrame) -> list[dict]:
    n = policy.DRIFT_CURRENT_BARS
    out = []
    for s in range(0, len(period), n):
        cur = period.iloc[s:s + n]
        r = data_drift(ref, cur)
        out.append({
            "first_date": cur["date"].iloc[0], "last_date": cur["date"].iloc[-1],
            "n_current": r.n_current, "sufficient": r.sufficient,
            "detected": r.detected, "severe": r.severe,
            "watch": bool(r.sufficient and r.statistics["max_psi"] > policy.PSI_WATCH),
            "statistics": {k: round(v, 4) for k, v in r.statistics.items()},
        })
    return out


def summarise(ws: list[dict]) -> dict:
    suff = [w for w in ws if w["sufficient"]]
    return {"windows": len(ws), "sufficient": len(suff),
            "covariate_drift": sum(w["detected"] for w in suff),
            "severe": sum(w["severe"] for w in suff),
            "covariate_windows": [f'{w["first_date"]}..{w["last_date"]}' for w in suff if w["detected"]]}


def in_sample_false_alarms(feats_v1: pd.DataFrame) -> dict:
    """Roll through v1: reference = preceding DRIFT_REFERENCE_BARS rows, current = next window."""
    n, m = policy.DRIFT_CURRENT_BARS, policy.DRIFT_REFERENCE_BARS
    d = feats_v1.dropna(subset=FEATS).reset_index(drop=True)
    res = [data_drift(d.iloc[s - m:s], d.iloc[s:s + n]) for s in range(m, len(d) - n + 1, n)]
    per_feature = {f: float(np.mean([r.statistics[f"psi_{f}"] > policy.PSI_ACTIONABLE for r in res]))
                   for f in FEATS}
    return {"windows": len(res),
            "alarm_rate": float(np.mean([r.detected for r in res])),
            "severe_rate": float(np.mean([r.severe for r in res])),
            "alarm_rate_per_feature": per_feature}


def null_calibration(trials: int = 500, seed: int = policy.RANDOM_SEED) -> dict:
    rng = np.random.default_rng(seed)
    det, sev, single = [], [], []
    for _ in range(trials):
        ref = pd.DataFrame({f: rng.normal(size=policy.DRIFT_REFERENCE_BARS) for f in FEATS})
        cur = pd.DataFrame({f: rng.normal(size=policy.DRIFT_CURRENT_BARS) for f in FEATS})
        r = data_drift(ref, cur)
        det.append(r.detected)
        sev.append(r.severe)
        single.append(r.statistics[f"psi_{FEATS[0]}"])
    return {"trials": trials, "false_alarm_rate": float(np.mean(det)),
            "false_severe_rate": float(np.mean(sev)),
            "median_single_feature_psi": float(np.median(single))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v1", type=Path, default=ROOT / "data" / "nvda_v1.csv")
    ap.add_argument("--v2", type=Path, default=ROOT / "data" / "nvda_v2.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "drift_report.json")
    args = ap.parse_args(argv)

    v1, v2 = valid_bars(args.v1), valid_bars(args.v2)
    f1 = build_features(v1)
    ref = f1.dropna(subset=FEATS).tail(policy.DRIFT_REFERENCE_BARS)
    f2 = build_features(v2)
    period = f2[f2["date"] >= V2_START].dropna(subset=FEATS)

    shifted = inject_shift(v2, V2_START, vol_factor=3.0, volume_factor=5.0)
    shifted_check = validate_bars(shifted.to_dict("records"))
    fs = build_features(shifted_check.valid)
    syn_period = fs[fs["date"] >= V2_START].dropna(subset=FEATS)

    real = windows(ref, period)
    syn = windows(ref, syn_period)
    report = {
        "policy": {"features": FEATS, "psi_bins": policy.PSI_BINS, "psi_epsilon": policy.PSI_EPSILON,
                   "psi_watch": policy.PSI_WATCH, "psi_actionable": policy.PSI_ACTIONABLE,
                   "psi_severe": policy.PSI_SEVERE, "reference_bars": policy.DRIFT_REFERENCE_BARS,
                   "current_bars": policy.DRIFT_CURRENT_BARS, "min_current": policy.DRIFT_MIN_CURRENT},
        "data": {"v1": {"path": "data/nvda_v1.csv", "sha256": file_sha256(args.v1)},
                 "v2": {"path": "data/nvda_v2.csv", "sha256": file_sha256(args.v2)}},
        "reference": {"first_date": ref["date"].iloc[0], "last_date": ref["date"].iloc[-1], "n": len(ref)},
        "real_v2_period": {"summary": summarise(real), "windows": real},
        "synthetic_shift": {"injection": {"from": V2_START, "volatility_factor": 3.0, "volume_factor": 5.0,
                                          "validation_failures": shifted_check.n_failures},
                            "summary": summarise(syn), "windows": syn},
        "in_sample_false_alarms_v1": in_sample_false_alarms(f1),
        "null_calibration_gaussian": null_calibration(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("policy", "reference", "in_sample_false_alarms_v1",
                                              "null_calibration_gaussian")}, indent=2))
    print("real:", json.dumps(report["real_v2_period"]["summary"]))
    print("synthetic:", json.dumps(report["synthetic_shift"]["summary"]))
    for w in real:
        print(" ", w["first_date"], w["last_date"], {k: v for k, v in w["statistics"].items() if k.startswith("psi")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
