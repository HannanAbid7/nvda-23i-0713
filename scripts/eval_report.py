"""CP3 evaluation report: rolling-window model vs grader-baseline Brier on NVDA.

Usage:
    PYTHONPATH=src python scripts/eval_report.py [--raw all_stocks_5yr.csv] [--data data/nvda.csv]
                                                 [--out reports/eval_report.json]

If --data exists (Track A's NVDA slice) it is used; otherwise NVDA is extracted in memory
from the raw multi-ticker CSV (Name == "NVDA", Name column dropped). No files besides the
report are written.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nvda import policy  # noqa: E402
from nvda.ml.evaluate import select_hyperparams  # noqa: E402
from nvda.ml.labels import training_frame  # noqa: E402

COLS = ["date", "open", "high", "low", "close", "volume"]


def load_nvda(raw: Path, data: Path) -> tuple[pd.DataFrame, str]:
    if data.exists():
        df, src = pd.read_csv(data), str(data)
    else:
        df = pd.read_csv(raw)
        df = df[df["Name"] == policy.SYMBOL].drop(columns=["Name"])
        src = f"{raw} (Name == {policy.SYMBOL}, in memory)"
    df = df[COLS].sort_values("date", kind="mergesort").drop_duplicates("date", keep="last")
    return df.reset_index(drop=True), src


def _json_safe(o):
    if isinstance(o, float) and math.isnan(o):
        return None
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_json_safe(v) for v in o]
    return o


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT / "all_stocks_5yr.csv")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "nvda.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "eval_report.json")
    args = ap.parse_args(argv)

    bars, src = load_nvda(args.raw, args.data)
    frame = training_frame(bars)
    chosen, rep = select_hyperparams(frame)
    best = rep["best"]
    report = {
        "source": src,
        "n_bars": len(bars),
        "first_date": str(bars["date"].iloc[0]),
        "last_date": str(bars["date"].iloc[-1]),
        "n_labelled_rows": len(frame),
        "protocol": {"train_window": policy.EVAL_TRAIN_WINDOW, "test_window": policy.EVAL_TEST_WINDOW,
                     "step": policy.EVAL_STEP, "c_grid": list(policy.LOGREG_C_GRID),
                     "shrink_weights": list(policy.SHRINK_WEIGHTS)},
        "chosen": chosen,
        "n_folds": best["n_folds"],
        "n_test": best["n_test"],
        "model": best["model"],
        "baseline": best["baseline"],
        "brier_skill_vs_baseline": best["brier_skill_vs_baseline"],
        "beats_baseline": best["model"]["brier"] < best["baseline"]["brier"],
        "grid": rep["grid"],
        "folds": best["folds"],
    }
    report = _json_safe(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")

    m, b = report["model"], report["baseline"]
    print(f"data: {src}  bars={report['n_bars']}  labelled={report['n_labelled_rows']}")
    print(f"rolling window: {report['n_folds']} folds, {report['n_test']} test predictions")
    print(f"chosen: C={chosen['C']}  shrink_weight={chosen['shrink_weight']}")
    print("grid (C, w -> pooled Brier):")
    for g in report["grid"]:
        print(f"  C={g['C']:<5} w={g['shrink_weight']:<5} brier={g['brier']:.5f}")
    print(f"MODEL    brier={m['brier']:.5f} log_loss={m['log_loss']:.5f} acc={m['accuracy']:.4f} "
          f"bal_acc={m['balanced_accuracy']:.4f} coverage={m['coverage']:.2f} up_rate_pred={m['up_rate_pred']:.3f}")
    print(f"BASELINE brier={b['brier']:.5f} log_loss={b['log_loss']:.5f} acc={b['accuracy']:.4f} "
          f"bal_acc={b['balanced_accuracy']:.4f}")
    print(f"Brier skill vs baseline = {report['brier_skill_vs_baseline']:+.4f} "
          f"({'model beats baseline' if report['beats_baseline'] else 'model does NOT beat baseline'})")
    print(f"wrote {args.out}")
    return report


if __name__ == "__main__":
    main()
