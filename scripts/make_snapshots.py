"""Write the DVC-tracked snapshots and evidence/data_manifest.json.

  data/nvda_v1.csv  sessions through --v1-cutoff (default 2017-02-07)
  data/nvda_v2.csv  full series (the "changed snapshot")

Usage: python scripts/make_snapshots.py [--source data/nvda.csv] [--v1-cutoff 2017-02-07]
Then: dvc add data/nvda.csv data/nvda_v1.csv data/nvda_v2.csv && dvc push
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from nvda.data.canonical import data_sha256, file_sha256  # noqa: E402
from nvda.data.ingest import REQUIRED_COLUMNS, load_dataset  # noqa: E402
from nvda.data.validate import validate_bars  # noqa: E402


def describe(path: Path) -> dict:
    bars = load_dataset(path)
    res = validate_bars(bars)
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "rows": len(bars),
        "first_date": res.valid["date"].iloc[0] if len(res.valid) else None,
        "last_date": res.latest_date,
        "file_sha256": file_sha256(path),
        "canonical_data_sha256": data_sha256(bars),
        "validation_failures": res.n_failures,
        "dvc_file": path.relative_to(ROOT).as_posix() + ".dvc",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=ROOT / "data" / "nvda.csv")
    ap.add_argument("--v1-cutoff", default="2017-02-07")
    ap.add_argument("--manifest", type=Path, default=ROOT / "evidence" / "data_manifest.json")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.source, dtype={"date": str})[REQUIRED_COLUMNS]
    data_dir = args.source.parent
    v1 = data_dir / "nvda_v1.csv"
    v2 = data_dir / "nvda_v2.csv"
    df[df["date"] <= args.v1_cutoff].to_csv(v1, index=False, lineterminator="\n")
    v2.write_bytes(args.source.read_bytes())  # byte-identical full copy

    manifest = {
        "symbol": "NVDA",
        "source": "all_stocks_5yr.csv filtered Name == NVDA, columns date,open,high,low,close,volume",
        "v1_cutoff": args.v1_cutoff,
        "dvc_remote": "dvcstore/ (in-repo local remote, DECISIONS D17)",
        "files": {
            "nvda": describe(args.source.resolve()),
            "nvda_v1": describe(v1.resolve()),
            "nvda_v2": describe(v2.resolve()),
        },
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
