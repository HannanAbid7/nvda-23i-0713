"""Extract one symbol from the multi-ticker CSV into data/nvda.csv (date,open,high,low,close,volume).

Usage: python scripts/prepare_data.py /path/to/all_stocks_5yr.csv [--out data/nvda.csv] [--symbol NVDA]
Fails (exit 1) if the extracted series does not pass validation.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nvda.data.canonical import file_sha256  # noqa: E402
from nvda.data.ingest import extract_symbol, load_dataset  # noqa: E402
from nvda.data.validate import validate_bars  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="raw multi-ticker CSV (e.g. all_stocks_5yr.csv)")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "nvda.csv")
    ap.add_argument("--symbol", default="NVDA")
    args = ap.parse_args(argv)

    df = extract_symbol(args.source, args.symbol)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, lineterminator="\n")

    result = validate_bars(load_dataset(args.out))
    print(f"wrote {args.out}: {len(df)} rows {df['date'].iloc[0]}..{df['date'].iloc[-1]} "
          f"sha256={file_sha256(args.out)} validation_failures={result.n_failures}")
    for f in result.failures[:20]:
        print("  ", f)
    return 0 if result.n_failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
