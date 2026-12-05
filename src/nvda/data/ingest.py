"""Track A. Load the development dataset into the canonical 6-column schema."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = ["date", "open", "high", "low", "close", "volume"]


def extract_symbol(source_csv: Path, symbol: str = "NVDA", symbol_column: str = "Name") -> pd.DataFrame:
    """Filter a multi-ticker CSV to one symbol; return REQUIRED_COLUMNS sorted by date."""
    df = pd.read_csv(source_csv, dtype={"date": str, symbol_column: str})
    missing = [c for c in REQUIRED_COLUMNS + [symbol_column] if c not in df.columns]
    if missing:
        raise ValueError(f"{source_csv}: missing columns {missing}")
    out = df.loc[df[symbol_column] == symbol, REQUIRED_COLUMNS]
    if out.empty:
        raise ValueError(f"{source_csv}: no rows for symbol {symbol!r}")
    return out.sort_values("date", kind="mergesort").reset_index(drop=True)


def _parse_cell(text: str | None) -> Any:
    """CSV cell -> int / float / None, or the original string if it is not numeric."""
    if text is None:
        return None
    s = text.strip()
    if s == "":
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return text


def load_dataset(path: Path) -> list[dict]:
    """Read a 6-column CSV as raw bar dicts (no validation, original values preserved).

    Numeric cells become int/float, empty cells None, anything else stays a string; the
    date column is kept verbatim. Row order is preserved.
    """
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        bars = []
        for row in reader:
            bar: dict[str, Any] = {}
            for key, value in row.items():
                if key is None:  # surplus cells without a header
                    continue
                bar[key] = value if key == "date" else _parse_cell(value)
            bars.append(bar)
    return bars
