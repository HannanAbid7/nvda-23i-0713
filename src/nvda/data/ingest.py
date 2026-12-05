"""Track A. Load the development dataset into the canonical 6-column schema."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["date", "open", "high", "low", "close", "volume"]


def extract_symbol(source_csv: Path, symbol: str = "NVDA", symbol_column: str = "Name") -> pd.DataFrame:
    """Filter a multi-ticker CSV to one symbol; return REQUIRED_COLUMNS sorted by date."""
    raise NotImplementedError


def load_dataset(path: Path) -> list[dict]:
    """Read a 6-column CSV as raw bar dicts (no validation, original values preserved)."""
    raise NotImplementedError
