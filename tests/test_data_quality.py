"""Track A: data-quality rules, canonical hashing, ingestion and history merge."""
from __future__ import annotations

import copy
import hashlib
import json
import math

import pandas as pd
import pytest

from nvda.data import validate as V
from nvda.data.canonical import canonical_bytes, data_sha256, file_sha256
from nvda.data.history import merge_history
from nvda.data.ingest import REQUIRED_COLUMNS, extract_symbol, load_dataset
from nvda.data.validate import validate_bars
from tests.conftest import make_bars


def rules(result, index=None):
    return {f["rule"] for f in result.failures if index is None or f["index"] == index}


def test_clean_bars_pass(bars):
    res = validate_bars(bars)
    assert res.n_failures == 0 and res.latest_valid
    assert len(res.valid) == len(bars) == res.n_raw
    assert list(res.valid.columns) == REQUIRED_COLUMNS
    assert res.valid["volume"].dtype == "int64" and res.valid["close"].dtype == "float64"
    assert res.latest_date == bars[-1]["date"]


@pytest.mark.parametrize("field,value,rule", [
    ("close", None, V.RULE_NULL),
    ("open", None, V.RULE_NULL),
    ("close", float("nan"), V.RULE_NON_FINITE),
    ("high", float("inf"), V.RULE_NON_FINITE),
    ("low", float("-inf"), V.RULE_NON_FINITE),
    ("close", "12.5", V.RULE_NON_NUMERIC),
    ("close", True, V.RULE_NON_NUMERIC),
    ("low", 0.0, V.RULE_NON_POSITIVE),
    ("close", -1.0, V.RULE_NON_POSITIVE),
    ("volume", -5, V.RULE_NEGATIVE_VOLUME),
    ("volume", 1000.5, V.RULE_FRACTIONAL_VOLUME),
    ("volume", None, V.RULE_NULL),
    ("volume", float("nan"), V.RULE_NON_FINITE),
    ("date", "2016/03/01", V.RULE_BAD_DATE),
    ("date", "2016-02-30", V.RULE_BAD_DATE),
    ("date", "16-3-1", V.RULE_BAD_DATE),
    ("date", None, V.RULE_BAD_DATE),
])
def test_single_field_rule(bars, field, value, rule):
    raw = copy.deepcopy(bars)
    raw[10][field] = value
    before = copy.deepcopy(raw)
    res = validate_bars(raw)
    assert rule in rules(res, 10)
    assert len(res.valid) == len(bars) - 1
    f = next(f for f in res.failures if f["rule"] == rule)
    assert f["index"] == 10 and set(f) >= {"index", "date", "rule", "value"}
    if not (isinstance(value, float) and math.isnan(value)):
        assert f["value"] == value
    # raw input untouched
    assert repr(raw) == repr(before)


def test_missing_key(bars):
    raw = copy.deepcopy(bars)
    del raw[5]["volume"]
    res = validate_bars(raw)
    assert any(f["rule"] == V.RULE_MISSING_KEY and f["field"] == "volume" for f in res.failures)
    assert raw[5]["date"] not in set(res.valid["date"])


def test_non_dict_row(bars):
    res = validate_bars(bars[:5] + [None] + bars[5:10])
    assert V.RULE_NOT_OBJECT in rules(res, 5) and len(res.valid) == 10


def test_high_below_low(bars):
    raw = copy.deepcopy(bars)
    b = raw[20]
    b["high"], b["low"] = b["low"], b["high"]
    res = validate_bars(raw)
    assert V.RULE_HIGH_LT_LOW in rules(res, 20)
    assert b["date"] not in set(res.valid["date"])


def test_open_outside_range(bars):
    raw = copy.deepcopy(bars)
    raw[30]["open"] = raw[30]["high"] * 1.1
    raw[31]["open"] = raw[31]["low"] * 0.9
    res = validate_bars(raw)
    assert V.RULE_HIGH_LT_OPEN_CLOSE in rules(res, 30)
    assert V.RULE_LOW_GT_OPEN_CLOSE in rules(res, 31)


def test_close_outside_range(bars):
    raw = copy.deepcopy(bars)
    raw[40]["close"] = raw[40]["high"] + 1
    assert V.RULE_HIGH_LT_OPEN_CLOSE in rules(validate_bars(raw), 40)


def test_zero_and_integral_float_volume_allowed(bars):
    raw = copy.deepcopy(bars)
    raw[3]["volume"] = 0
    raw[4]["volume"] = 1234.0
    res = validate_bars(raw)
    assert res.n_failures == 0
    assert res.valid.loc[res.valid["date"] == raw[4]["date"], "volume"].item() == 1234


def test_latest_invalid_sets_latest_valid_false(bars):
    raw = copy.deepcopy(bars)
    raw[-1]["close"] = None
    res = validate_bars(raw)
    assert res.latest_date == raw[-1]["date"] and res.latest_valid is False
    assert res.valid["date"].iloc[-1] == raw[-2]["date"]


def test_trailing_undated_row_sets_latest_valid_false(bars):
    raw = copy.deepcopy(bars) + [{"date": "garbage", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1}]
    res = validate_bars(raw)
    assert res.latest_date == bars[-1]["date"] and res.latest_valid is False


def test_earlier_invalid_keeps_latest_valid(bars):
    raw = copy.deepcopy(bars)
    raw[0]["volume"] = -1
    assert validate_bars(raw).latest_valid is True


def test_empty_snapshot():
    res = validate_bars([])
    assert res.n_raw == 0 and res.valid.empty and res.latest_date is None and not res.latest_valid
    assert list(res.valid.columns) == REQUIRED_COLUMNS


# ------------------------------------------------------------------ canonical hash
def test_canonical_matches_spec_reference(bars):
    shuffled = list(reversed(bars))
    ref = json.dumps(sorted(shuffled, key=lambda b: b["date"]), sort_keys=True,
                     separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    assert canonical_bytes(shuffled) == ref
    assert data_sha256(shuffled) == hashlib.sha256(ref).hexdigest() == data_sha256(bars)


def test_canonical_known_value():
    # spec's illustrative /v1/bars example
    bars = [{"date": "2025-03-06", "open": 120.0, "high": 124.0, "low": 119.0, "close": 123.0, "volume": 210000000},
            {"date": "2025-03-05", "open": 119.0, "high": 122.0, "low": 118.0, "close": 120.0, "volume": 200000000}]
    expected = (b'[{"close":120.0,"date":"2025-03-05","high":122.0,"low":118.0,"open":119.0,"volume":200000000},'
                b'{"close":123.0,"date":"2025-03-06","high":124.0,"low":119.0,"open":120.0,"volume":210000000}]')
    assert canonical_bytes(bars) == expected
    assert data_sha256(bars) == hashlib.sha256(expected).hexdigest()
    assert data_sha256(bars) == "3b72051ec01f078b09feb091a177ace0b303413b058da5d5fb0c6c022e613845"


def test_canonical_stable_for_duplicate_dates():
    a = {"date": "2025-03-05", "close": 1.0}
    b = {"date": "2025-03-05", "close": 2.0}
    c = {"date": "2025-03-04", "close": 3.0}
    out = json.loads(canonical_bytes([a, b, c]))
    assert [x["close"] for x in out] == [3.0, 1.0, 2.0]
    assert canonical_bytes([b, a, c]) != canonical_bytes([a, b, c])  # order of copies preserved


def test_canonical_hash_independent_of_key_order():
    x = {"date": "2025-03-05", "open": 1.0, "volume": 3}
    y = {"volume": 3, "open": 1.0, "date": "2025-03-05"}
    assert data_sha256([x]) == data_sha256([y])
    assert data_sha256([x]) == data_sha256([x]).lower()


def test_canonical_nan_is_unserialisable():
    bars = [{"date": "2025-03-05", "close": float("nan")}]
    with pytest.raises(ValueError):
        canonical_bytes(bars)
    assert data_sha256(bars) is None


def test_canonical_handles_malformed_dates():
    bars = [{"date": None, "close": 1.0}, {"date": "2025-03-05", "close": 2.0}, {"close": 3.0}]
    assert data_sha256(bars) is not None
    assert json.loads(canonical_bytes(bars))[0]["date"] == "2025-03-05"


def test_canonical_does_not_mutate(bars):
    raw = list(reversed(bars))
    before = copy.deepcopy(raw)
    canonical_bytes(raw)
    assert raw == before


def test_file_sha256(tmp_path):
    p = tmp_path / "m.bin"
    p.write_bytes(b"abc")
    assert file_sha256(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


# ------------------------------------------------------------------ ingestion
def test_extract_symbol_and_load_roundtrip(tmp_path):
    src = tmp_path / "all.csv"
    src.write_text("date,open,high,low,close,volume,Name\n"
                   "2013-02-11,2,3,1,2.5,200,NVDA\n"
                   "2013-02-08,15.07,15.12,14.63,14.75,8407500,AAL\n"
                   "2013-02-08,1,2,0.5,1.5,100,NVDA\n")
    df = extract_symbol(src)
    assert list(df.columns) == REQUIRED_COLUMNS
    assert list(df["date"]) == ["2013-02-08", "2013-02-11"]
    out = tmp_path / "nvda.csv"
    df.to_csv(out, index=False)
    assert out.read_text().splitlines()[0] == "date,open,high,low,close,volume"
    raw = load_dataset(out)
    assert raw[0] == {"date": "2013-02-08", "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 100}
    assert validate_bars(raw).n_failures == 0


def test_extract_symbol_missing_symbol(tmp_path):
    src = tmp_path / "all.csv"
    src.write_text("date,open,high,low,close,volume,Name\n2013-02-08,1,2,0.5,1.5,100,AAL\n")
    with pytest.raises(ValueError):
        extract_symbol(src)


def test_load_dataset_preserves_malformed(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("date,open,high,low,close,volume\n2013-02-08,1,2,0.5,,abc\n2013-2-9,1,2,0.5,1,10.5\n")
    raw = load_dataset(p)
    assert raw[0]["close"] is None and raw[0]["volume"] == "abc" and raw[1]["date"] == "2013-2-9"
    res = validate_bars(raw)
    assert {V.RULE_NULL, V.RULE_NON_NUMERIC, V.RULE_BAD_DATE, V.RULE_FRACTIONAL_VOLUME} <= rules(res)
    assert res.valid.empty


# ------------------------------------------------------------------ history merge
def _df(bars):
    return validate_bars(bars).valid


def test_merge_with_repaired_bar():
    hist_bars = make_bars(40, seed=1)
    history = _df(hist_bars)
    # new snapshot: last 10 bars of history (one repaired) + 1 new bar
    snap = copy.deepcopy(make_bars(41, seed=1)[30:])
    snap[3]["close"] = snap[3]["low"] = round(snap[3]["low"] * 0.99, 4)  # repaired value, still valid
    res = validate_bars(snap)
    assert res.n_failures == 0
    merged = merge_history(history, res.valid, {b["date"] for b in snap})
    assert len(merged) == 41 and merged["date"].is_unique and merged["date"].is_monotonic_increasing
    row = merged.loc[merged["date"] == snap[3]["date"]].iloc[0]
    assert row["close"] == snap[3]["close"] != history.loc[history["date"] == snap[3]["date"], "close"].item()
    assert merged["volume"].dtype == "int64"


def test_merge_drops_date_invalid_in_snapshot():
    hist_bars = make_bars(20, seed=2)
    history = _df(hist_bars)
    snap = copy.deepcopy(hist_bars[10:])
    snap[2]["close"] = None
    res = validate_bars(snap)
    merged = merge_history(history, res.valid, {b["date"] for b in snap})
    assert snap[2]["date"] not in set(merged["date"])
    assert len(merged) == 19


def test_merge_keeps_history_outside_snapshot_and_empty_history():
    hist_bars = make_bars(20, seed=3)
    merged = merge_history(pd.DataFrame(), _df(hist_bars), {b["date"] for b in hist_bars})
    assert len(merged) == 20
    merged2 = merge_history(merged, _df(hist_bars[15:]), {b["date"] for b in hist_bars[15:]})
    pd.testing.assert_frame_equal(merged2, merged)
