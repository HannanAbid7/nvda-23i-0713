"""Track A: duplicate dates and ordering in a bar snapshot.

(Track C may append event/receipt idempotence tests to this file.)
"""
from __future__ import annotations

import copy

from nvda.data import validate as V
from nvda.data.validate import validate_bars


def test_identical_duplicate_collapses(bars):
    raw = copy.deepcopy(bars[:50])
    raw.insert(21, dict(raw[20]))
    res = validate_bars(raw)
    assert len(res.valid) == 50 and res.valid["date"].is_unique
    dup = [f for f in res.failures if f["rule"] == V.RULE_DUPLICATE_IDENTICAL]
    assert len(dup) == 1 and dup[0]["index"] == 21 and dup[0]["date"] == raw[20]["date"]
    assert res.latest_valid


def test_identical_duplicate_key_order_irrelevant(bars):
    raw = copy.deepcopy(bars[:10])
    raw.append({k: raw[-1][k] for k in reversed(list(raw[-1]))})
    res = validate_bars(raw)
    assert len(res.valid) == 10 and res.latest_valid


def test_conflicting_duplicate_rejected(bars):
    raw = copy.deepcopy(bars[:50])
    other = dict(raw[20], close=round(raw[20]["close"] * 1.0001, 4), high=raw[20]["high"] * 1.01)
    raw.insert(21, other)
    res = validate_bars(raw)
    conflict = [f for f in res.failures if f["rule"] == V.RULE_DUPLICATE_CONFLICT]
    assert {f["index"] for f in conflict} == {20, 21}
    assert raw[20]["date"] not in set(res.valid["date"])
    assert len(res.valid) == 49


def test_conflicting_duplicate_on_latest_date(bars):
    raw = copy.deepcopy(bars[:30])
    raw.append(dict(raw[-1], volume=raw[-1]["volume"] + 1))
    res = validate_bars(raw)
    assert res.latest_date == raw[-1]["date"] and res.latest_valid is False


def test_unsorted_input_tolerated_and_recorded(bars):
    raw = copy.deepcopy(bars[:30])
    raw[10], raw[11] = raw[11], raw[10]
    res = validate_bars(raw)
    assert [f["rule"] for f in res.failures] == [V.RULE_NON_CHRONOLOGICAL]
    assert res.failures[0]["index"] == 11
    assert len(res.valid) == 30 and res.valid["date"].is_monotonic_increasing
    assert list(res.valid["date"]) == sorted(b["date"] for b in bars[:30])


def test_reversed_input(bars):
    raw = list(reversed(copy.deepcopy(bars[:20])))
    res = validate_bars(raw)
    assert len(res.valid) == 20 and res.valid["date"].is_monotonic_increasing
    assert res.latest_date == bars[19]["date"] and res.latest_valid
