"""
Tests for Milestones 5 and 6. The business rules are the part a person is
most likely to get wrong, so each rule gets a test that would fail if the
rule silently did nothing.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m5_rules_impact import (  # noqa: E402
    apply_price_ceiling, apply_change_cap, estimate_impact,
    CHANGE_CAP_PCT, IMPACT_HAIRCUT,
)


def scorecard():
    """TX_2 FOODS_1 prices are 1,2,3,4 -> the 75th percentile is 3.25."""
    rows = []
    for store in ("TX_1", "TX_2"):
        for i, price in enumerate([1.0, 2.0, 3.0, 4.0]):
            rows.append((f"IT{i}", store, "FOODS_1", 100, 100 * price))
    return pd.DataFrame(rows, columns=["item_id", "store_id", "dept_id", "units", "revenue"])


def swaps():
    """Two paired swaps in TX_2: one cheap addition, one above the ceiling."""
    return pd.DataFrame([
        {"store_id": "TX_2", "dept_id": "FOODS_1", "remove_item": "OLD1", "add_item": "CHEAP",
         "candidate_type": "underweighted", "source_store": "TX_1",
         "removed_weekly_revenue": 1.0, "expected_weekly_revenue": 10.0,
         "add_item_price": 2.00, "weekly_delta": 9.0, "swap_type": "paired", "rule_applied": ""},
        {"store_id": "TX_2", "dept_id": "FOODS_1", "remove_item": "OLD2", "add_item": "PRICEY",
         "candidate_type": "underweighted", "source_store": "TX_1",
         "removed_weekly_revenue": 2.0, "expected_weekly_revenue": 40.0,
         "add_item_price": 4.00, "weekly_delta": 38.0, "swap_type": "paired", "rule_applied": ""},
        {"store_id": "TX_1", "dept_id": "FOODS_1", "remove_item": "OLD3", "add_item": "ALSO_PRICEY",
         "candidate_type": "underweighted", "source_store": "TX_2",
         "removed_weekly_revenue": 1.0, "expected_weekly_revenue": 50.0,
         "add_item_price": 4.00, "weekly_delta": 49.0, "swap_type": "paired", "rule_applied": ""},
    ])


def test_price_ceiling_cancels_only_the_expensive_tx2_addition():
    out = apply_price_ceiling(swaps(), scorecard()).set_index("remove_item")

    # $4.00 is above TX_2's $3.25 ceiling -> addition cancelled
    assert out.loc["OLD2", "swap_type"] == "free slot"
    assert pd.isna(out.loc["OLD2", "add_item"])
    assert "R3" in out.loc["OLD2", "rule_applied"]

    # $2.00 is under the ceiling -> untouched
    assert out.loc["OLD1", "swap_type"] == "paired"
    assert out.loc["OLD1", "rule_applied"] == ""


def test_price_ceiling_does_not_touch_other_stores():
    """The same $4.00 item is fine in TX_1 — the rule belongs to one account."""
    out = apply_price_ceiling(swaps(), scorecard()).set_index("remove_item")
    assert out.loc["OLD3", "swap_type"] == "paired"
    assert out.loc["OLD3", "rule_applied"] == ""


def test_cancelled_addition_still_removes_the_weak_item():
    """A rejected replacement must not rescue the item being removed."""
    out = apply_price_ceiling(swaps(), scorecard()).set_index("remove_item")
    row = out.loc["OLD2"]
    assert row["expected_weekly_revenue"] == 0.0
    # the slot now costs what the removed item used to earn
    assert row["weekly_delta"] == pytest.approx(-row["removed_weekly_revenue"])


def test_change_cap_defers_the_least_valuable_changes():
    """8 items in the store at a 5% cap allows 0 changes... so use a bigger store.

    200 items x 5% = 10 allowed. We give the store 12 swaps; the 2 worth least
    per week must be deferred, not dropped.
    """
    sc = pd.DataFrame({"item_id": [f"I{i}" for i in range(200)], "store_id": "TX_1",
                       "dept_id": "FOODS_1", "units": 1, "revenue": 1.0})
    sw = pd.DataFrame({
        "store_id": "TX_1", "dept_id": "FOODS_1",
        "remove_item": [f"R{i}" for i in range(12)],
        "weekly_delta": [float(i) for i in range(12)],   # 0 is worst, 11 is best
        "swap_type": "paired", "rule_applied": "",
    })
    out = apply_change_cap(sw, sc).set_index("remove_item")
    cap = int(200 * CHANGE_CAP_PCT)
    assert (~out["deferred"]).sum() == cap
    assert out.loc["R0", "deferred"] and out.loc["R1", "deferred"]   # the two worst
    assert not out.loc["R11", "deferred"]                            # the best survives
    assert "R2" in out.loc["R0", "rule_applied"]


def test_cap_does_nothing_when_it_is_not_reached():
    sc = pd.DataFrame({"item_id": [f"I{i}" for i in range(200)], "store_id": "TX_1",
                       "dept_id": "FOODS_1", "units": 1, "revenue": 1.0})
    sw = pd.DataFrame({"store_id": "TX_1", "dept_id": "FOODS_1",
                       "remove_item": ["R0", "R1"], "weekly_delta": [5.0, 6.0],
                       "swap_type": "paired", "rule_applied": ""})
    out = apply_change_cap(sw, sc)
    assert not out["deferred"].any()
    assert (out["rule_applied"] == "").all()


def test_impact_halves_the_gain_and_ignores_free_slots():
    sw = pd.DataFrame({
        "store_id": "TX_1", "dept_id": "FOODS_1",
        "remove_item": ["A", "B"], "add_item": ["X", None],
        "weekly_delta": [100.0, -5.0],
        "swap_type": ["paired", "free slot"],
        "rule_applied": "", "deferred": False,
    })
    sc = pd.DataFrame({"revenue": [1_000_000.0]})
    _, lines = estimate_impact(sw, sc)
    text = "\n".join(lines)
    # 100/week x 52 = 5,200 gross; the free slot's -5 is excluded
    assert "$5,200" in text
    assert f"${5200 * IMPACT_HAIRCUT:,.0f}" in text


def test_deferred_swaps_are_left_out_of_the_impact():
    sw = pd.DataFrame({
        "store_id": "TX_1", "dept_id": "FOODS_1",
        "remove_item": ["A", "B"], "add_item": ["X", "Y"],
        "weekly_delta": [100.0, 100.0],
        "swap_type": "paired", "rule_applied": "", "deferred": [False, True],
    })
    sc = pd.DataFrame({"revenue": [1_000_000.0]})
    _, lines = estimate_impact(sw, sc)
    assert "$5,200" in "\n".join(lines)    # only the one that was not deferred
