"""
Tests for Milestone 3. Each item below is built to trigger exactly one path
through the rules, so a failure tells you which condition is wrong.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m3_removals import flag_actions, apply_protected_rule  # noqa: E402


def cases():
    """One row per scenario. slow_cutoff is 1.0 everywhere for simplicity."""
    rows = [
        # name,            abc, velocity, weeks_listed, trend, is_new, is_dead, streak, units, rank
        ("CLASSIC_SLOW",   "C", 0.5, 52, 0.8, False, False, 1,  40, 50),   # all 4 conditions -> remove
        ("DEAD",           "C", 0.0, 52, None, False, True, 52,  0, 60),   # never sold -> remove
        ("STOCKOUT",       "C", 0.5, 52, 0.8, False, False, 6,  40, 55),   # sold, then silent -> check stock
        ("GROWING",        "C", 0.5, 52, 1.4, False, False, 1,  40, 52),   # rising -> keep
        ("BRAND_NEW",      "C", 0.5, 52, None, True, False, 1,  40, 53),   # no baseline, selling -> keep
        ("TOO_RECENT",     "C", 0.5, 10, 0.8, False, False, 1,  40, 54),   # not enough weeks -> keep
        ("FAST_BUT_CHEAP", "C", 5.0, 52, 0.8, False, False, 1, 260, 56),   # sells fine, just cheap -> keep
        ("SLOW_BUT_RICH",  "A", 0.5, 52, 0.8, False, False, 1,  40,  8),   # pricey slow seller -> keep
        ("TOP_SELLER",     "C", 0.5, 52, 0.8, False, False, 1,  40,  2),   # would be removed, but protected
    ]
    df = pd.DataFrame(rows, columns=[
        "item_id", "abc_class", "velocity", "weeks_listed", "trend_ratio",
        "is_new", "is_dead", "zero_streak", "units", "revenue_rank"])
    df["store_id"] = "TX_1"
    df["dept_id"] = "FOODS_1"
    df["slow_cutoff"] = 1.0
    df["revenue"] = 100.0
    return df


def run():
    return apply_protected_rule(flag_actions(cases())).set_index("item_id")


def test_each_scenario_lands_in_the_right_bucket():
    out = run()
    expected = {
        "CLASSIC_SLOW": "remove",
        "DEAD": "remove",
        "STOCKOUT": "check stock",
        "GROWING": "keep",
        "BRAND_NEW": "keep",
        "TOO_RECENT": "keep",
        "FAST_BUT_CHEAP": "keep",
        "SLOW_BUT_RICH": "keep",
        "TOP_SELLER": "keep",
    }
    for item, want in expected.items():
        assert out.loc[item, "action"] == want, (
            f"{item}: expected {want}, got {out.loc[item, 'action']}"
        )


def test_dead_item_is_removed_not_sent_to_check_stock():
    """A dead item has a 52-week silent run, so it fires the stock-out test too.

    It must still be removed: a stock-out is a gap in an item that otherwise
    sells, and this one never sold.
    """
    out = run()
    assert out.loc["DEAD", "zero_streak"] >= 4        # the stock-out test does fire
    assert out.loc["DEAD", "action"] == "remove"      # and loses anyway


def test_protected_item_records_why_it_was_spared():
    out = run()
    assert out.loc["TOP_SELLER", "action"] == "keep"
    assert "R1" in out.loc["TOP_SELLER", "rule_applied"]
    # an item no rule touched has an empty reason
    assert out.loc["CLASSIC_SLOW", "rule_applied"] == ""
