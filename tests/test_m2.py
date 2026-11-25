"""
Tests for Milestone 2, run on a tiny hand-made fact table where you can work
out the right answer with a calculator.

Run:  pytest -q
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m2_scorecard import add_base_metrics  # noqa: E402


def tiny_fact():
    """4 weeks, 2 items in 1 store, with every edge case we care about.

    ITEM_A: listed all 4 weeks, sells every week      -> easy case
    ITEM_B: listed 2 weeks only, sells in 1 of them   -> velocity must use 2, not 4
    """
    rows = [
        # item,     store,  week, units, price, listed
        ("ITEM_A", "TX_1", 1, 10, 2.0, 1),
        ("ITEM_A", "TX_1", 2, 20, 2.0, 1),
        ("ITEM_A", "TX_1", 3, 30, 2.0, 1),
        ("ITEM_A", "TX_1", 4, 40, 2.0, 1),
        ("ITEM_B", "TX_1", 1, 0, None, 0),
        ("ITEM_B", "TX_1", 2, 0, None, 0),
        ("ITEM_B", "TX_1", 3, 6, 5.0, 1),
        ("ITEM_B", "TX_1", 4, 0, 5.0, 1),
    ]
    df = pd.DataFrame(rows, columns=["item_id", "store_id", "wm_yr_wk", "units", "sell_price", "listed"])
    df["revenue"] = (df["units"] * df["sell_price"]).fillna(0.0)
    df["dept_id"] = "FOODS_1"
    return df


def test_totals_and_counts():
    sc = add_base_metrics(tiny_fact()).set_index("item_id")

    # ITEM_A: 10+20+30+40 = 100 units, all 4 weeks listed, sold in all 4
    assert sc.loc["ITEM_A", "units"] == 100
    assert sc.loc["ITEM_A", "weeks_listed"] == 4
    assert sc.loc["ITEM_A", "weeks_with_sales"] == 4
    assert sc.loc["ITEM_A", "revenue"] == pytest.approx(200.0)

    # ITEM_B: 6 units, listed only in weeks 3 and 4, sold only in week 3
    assert sc.loc["ITEM_B", "units"] == 6
    assert sc.loc["ITEM_B", "weeks_listed"] == 2
    assert sc.loc["ITEM_B", "weeks_with_sales"] == 1


def test_velocity_uses_weeks_listed_not_calendar_weeks():
    sc = add_base_metrics(tiny_fact()).set_index("item_id")

    # ITEM_A: 100 units / 4 listed weeks = 25.0
    assert sc.loc["ITEM_A", "velocity"] == pytest.approx(25.0)

    # ITEM_B: 6 units / 2 LISTED weeks = 3.0.
    # If the code wrongly divided by 4 calendar weeks it would be 1.5 and
    # ITEM_B would look half as good as it really is.
    assert sc.loc["ITEM_B", "velocity"] == pytest.approx(3.0)


def test_never_listed_item_does_not_break_velocity():
    fact = tiny_fact()
    fact.loc[fact["item_id"] == "ITEM_B", ["listed", "units", "revenue"]] = [0, 0, 0.0]
    sc = add_base_metrics(fact).set_index("item_id")
    # 0 units / 0 weeks must not become NaN or inf
    assert sc.loc["ITEM_B", "weeks_listed"] == 0
    assert sc.loc["ITEM_B", "velocity"] == 0.0


# ---------------------------------------------------------------------------
# Tests for the other three functions. Same idea: numbers small enough that
# you can check the answer on paper.
# ---------------------------------------------------------------------------

from m2_scorecard import add_abc_class, add_trend_ratio, add_zero_streak  # noqa: E402


def test_abc_split_and_boundary_item():
    """Revenue 50, 30, 15, 5 out of 100 -> shares .50 .30 .15 .05

    Running totals:      .50  .80  .95  1.00
    Totals BEFORE item:  .00  .50  .80   .95
    So item 2 is the one straddling the 80% line and must land in A.
    """
    sc = pd.DataFrame({
        "item_id": ["I1", "I2", "I3", "I4"],
        "store_id": ["TX_1"] * 4,
        "dept_id": ["FOODS_1"] * 4,
        "revenue": [50.0, 30.0, 15.0, 5.0],
    })
    out = add_abc_class(sc).set_index("item_id")
    assert out.loc["I1", "abc_class"] == "A"
    assert out.loc["I2", "abc_class"] == "A"   # crosses 80%, counted as A
    assert out.loc["I3", "abc_class"] == "B"
    assert out.loc["I4", "abc_class"] == "C"
    assert out["revenue_share"].sum() == pytest.approx(1.0)


def test_abc_is_calculated_per_store_and_department():
    """The same revenue can be an A in a small department and a C in a big one."""
    sc = pd.DataFrame({
        "item_id": ["BIG", "SMALL", "BIG2", "SMALL2"],
        "store_id": ["TX_1", "TX_1", "TX_2", "TX_2"],
        "dept_id": ["FOODS_1", "FOODS_2", "FOODS_1", "FOODS_2"],
        "revenue": [100.0, 100.0, 100.0, 100.0],
    })
    out = add_abc_class(sc)
    # each item is alone in its group, so each takes 100% and is an A
    assert (out["abc_class"] == "A").all()
    assert out["revenue_share"].eq(1.0).all()


def _trend_fact():
    """2 items. SOLID sold in both halves. FRESH sold only in the recent half."""
    rows = []
    for wk in range(1, 5):
        part = "prior" if wk <= 2 else "recent"
        rows.append(("SOLID", "TX_1", wk, 10 if part == "prior" else 5, 1, part))
        rows.append(("FRESH", "TX_1", wk, 0 if part == "prior" else 8, 1, part))
    return pd.DataFrame(rows, columns=["item_id", "store_id", "wm_yr_wk", "units", "listed", "trend_part"])


def test_trend_ratio_and_new_item_flag():
    sc = pd.DataFrame({"item_id": ["SOLID", "FRESH"], "store_id": ["TX_1", "TX_1"]})
    out = add_trend_ratio(_trend_fact(), sc).set_index("item_id")

    # SOLID: 10 recent / 20 prior = 0.5 -> shrinking
    assert out.loc["SOLID", "trend_ratio"] == pytest.approx(0.5)
    assert not out.loc["SOLID", "is_new"]

    # FRESH: nothing before, 16 now. No ratio exists; it is new, not shrinking.
    assert pd.isna(out.loc["FRESH", "trend_ratio"])
    assert out.loc["FRESH", "is_new"]
    assert not out.loc["FRESH", "is_dead"]


def test_dead_item_is_not_mistaken_for_new():
    fact = _trend_fact()
    fact.loc[fact["item_id"] == "FRESH", "units"] = 0    # sells nothing, ever
    sc = pd.DataFrame({"item_id": ["SOLID", "FRESH"], "store_id": ["TX_1", "TX_1"]})
    out = add_trend_ratio(fact, sc).set_index("item_id")
    assert out.loc["FRESH", "is_dead"] and not out.loc["FRESH", "is_new"]


def test_zero_streak_counts_only_listed_weeks():
    """GAP: sells, then 3 silent weeks on the shelf, then sells again -> streak 3.

    OFFSHELF: same silence, but the item was not stocked in those weeks, so
    those weeks are an absence and must not count. Its longest real run is 1.
    """
    rows = [
        ("GAP", "TX_1", 1, 5, 1), ("GAP", "TX_1", 2, 0, 1), ("GAP", "TX_1", 3, 0, 1),
        ("GAP", "TX_1", 4, 0, 1), ("GAP", "TX_1", 5, 7, 1),
        ("OFFSHELF", "TX_1", 1, 5, 1), ("OFFSHELF", "TX_1", 2, 0, 0), ("OFFSHELF", "TX_1", 3, 0, 0),
        ("OFFSHELF", "TX_1", 4, 0, 1), ("OFFSHELF", "TX_1", 5, 7, 1),
    ]
    fact = pd.DataFrame(rows, columns=["item_id", "store_id", "wm_yr_wk", "units", "listed"])
    sc = pd.DataFrame({"item_id": ["GAP", "OFFSHELF"], "store_id": ["TX_1", "TX_1"]})
    out = add_zero_streak(fact, sc).set_index("item_id")

    assert out.loc["GAP", "zero_streak"] == 3
    assert out.loc["OFFSHELF", "zero_streak"] == 1


def test_item_that_never_goes_quiet_gets_zero():
    rows = [("BUSY", "TX_1", wk, 5, 1) for wk in range(1, 5)]
    fact = pd.DataFrame(rows, columns=["item_id", "store_id", "wm_yr_wk", "units", "listed"])
    sc = pd.DataFrame({"item_id": ["BUSY"], "store_id": ["TX_1"]})
    out = add_zero_streak(fact, sc).set_index("item_id")
    assert out.loc["BUSY", "zero_streak"] == 0
