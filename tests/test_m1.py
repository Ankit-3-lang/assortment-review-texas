"""
Tests for Milestone 1, run on a tiny fake dataset with the same columns as M5.
Run from the project folder:  pytest -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m1_load_reshape import build_tables  # noqa: E402

N_WEEKS = 70          # complete weeks in the fake data (needs at least 52 + 13)
EXTRA_DAYS = 2        # a partial final week, like the real data


def make_fake_m5(seed=0):
    rng = np.random.default_rng(seed)
    n_days = N_WEEKS * 7 + EXTRA_DAYS
    day_cols = [f"d_{i}" for i in range(1, n_days + 1)]
    dates = pd.date_range("2011-01-29", periods=n_days, freq="D")  # a Saturday, like M5
    week_ids = [11101 + i // 7 for i in range(n_days)]
    calendar = pd.DataFrame({"date": dates, "wm_yr_wk": week_ids, "d": day_cols})

    rows = []
    items = [("FOODS_1_001", "FOODS_1", "FOODS"), ("FOODS_2_001", "FOODS_2", "FOODS"),
             ("HOBBIES_1_001", "HOBBIES_1", "HOBBIES")]
    for store, state in [("TX_1", "TX"), ("TX_2", "TX"), ("TX_3", "TX"), ("CA_1", "CA")]:
        for item, dept, cat in items:
            rows.append({"id": f"{item}_{store}_evaluation", "item_id": item, "dept_id": dept,
                         "cat_id": cat, "store_id": store, "state_id": state})
    sales = pd.DataFrame(rows)
    units = rng.integers(0, 5, size=(len(sales), n_days))
    sales = pd.concat([sales, pd.DataFrame(units, columns=day_cols)], axis=1)

    # FOODS_2_001 is not on the shelf in TX_2 for its first 10 weeks: no price, no sales
    mask = (sales["item_id"] == "FOODS_2_001") & (sales["store_id"] == "TX_2")
    sales.loc[mask, day_cols[: 10 * 7]] = 0

    price_rows = []
    for _, r in sales[["store_id", "item_id"]].iterrows():
        for wk in sorted(set(week_ids)):
            if r.item_id == "FOODS_2_001" and r.store_id == "TX_2" and wk < 11101 + 10:
                continue
            price_rows.append({"store_id": r.store_id, "item_id": r.item_id,
                               "wm_yr_wk": wk, "sell_price": 2.5})
    prices = pd.DataFrame(price_rows)
    return sales, calendar, prices, day_cols


def test_filter_reshape_and_reconcile():
    sales, calendar, prices, day_cols = make_fake_m5()
    dim_item, dim_week, fact, checks = build_tables(sales, calendar, prices)

    # only Texas FOODS kept: 2 items x 3 stores x 70 complete weeks
    assert set(fact["store_id"]) == {"TX_1", "TX_2", "TX_3"}
    assert set(dim_item["item_id"]) == {"FOODS_1_001", "FOODS_2_001"}
    assert len(fact) == 2 * 3 * N_WEEKS

    # the 2-day partial week is dropped
    assert fact["wm_yr_wk"].nunique() == N_WEEKS
    assert fact["wm_yr_wk"].max() == 11101 + N_WEEKS - 1

    # weekly units equal the sum of the 7 daily values
    tx = sales[sales["store_id"].str.startswith("TX") & (sales["cat_id"] == "FOODS")]
    first = tx[(tx["item_id"] == "FOODS_1_001") & (tx["store_id"] == "TX_1")]
    expected_week1 = int(first[day_cols[:7]].to_numpy().sum())
    got = fact.query("item_id == 'FOODS_1_001' and store_id == 'TX_1' and wm_yr_wk == 11101")
    assert int(got["units"].iloc[0]) == expected_week1


def test_listed_flag_and_revenue():
    sales, calendar, prices, _ = make_fake_m5()
    _, _, fact, _ = build_tables(sales, calendar, prices)
    off_shelf = fact.query("item_id == 'FOODS_2_001' and store_id == 'TX_2' and wm_yr_wk < 11111")
    assert (off_shelf["listed"] == 0).all() and (off_shelf["revenue"] == 0).all()
    on_shelf = fact[fact["listed"] == 1]
    assert np.allclose(on_shelf["revenue"], on_shelf["units"] * on_shelf["sell_price"])


def test_windows():
    sales, calendar, prices, _ = make_fake_m5()
    _, dim_week, _, _ = build_tables(sales, calendar, prices)
    counts = dim_week["window"].value_counts()
    assert counts["check"] == 13 and counts["analysis"] == 52
    # check window is the last 13 weeks; trend halves sit inside the analysis window
    assert (dim_week.tail(13)["window"] == "check").all()
    assert set(dim_week.loc[dim_week["trend_part"].notna(), "window"]) == {"analysis"}
    assert (dim_week["trend_part"] == "recent").sum() == 13
    assert (dim_week["trend_part"] == "prior").sum() == 13


def test_stops_on_sales_without_price():
    sales, calendar, prices, _ = make_fake_m5()
    # remove one price row where the item did sell: the script must refuse to continue
    drop = prices.query("item_id == 'FOODS_1_001' and store_id == 'TX_1' and wm_yr_wk == 11105").index
    with pytest.raises(AssertionError):
        build_tables(sales, calendar, prices.drop(drop))
