"""
Milestone 1: load the M5 files, keep the Texas FOODS items, and reshape the
daily sales into one row per item x store x week.

Run from the project folder:
    python src/m1_load_reshape.py

Inputs  (data/raw/):        sales_train_evaluation.csv, calendar.csv, sell_prices.csv
Outputs (data/processed/):
    dim_item.parquet              one row per item
    dim_week.parquet              one row per COMPLETE Walmart week, with window labels
    fact_item_store_week.parquet  one row per item x store x complete week
    m1_checks.txt                 every check result (send this to Claude)

The script stops with an error if any check fails, so a bad table can never
reach Milestone 2.
"""

import argparse
from pathlib import Path

import pandas as pd

# ---- Step 0 decisions (change here only, never inside the functions) --------
STORES = ["TX_1", "TX_2", "TX_3"]
CATEGORY = "FOODS"
CHECK_WEEKS = 13      # final weeks kept aside to test recommendations
ANALYSIS_WEEKS = 52   # weeks used to make recommendations
TREND_WEEKS = 13      # recent vs prior comparison inside the analysis window


def load_raw(raw_dir: Path):
    """Read the three M5 files, keeping only the Texas stores while reading.

    The files are read in chunks and filtered as they load, so the full
    30,490-row sales file and 6.8-million-row price file never sit in memory
    at once. Daily units are stored as int32 (the largest daily value in M5
    is far below its limit) to save memory.
    """
    header = pd.read_csv(raw_dir / "sales_train_evaluation.csv", nrows=0).columns
    day_dtypes = {c: "int32" for c in header if c.startswith("d_")}
    sales = pd.concat(
        chunk[chunk["store_id"].isin(STORES)]
        for chunk in pd.read_csv(
            raw_dir / "sales_train_evaluation.csv", dtype=day_dtypes, chunksize=2000
        )
    ).reset_index(drop=True)

    calendar = pd.read_csv(
        raw_dir / "calendar.csv", usecols=["date", "wm_yr_wk", "d"], parse_dates=["date"]
    )

    prices = pd.concat(
        chunk[chunk["store_id"].isin(STORES)]
        for chunk in pd.read_csv(
            raw_dir / "sell_prices.csv", dtype={"wm_yr_wk": "int64"}, chunksize=1_000_000
        )
    ).reset_index(drop=True)
    return sales, calendar, prices


def build_tables(sales: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame):
    """Return dim_item, dim_week, fact table and a list of check messages.

    Every check is an assert: if the data is not what we expect, we stop here
    instead of producing wrong numbers later.
    """
    checks = []
    day_cols = [c for c in sales.columns if c.startswith("d_")]

    # 1. Keep only the Texas stores and the FOODS category -------------------
    tx = sales[sales["store_id"].isin(STORES) & (sales["cat_id"] == CATEGORY)].copy()
    n_items = tx["item_id"].nunique()
    assert len(tx) == n_items * len(STORES), "every item should appear once in every store"
    assert not tx.duplicated(["item_id", "store_id"]).any(), "duplicate item x store rows"
    checks.append(f"Filtered rows: {len(tx):,} = {n_items:,} items x {len(STORES)} stores")

    raw_total_units = int(tx[day_cols].to_numpy().sum())
    checks.append(f"Total units in raw file (these rows): {raw_total_units:,}")

    # 2. Reshape wide -> long: one row per item x store x day ----------------
    # Only item_id and store_id are carried along (department lives in dim_item),
    # which keeps memory low: the real data becomes about 8.4 million daily rows.
    long = tx.melt(
        id_vars=["item_id", "store_id"],
        value_vars=day_cols,
        var_name="d",
        value_name="units",
    )
    assert calendar["d"].is_unique, "calendar.csv has a repeated day"
    day_to_week = dict(zip(calendar["d"], calendar["wm_yr_wk"]))
    long["wm_yr_wk"] = long["d"].map(day_to_week)
    assert long["wm_yr_wk"].notna().all(), "some days have no week in calendar.csv"
    assert int(long["units"].sum()) == raw_total_units, "units changed during the reshape"
    assert (long["units"] >= 0).all(), "negative units found"
    checks.append("Reshape check passed: long-format units equal raw units exactly")

    # 3. Keep only complete weeks (7 days) -----------------------------------
    # Walmart weeks run Saturday-Friday. The data ends on a Sunday, so the last
    # week has only 2 days. Keeping it would make that week look like a crash
    # in sales and would distort the check window.
    days_per_week = calendar[calendar["d"].isin(day_cols)].groupby("wm_yr_wk").size()
    complete_weeks = days_per_week[days_per_week == 7].index
    partial_weeks = days_per_week[days_per_week < 7]
    checks.append(
        f"Weeks in data: {len(days_per_week)}; complete: {len(complete_weeks)}; "
        f"partial dropped: { {int(k): int(v) for k, v in partial_weeks.items()} } (week id: days)"
    )

    # 4. Roll days up to weeks -----------------------------------------------
    weekly = long.groupby(["item_id", "store_id", "wm_yr_wk"], as_index=False)["units"].sum()
    dropped_units = int(weekly.loc[~weekly["wm_yr_wk"].isin(complete_weeks), "units"].sum())
    weekly = weekly[weekly["wm_yr_wk"].isin(complete_weeks)]

    # 5. Join weekly prices; no price row = item not on the shelf that week --
    p = prices[prices["store_id"].isin(STORES) & prices["item_id"].isin(tx["item_id"])]
    assert not p.duplicated(["store_id", "item_id", "wm_yr_wk"]).any(), "duplicate price rows"
    fact = weekly.merge(p, on=["store_id", "item_id", "wm_yr_wk"], how="left", validate="one_to_one")
    fact["listed"] = fact["sell_price"].notna().astype("int8")
    fact["revenue"] = (fact["units"] * fact["sell_price"]).fillna(0.0)
    assert (fact["sell_price"].dropna() > 0).all(), "zero or negative prices found"

    problem = fact[(fact["listed"] == 0) & (fact["units"] > 0)]
    checks.append(f"Rows with sales but no price (should be 0): {len(problem)}")
    assert problem.empty, (
        f"{len(problem)} item-weeks have sales but no price. Do not continue; send Claude "
        f"this message. First rows:\n{problem.head().to_string()}"
    )

    # 6. Final shape and reconciliation checks -------------------------------
    expected_rows = n_items * len(STORES) * len(complete_weeks)
    assert len(fact) == expected_rows, f"expected {expected_rows} rows, got {len(fact)}"
    assert not fact.duplicated(["item_id", "store_id", "wm_yr_wk"]).any(), "duplicate keys"
    assert int(fact["units"].sum()) + dropped_units == raw_total_units, "units do not reconcile"
    checks.append(
        f"Fact rows: {len(fact):,} = {n_items:,} items x {len(STORES)} stores x "
        f"{len(complete_weeks)} weeks"
    )
    checks.append(
        f"Units reconcile: {int(fact['units'].sum()):,} kept + {dropped_units:,} in partial "
        f"week = {raw_total_units:,} raw"
    )

    # 7. Week table with the Step 0 windows ----------------------------------
    dim_week = (
        calendar[calendar["wm_yr_wk"].isin(complete_weeks)]
        .groupby("wm_yr_wk", as_index=False)["date"].min()
        .rename(columns={"date": "week_start"})
        .sort_values("wm_yr_wk")
        .reset_index(drop=True)
    )
    n_weeks = len(dim_week)
    assert n_weeks >= CHECK_WEEKS + ANALYSIS_WEEKS, "not enough weeks for the windows"
    dim_week["week_index"] = range(n_weeks)
    check_start = n_weeks - CHECK_WEEKS
    analysis_start = check_start - ANALYSIS_WEEKS
    dim_week["window"] = "older"
    dim_week.loc[dim_week["week_index"] >= analysis_start, "window"] = "analysis"
    dim_week.loc[dim_week["week_index"] >= check_start, "window"] = "check"
    # trend halves live inside the analysis window only
    dim_week["trend_part"] = pd.NA
    recent_start = check_start - TREND_WEEKS
    prior_start = recent_start - TREND_WEEKS
    dim_week.loc[dim_week["week_index"].between(prior_start, recent_start - 1), "trend_part"] = "prior"
    dim_week.loc[dim_week["week_index"].between(recent_start, check_start - 1), "trend_part"] = "recent"

    counts = dim_week["window"].value_counts()
    assert counts.get("analysis") == ANALYSIS_WEEKS and counts.get("check") == CHECK_WEEKS
    for w in ["analysis", "check"]:
        span = dim_week[dim_week["window"] == w]["week_start"]
        checks.append(
            f"{w.title()} window: {counts[w]} weeks, {span.min():%Y-%m-%d} to week starting {span.max():%Y-%m-%d}"
        )

    # 8. Item table -----------------------------------------------------------
    dim_item = tx[["item_id", "dept_id", "cat_id"]].drop_duplicates().reset_index(drop=True)
    assert dim_item["item_id"].is_unique, "an item belongs to more than one department"
    checks.append(f"Items per department: {dim_item['dept_id'].value_counts().sort_index().to_dict()}")

    listed_share = fact.merge(dim_week[["wm_yr_wk", "window"]], on="wm_yr_wk")
    listed_share = listed_share[listed_share["window"] == "analysis"].groupby("store_id")["listed"].mean()
    checks.append(f"Share of item-weeks on the shelf in the analysis window: {listed_share.round(3).to_dict()}")

    fact = fact[["item_id", "store_id", "wm_yr_wk", "units", "sell_price", "revenue", "listed"]]
    return dim_item, dim_week, fact, checks


def main():
    parser = argparse.ArgumentParser(description="Milestone 1: load and reshape M5 data")
    parser.add_argument("--raw", default="data/raw", type=Path)
    parser.add_argument("--out", default="data/processed", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sales, calendar, prices = load_raw(args.raw)
    dim_item, dim_week, fact, checks = build_tables(sales, calendar, prices)

    dim_item.to_parquet(args.out / "dim_item.parquet", index=False)
    dim_week.to_parquet(args.out / "dim_week.parquet", index=False)
    fact.to_parquet(args.out / "fact_item_store_week.parquet", index=False)
    (args.out / "m1_checks.txt").write_text("\n".join(checks) + "\nALL CHECKS PASSED\n")

    print("\n".join(checks))
    print("ALL CHECKS PASSED. Files saved to", args.out)


if __name__ == "__main__":
    main()
