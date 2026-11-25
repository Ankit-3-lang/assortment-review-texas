"""
Milestone 2: build the scorecard — one row per item x store, analysis window only.

HOW TO USE THIS FILE
--------------------
The loading, saving and checking are already written. The four functions marked
TODO are yours: they hold the decisions from your Step 0 table. Fill them in one
at a time and run the script after each one.

Run:  python src/m2_scorecard.py

Output: data/processed/scorecard.parquet and data/processed/m2_checks.txt
"""

from pathlib import Path

import pandas as pd

# ---- Step 0 constants (your decisions live here, never inside functions) ----
A_CUTOFF = 0.80   # items making up the first 80% of department revenue are A
B_CUTOFF = 0.95   # the next 15% are B; the rest are C


def load_analysis_data(processed: Path):
    """Load the Milestone 1 tables and keep only analysis-window weeks.

    Returns (fact, dim_item) where fact has one row per item x store x week,
    with the trend_part column joined on so you can use it later.
    """
    fact = pd.read_parquet(processed / "fact_item_store_week.parquet")
    dim_item = pd.read_parquet(processed / "dim_item.parquet")
    dim_week = pd.read_parquet(processed / "dim_week.parquet")

    fact = fact.merge(dim_week[["wm_yr_wk", "window", "trend_part"]], on="wm_yr_wk")
    fact = fact[fact["window"] == "analysis"].copy()
    fact = fact.merge(dim_item[["item_id", "dept_id"]], on="item_id")
    assert fact["wm_yr_wk"].nunique() == 52, "expected 52 analysis weeks"
    return fact, dim_item


def add_base_metrics(fact: pd.DataFrame) -> pd.DataFrame:
    """Collapse the weekly fact table into one row per item x store.

    Each item x store has up to 52 weekly rows. We turn those into a single
    row of totals and rates. Everything here is arithmetic on the analysis
    window only — load_analysis_data already filtered to those weeks.
    """
    scorecard = (
        fact.groupby(["item_id", "store_id", "dept_id"], as_index=False)
        .agg(
            units=("units", "sum"),
            revenue=("revenue", "sum"),
            # listed is 0 or 1, so summing it counts the weeks on the shelf
            weeks_listed=("listed", "sum"),
            # count the weeks where at least one unit sold
            weeks_with_sales=("units", lambda s: int((s > 0).sum())),
        )
    )

    # Velocity = units per week ON THE SHELF, not per calendar week. An item
    # stocked for 20 weeks is judged on those 20 weeks, not punished for the
    # 32 weeks customers could not buy it.
    #
    # An item never listed in the analysis window has weeks_listed == 0, which
    # would make this 0/0. We set its velocity to 0.0 rather than leaving NaN.
    # It cannot be wrongly flagged for removal later: the slow-seller rule
    # requires at least 26 listed weeks, which this item fails by definition.
    scorecard["velocity"] = (
        scorecard["units"].div(scorecard["weeks_listed"]).fillna(0.0)
    )
    scorecard.loc[scorecard["weeks_listed"] == 0, "velocity"] = 0.0

    return scorecard


def add_abc_class(scorecard: pd.DataFrame) -> pd.DataFrame:
    """Label every item A, B or C by how much revenue it brings in.

    A = the items making up the first 80% of revenue (the ones that matter)
    B = the next 15%
    C = the last 5% (the long tail)

    Your row 3 decision: this is calculated INSIDE each store x department,
    never across the whole store, because those are the items that share
    shelf space.

    Boundary rule: the one item whose running total crosses 80% is counted
    as an A. The cutoff falls in the middle of an item, and including it is
    the usual retail convention — a borderline item gets the safer label.
    """
    # Sort biggest seller first inside each group. item_id breaks ties so the
    # result is identical every time we run it.
    scorecard = scorecard.sort_values(
        ["store_id", "dept_id", "revenue", "item_id"], ascending=[True, True, False, True]
    ).reset_index(drop=True)

    group = scorecard.groupby(["store_id", "dept_id"])

    # Each item's slice of its department's revenue. transform("sum") repeats
    # the group total on every row of that group, so the division lines up.
    dept_revenue = group["revenue"].transform("sum")
    scorecard["revenue_share"] = scorecard["revenue"].div(dept_revenue).fillna(0.0)

    # Running total down the sorted list: 0.42, 0.68, 0.81, 0.89 ...
    scorecard["cum_share"] = group["revenue_share"].cumsum()

    # The running total BEFORE this item is added. An item is an A if the
    # list had not yet reached 80% when we got to it — that is what puts the
    # item straddling the line into A rather than B.
    #
    # Rounded to 9 decimals first. Adding up fractions in a computer leaves
    # tiny errors: a total that should be exactly 0.80 can come out as
    # 0.79999999999999993, which would sneak past a "< 0.80" test and put the
    # item in the wrong class. Nine decimals is far finer than any real
    # revenue share, so rounding cannot change a genuine answer.
    share_before = (scorecard["cum_share"] - scorecard["revenue_share"]).round(9)
    scorecard["abc_class"] = "C"
    scorecard.loc[share_before < B_CUTOFF, "abc_class"] = "B"
    scorecard.loc[share_before < A_CUTOFF, "abc_class"] = "A"

    return scorecard

def add_trend_ratio(fact: pd.DataFrame, scorecard: pd.DataFrame) -> pd.DataFrame:
    """Is the item growing or shrinking? Compare its last 13 weeks with the 13 before.

    trend_ratio above 1 = growing, below 1 = shrinking.

    Your row 4 exception: an item that sold nothing in the prior 13 weeks has
    no baseline to compare against. Dividing by zero would be meaningless, so
    we leave trend_ratio empty and flag it separately:

        is_new   = sold nothing before, sells something now -> treat as new, never remove
        is_dead  = sold nothing in either half             -> genuinely not selling

    Milestone 3 uses these two flags instead of trying to read a ratio that
    does not exist.
    """
    halves = fact[fact["trend_part"].notna()]
    # One row per item x store, with a column of units for each half.
    units = (
        halves.pivot_table(
            index=["item_id", "store_id"], columns="trend_part",
            values="units", aggfunc="sum", fill_value=0,
        )
        .rename(columns={"recent": "units_recent", "prior": "units_prior"})
        .reset_index()
    )
    units.columns.name = None

    scorecard = scorecard.merge(units, on=["item_id", "store_id"], how="left", validate="one_to_one")
    scorecard[["units_recent", "units_prior"]] = scorecard[["units_recent", "units_prior"]].fillna(0)

    has_baseline = scorecard["units_prior"] > 0
    # .where() keeps the division only where the baseline exists, NaN elsewhere.
    scorecard["trend_ratio"] = (
        scorecard["units_recent"].div(scorecard["units_prior"]).where(has_baseline)
    )
    scorecard["is_new"] = (~has_baseline) & (scorecard["units_recent"] > 0)
    scorecard["is_dead"] = (~has_baseline) & (scorecard["units_recent"] == 0)

    return scorecard

def add_zero_streak(fact: pd.DataFrame, scorecard: pd.DataFrame) -> pd.DataFrame:
    """Longest run of weeks that sold nothing WHILE THE ITEM WAS ON THE SHELF.

    This is the out-of-stock detector. An item that sold steadily and then went
    quiet for 4+ weeks in a row, while still being stocked, was probably missing
    from the shelf rather than unwanted. Milestone 3 sends those to "check stock"
    instead of removing them.

    A week when the item was NOT listed does not count as a zero-sales week —
    it is an absence, not a sales problem — and it breaks the run.
    """
    f = fact.sort_values(["item_id", "store_id", "wm_yr_wk"]).copy()

    # The thing we are looking for: a silent week on a stocked shelf.
    f["quiet"] = (f["units"] == 0) & (f["listed"] == 1)

    # Give every unbroken run of same-value weeks its own id. The value flips
    # whenever "quiet" changes, and cumsum turns each flip into a new number.
    # Inside one item x store, True True False True becomes blocks 1 1 2 3.
    changed = f["quiet"] != f.groupby(["item_id", "store_id"])["quiet"].shift()
    f["block"] = changed.cumsum()

    # Measure only the quiet blocks, then keep each item's longest one.
    quiet_runs = f[f["quiet"]].groupby(["item_id", "store_id", "block"]).size()
    longest = (
        quiet_runs.groupby(["item_id", "store_id"]).max().rename("zero_streak").reset_index()
    )

    scorecard = scorecard.merge(longest, on=["item_id", "store_id"], how="left", validate="one_to_one")
    # No quiet weeks at all means a streak of zero.
    scorecard["zero_streak"] = scorecard["zero_streak"].fillna(0).astype(int)

    return scorecard

def run_checks(scorecard: pd.DataFrame, fact: pd.DataFrame) -> list:
    """The four checks from the plan. Do not weaken these to make them pass."""
    checks = []

    n_expected = fact.groupby(["item_id", "store_id"]).ngroups
    assert len(scorecard) == n_expected, (
        f"scorecard has {len(scorecard)} rows, expected {n_expected} item x store pairs"
    )
    checks.append(f"Scorecard rows: {len(scorecard):,} item x store pairs")

    # 1. revenue shares sum to 100% in every store x department
    sums = scorecard.groupby(["store_id", "dept_id"])["revenue_share"].sum()
    off = sums[(sums - 1).abs() > 1e-6]
    assert off.empty, f"revenue shares do not sum to 1 in:\n{off}"
    checks.append(f"Revenue shares sum to 100% in all {len(sums)} store x dept groups")

    # 2. A items are a minority of the item count
    mix = (
        scorecard.groupby(["store_id", "dept_id"])["abc_class"]
        .value_counts(normalize=True).unstack(fill_value=0).round(3)
    )
    assert (mix.get("A", pd.Series(dtype=float)) < 0.5).all(), (
        "A items are more than half the items in some group — check the sort order"
    )
    checks.append("Share of items in each class by store x dept:\n" + mix.to_string())

    # 3. velocity is always a real, finite number
    import numpy as np
    assert np.isfinite(scorecard["velocity"]).all(), "velocity has inf or NaN values"
    checks.append(
        f"Velocity range: {scorecard['velocity'].min():.2f} to "
        f"{scorecard['velocity'].max():.2f} units per listed week"
    )

    # 4. weeks_listed never exceeds the window
    assert scorecard["weeks_listed"].max() <= 52, "weeks_listed above 52 — check the join"
    checks.append(f"Max weeks_listed: {int(scorecard['weeks_listed'].max())} (limit 52)")

    checks.append(
        "Revenue by class:\n"
        + scorecard.groupby("abc_class")["revenue"].agg(["count", "sum"]).round(0).to_string()
    )
    return checks


def main():
    processed = Path("data/processed")
    fact, _ = load_analysis_data(processed)

    scorecard = add_base_metrics(fact)
    scorecard = add_abc_class(scorecard)
    scorecard = add_trend_ratio(fact, scorecard)
    scorecard = add_zero_streak(fact, scorecard)

    checks = run_checks(scorecard, fact)
    scorecard.to_parquet(processed / "scorecard.parquet", index=False)
    (processed / "m2_checks.txt").write_text("\n".join(checks) + "\nALL CHECKS PASSED\n")

    print("\n".join(checks))
    print("\nALL CHECKS PASSED. Saved to", processed / "scorecard.parquet")


if __name__ == "__main__":
    main()
