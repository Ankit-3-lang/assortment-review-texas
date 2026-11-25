"""
Milestone 3: flag removal candidates and stock-out suspects.

YOURS TO WRITE. The loading and the checks are done; the two functions marked
TODO hold your Step 0 rules. Everything you need is already a column on the
scorecard — this is boolean logic, not pandas mechanics.

Run:  python src/m3_removals.py
Output: data/processed/removals.parquet and data/processed/m3_checks.txt
"""

from pathlib import Path

import pandas as pd

# ---- Step 0 constants ------------------------------------------------------
SLOW_PERCENTILE = 0.20   # bottom 20% of velocity inside each store x dept
MIN_WEEKS_LISTED = 26    # an item needs a fair chance before we judge it
STOCKOUT_STREAK = 4      # 4+ silent weeks while stocked = suspect a stock-out
PROTECTED_TOP_N = 3      # R1: a department's top 3 by revenue are never removed


def load_scorecard(processed: Path) -> pd.DataFrame:
    """Load Milestone 2's scorecard and add the velocity cutoff for each group."""
    sc = pd.read_parquet(processed / "scorecard.parquet")
    # The 20th-percentile velocity of this item's own store x department,
    # repeated on every row so you can compare each item against it directly.
    sc["slow_cutoff"] = sc.groupby(["store_id", "dept_id"])["velocity"].transform(
        lambda s: s.quantile(SLOW_PERCENTILE)
    )
    # R1: rank by revenue inside each store x dept. rank 1 = biggest seller.
    sc["revenue_rank"] = sc.groupby(["store_id", "dept_id"])["revenue"].rank(
        ascending=False, method="first"
    )
    return sc


def flag_actions(sc: pd.DataFrame) -> pd.DataFrame:
    """Give every item x store one of three actions: remove, check stock, keep.

    THE FOUR REMOVAL CONDITIONS (all must be true)
        1. C class            — bottom 5% of its department's revenue
        2. slow               — velocity at or below its group's 20th percentile
        3. not growing        — see below
        4. had a fair chance  — listed at least MIN_WEEKS_LISTED weeks

    "NOT GROWING" has three cases, because some items have no baseline:
        - normal item   -> trend_ratio <= 1 means flat or shrinking
        - is_new        -> sold nothing before, selling now. NEVER removed.
        - is_dead       -> sold nothing in either half. Definitely not growing.

    WHICH RULE WINS WHEN BOTH FIRE
        An item can look removable AND have a long silent run. A silent run
        usually means a stock-out, and removing an item that was simply missing
        from the shelf is an expensive mistake — so "check stock" normally wins.
        EXCEPT for items that sold nothing at all. A stock-out is a GAP in an
        item that otherwise sells; if it never sold, there is no gap to explain,
        only an item nobody wants. Those are removed.
    """
    sc = sc.copy()

    # --- the four conditions, each its own true/false column ---------------
    is_c_class = sc["abc_class"] == "C"
    is_slow = sc["velocity"] <= sc["slow_cutoff"]
    had_fair_chance = sc["weeks_listed"] >= MIN_WEEKS_LISTED

    # trend_ratio is empty for items with no baseline, and comparing an empty
    # value gives False — which is what we want for a new item, but NOT for a
    # dead one. So dead items are added back in explicitly.
    not_growing = (sc["trend_ratio"] <= 1) | sc["is_dead"]

    meets_removal_rule = is_c_class & is_slow & not_growing & had_fair_chance & ~sc["is_new"]

    # --- the stock-out exception -------------------------------------------
    long_silence = sc["zero_streak"] >= STOCKOUT_STREAK
    sold_something = sc["units"] > 0
    # Only an item that sold SOMETHING can have been interrupted.
    looks_like_stockout = long_silence & sold_something

    # --- assign, most specific last so it wins ------------------------------
    sc["action"] = "keep"
    sc.loc[meets_removal_rule, "action"] = "remove"
    sc.loc[meets_removal_rule & looks_like_stockout, "action"] = "check stock"

    return sc

def apply_protected_rule(sc: pd.DataFrame) -> pd.DataFrame:
    """R1: a department's top PROTECTED_TOP_N items by revenue are never removed.

    Customers notice when their favourite disappears, and the cost of losing
    them outweighs whatever the shelf slot would earn from something else.
    This is the rule that exists because a person knows something the data
    does not — which is the whole point of reviewing a recommendation rather
    than executing it.
    """
    sc = sc.copy()
    sc["rule_applied"] = ""

    is_protected = sc["revenue_rank"] <= PROTECTED_TOP_N
    was_flagged = sc["action"].isin(["remove", "check stock"])
    overruled = is_protected & was_flagged

    sc.loc[overruled, "rule_applied"] = f"R1: top {PROTECTED_TOP_N} in department, never removed"
    sc.loc[overruled, "action"] = "keep"

    return sc

def run_checks(sc: pd.DataFrame) -> list:
    checks = []
    assert set(sc["action"]) <= {"remove", "check stock", "keep"}, "unexpected action value"

    counts = sc.groupby(["store_id", "action"]).size().unstack(fill_value=0)
    checks.append("Actions by store:\n" + counts.to_string())

    removals = sc[sc["action"] == "remove"]
    assert (removals["abc_class"] == "C").all(), "a non-C item was flagged for removal"
    assert (removals["weeks_listed"] >= MIN_WEEKS_LISTED).all(), "removed an item with too few listed weeks"
    assert not removals["is_new"].any(), "a new item was flagged for removal"
    assert (removals["revenue_rank"] > PROTECTED_TOP_N).all(), "a protected top item was flagged"
    # A long silent run means "check stock", not "remove" — unless the item never
    # sold at all. A stock-out is a gap in an item that otherwise sells; an item
    # with zero units has no gap to explain (decision: never-sold items are removed).
    silent_removals = removals[removals["zero_streak"] >= STOCKOUT_STREAK]
    assert (silent_removals["units"] == 0).all(), (
        "an item that sold something and had a long silent run was removed instead of sent to check stock"
    )
    checks.append(f"Removal candidates: {len(removals):,} ({len(removals)/len(sc):.1%} of all item x store rows)")
    checks.append(f"  of which never sold in 52 weeks (removed despite silent run): {len(silent_removals)}")

    overridden = sc[sc["rule_applied"].fillna("") != ""]
    checks.append(f"Rows where a rule overrode the data: {len(overridden)}")
    if len(overridden):
        checks.append(overridden["rule_applied"].value_counts().to_string())

    share = removals.groupby("store_id").size() / sc.groupby("store_id").size()
    checks.append("Removal candidates as a share of each store's items:\n" + share.round(3).to_string())
    checks.append(
        "Revenue at risk: $" + f"{removals['revenue'].sum():,.0f}"
        + f" of ${sc['revenue'].sum():,.0f} total ({removals['revenue'].sum()/sc['revenue'].sum():.2%})"
    )
    return checks


def main():
    processed = Path("data/processed")
    sc = load_scorecard(processed)
    sc = flag_actions(sc)
    sc = apply_protected_rule(sc)

    checks = run_checks(sc)
    sc.to_parquet(processed / "removals.parquet", index=False)
    (processed / "m3_checks.txt").write_text("\n".join(checks) + "\nALL CHECKS PASSED\n")
    print("\n".join(checks))
    print("\nALL CHECKS PASSED. Saved to", processed / "removals.parquet")


if __name__ == "__main__":
    main()
