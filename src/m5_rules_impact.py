"""
Milestones 5 and 6: apply the business rules, then size the impact honestly.

Milestone 5 is the part of this project that is NOT analysis. Every rule here
exists because a person knows something the sales data does not: that a client
will not accept expensive items, or that route drivers can only reset so many
slots in one visit. Each override is recorded with its reason, so the final
table shows exactly where judgment overruled the numbers.

Milestone 6 then turns the surviving swaps into an annual figure, with every
assumption written down beside it.

Run:  python src/m5_rules_impact.py
Output: data/processed/final_recommendations.parquet
        data/processed/impact_summary.txt
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ---- Step 0 constants ------------------------------------------------------
PRICE_CEILING_STORE = "TX_2"        # R3 applies to this store only
PRICE_CEILING_PERCENTILE = 0.75     # no additions above this price in its dept
CHANGE_CAP_PCT = 0.05               # R2: at most 5% of a store's items per cycle
IMPACT_HAIRCUT = 0.50               # count only half the estimated gain


def load_inputs(processed: Path):
    swaps = pd.read_parquet(processed / "recommendations.parquet")
    sc = pd.read_parquet(processed / "removals.parquet")
    assert "add_item_price" in swaps.columns, "re-run milestone 4 to add add_item_price"
    swaps = swaps.copy()
    swaps["rule_applied"] = ""
    return swaps, sc


def apply_price_ceiling(swaps: pd.DataFrame, sc: pd.DataFrame) -> pd.DataFrame:
    """R3: TX_2's client will not take expensive items.

    Stands in for a real account restriction — a workplace that wants its
    break room stocked at low price points. The sales data cannot see this
    rule, which is exactly why a person has to apply it.

    A rejected addition does not cancel the removal. The slow item still comes
    off; the slot simply has no named replacement, so the swap becomes a free
    slot like any other.
    """
    swaps = swaps.copy()

    # The price ceiling for each department, worked out from what that store
    # actually sells. Items with no sales have no price and are left out of
    # the percentile so they cannot drag it around.
    prices = sc["revenue"].div(sc["units"]).replace([np.inf, -np.inf], np.nan)
    store_prices = sc.assign(price=prices)
    store_prices = store_prices[store_prices["store_id"] == PRICE_CEILING_STORE]
    ceiling = store_prices.groupby("dept_id")["price"].quantile(PRICE_CEILING_PERCENTILE)

    in_scope = (swaps["store_id"] == PRICE_CEILING_STORE) & (swaps["swap_type"] == "paired")
    limit = swaps["dept_id"].map(ceiling)
    too_expensive = in_scope & (swaps["add_item_price"] > limit)

    swaps.loc[too_expensive, "rule_applied"] = (
        f"R3: above {PRICE_CEILING_PERCENTILE:.0%} price ceiling in {PRICE_CEILING_STORE}"
    )
    # the addition is cancelled; the removal stands
    swaps.loc[too_expensive, "swap_type"] = "free slot"
    swaps.loc[too_expensive, "weekly_delta"] = -swaps.loc[too_expensive, "removed_weekly_revenue"]
    swaps.loc[too_expensive, ["add_item", "candidate_type", "source_store"]] = None
    swaps.loc[too_expensive, ["expected_weekly_revenue", "add_item_price"]] = [0.0, np.nan]

    return swaps


def apply_change_cap(swaps: pd.DataFrame, sc: pd.DataFrame) -> pd.DataFrame:
    """R2: route drivers can only reset so many slots in one visit.

    Each row here is one slot being changed. If a store has more changes than
    the cap allows, keep the ones worth most per week and defer the rest to a
    later cycle — your Step 0 decision.
    """
    swaps = swaps.copy()
    swaps["deferred"] = False

    items_per_store = sc.groupby("store_id").size()
    for store, group in swaps.groupby("store_id"):
        cap = int(items_per_store[store] * CHANGE_CAP_PCT)
        if len(group) <= cap:
            continue
        keep = group.sort_values("weekly_delta", ascending=False).head(cap).index
        defer = group.index.difference(keep)
        swaps.loc[defer, "deferred"] = True
        swaps.loc[defer, "rule_applied"] = f"R2: beyond the {CHANGE_CAP_PCT:.0%} change cap, deferred"

    return swaps


def estimate_impact(swaps: pd.DataFrame, sc: pd.DataFrame) -> tuple:
    """Turn the surviving swaps into one annual number, plus its assumptions.

    Only paired swaps are counted. A free slot removes a weak item and returns
    the space to the department's existing top sellers — a real gain, but one
    this data cannot size, so it is reported separately and counted as zero.
    """
    live = swaps[~swaps["deferred"]]
    paired = live[live["swap_type"] == "paired"]
    free = live[live["swap_type"] == "free slot"]

    gross_annual = paired["weekly_delta"].sum() * 52
    net_annual = gross_annual * IMPACT_HAIRCUT
    total_revenue = sc["revenue"].sum()

    lines = [
        "IMPACT ESTIMATE",
        "=" * 70,
        f"Paired swaps counted:            {len(paired)}",
        f"Free slots (no replacement):     {len(free)}",
        f"Deferred by the change cap:      {int(swaps['deferred'].sum())}",
        "",
        f"Gross annual revenue change:     ${gross_annual:,.0f}",
        f"After the {IMPACT_HAIRCUT:.0%} haircut:            ${net_annual:,.0f}",
        f"As a share of category revenue:  {net_annual / total_revenue:.2%}"
        f"  (of ${total_revenue:,.0f})",
        "",
        "NOT THE FINAL NUMBER. This is the estimate as the rules produced it,",
        "before the recommendations were tested. Milestone 7 shows that some of",
        "these removals were wrong, and m6b_sensitivity.py reports the corrected",
        "figure. Run m7 and then m6b before quoting anything from here.",
        "",
        "ASSUMPTIONS — every one of these could be wrong",
        "-" * 70,
        f"1. An item that sells well in another Texas store would sell comparably",
        f"   here, scaled by the relative size of the two departments.",
        f"2. Only {IMPACT_HAIRCUT:.0%} of the estimated gain is counted, because new items take",
        f"   some sales from items already on the shelf, and because a result in",
        f"   one store may not carry to another.",
        f"3. Free slots are counted as ZERO, not as a loss and not as a gain. The",
        f"   space returns to the department's existing top sellers; this data has",
        f"   no facing counts, so that gain cannot be sized.",
        f"4. Prices are held at their current level. No promotions are modelled.",
        f"5. The estimate uses 52 weeks of history. A product trend that turns",
        f"   after the analysis window would not be captured.",
    ]
    return swaps, lines


def run_checks(swaps: pd.DataFrame, lines: list) -> list:
    checks = []
    overridden = swaps[swaps["rule_applied"] != ""]

    assert (swaps.loc[swaps["swap_type"] == "paired", "add_item"].notna()).all(), \
        "a paired swap lost its add item"
    assert (swaps.loc[swaps["swap_type"] == "free slot", "expected_weekly_revenue"] == 0).all(), \
        "a free slot still carries expected revenue"

    checks.append("Swaps by store after the rules:\n" +
                  swaps.groupby(["store_id", "swap_type"]).size().unstack(fill_value=0).to_string())
    checks.append(f"\nRows where a business rule overrode the data: {len(overridden)}")
    if len(overridden):
        checks.append(overridden["rule_applied"].value_counts().to_string())
        checks.append("\nThe overrides:\n" + overridden[
            ["store_id", "dept_id", "remove_item", "rule_applied"]].to_string(index=False))
    else:
        checks.append("  (none — both rules were built and neither was reached on this data)")

    checks.append("\n" + "\n".join(lines))
    return checks


def main():
    processed = Path("data/processed")
    swaps, sc = load_inputs(processed)
    swaps = apply_price_ceiling(swaps, sc)
    swaps = apply_change_cap(swaps, sc)
    swaps, lines = estimate_impact(swaps, sc)

    checks = run_checks(swaps, lines)
    swaps.to_parquet(processed / "final_recommendations.parquet", index=False)
    (processed / "impact_summary.txt").write_text("\n".join(checks) + "\n")
    print("\n".join(checks))
    print("\nALL CHECKS PASSED. Saved to", processed / "final_recommendations.parquet")


if __name__ == "__main__":
    main()
