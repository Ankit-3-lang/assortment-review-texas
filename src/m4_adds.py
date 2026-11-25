"""
Milestone 4: find replacement items and pair them with the removals.

The question this answers: a slot is about to open up — what goes in it?

An item earns a place on the list if it already sells well in ANOTHER Texas
store. That is the whole idea: a comparable store with comparable customers
has proved the item can sell, and this store is not getting that from it.

Run:  python src/m4_adds.py
Output: data/processed/recommendations.parquet and data/processed/m4_checks.txt
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ---- Step 0 constants ------------------------------------------------------
MIN_WEEKS_LISTED = 26     # below this, the item was barely stocked here = a gap
SOURCE_CLASS = "A"        # the item must be this class in the other store


def load_inputs(processed: Path):
    """Milestone 3's output carries the scorecard columns plus `action`."""
    rec = pd.read_parquet(processed / "removals.parquet")
    assert "action" in rec.columns, "run milestone 3 first"
    return rec


def find_candidates(sc: pd.DataFrame) -> pd.DataFrame:
    """List every item x store that another Texas store says is worth stocking.

    Two ways to qualify:
      gap          — barely on the shelf here (weeks_listed < 26), A elsewhere
      underweighted— stocked here but only a C, while it is an A elsewhere

    Both mean the same thing in practice: proven demand nearby that this store
    is not capturing.
    """
    # Where is each item an A? One row per item x the store that rates it A.
    a_stores = sc.loc[sc["abc_class"] == SOURCE_CLASS, ["item_id", "store_id", "velocity"]]
    a_stores = a_stores.rename(columns={"store_id": "source_store", "velocity": "source_velocity"})

    # Join every item x store to every OTHER store that rates that item an A.
    pairs = sc.merge(a_stores, on="item_id", how="inner")
    pairs = pairs[pairs["store_id"] != pairs["source_store"]]

    # An item can be an A in both other stores. Average their speed of sale —
    # your Step 0 decision — so one unusual store does not drive the estimate.
    agg = (
        pairs.groupby(["item_id", "store_id"], as_index=False)
        .agg(
            source_velocity=("source_velocity", "mean"),
            source_store=("source_store", lambda s: "+".join(sorted(s))),
        )
    )

    cand = sc.merge(agg, on=["item_id", "store_id"], how="inner")

    # Which of the two kinds is it? A barely-stocked item is a true gap.
    is_gap = cand["weeks_listed"] < MIN_WEEKS_LISTED
    is_underweighted = cand["abc_class"] == "C"
    cand = cand[is_gap | is_underweighted].copy()
    cand["candidate_type"] = np.where(cand["weeks_listed"] < MIN_WEEKS_LISTED, "gap", "underweighted")

    return cand


def estimate_local_performance(cand: pd.DataFrame, sc: pd.DataFrame) -> pd.DataFrame:
    """How much would this item sell HERE, and what is that worth per week?

    A bigger department sells more of everything, so a speed of sale copied
    straight from another store would be overstated (or understated). Scale it
    by the relative size of the two departments.
    """
    # Total units each store x department moved in the analysis window.
    dept_size = sc.groupby(["store_id", "dept_id"])["units"].sum().rename("dept_units")

    cand = cand.merge(dept_size, left_on=["store_id", "dept_id"], right_index=True, how="left")

    # The source store's department size. For an item that is an A in two
    # stores, use the average of those stores' department sizes to match the
    # averaged velocity above.
    src = cand["source_store"].str.split("+")
    src_sizes = [
        np.mean([dept_size.get((s, dept), np.nan) for s in stores])
        for stores, dept in zip(src, cand["dept_id"])
    ]
    cand["source_dept_units"] = src_sizes

    size_ratio = cand["dept_units"] / cand["source_dept_units"]
    cand["expected_velocity"] = cand["source_velocity"] * size_ratio

    # Price it at THIS store's price, because we are estimating revenue here.
    # revenue / units is the average price actually achieved. An item with no
    # sales here has no price of its own, so fall back to the department's
    # median price.
    local_price = cand["revenue"].div(cand["units"]).replace([np.inf, -np.inf], np.nan)
    sc_price = sc["revenue"].div(sc["units"]).replace([np.inf, -np.inf], np.nan)
    dept_median = sc.assign(p=sc_price).groupby(["store_id", "dept_id"])["p"].median()
    fallback = cand.set_index(["store_id", "dept_id"]).index.map(dept_median)
    cand["local_price"] = local_price.fillna(pd.Series(fallback, index=cand.index))

    cand["expected_weekly_revenue"] = cand["expected_velocity"] * cand["local_price"]
    cand = cand[cand["expected_weekly_revenue"].notna()]

    return cand


def pair_swaps(rec: pd.DataFrame, cand: pd.DataFrame) -> pd.DataFrame:
    """Match each freed slot with the best available replacement.

    Inside one store and one department:
      - best candidate first   (most expected weekly revenue)
      - worst removal first    (least current weekly revenue)
    so the strongest replacement lands in the slot being vacated by the
    weakest item. Shelf space stays constant: one out, one in.

    There are always more removals than candidates here, so the slots left
    over get no named replacement — they are simply space returned to the
    department's existing top sellers.
    """
    removals = rec[rec["action"] == "remove"].copy()
    removals["current_weekly_revenue"] = removals["revenue"] / 52.0

    # Never recommend adding an item this same store is about to remove.
    flagged = set(zip(rec.loc[rec["action"] != "keep", "item_id"],
                      rec.loc[rec["action"] != "keep", "store_id"]))
    cand = cand[~pd.Series(list(zip(cand["item_id"], cand["store_id"])), index=cand.index).isin(flagged)]

    rows = []
    for (store, dept), outs in removals.groupby(["store_id", "dept_id"]):
        ins = cand[(cand["store_id"] == store) & (cand["dept_id"] == dept)]
        outs = outs.sort_values("current_weekly_revenue", ascending=True)
        ins = ins.sort_values("expected_weekly_revenue", ascending=False)

        for i, (_, out) in enumerate(outs.iterrows()):
            if i < len(ins):
                add = ins.iloc[i]
                rows.append({
                    "store_id": store, "dept_id": dept,
                    "remove_item": out["item_id"], "add_item": add["item_id"],
                    "candidate_type": add["candidate_type"],
                    "source_store": add["source_store"],
                    "removed_weekly_revenue": out["current_weekly_revenue"],
                    "expected_weekly_revenue": add["expected_weekly_revenue"],
                    "add_item_price": add["local_price"],
                    "weekly_delta": add["expected_weekly_revenue"] - out["current_weekly_revenue"],
                    "swap_type": "paired",
                })
            else:
                rows.append({
                    "store_id": store, "dept_id": dept,
                    "remove_item": out["item_id"], "add_item": None,
                    "candidate_type": None, "source_store": None,
                    "removed_weekly_revenue": out["current_weekly_revenue"],
                    "expected_weekly_revenue": 0.0,
                    "add_item_price": np.nan,
                    "weekly_delta": -out["current_weekly_revenue"],
                    "swap_type": "free slot",
                })

    # An empty list would produce a frame with no columns at all, which breaks
    # every check below. Spell the columns out so "no removals" is a valid,
    # readable result rather than a crash.
    columns = [
        "store_id", "dept_id", "remove_item", "add_item", "candidate_type",
        "source_store", "removed_weekly_revenue", "expected_weekly_revenue",
        "add_item_price", "weekly_delta", "swap_type",
    ]
    return pd.DataFrame(rows, columns=columns)


def run_checks(swaps: pd.DataFrame, rec: pd.DataFrame, cand: pd.DataFrame) -> list:
    checks = []
    n_removals = (rec["action"] == "remove").sum()

    assert len(swaps) == n_removals, f"{len(swaps)} swap rows but {n_removals} removals"
    checks.append(f"Every one of the {n_removals} removals has a row")

    paired = swaps[swaps["swap_type"] == "paired"]
    assert paired["add_item"].notna().all(), "a paired row has no replacement item"
    # one item cannot fill two slots in the same store
    assert not paired.duplicated(["store_id", "add_item"]).any(), "an item was added twice in one store"
    checks.append(f"Candidates found: {len(cand)} | paired: {len(paired)} | free slots: {len(swaps)-len(paired)}")

    checks.append("\nSwaps by store:\n" + swaps.groupby(["store_id", "swap_type"]).size().unstack(fill_value=0).to_string())
    checks.append("\nPaired swaps by candidate type:\n" + paired["candidate_type"].value_counts().to_string())

    annual = paired["weekly_delta"].sum() * 52
    checks.append(f"\nRaw annual revenue change from paired swaps: ${annual:,.0f}")
    checks.append("  (Milestone 6 applies the 50% rule and the business rules — this is the gross figure)")
    if len(paired):
        checks.append("\nTop 5 swaps by weekly gain:\n" + paired.nlargest(5, "weekly_delta")[
            ["store_id", "dept_id", "remove_item", "add_item", "weekly_delta"]].round(2).to_string(index=False))
    return checks


def main():
    processed = Path("data/processed")
    rec = load_inputs(processed)
    cand = find_candidates(rec)
    cand = estimate_local_performance(cand, rec)
    swaps = pair_swaps(rec, cand)

    checks = run_checks(swaps, rec, cand)
    swaps.to_parquet(processed / "recommendations.parquet", index=False)
    (processed / "m4_checks.txt").write_text("\n".join(checks) + "\nALL CHECKS PASSED\n")
    print("\n".join(checks))
    print("\nALL CHECKS PASSED. Saved to", processed / "recommendations.parquet")


if __name__ == "__main__":
    main()
