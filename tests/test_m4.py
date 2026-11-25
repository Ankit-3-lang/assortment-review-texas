"""
Tests for Milestone 4. Hand-made data where the right answer is arithmetic
you can do on paper.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m4_adds import find_candidates, estimate_local_performance, pair_swaps  # noqa: E402


def scorecard():
    """STAR is an A in TX_2 and a C in TX_1 -> underweighted candidate for TX_1.
    GHOST is an A in TX_2 and barely stocked in TX_1 -> gap candidate.
    DUD is a C in TX_1 and will be the removal.
    """
    rows = [
        # item,  store,  dept,     abc, velocity, units, revenue, weeks_listed, action
        ("STAR",  "TX_1", "FOODS_1", "C", 0.5,  26,   78.0, 52, "keep"),   # $3.00 here
        ("STAR",  "TX_2", "FOODS_1", "A", 10.0, 520, 1040.0, 52, "keep"),
        ("GHOST", "TX_1", "FOODS_1", "C", 0.2,  2,     4.0,  5, "keep"),   # $2.00 here
        ("GHOST", "TX_2", "FOODS_1", "A", 8.0,  416,  1248.0, 52, "keep"),
        ("DUD",   "TX_1", "FOODS_1", "C", 0.1,  5,    10.4, 52, "remove"),
        ("DUD",   "TX_2", "FOODS_1", "C", 0.1,  5,    10.4, 52, "keep"),
        ("BULK",  "TX_1", "FOODS_1", "A", 20.0, 1040, 2080.0, 52, "keep"),
        ("BULK",  "TX_2", "FOODS_1", "A", 20.0, 1040, 2080.0, 52, "keep"),
    ]
    return pd.DataFrame(rows, columns=[
        "item_id", "store_id", "dept_id", "abc_class", "velocity",
        "units", "revenue", "weeks_listed", "action"])


def test_candidates_are_only_items_strong_in_another_store():
    cand = find_candidates(scorecard())
    found = set(zip(cand["item_id"], cand["store_id"]))
    assert ("STAR", "TX_1") in found      # C here, A in TX_2
    assert ("GHOST", "TX_1") in found     # barely stocked here, A in TX_2
    assert ("DUD", "TX_1") not in found   # nobody rates it an A
    assert ("BULK", "TX_1") not in found  # already an A here, nothing to fix


def test_candidate_type_separates_gap_from_underweighted():
    cand = find_candidates(scorecard()).set_index("item_id")
    assert cand.loc["GHOST", "candidate_type"] == "gap"            # 5 weeks listed
    assert cand.loc["STAR", "candidate_type"] == "underweighted"   # 52 weeks listed


def test_velocity_is_scaled_by_department_size():
    """TX_1's dept moved 1073 units, TX_2's moved 1981.

    STAR sells 10/week in TX_2, so in the smaller TX_1 we expect
    10 x (1073/1981) = 5.42/week, not 10.
    """
    sc = scorecard()
    cand = estimate_local_performance(find_candidates(sc), sc).set_index("item_id")
    tx1 = sc[sc.store_id == "TX_1"]["units"].sum()
    tx2 = sc[sc.store_id == "TX_2"]["units"].sum()
    assert cand.loc["STAR", "expected_velocity"] == pytest.approx(10.0 * tx1 / tx2, rel=1e-6)
    assert cand.loc["STAR", "expected_velocity"] < 10.0, "a smaller store must expect less"


def test_pairing_fills_the_worst_slot_with_the_best_candidate():
    sc = scorecard()
    cand = estimate_local_performance(find_candidates(sc), sc)
    swaps = pair_swaps(sc, cand)

    # one removal -> exactly one row
    assert len(swaps) == 1
    row = swaps.iloc[0]
    assert row["remove_item"] == "DUD"
    assert row["swap_type"] == "paired"
    # STAR has the higher expected revenue, so it wins the only slot
    assert row["add_item"] == "STAR"
    assert row["weekly_delta"] > 0


def test_extra_removals_become_free_slots():
    """Two removals, one candidate -> one paired swap and one free slot."""
    sc = scorecard()
    sc.loc[(sc.item_id == "GHOST") & (sc.store_id == "TX_1"), "action"] = "remove"
    cand = estimate_local_performance(find_candidates(sc), sc)
    swaps = pair_swaps(sc, cand)

    assert len(swaps) == 2
    assert set(swaps["swap_type"]) == {"paired", "free slot"}
    free = swaps[swaps.swap_type == "free slot"].iloc[0]
    assert pd.isna(free["add_item"])
    assert free["weekly_delta"] < 0, "losing an item with no replacement is a loss"


def test_an_item_being_removed_is_never_recommended_as_an_add():
    sc = scorecard()
    sc.loc[(sc.item_id == "STAR") & (sc.store_id == "TX_1"), "action"] = "check stock"
    cand = estimate_local_performance(find_candidates(sc), sc)
    swaps = pair_swaps(sc, cand)
    assert "STAR" not in set(swaps["add_item"].dropna())


def test_a_pricier_slower_item_can_beat_a_cheaper_faster_one():
    """What matters is revenue, not units.

    Flip STAR's price to $1.00 and GHOST's to $4.00. STAR still sells faster
    (10/week vs 8/week in the source store) but GHOST now earns more per week
    here, so GHOST should win the slot.
    """
    sc = scorecard()
    sc.loc[(sc.item_id == "STAR") & (sc.store_id == "TX_1"), "revenue"] = 26.0    # $1.00
    sc.loc[(sc.item_id == "GHOST") & (sc.store_id == "TX_1"), "revenue"] = 8.0    # $4.00
    cand = estimate_local_performance(find_candidates(sc), sc)
    swaps = pair_swaps(sc, cand)
    assert swaps.iloc[0]["add_item"] == "GHOST"
