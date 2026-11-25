"""
Tests for Milestone 7. The danger with a validation step is that it quietly
flatters the recommendations, so these tests check it reports a WEAK result
when the result really is weak.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m7_validate import score_check_window, compare_groups  # noqa: E402


def rec_table(actions):
    """One row per item, all in one store and department."""
    return pd.DataFrame({
        "item_id": [f"I{i}" for i in range(len(actions))],
        "store_id": "TX_1",
        "dept_id": "FOODS_1",
        "action": actions,
        "abc_class": "C",
        "velocity": 1.0,
    })


def check_fact(units_by_item, weeks=13):
    """Spread each item's units evenly over the check weeks, always listed."""
    rows = []
    for item, total in units_by_item.items():
        per_week = total / weeks
        for w in range(weeks):
            rows.append((item, "TX_1", 1000 + w, per_week, 1, per_week * 2.0))
    return pd.DataFrame(rows, columns=["item_id", "store_id", "wm_yr_wk", "units", "listed", "revenue"])


def test_velocity_after_uses_listed_weeks():
    rec = rec_table(["remove"])
    out = score_check_window(check_fact({"I0": 26}), rec)
    # 26 units over 13 listed weeks = 2.0 per week
    assert out.loc[0, "check_velocity"] == pytest.approx(2.0)
    assert out.loc[0, "check_units"] == pytest.approx(26)


def test_recovery_flag_is_true_only_when_sales_speed_up():
    rec = rec_table(["check stock", "check stock"])
    rec["velocity"] = [1.0, 1.0]
    # I0 sells faster than before (2/wk vs 1/wk), I1 sells nothing
    out = score_check_window(check_fact({"I0": 26, "I1": 0}), rec).set_index("item_id")
    assert out.loc["I0", "recovered"]
    assert not out.loc["I1", "recovered"]
    assert out.loc["I1", "sold_nothing_after"]


def test_reports_a_weak_result_when_the_rule_adds_nothing():
    """Flagged and control items behave identically -> the gap must be ~0 and
    the warning must appear. A validation that always flatters is useless."""
    rec = rec_table(["remove"] * 10 + ["keep"] * 10)
    units = {f"I{i}": 13.0 for i in range(20)}       # everyone identical
    out = score_check_window(check_fact(units), rec)
    text = "\n".join(compare_groups(out))
    assert "READ THIS CAREFULLY" in text


def test_reports_a_real_gap_when_the_rule_works():
    """Flagged items die, kept items sell well -> no warning, clear gap."""
    rec = rec_table(["remove"] * 10 + ["keep"] * 10)
    units = {f"I{i}": (0.0 if i < 10 else 260.0) for i in range(20)}
    out = score_check_window(check_fact(units), rec)
    text = "\n".join(compare_groups(out))
    assert "READ THIS CAREFULLY" not in text
    assert "more likely to stay in the slowest fifth" in text


def test_control_group_is_only_kept_c_class_items():
    """An A-class kept item must not be used as the control — it would make
    any rule look brilliant by comparison."""
    rec = rec_table(["remove"] * 5 + ["keep"] * 5)
    rec.loc[5:, "abc_class"] = "A"          # the kept items are all A now
    units = {f"I{i}": 13.0 for i in range(10)}
    out = score_check_window(check_fact(units), rec)
    text = "\n".join(compare_groups(out))
    # no C-class control exists, so no comparison line should be printed
    assert "more likely to stay in the slowest fifth" not in text
