"""
Milestone 7: test the recommendations against the 13 weeks held back in
Milestone 1 — weeks the rules never saw.

The question is not "did the flagged items sell badly?" On its own that number
means nothing: if most weak items stay weak no matter what, a rule that flags
weak items has told you nothing you did not already know.

The question is whether the flagged items did WORSE THAN A COMPARABLE GROUP
that was not flagged. That is what a control group is for, and it is the
difference between a real test and a vanity number.

Run:  python src/m7_validate.py
Output: data/processed/validation.parquet and data/processed/m7_results.txt
"""

from pathlib import Path

import numpy as np
import pandas as pd

BOTTOM_QUINTILE = 0.20   # the same cutoff the removal rule used


def load_inputs(processed: Path):
    fact = pd.read_parquet(processed / "fact_item_store_week.parquet")
    dim_week = pd.read_parquet(processed / "dim_week.parquet")
    rec = pd.read_parquet(processed / "removals.parquet")

    check_weeks = dim_week.loc[dim_week["window"] == "check", "wm_yr_wk"]
    check = fact[fact["wm_yr_wk"].isin(check_weeks)].copy()
    assert check["wm_yr_wk"].nunique() == len(check_weeks), "check window weeks missing from fact"
    return check, rec, len(check_weeks)


def score_check_window(check: pd.DataFrame, rec: pd.DataFrame) -> pd.DataFrame:
    """Rebuild the same measures over the held-out weeks.

    Identical arithmetic to Milestone 2, so the before and after are comparable.
    Anything different here would make the test meaningless.
    """
    after = (
        check.groupby(["item_id", "store_id"], as_index=False)
        .agg(
            check_units=("units", "sum"),
            check_revenue=("revenue", "sum"),
            check_weeks_listed=("listed", "sum"),
        )
    )
    after["check_velocity"] = after["check_units"].div(after["check_weeks_listed"]).fillna(0.0)
    after.loc[after["check_weeks_listed"] == 0, "check_velocity"] = 0.0

    out = rec.merge(after, on=["item_id", "store_id"], how="left", validate="one_to_one")
    out[["check_units", "check_revenue", "check_weeks_listed", "check_velocity"]] = \
        out[["check_units", "check_revenue", "check_weeks_listed", "check_velocity"]].fillna(0.0)

    # Was the item still in the slowest fifth of its department AFTERWARDS?
    cutoff = out.groupby(["store_id", "dept_id"])["check_velocity"].transform(
        lambda s: s.quantile(BOTTOM_QUINTILE)
    )
    out["still_slow"] = out["check_velocity"] <= cutoff
    out["sold_nothing_after"] = out["check_units"] == 0

    # For the stock-out suspects: did sales come back?
    # Compare speed of sale after against speed of sale before.
    out["recovered"] = (out["check_velocity"] > out["velocity"]) & (out["check_units"] > 0)
    return out


def compare_groups(out: pd.DataFrame) -> list:
    """The actual test: flagged items against a comparable unflagged control."""
    lines = []

    removed = out[out["action"] == "remove"]
    checkstock = out[out["action"] == "check stock"]
    # The control: C-class items we chose to KEEP. Same weak end of the
    # catalogue, not selected by the rule. If the rule works, the removal
    # group should look clearly worse than this one.
    control = out[(out["action"] == "keep") & (out["abc_class"] == "C")]

    lines.append("DID THE FLAGS HOLD UP? (13 weeks the rules never saw)")
    lines.append("=" * 70)
    rows = []
    for name, grp in [("Flagged: remove", removed),
                      ("Flagged: check stock", checkstock),
                      ("CONTROL: C class, kept", control)]:
        if not len(grp):
            continue
        rows.append({
            "group": name,
            "items": len(grp),
            "still in slowest 20%": f"{grp['still_slow'].mean():.0%}",
            "sold nothing at all": f"{grp['sold_nothing_after'].mean():.0%}",
            "median velocity after": round(grp["check_velocity"].median(), 2),
        })
    lines.append(pd.DataFrame(rows).to_string(index=False))

    if len(removed) and len(control):
        lift = removed["still_slow"].mean() - control["still_slow"].mean()
        lines.append("")
        lines.append(
            f"The removal flags were {lift:+.0%} more likely to stay in the slowest fifth "
            f"than comparable items that were kept."
        )
        if lift <= 0.05:
            lines.append(
                "  READ THIS CAREFULLY: that gap is small. The rule is barely doing better "
                "than picking any weak item. Say so rather than claiming the rule works."
            )

    lines.append("")
    lines.append("THE STOCK-OUT THEORY")
    lines.append("-" * 70)
    if len(checkstock):
        rec_rate = checkstock["recovered"].mean()
        lines.append(
            f"{rec_rate:.0%} of the {len(checkstock)} 'check stock' items sold FASTER in the "
            f"check window than before."
        )
        lines.append(
            "  A recovery supports the stock-out reading: the item was wanted, it was simply"
        )
        lines.append(
            "  missing. An item that stayed silent was more likely never wanted at all."
        )
        still_dead = checkstock["sold_nothing_after"].mean()
        lines.append(f"  {still_dead:.0%} sold nothing in the check window either.")
    return lines


def run_checks(out: pd.DataFrame, lines: list, n_weeks: int) -> list:
    checks = [f"Check window: {n_weeks} weeks, {len(out):,} item x store rows"]
    assert out["check_velocity"].notna().all(), "missing check-window velocity"
    assert not out.duplicated(["item_id", "store_id"]).any(), "duplicate rows after the join"
    checks.append("")
    checks.extend(lines)
    return checks


def main():
    processed = Path("data/processed")
    check, rec, n_weeks = load_inputs(processed)
    out = score_check_window(check, rec)
    lines = compare_groups(out)

    checks = run_checks(out, lines, n_weeks)
    out.to_parquet(processed / "validation.parquet", index=False)
    (processed / "m7_results.txt").write_text("\n".join(checks) + "\n")
    print("\n".join(checks))
    print("\nALL CHECKS PASSED. Saved to", processed / "validation.parquet")


if __name__ == "__main__":
    main()
