"""
Milestone 6b: how much does the answer depend on what we assumed?

RUN THIS AFTER MILESTONE 7, not after 6. It applies a correction that only
exists because the check window exposed it — 12 removals that looked dead in
the analysis window but started selling afterwards. Milestone 5 cannot know
about them, so its figure is the before-testing estimate and this one is the
answer.

One number invites one question: "what if you're wrong?" This answers it in
advance. Two things are varied:

  1. The transfer assumption — how much of an item's performance in another
     store actually carries over to this one. The whole estimate is linear in
     this, so it is the single biggest lever.

  2. The 12 removals the check window suggests were mistakes — items that sold
     nothing for 52 weeks and then started selling. Dropping them shows what
     the recommendation is worth without them.

Run:  python src/m6b_sensitivity.py
Output: data/processed/sensitivity.txt
"""

from pathlib import Path

import pandas as pd

TRANSFER_RATES = [0.25, 0.50, 0.75, 1.00]   # 0.50 is the figure in the memo


def load(processed: Path):
    swaps = pd.read_parquet(processed / "final_recommendations.parquet")
    sc = pd.read_parquet(processed / "removals.parquet")
    live = swaps[(~swaps["deferred"]) & (swaps["swap_type"] == "paired")].copy()

    # Mark the swaps whose removed item never sold during the analysis window.
    units = sc.set_index(["item_id", "store_id"])["units"]
    keys = list(zip(live["remove_item"], live["store_id"]))
    live["removed_item_units"] = [units.get(k, 0) for k in keys]
    live["removed_never_sold"] = live["removed_item_units"] == 0
    return live, sc


def build_table(live: pd.DataFrame, sc: pd.DataFrame) -> list:
    total_revenue = sc["revenue"].sum()
    gross_weekly = live["weekly_delta"].sum()
    trimmed = live[~live["removed_never_sold"]]
    trimmed_weekly = trimmed["weekly_delta"].sum()

    lines = [
        "SENSITIVITY: HOW MUCH DOES THE ANSWER DEPEND ON THE ASSUMPTIONS?",
        "=" * 72,
        f"Paired swaps in the estimate: {len(live)}",
        f"  of which remove an item that never sold in 52 weeks: {int(live['removed_never_sold'].sum())}",
        "",
        "1. THE TRANSFER ASSUMPTION",
        "-" * 72,
        "How much of an item's performance in another Texas store carries over?",
        "The estimate is linear in this, so it is the main thing to argue about.",
        "",
    ]

    n_never = int(live["removed_never_sold"].sum())
    rows = []
    for rate in TRANSFER_RATES:
        rows.append({
            "transfer rate": f"{rate:.0%}",
            f"all {len(live)} swaps": f"${gross_weekly * 52 * rate:,.0f}",
            f"excl. {n_never} never-sold": f"${trimmed_weekly * 52 * rate:,.0f}",
            "% of category revenue": f"{gross_weekly * 52 * rate / total_revenue:.2%}",
        })
    lines.append(pd.DataFrame(rows).to_string(index=False))

    lines += ["", f"2. THE {n_never} REMOVALS THE CHECK WINDOW QUESTIONS", "-" * 72]
    if n_never:
        lines += [
            f"{n_never} of the {len(live)} swaps remove an item with zero sales across the",
            "whole analysis window. The check window shows most of those items began",
            "selling afterwards, so removing them was probably wrong.",
            "Excluding them is the conservative read:",
            "",
            "  At the 50% transfer rate used in the memo:",
            f"    all {len(live)} swaps            ${gross_weekly * 52 * 0.50:,.0f}",
            f"    excluding those {n_never}      ${trimmed_weekly * 52 * 0.50:,.0f}   ({len(trimmed)} swaps)",
        ]
    else:
        lines.append("None of the swaps remove a never-sold item, so there is nothing to exclude.")
    lines += ["",
        "WHAT TO SAY",
        "-" * 72,
        f"The defensible statement is a range, not a point: roughly",
        f"${trimmed_weekly * 52 * 0.25:,.0f} to ${gross_weekly * 52 * 0.75:,.0f} a year, with "
        f"${gross_weekly * 52 * 0.50:,.0f} as the central case.",
        "The range is driven almost entirely by how much performance transfers",
        "between stores, which this data cannot settle. A pilot in one store",
        "would settle it in a quarter.",
    ]
    return lines


def main():
    processed = Path("data/processed")
    live, sc = load(processed)
    lines = build_table(live, sc)
    (processed / "sensitivity.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
