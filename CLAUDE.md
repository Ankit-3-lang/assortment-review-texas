# Project instructions for Claude Code

## What this project is
An assortment review for 3 Texas Walmart stores (TX_1, TX_2, TX_3), FOODS category,
using the M5 dataset (2015-2016). It recommends which items to remove, add or keep,
the same kind of decision an AI merchandising tool such as MAXIS supports.
The owner is Ankit, a Business Analytics graduate building this as a portfolio project.

## Decisions already made (Step 0) - do not change without asking
- Analysis window: the 52 complete weeks before the final 13. Check window: the final 13 weeks.
- Items compete within store x department.
- Remove only if ALL are true: C class, bottom 20% velocity in its department, trend ratio <= 1,
  listed at least 26 of 52 weeks. Exceptions: 0 sales in the earlier 13 weeks = new item;
  4+ zero-sales weeks in a row while listed = "check stock", not remove.
- Add if A class in another Texas store and missing or C class here; one-for-one swap with a
  removal in the same department.
- Rules: R1 never remove a department's top 3 items; R2 change at most 5% of a store's items,
  biggest revenue impact first; R3 no additions in TX_2 above the department's 75th-percentile price.
- Count only 50% of the estimated gain.
- Velocity = units / weeks listed. Use the word revenue, never profit (the data has no costs).

## How to work with Ankit
- Ankit writes the decision logic for Milestones 2-5 himself. Review it, explain problems and
  ask questions; do not write the rule logic for him unless he asks directly.
- Explain the "why" in plain, simple English. English is not his first language.
- Before changing code, say what you will change and why.

## Rules that must never be broken
- Never delete, weaken or skip an assert or a test to make an error go away. If a check fails,
  explain what it means and find the real cause.
- Run `pytest -q` after every code change and report the result.
- Never edit files in data/raw/. Never commit data/ to git.
- Keep every Step 0 number in the constants at the top of each script, never inside functions.
