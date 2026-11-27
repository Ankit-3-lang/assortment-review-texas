# Assortment Review — 3 Texas Stores

Which food products should three Texas stores stop carrying, and what should
replace them?

A decision-support analysis on Walmart store-level sales data: score the
assortment, flag changes, apply business rules that override the data, estimate
the impact, then **test the recommendations against 13 weeks the rules never saw.**

**→ [Read the recommendation memo](MEMO.md)**

---

## The short version

| | |
|---|---|
| **Scope** | 1,437 food items × 3 stores × 52 weeks (Feb 2015 – Feb 2016) |
| **Held back for testing** | the following 13 weeks (Feb – May 2016) |
| **Flagged for removal** | 86 items (2.0%): 74 to remove, 12 held after testing |
| **Flagged as possible stock-outs** | 355 items (8.2%) |
| **Replacements paired** | 23 before testing, 11 after the correction (2 were blocked by a client price rule) |
| **Validation** | flagged items stayed in the slowest fifth **84%** of the time vs **35%** for a comparable group that was kept |
| **Defensible annual impact** | **$4,880** (range $2,440 – $7,320, see the memo) |

**The conclusion is that the assortment is already well-optimised.** The larger
opportunity found here is availability — 355 items that look like stock-outs
rather than weak demand, 59% of which sold faster once the quiet period ended.

The held-out test also caught **12 removals that were wrong**: items with zero
sales for a year that started selling once the test period began. They carried 66% of the
original estimate. That correction is described in the memo.

## How it works

| Step | Script | What it does |
|---|---|---|
| 1 | `src/m1_load_reshape.py` | Load M5, filter to the Texas stores and the food category, reshape 1,941 day-columns into 1.19M item×store×week rows, reconcile unit totals exactly |
| 2 | `src/m2_scorecard.py` | Velocity, revenue share, ABC class, trend ratio, zero-sales streaks |
| 3 | `src/m3_removals.py` | The four-condition slow-seller rule, plus the stock-out exception |
| 4 | `src/m4_adds.py` | Find replacements proven in another store, scale for store size, pair one-for-one |
| 5–6 | `src/m5_rules_impact.py` | Apply the client price ceiling and the change cap; size the impact |
| 7 | `src/m7_validate.py` | Test the flags against the held-out weeks, against a control group |
| 6b | `src/m6b_sensitivity.py` | Vary the assumptions; correct for what milestone 7 found. **Runs last** |

### The decisions behind it

Every threshold was chosen before any code was written:

- **Items compete within store × department**, because those are the products
  sharing shelf space.
- **An item is removed only if all four are true**: C class, bottom 20% velocity,
  flat or declining, and listed at least 26 of 52 weeks. Requiring all four
  avoids punishing a cheap item that sells perfectly well.
- **Velocity is units ÷ weeks listed**, not ÷ 52, so an item is not penalised for
  weeks when customers could not buy it.
- **Three business rules override the data**: never remove a department's top 3;
  change at most 5% of a store's items per cycle; no additions in TX_2 above the
  department's 75th-percentile price. These stand in for customer loyalty,
  driver capacity, and an account restriction — none of which the sales data can see.
- **Only 50% of the estimated gain is counted**, because new items take sales
  from existing ones and a result in one store may not carry to another.

## Running it

Requires Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                          # 35 tests
python src/m1_load_reshape.py      # then m2, m3, m4, m5, m7, m6b in that order
```

Each script stops with an explanatory error if a data check fails, so a bad
table cannot reach the next step.

**Note the order: m6b runs last, after m7.** It applies a correction that only
exists because the validation step found it.

### Which number is the answer?

Running the scripts prints two different impact figures, and the difference is
the point of the project:

| Script | Figure | What it is |
|---|---|---|
| `m5_rules_impact.py` | **$14,243** | The estimate as the rules produced it, before testing |
| `m6b_sensitivity.py` | **$4,880** | After removing the 12 recommendations the held-out test showed were wrong |

**$4,880 is the answer.** The first figure is kept rather than overwritten
because the gap between them is the finding: two thirds of the original estimate
rested on removing items that began selling as soon as the test period started,
and only a test
against unseen data revealed it.

The removal rule in `m3_removals.py` is deliberately left as it was written.
Correcting it after the fact would hide the error instead of reporting it; the
memo states what I would change before acting on any of these recommendations.

### Tests

35 tests on hand-built data where the answer can be checked on paper. They are
written to catch specific wrong answers, not just to confirm the code runs — for
example, `test_velocity_uses_weeks_listed_not_calendar_weeks` fails if an item
stocked for 20 weeks is judged over 52, and
`test_reports_a_weak_result_when_the_rule_adds_nothing` fails if the validation
step flatters its own recommendations.

Two bugs were caught this way during development: a floating-point comparison
that put a boundary item in the wrong ABC class, and a crash when a store had no
removals at all.

## Data

M5 Forecasting – Accuracy (Walmart store-level sales, 2011–2016), via the
[Zenodo mirror](https://zenodo.org/records/12636070), CC BY 4.0. Place
`sales_train_evaluation.csv`, `calendar.csv` and `sell_prices.csv` in `data/raw/`.

The data is from 2015–16. The products are not current; the method is the point.
