# Freight Rate Prediction

Solution for the Spotter ML assessment: predict `posted_rate` for 12,000 truckload
bookings, and produce a 31-day December rate curve for one fixed lane.

**Final model:** CatBoost on 12 features, trained on all 48,000 labelled rows.
**5.42% WMAPE** on expanding-window cross-validation, **6.19%** on a two-month
forward holdout. The mean-predictor floor is 47.97%.

The written report is [`Freight_Rate_Report.docx`](Freight_Rate_Report.docx).

---

## Quickstart

```bash
pip install -r requirements-ml.txt
python run_pipeline.py --check     # verify the environment
python run_pipeline.py             # everything (~45 min; the model ladder dominates)
```

Spotter's original CSVs are not in this repo. Drop the assessment archive back
into the root before running; every module accepts either the hyphenated root
layout or `data/` with underscores.

To skip the slow parts and just reproduce the submission:

```bash
python run_pipeline.py --only clean features predict
```

Full instructions, including the pandas 2.x environment `score.py` needs, are in
[`RUNNING.md`](RUNNING.md).

---

## What I found

**The coordinates are fabricated.** Every one of the 72 cities is displaced from
its real location, median 127 miles, worst 402. Los Angeles lands in the Pacific
off Baja California, Boston in the Atlantic. The `distance` column, on the other
hand, matches true city-to-city distances at a median ratio of 1.185 — the
expected road-circuity factor. The coordinates look reverse-engineered to
reproduce those distances: the haversine computed from them correlates 0.9995
with `distance`, while the real great-circle distance manages only 0.9712.

So `distance` is the only spatial signal I trusted. Every coordinate-derived
feature was dropped, and regions are built from city names instead.

**The split has to be temporal.** Labelled data is January–October; the loads to
predict are November–December. Five expanding-window folds, each validating one
month and training on everything before it, plus a separate January–August /
September–October holdout as the headline. No `train_test_split`, no `KFold`, no
shuffling — every fold asserts `max(train date) < min(val date)` and raises
rather than returning a leaking split.

**December is nearly flat, and that is the honest answer.** There is no December
anywhere in the training data, so the model extrapolates into a month it has
never seen. The four date features carry about 1% of total gain. A confident
seasonal swing here would be invented. Extending the frozen lane into January
shows the curve running near-continuously across the year boundary, which says
the slight month-end decline is the cyclical encoding pulling toward the observed
January low rather than a learned holiday effect.

---

## Model comparison

| Model | Features | CV WMAPE | RMSE |
|---|---|---|---|
| Mean predictor (floor) | 0 | 47.969% | $1,598.20 |
| Distance only | 1 | 8.210% | $670.80 |
| LightGBM, tuned | 15 | 6.264% | $653.92 |
| CatBoost, tuned | 15 | 5.359% | $648.07 |
| **CatBoost, final feature set** | **12** | **5.417%** | **$648.38** |

Everything ran through the same folds via one harness, with matched eight-
combination tuning budgets — verified effective, not merely declared. The
distance-only row is the useful one: a single feature reaches 8.21%, so
everything else contributes about 2.8 points.

Full write-up with the ablation and diagnostics:
[`results/model_comparison.md`](results/model_comparison.md).

---

## Layout

```
src/
  eda.py                 exploratory analysis -> eda/eda_report.html
  clean.py               cleaning + December coordinate reconstruction
  features.py            feature engineering, category manifest
  validation.py          time-ordered folds and dollar-scale metrics
  models.py              the model ladder and tuning
  december_curve.py      December curve comparison (diagnostic)
  model_diagnostics.py   January-wrap test, regularisation test, ablation
  predict.py             final model -> submission files
  build_report.py        builds the DOCX report

run_pipeline.py          runs every step in order, with output checks
results/                 model comparison, tuning trials, importances
diagnostics/             wrap test, regularisation test, feature ablation
eda/                     standalone HTML report + 24 charts
```

Per-file detail is in [`FILES.md`](FILES.md).

---

## Deliverables

| file | what it is |
|---|---|
| `validation_predictions.csv` | 12,000 rows, `load_id,predicted_rate` |
| `december_chart_inputs.csv` | the December template with `predicted_rate` filled |
| `scorer_results/candidate_december.png` | the chart `score.py` produced |
| `Freight_Rate_Report.docx` | the written report |

`score.py` validates both files and exits clean. `src/predict.py` runs a further
36 assertions before writing: feature list, identifier set and ordering, row
counts, positivity, header bytes, and that every fixed December column is
preserved.

---

## Known limitations

- **Expensive loads come out low.** Predictions span $202–$6,513 against actuals
  reaching $25,533, with predicted spread 0.88× the real one. That is what a
  squared-error objective on a log target does, but it matters if pricing the
  expensive tail is the point.
- **The December level is softer than it looks.** Four different seeds move the
  December mean across a $30 range, and dropping one feature shifted it $13.55 —
  both larger than the $9.32 the curve itself spans.
- **December cannot be validated.** With no labelled December anywhere, no fold
  can measure December accuracy. The chart is a defensible extrapolation, not an
  evaluated forecast.
