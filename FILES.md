# Repository contents

Every file in the repo and what it is. Provided files from Spotter are marked
**[given]** and are never modified; everything else is generated or written for
this solution.

Setup and run instructions are in `RUNNING.md`.

---

## Submission deliverables

The files that actually get handed in.

| file | what it is |
|---|---|
| `validation_predictions.csv` | **The main deliverable.** 12,000 rows, `load_id,predicted_rate`. Merged onto the template so IDs and order match it exactly. |
| `december_chart_inputs.csv` | The December template with `predicted_rate` filled. 31 rows, original seven columns in original order. Underscored name; the hyphenated original is untouched. |
| `scorer_results/candidate_december.png` | The official December chart, produced by Spotter's own `score.py`. |
| `Freight_Rate_Report.docx` | **The written report.** Train/validation split and validation approach, model selection, and the December chart. |

---

## Given by Spotter

| file | what it is |
|---|---|
| `train-test.csv` **[given]** | Labelled development data. 48,000 loads, Jan–Oct 2025, 14 columns including the `posted_rate` target. |
| `validation.csv` **[given]** | The 12,000 loads needing predictions. Nov–Dec 2025, same columns minus the target. |
| `december-chart-inputs.csv` **[given]** | 31 December days of one constant load (Lexington→Fort Wayne, 360 mi, Dry Van, 32,000 lb) with an empty `predicted_rate`. Only six input columns — no coordinates, no `market_index`, no `quote_signal`. |
| `validation-predictions-template.csv` **[given]** | The 12,000 `load_id` values with an empty `predicted_rate` column. Used as the authoritative ID list and ordering. |
| `score.py` **[given]** | Format validator and chart generator. Does **not** score accuracy — it checks row counts, ID sets, column order and positivity, then draws `candidate_december.png`. Real metrics are computed by Spotter after submission. |
| `requirements.txt` **[given]** | The scorer's dependencies. Pins `pandas>=2.0,<3`. Left exactly as shipped. |
| `readme.md` **[given]** | Spotter's instructions. Left exactly as shipped. |
| `freight-rate-ml-assessment.pdf` **[given]** | The assessment brief. |

---

## Source code (`src/`)

Each module is importable and runnable standalone (`python -m src.<name>`).

| file | what it does |
|---|---|
| `src/eda.py` | Exploratory analysis. Ten sections plus a coordinate-integrity check; writes the standalone HTML report and 24 charts. Contains the real-world city coordinate table used to prove the dataset's lat/lon are fabricated. |
| `src/clean.py` | Cleaning. Builds the city→coordinate map, reconstructs December's missing coordinates, flips 437 sign-corrupted weights, flags suspect coordinates, and computes circuity. Never modifies `distance` and never drops a row. |
| `src/features.py` | Feature engineering. Cyclical date features, name-based US Census regions for all 72 cities, shared category dtypes. Defines `MODEL_FEATURES` and the excluded-column boundary. Provides `load_features()` and `modeling_frame()`, used by every downstream module. |
| `src/validation.py` | The temporal validation harness. Five expanding-window folds, the Jan–Aug/Sep–Oct forward holdout, WMAPE/RMSE/MAE in real dollars, and `cross_validate()`. Asserts no fold leaks. Contains no model. |
| `src/models.py` | The model ladder: mean predictor, distance-only baseline, LightGBM and CatBoost (defaults then tuned), all through the same folds with matched tuning budgets. Includes `inert_parameters()`, which catches hyperparameters a library silently ignores. |
| `src/december_curve.py` | Retrains both tuned models on all labelled data and compares their December curves. Diagnostic — this is where the near-flat curve problem was found. |
| `src/model_diagnostics.py` | Three diagnostics: the January-wrap test (extends the frozen lane into January), the CatBoost regularisation test, and leave-one-out feature ablation including a cold-city test for the region features. |
| `src/predict.py` | **Generates the deliverables.** Trains the locked champion on all 48,000 rows, predicts validation and December, writes both submission files, and runs 36 format and content assertions against the templates. The champion uses 12 features. |
| `src/build_report.py` | Builds `Freight_Rate_Report.docx`, reading every figure from the generated result files rather than hardcoding them. |
| `src/analyze_clean.ipynb` | Interactive notebook for reviewing the cleaned data — schema, independent re-verification of the cleaning, the suspect-coordinate rows, weight, December, and the target. 30 cells, shipped unexecuted. |

---

## Pipeline and docs

| file | what it is |
|---|---|
| `run_pipeline.py` | End-to-end runner. Seven steps with prerequisite and output checks, unbuffered output, and `--list` / `--check` / `--only` / `--skip` / `--dry-run`. |
| `requirements-ml.txt` | Dependencies for the solution code (adds lightgbm and catboost). Kept separate from Spotter's `requirements.txt`. |
| `RUNNING.md` | Setup, how to run everything or one step, what each step self-verifies, and how to plug a new model into the harness. |
| `FILES.md` | This file. |

---

## Generated data (`data/`)

Intermediate artifacts. All are reproducible from the raw CSVs; none are edited by hand.

### `data/clean/` — output of `src/clean.py`

| file | what it is |
|---|---|
| `train_clean.csv` | 48,000 rows, 19 columns. Original columns plus `weight_is_missing`, `haversine_from_fake_coords`, `coord_suspect`, `circuity_ratio`, `circuity_ratio_capped`. `distance` byte-identical to raw. |
| `validation_clean.csv` | 12,000 rows, 18 columns. Same treatment, no target. |
| `december_clean.csv` | 31 rows, 16 columns. Coordinates reconstructed from the city map; `distance` still exactly 360. |

### `data/features/` — output of `src/features.py`

| file | what it is |
|---|---|
| `train_features.csv` | 48,000 rows with the 15 model features, `log_posted_rate`, and the excluded columns retained for traceability. |
| `validation_features.csv` | 12,000 rows, same feature pipeline, no target. |
| `december_features.csv` | 31 rows, same feature pipeline. |
| `feature_manifest.json` | The contract: the 15 built features, the champion's final 12, the three dropped by ablation, category levels shared across all three files, and excluded columns with reasons. `load_features()` reads this to restore category dtypes a CSV round-trip would otherwise lose. |
| `city_region_map.csv` | All 72 cities → state → Census region, with `in_train` and the distance-based evidence for each ambiguous name. The one input drawn from outside knowledge, so kept auditable as data. |

---

## Results (`results/`)

Model comparison outputs, from `src/models.py` and `src/december_curve.py`.

| file | what it is |
|---|---|
| `model_comparison.md` | **The written comparison and final selection.** Protocol, results table, per-fold stability, budget parity, findings, the feature ablation, and the final 12-feature model. |
| `model_comparison.csv` | The results table: six rungs with WMAPE, spread, RMSE, MAE. |
| `model_comparison_per_fold.csv` | Per-fold WMAPE for every rung — the stability check. |
| `lightgbm_gain_importance.csv` | Gain and split counts for all 15 features. Note: from default LightGBM, not the champion, and gain is an in-sample structural measure. |
| `lightgbm_tuning_trials.csv` | All 8 LightGBM trials, ranked. Also the source `src/december_curve.py` reads the winning config from. |
| `catboost_tuning_trials.csv` | All 8 CatBoost trials, ranked. |
| `december_predictions.csv` | Both tuned models' December curves side by side, with per-day difference. |
| `december_curve_comparison.png` | Chart of those two curves against the training anchor for the lane. |

---

## Diagnostics (`diagnostics/`)

Output of `src/model_diagnostics.py`.

| file | what it is |
|---|---|
| `december_january_wrap.png` | The frozen lane extended Dec 1 → Jan 15. Shows a $0.00 step across the year boundary — the evidence that the December dip is a cyclical-encoding artifact, not learned holiday behaviour. |
| `catboost_regularisation.png` | CatBoost's December curve at `l2_leaf_reg` 12.0 vs 3.0. Shows the flatness is structural, not a regularisation setting. |
| `feature_ablation.csv` | Leave-one-out ablation. `circuity_ratio_capped`, `weight_is_missing` and `coord_suspect` were dropped from the final model; the region pair was kept. |
| `region_cold_city_test.csv` | Whether region features help on cities absent from training. They don't — the fallback hypothesis is unsupported. |

---

## EDA report (`eda/`)

| file | what it is |
|---|---|
| `eda_report.html` | Self-contained report, 11 sections, all 24 charts embedded as base64 — no external dependencies, opens anywhere. |
| `eda/img/` | The same 24 charts as individual PNGs, numbered in report order (`01-target-posted-rate-raw.png` … `24-daily-mean-rate-per-mile.png`), for reuse in the write-up. |

---

## Notes

**The final model** is CatBoost on 12 features — see `results/model_comparison.md`
for the ablation evidence and the full feature list.

**Two December files.** `december-chart-inputs.csv` (hyphens) is Spotter's untouched original; `december_chart_inputs.csv` (underscores) is the filled submission copy. The scorer is pointed at the second.

**Path flexibility.** The brief describes files under `data/` with underscores; the shipped archive puts them at the repo root with hyphens. Every module accepts either.

**Not in the repo.** `__pycache__/` is generated by Python. A `pandas<3` virtualenv is needed to run `score.py` (both conda envs here carry pandas 3.x) — see `RUNNING.md`.
