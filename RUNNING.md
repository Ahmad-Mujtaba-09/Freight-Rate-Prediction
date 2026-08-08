# Running this solution

Reproduces every step from the raw CSVs. Spotter's own `readme.md`, `score.py`
and `requirements.txt` are left exactly as shipped.

## Setup

```bash
conda create -n freight python=3.12 -y && conda activate freight
pip install -r requirements-ml.txt
```

`requirements-ml.txt` covers the solution code. `requirements.txt` is Spotter's
scorer file — install it separately when you run `score.py`.

> **Version note.** The scorer pins `pandas>=2.0,<3`. The solution runs on
> pandas 2.x and 3.x alike, but if you score in the same environment, keep
> pandas below 3.0 so `score.py` matches its declared requirement.

Verify before running anything long:

```bash
python run_pipeline.py --check
```

## Run everything

```bash
python run_pipeline.py                      # all steps
python run_pipeline.py 2>&1 | tee pipeline.log
```

Output is unbuffered, so progress is visible as it goes. Total runtime is
dominated by the model ladder (~30 min); everything else finishes in under two
minutes.

## Run part of it

```bash
python run_pipeline.py --list               # steps + whether outputs exist
python run_pipeline.py --skip models        # everything but the slow step
python run_pipeline.py --only features      # a single step
python run_pipeline.py --dry-run            # show the plan, execute nothing
```

Each step can also be run on its own:

```bash
python -m src.clean
python -m src.features
python -m src.validation
python -m src.models
python -m src.december_curve
python -m src.model_diagnostics
python -m src.predict
python -m src.build_report      # after score.py has produced the chart
```

Order matters on a first run: `features` reads `data/clean/`; `validation`,
`models` and `model_diagnostics` read `data/features/`; `december_curve` reads the
tuning trials in `results/`.

## Pipeline steps

| step | module | writes | runtime |
|---|---|---|---|
| `eda` | `src.eda` | `eda/eda_report.html`, `eda/img/` (24 charts) | ~1 min |
| `clean` | `src.clean` | `data/clean/` (3 CSVs) | ~5 s |
| `features` | `src.features` | `data/features/` (3 CSVs + manifest + city map) | ~10 s |
| `validation` | `src.validation` | nothing — prints the fold table | ~10 s |
| `models` | `src.models` | `results/` (comparison + importances + trials) | **~30 min** |
| `december_curve` | `src.december_curve` | `results/december_*` (curve + predictions) | ~3 min |
| `model_diagnostics` | `src.model_diagnostics` | `diagnostics/` (wrap test, regularisation test, ablation) | ~12 min |
| `predict` | `src.predict` | `validation_predictions.csv`, `december_chart_inputs.csv` | ~2 min |

Every step is idempotent and rewrites only its own outputs. The raw CSVs are
never modified — `src.clean` reads them and writes elsewhere.

## What each step guarantees

Each module self-verifies and prints the evidence rather than asking you to
trust it.

- **`clean`** — row counts unchanged (48,000 / 12,000 / 31); `distance` compared
  against the raw files and confirmed byte-identical; December's fixed 360 mi
  preserved for `score.py`.
- **`features`** — the 72-city region table printed before use, and the build
  *aborts* if any city is unmapped; December confirmed to have all 15 model
  features with no nulls; asserts no coordinate-derived column reached the
  feature list.
- **`validation`** — asserts `max(train date) < min(val date)` on every fold and
  raises rather than returning a leaking split. No `train_test_split`, no
  `KFold`, no shuffling anywhere.
- **`models`** — asserts the two GBMs searched the same number of hyperparameter
  combinations, *and* that every grid parameter actually moved the score, before
  reporting any comparison.
- **`model_diagnostics`** — reports when a requested analysis cannot be computed
  (the unseen-city slice is empty by construction) rather than returning a
  misleading number.
- **`predict`** — asserts the champion's 12-feature list matches
  `CHAMPION_FEATURES` exactly, that no excluded column reached the model, and
  that both submission files match the provided templates before writing.

## Reading the outputs

```bash
xdg-open eda/eda_report.html            # standalone; charts embedded as base64
cat results/model_comparison.csv        # the model ladder
cat results/model_comparison.md         # the written comparison + findings
cat diagnostics/feature_ablation.csv    # leave-one-out ablation
cat data/features/city_region_map.csv   # city -> state -> region, 72 rows
jupyter lab src/analyze_clean.ipynb     # interactive review of the clean data
```

## Importing the modules

Everything is importable, so a notebook or later work can reuse it:

```python
from src.clean import clean_all
from src.features import load_features, modeling_frame, MODEL_FEATURES
from src.validation import expanding_window_folds, final_holdout, cross_validate, evaluate
from src.models import lightgbm_factory, catboost_factory

train = load_features("train")          # category dtypes restored from the manifest
folds = expanding_window_folds(train)   # 5 expanding-window folds, time-ordered
result = cross_validate(lightgbm_factory(), frame=train, folds=folds)
print(result.to_frame())
```

`load_features()` matters: a CSV round-trip drops pandas category dtype, and
rebuilding categories per file would give the same city different integer codes
in train and at predict time. The manifest keeps them aligned.

## Scoring the submission

`src/predict.py` writes `validation_predictions.csv` and the filled
`december_chart_inputs.csv`. Validate them with Spotter's scorer, in a pandas 2.x
environment:

```bash
python -m venv .venv-scorer && .venv-scorer/bin/pip install -r requirements.txt
.venv-scorer/bin/python score.py \
    --predictions validation_predictions.csv \
    --december-predictions december_chart_inputs.csv
```

It validates the formats and writes `scorer_results/candidate_december.png`.

## Adding a model

`cross_validate` takes any no-argument callable returning a fresh unfitted
estimator with `.fit(X, y)` / `.predict(X)`. Nothing model-specific lives in the
harness:

```python
from src.validation import cross_validate

def my_factory():
    return MyRegressor(...)             # predicts on the log scale

cross_validate(my_factory, frame=train)  # scored in dollars via expm1
```

Pass `predicts_log=False` if your estimator predicts dollars directly.
