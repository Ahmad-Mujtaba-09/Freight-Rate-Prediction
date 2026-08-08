"""
Trains the locked champion on all labelled data and writes the submission files.

CatBoost (depth 6, lr 0.03, l2_leaf_reg 12.0, 900 iterations) on 12 features —
the model features minus circuity_ratio_capped, weight_is_missing and
coord_suspect, none of which the ablation showed contributing. Outputs are
verified against the provided templates; nothing is adjusted after prediction.

    python -m src.predict
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .features import (CHAMPION_DROPPED_FEATURES, CHAMPION_FEATURES, LOG_TARGET,
                           TARGET, load_features, modeling_frame)
    from .models import CatBoostWrapper
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.features import (CHAMPION_DROPPED_FEATURES, CHAMPION_FEATURES, LOG_TARGET,
                              TARGET, load_features, modeling_frame)
    from src.models import CatBoostWrapper


ROOT = Path(__file__).resolve().parent.parent

# Repo root, matching the names score.py is invoked with. Raw files stay untouched.
VALIDATION_OUTPUT = ROOT / "validation_predictions.csv"
DECEMBER_OUTPUT = ROOT / "december_chart_inputs.csv"

VALIDATION_TEMPLATE = ROOT / "validation-predictions-template.csv"
DECEMBER_TEMPLATE = ROOT / "december-chart-inputs.csv"

ID_COL = "load_id"
PREDICTION_COL = "predicted_rate"

# Locked; not re-tuned here.
CHAMPION = {
    "depth": 6,
    "learning_rate": 0.03,
    "l2_leaf_reg": 12.0,
    "iterations": 900,
}

# The seven columns score.py requires, in this order.
DECEMBER_COLUMNS = ["pickup", "delivery", "distance", "equipment", "weight", "date",
                    PREDICTION_COL]

# Substrings that must never appear in a feature name.
FORBIDDEN_MARKERS = ("_lat", "_lon", "haversine", "bearing", "market_index",
                     "quote_signal")


class PredictionError(RuntimeError):
    """Raised when an output would not satisfy the scorer."""


def heading(title: str) -> None:
    print(f"\n{'=' * 78}\n{title.upper()}\n{'=' * 78}")


def check(passed: bool, message: str, failures: list[str]) -> bool:
    print(f"  [{'PASS' if passed else 'FAIL'}] {message}")
    if not passed:
        failures.append(message)
    return passed


def champion_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """The champion's 12 features, by dropping ablated columns before modeling_frame.

    The feature list lives in src/features.py so the manifest cannot drift from it.
    """
    return modeling_frame(frame.drop(columns=CHAMPION_DROPPED_FEATURES, errors="ignore"))


def main() -> None:
    failures: list[str] = []

    heading("1. training the champion on all labelled data")
    train = load_features("train")
    X_train = champion_frame(train)
    y_train = train[LOG_TARGET].to_numpy(dtype=float)

    print(f"  rows: {len(train):,} (all of "
          f"{pd.to_datetime(train['date']).min().date()} to "
          f"{pd.to_datetime(train['date']).max().date()} — nothing held back)")
    print(f"  config: CatBoost {CHAMPION}")
    print(f"  target: {LOG_TARGET}, inverted with expm1 at predict time")
    print(f"\n  Features used ({X_train.shape[1]}):")
    for name in X_train.columns:
        print(f"    - {name}  [{X_train[name].dtype}]")
    print(f"\n  Dropped per the ablation ({len(CHAMPION_DROPPED_FEATURES)}): "
          f"{', '.join(CHAMPION_DROPPED_FEATURES)}")

    print("\n  Feature-set assertions:")
    check(X_train.shape[1] == 12, f"exactly 12 features (got {X_train.shape[1]})", failures)
    check(list(X_train.columns) == CHAMPION_FEATURES,
          "feature list matches CHAMPION_FEATURES exactly", failures)
    for dropped in CHAMPION_DROPPED_FEATURES:
        check(dropped not in X_train.columns, f"{dropped} excluded", failures)
    offenders = [c for c in X_train.columns
                 if any(m in c.lower() for m in FORBIDDEN_MARKERS)]
    check(not offenders,
          f"no coordinate / haversine / market_index / quote_signal columns "
          f"({offenders or 'none found'})", failures)
    check("date" not in X_train.columns, "raw `date` excluded (cyclical features carry it)",
          failures)
    check(ID_COL not in X_train.columns, "load_id excluded (key, not a feature)", failures)
    check(TARGET not in X_train.columns and LOG_TARGET not in X_train.columns,
          "no target column leaked into the features", failures)

    print("\n  Fitting ...", flush=True)
    model = CatBoostWrapper(**CHAMPION)
    model.fit(X_train, y_train)
    print("  Done.")

    heading("2. predicting validation.csv")
    validation = load_features("validation")
    X_validation = champion_frame(validation)
    check(list(X_validation.columns) == list(X_train.columns),
          "validation features match the training features exactly", failures)

    validation_dollars = np.expm1(model.predict(X_validation))
    print(f"\n  rows predicted: {len(validation_dollars):,}")
    check(len(validation_dollars) == 12_000,
          f"exactly 12,000 predictions (got {len(validation_dollars):,})", failures)
    check(bool(np.isfinite(validation_dollars).all()), "all predictions finite", failures)
    check(bool((validation_dollars > 0).all()),
          f"all predictions strictly positive (min ${validation_dollars.min():,.2f})", failures)

    print(f"\n  predicted dollars — min ${validation_dollars.min():,.2f} | "
          f"median ${np.median(validation_dollars):,.2f} | "
          f"max ${validation_dollars.max():,.2f}")
    print(f"  training actuals  — min ${train[TARGET].min():,.2f} | "
          f"median ${train[TARGET].median():,.2f} | "
          f"max ${train[TARGET].max():,.2f}")
    per_mile = validation_dollars / validation["distance"].to_numpy(dtype=float)
    print(f"  implied $/mile    — min ${per_mile.min():.2f} | "
          f"median ${np.median(per_mile):.2f} | max ${per_mile.max():.2f}  "
          f"(training median ${(train[TARGET] / train['distance']).median():.2f})")

    heading("3. predicting december")
    december = load_features("december")
    december["date"] = pd.to_datetime(december["date"])
    december = december.sort_values("date").reset_index(drop=True)
    X_december = champion_frame(december)
    check(list(X_december.columns) == list(X_train.columns),
          "December features match the training features exactly", failures)

    december_dollars = np.expm1(model.predict(X_december))
    check(len(december_dollars) == 31, f"exactly 31 rows (got {len(december_dollars)})",
          failures)
    check(bool((december_dollars > 0).all()), "all December predictions positive", failures)
    check(bool(np.isfinite(december_dollars).all()), "all December predictions finite",
          failures)

    print(f"\n  December curve — min ${december_dollars.min():,.2f} | "
          f"max ${december_dollars.max():,.2f} | "
          f"range ${december_dollars.max() - december_dollars.min():,.2f} "
          f"({(december_dollars.max() / december_dollars.min() - 1) * 100:.2f}%)")
    print(f"  Dec 1 ${december_dollars[0]:,.2f} -> Dec 31 ${december_dollars[-1]:,.2f} "
          f"({december_dollars[-1] - december_dollars[0]:+,.2f})")

    heading("4. writing submission files")

    # Merge onto the template so IDs and order come from it, not from our row order.
    template = pd.read_csv(VALIDATION_TEMPLATE)
    predicted = pd.DataFrame({ID_COL: validation[ID_COL].astype(str),
                              PREDICTION_COL: validation_dollars})
    merged = template[[ID_COL]].merge(predicted, on=ID_COL, how="left", validate="one_to_one")
    check(not merged[PREDICTION_COL].isna().any(),
          f"every template load_id received a prediction "
          f"({int(merged[PREDICTION_COL].isna().sum())} missing)", failures)
    merged[PREDICTION_COL] = merged[PREDICTION_COL].round(2)
    merged.to_csv(VALIDATION_OUTPUT, index=False)
    print(f"  {VALIDATION_OUTPUT.relative_to(ROOT)}  "
          f"({len(merged):,} rows, columns {list(merged.columns)})")

    # Start from the shipped template so the six fixed columns survive untouched.
    december_out = pd.read_csv(DECEMBER_TEMPLATE)
    december_out["date"] = pd.to_datetime(december_out["date"])
    lookup = dict(zip(december["date"], december_dollars))
    december_out[PREDICTION_COL] = december_out["date"].map(lookup).round(2)
    check(not december_out[PREDICTION_COL].isna().any(),
          "every December date received a prediction", failures)
    december_out["date"] = december_out["date"].dt.strftime("%Y-%m-%d")
    december_out = december_out[DECEMBER_COLUMNS]
    december_out.to_csv(DECEMBER_OUTPUT, index=False)
    print(f"  {DECEMBER_OUTPUT.relative_to(ROOT)}  "
          f"({len(december_out)} rows, columns {list(december_out.columns)})")

    heading("5. verification against the templates")
    written = pd.read_csv(VALIDATION_OUTPUT)

    print("  validation_predictions.csv:")
    check(list(written.columns) == [ID_COL, PREDICTION_COL],
          f"columns are exactly [load_id, predicted_rate] (got {list(written.columns)})",
          failures)
    check(len(written) == len(template),
          f"row count matches the template ({len(written):,} vs {len(template):,})", failures)
    check(set(written[ID_COL]) == set(template[ID_COL]), "load_id sets are identical", failures)
    check(list(written[ID_COL]) == list(template[ID_COL]),
          "load_id order matches the template exactly", failures)
    check(not written[ID_COL].duplicated().any(), "no duplicate load_id", failures)
    check(not written[PREDICTION_COL].isna().any(),
          f"no nulls in predicted_rate ({int(written[PREDICTION_COL].isna().sum())} found)",
          failures)
    check(bool((written[PREDICTION_COL] > 0).all()), "all predicted_rate values positive",
          failures)

    header = VALIDATION_OUTPUT.read_text(encoding="utf-8").splitlines()[0]
    template_header = VALIDATION_TEMPLATE.read_text(encoding="utf-8").splitlines()[0]
    check(header == template_header,
          f"header byte-identical to the template ({header!r})", failures)

    print("\n  december_chart_inputs.csv:")
    written_december = pd.read_csv(DECEMBER_OUTPUT)
    template_december = pd.read_csv(DECEMBER_TEMPLATE)
    check(list(written_december.columns) == DECEMBER_COLUMNS,
          f"columns and order preserved (got {list(written_december.columns)})", failures)
    check(len(written_december) == 31, f"31 rows (got {len(written_december)})", failures)
    for column in ("pickup", "delivery", "equipment"):
        same = written_december[column].equals(template_december[column])
        check(same, f"{column} unchanged from the template", failures)
    for column in ("distance", "weight"):
        same = bool(np.allclose(written_december[column], template_december[column]))
        check(same, f"{column} unchanged from the template", failures)
    check(list(written_december["date"]) == list(template_december["date"]),
          "dates unchanged from the template", failures)
    check(bool((written_december[PREDICTION_COL] > 0).all()),
          "all December predicted_rate values positive", failures)

    heading("summary")
    print(f"  validation_predictions.csv   {len(written):,} rows")
    print(f"  december_chart_inputs.csv    {len(written_december)} rows")
    print(f"  December curve               ${december_dollars.min():,.2f} - "
          f"${december_dollars.max():,.2f}  "
          f"(range {(december_dollars.max() / december_dollars.min() - 1) * 100:.2f}%)")
    print(f"\n  checks run: {len(failures) + sum(1 for _ in range(0))} failures" if failures
          else "\n  ALL CHECKS PASSED")
    if failures:
        print("  FAILURES:")
        for failure in failures:
            print(f"    - {failure}")
        raise PredictionError(f"{len(failures)} verification check(s) failed")

    print("\n  Next: run the scorer in a pandas<3 environment —")
    print("    python score.py --predictions validation_predictions.csv \\")
    print("                    --december-predictions december_chart_inputs.csv")


if __name__ == "__main__":
    main()
