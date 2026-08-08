"""
Temporal validation harness: time-ordered folds and dollar-scale metrics.

No model is trained or chosen here. Splits are ordered by month so no fold ever
trains on data later than what it validates; there is no shuffling and no seed.
Models train on log_posted_rate, but every metric is computed in dollars after
expm1, since log-scale error understates misses on expensive loads.

    python -m src.validation
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, Sequence

import numpy as np
import pandas as pd

try:  # imported as a package member: from src.validation import ...
    from .features import LOG_TARGET, TARGET, load_features, modeling_frame
except ImportError:  # run directly: python src/validation.py
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.features import LOG_TARGET, TARGET, load_features, modeling_frame


DATE_COL = "date"

# June is the earliest validation month; earlier leaves too little training data.
CV_VALIDATION_MONTHS = ["2025-06", "2025-07", "2025-08", "2025-09", "2025-10"]

# Two-month horizon, mirroring the real Nov-Dec gap more closely than one-month folds.
HOLDOUT_TRAIN_MONTHS = ("2025-01", "2025-08")
HOLDOUT_VALIDATION_MONTHS = ("2025-09", "2025-10")

MONTH_NAMES = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}


class ValidationError(RuntimeError):
    """Raised when a split would leak future information."""


class Estimator(Protocol):
    """Minimal contract for `model_factory()`, so any library can be plugged in."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Estimator": ...

    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


ModelFactory = Callable[[], Estimator]


@dataclass(frozen=True)
class Fold:
    """One time-ordered split, held as row indices rather than copies of the data."""

    name: str
    train_index: np.ndarray
    validation_index: np.ndarray
    train_months: list[str]
    validation_months: list[str]
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp

    @property
    def train_span(self) -> str:
        return month_span(self.train_months)

    @property
    def validation_span(self) -> str:
        return month_span(self.validation_months)

    def is_time_ordered(self) -> bool:
        """No-leak condition: all training data strictly predates validation."""
        return bool(self.train_end < self.validation_start)


def month_span(months: Sequence[str]) -> str:
    """['2025-01', ..., '2025-05'] -> 'Jan-May'."""
    if not months:
        return "-"
    first, last = months[0], months[-1]
    start = MONTH_NAMES[int(first.split("-")[1])]
    end = MONTH_NAMES[int(last.split("-")[1])]
    return start if first == last else f"{start}-{end}"


def month_series(frame: pd.DataFrame) -> pd.Series:
    dates = pd.to_datetime(frame[DATE_COL], errors="coerce")
    if dates.isna().any():
        raise ValidationError(f"{int(dates.isna().sum())} unparseable dates in {DATE_COL}")
    return dates.dt.to_period("M").astype(str)


def _build_fold(
    name: str,
    frame: pd.DataFrame,
    train_months: list[str],
    validation_months: list[str],
) -> Fold:
    months = month_series(frame)
    dates = pd.to_datetime(frame[DATE_COL])

    train_mask = months.isin(train_months).to_numpy()
    validation_mask = months.isin(validation_months).to_numpy()

    if not train_mask.any():
        raise ValidationError(f"{name}: no rows in training months {train_months}")
    if not validation_mask.any():
        raise ValidationError(f"{name}: no rows in validation months {validation_months}")
    if (train_mask & validation_mask).any():
        raise ValidationError(f"{name}: a row landed in both sides of the split")

    fold = Fold(
        name=name,
        train_index=np.flatnonzero(train_mask),
        validation_index=np.flatnonzero(validation_mask),
        train_months=sorted(train_months),
        validation_months=sorted(validation_months),
        train_start=dates[train_mask].min(),
        train_end=dates[train_mask].max(),
        validation_start=dates[validation_mask].min(),
        validation_end=dates[validation_mask].max(),
    )

    # Refuse to hand back a leaking fold rather than merely reporting it.
    if not fold.is_time_ordered():
        raise ValidationError(
            f"{name}: training data reaches {fold.train_end.date()}, at or past the "
            f"validation start {fold.validation_start.date()} — this split leaks"
        )
    return fold


def expanding_window_folds(frame: pd.DataFrame | None = None) -> list[Fold]:
    """Five folds; each trains on every month strictly before its validation month.

    Expanding rather than sliding, so each fold sees all history available at that point.
    """
    frame = load_features("train") if frame is None else frame
    months = month_series(frame)
    available = sorted(months.unique())

    folds = []
    for position, validation_month in enumerate(CV_VALIDATION_MONTHS, start=1):
        if validation_month not in available:
            raise ValidationError(f"validation month {validation_month} absent from the data")
        train_months = [m for m in available if m < validation_month]
        folds.append(
            _build_fold(f"fold_{position}", frame, train_months, [validation_month])
        )
    return folds


def final_holdout(frame: pd.DataFrame | None = None) -> Fold:
    """The headline forward split: train Jan-Aug, validate Sep-Oct."""
    frame = load_features("train") if frame is None else frame
    months = month_series(frame)
    available = sorted(months.unique())

    train_low, train_high = HOLDOUT_TRAIN_MONTHS
    validation_low, validation_high = HOLDOUT_VALIDATION_MONTHS
    train_months = [m for m in available if train_low <= m <= train_high]
    validation_months = [m for m in available if validation_low <= m <= validation_high]
    return _build_fold("final_holdout", frame, train_months, validation_months)


def back_transform(log_predictions: np.ndarray) -> np.ndarray:
    """Invert the log1p target; every metric runs downstream of this."""
    return np.expm1(np.asarray(log_predictions, dtype=float))


def evaluate(y_true: np.ndarray, y_predicted: np.ndarray) -> dict[str, float]:
    """WMAPE, RMSE and MAE on dollar values; inputs must already be back-transformed.

    WMAPE rather than MAPE because rates span $57-$25,533 and MAPE lets cheap loads dominate.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_predicted = np.asarray(y_predicted, dtype=float)
    if y_true.shape != y_predicted.shape:
        raise ValidationError(
            f"shape mismatch: y_true {y_true.shape} vs y_predicted {y_predicted.shape}"
        )
    if not np.isfinite(y_predicted).all():
        raise ValidationError("predictions contain NaN or inf")

    error = y_true - y_predicted
    denominator = np.abs(y_true).sum()
    return {
        "wmape": float(np.abs(error).sum() / denominator * 100) if denominator else float("nan"),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "n": int(y_true.size),
    }


@dataclass
class FoldResult:
    fold: Fold
    metrics: dict[str, float]


@dataclass
class CrossValidationResult:
    fold_results: list[FoldResult]
    mean_metrics: dict[str, float]

    def to_frame(self) -> pd.DataFrame:
        rows = [
            {"fold": r.fold.name,
             "train": r.fold.train_span,
             "validate": r.fold.validation_span,
             "train_rows": r.fold.train_index.size,
             "val_rows": r.fold.validation_index.size,
             "wmape_pct": round(r.metrics["wmape"], 4),
             "rmse_usd": round(r.metrics["rmse"], 2),
             "mae_usd": round(r.metrics["mae"], 2)}
            for r in self.fold_results
        ]
        rows.append({
            "fold": "MEAN", "train": "", "validate": "",
            "train_rows": "", "val_rows": "",
            "wmape_pct": round(self.mean_metrics["wmape"], 4),
            "rmse_usd": round(self.mean_metrics["rmse"], 2),
            "mae_usd": round(self.mean_metrics["mae"], 2),
        })
        return pd.DataFrame(rows)


def cross_validate(
    model_factory: ModelFactory,
    frame: pd.DataFrame | None = None,
    folds: list[Fold] | None = None,
    predicts_log: bool = True,
    verbose: bool = True,
) -> CrossValidationResult:
    """Run a model factory over the folds, scoring in dollars.

    Set `predicts_log=False` if the estimator predicts dollars rather than the log target.
    """
    frame = load_features("train") if frame is None else frame
    folds = expanding_window_folds(frame) if folds is None else folds

    features = modeling_frame(frame)
    y_log = frame[LOG_TARGET].to_numpy(dtype=float)
    y_dollars = frame[TARGET].to_numpy(dtype=float)

    results = []
    for fold in folds:
        if not fold.is_time_ordered():
            raise ValidationError(f"{fold.name} is not time-ordered; refusing to run")

        X_train = features.iloc[fold.train_index]
        X_validation = features.iloc[fold.validation_index]
        y_train = y_log[fold.train_index] if predicts_log else y_dollars[fold.train_index]

        model = model_factory()
        model.fit(X_train, y_train)
        raw_predictions = np.asarray(model.predict(X_validation), dtype=float)

        predictions = back_transform(raw_predictions) if predicts_log else raw_predictions
        metrics = evaluate(y_dollars[fold.validation_index], predictions)
        results.append(FoldResult(fold=fold, metrics=metrics))

        if verbose:
            print(f"  {fold.name}: train {fold.train_span} ({fold.train_index.size:,} rows) "
                  f"-> validate {fold.validation_span} ({fold.validation_index.size:,} rows)  "
                  f"WMAPE {metrics['wmape']:.3f}%  RMSE ${metrics['rmse']:,.2f}")

    mean_metrics = {
        key: float(np.mean([r.metrics[key] for r in results]))
        for key in ("wmape", "rmse", "mae")
    }
    mean_metrics["n"] = int(sum(r.metrics["n"] for r in results))
    return CrossValidationResult(fold_results=results, mean_metrics=mean_metrics)


def heading(title: str) -> None:
    print(f"\n{'=' * 78}\n{title.upper()}\n{'=' * 78}")


def fold_table(folds: Sequence[Fold]) -> pd.DataFrame:
    return pd.DataFrame([
        {"fold": f.name,
         "train_months": f.train_span,
         "val_month": f.validation_span,
         "train_rows": f"{f.train_index.size:,}",
         "val_rows": f"{f.validation_index.size:,}",
         "train_dates": f"{f.train_start.date()} .. {f.train_end.date()}",
         "val_dates": f"{f.validation_start.date()} .. {f.validation_end.date()}"}
        for f in folds
    ])


def print_leakage_assertions(folds: Sequence[Fold]) -> bool:
    all_passed = True
    for fold in folds:
        passed = fold.is_time_ordered()
        all_passed = all_passed and passed
        gap = (fold.validation_start - fold.train_end).days
        print(f"  [{'PASS' if passed else 'FAIL'}] {fold.name:<14} "
              f"max(train) {fold.train_end.date()} < min(val) {fold.validation_start.date()}  "
              f"(gap {gap} day{'s' if gap != 1 else ''})")
    return all_passed


class _SmokeTestMeanPredictor:
    """Smoke test, not a model: predicts the training mean, ignoring every feature."""

    def __init__(self) -> None:
        self.constant: float = 0.0

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "_SmokeTestMeanPredictor":
        self.constant = float(np.mean(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.constant, dtype=float)


def main() -> None:
    heading("loading features")
    train = load_features("train")
    months = month_series(train)
    print(f"  train_features: {len(train):,} rows, "
          f"{months.min()} .. {months.max()} ({months.nunique()} months)")
    print(f"  target: {LOG_TARGET} (trained on), scored against {TARGET} in dollars")
    print(f"  model features: {modeling_frame(train).shape[1]}")

    heading("expanding-window cv folds")
    folds = expanding_window_folds(train)
    print(fold_table(folds).to_string(index=False))
    print(f"\n  Rows per month: "
          f"{ {m: int(c) for m, c in months.value_counts().sort_index().items()} }")

    heading("leakage assertions — max(train date) < min(val date)")
    folds_ok = print_leakage_assertions(folds)

    heading("final forward holdout")
    holdout = final_holdout(train)
    print(fold_table([holdout]).to_string(index=False))
    expected_train = month_span([f"2025-{m:02d}" for m in range(1, 9)])
    expected_validation = month_span(["2025-09", "2025-10"])
    train_ok = holdout.train_span == expected_train
    validation_ok = holdout.validation_span == expected_validation
    print(f"\n  [{'PASS' if train_ok else 'FAIL'}] train months are {expected_train} "
          f"(got {holdout.train_span})")
    print(f"  [{'PASS' if validation_ok else 'FAIL'}] validation months are {expected_validation} "
          f"(got {holdout.validation_span})")
    holdout_ok = print_leakage_assertions([holdout])
    print(f"  holdout covers {holdout.train_index.size:,} train / "
          f"{holdout.validation_index.size:,} validation rows "
          f"({holdout.train_index.size + holdout.validation_index.size:,} of {len(train):,} — "
          f"the remainder is unused by this split)")

    heading("smoke test — trivial mean predictor, NOT a model")
    print("  Predicts the training mean for every row, ignoring every feature.")
    print("  Purpose: prove the scaffold runs and the metric computes. These numbers")
    print("  are a floor for the model comparison to beat, not a result.\n")
    smoke = cross_validate(lambda: _SmokeTestMeanPredictor(), frame=train, folds=folds)
    print()
    print(smoke.to_frame().to_string(index=False))

    heading("metric sanity check")
    y_true = np.array([1000.0, 2000.0, 500.0])
    print(f"  perfect prediction      -> {evaluate(y_true, y_true)}")
    print(f"  +10% on every load      -> "
          f"{ {k: round(v, 4) for k, v in evaluate(y_true, y_true * 1.1).items()} }")
    log_true = np.log1p(y_true)
    print(f"  back_transform(log1p(y)) recovers y: "
          f"{np.allclose(back_transform(log_true), y_true)}")
    print("  (metric is computed in dollars only — never on the log scale)")

    heading("summary")
    print(f"  expanding-window folds: {len(folds)}  (validate "
          f"{', '.join(f.validation_span for f in folds)})")
    print(f"  leakage assertions:     {'ALL PASS' if folds_ok else 'FAILURES PRESENT'}")
    print(f"  final holdout:          {holdout.train_span} -> {holdout.validation_span}  "
          f"{'PASS' if train_ok and validation_ok and holdout_ok else 'FAIL'}")
    print("  splitting method:       month-ordered only — no train_test_split, no KFold,")
    print("                          no ShuffleSplit, no random_state, no shuffling")
    print("  metric:                 WMAPE + RMSE on expm1-inverted dollars")
    print("\n  Harness built and self-verified. No model trained, no tuning — as scoped.")


if __name__ == "__main__":
    main()
