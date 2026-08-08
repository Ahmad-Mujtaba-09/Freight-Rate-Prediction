"""
Model ladder: mean predictor, distance-only baseline, LightGBM and CatBoost.

Every rung runs through the same folds via `cross_validate`, on the same feature
frame, with the same tuning budget — asserted at run time, including that each
grid parameter actually moves the score. Stops at the comparison table: no
champion is chosen and nothing is retrained on all data.

    python -m src.models
"""

from __future__ import annotations

import itertools
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

try:  # imported as a package member
    from .features import LOG_TARGET, TARGET, load_features, modeling_frame
    from .validation import CrossValidationResult, cross_validate, expanding_window_folds
except ImportError:  # run directly: python src/models.py
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.features import LOG_TARGET, TARGET, load_features, modeling_frame
    from src.validation import CrossValidationResult, cross_validate, expanding_window_folds

import lightgbm as lgb
from catboost import CatBoostRegressor, Pool


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
RESULTS_PATH = RESULTS_DIR / "model_comparison.csv"

SEED = 42

# Floor from the smoke test in src/validation.py; carried in rather than rebuilt.
MEAN_PREDICTOR_FLOOR = {
    "wmape": 47.9691,
    "rmse": 1598.20,
    "mae": 1154.82,
    "per_fold_wmape": [48.4266, 47.5490, 47.5733, 47.9950, 48.3013],
}

DISTANCE_ONLY_FEATURES = ["distance"]

# Both GBMs search exactly this many combinations. Parity is asserted, not assumed.
TUNING_BUDGET = 8

LIGHTGBM_DEFAULTS: dict[str, Any] = {
    "objective": "regression",
    "n_estimators": 600,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 20,
    "subsample": 0.9,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "reg_lambda": 1.0,
    "max_cat_to_onehot": 4,
    "random_state": SEED,
    "n_jobs": -1,
    "verbose": -1,
}

CATBOOST_DEFAULTS: dict[str, Any] = {
    "loss_function": "RMSE",
    "iterations": 600,
    "learning_rate": 0.05,
    "depth": 6,
    # `min_data_in_leaf` omitted: under the default SymmetricTree policy CatBoost
    # accepts it, reports it back, then silently ignores it. l2_leaf_reg works.
    "l2_leaf_reg": 3.0,
    "random_seed": SEED,
    "allow_writing_files": False,
    "verbose": False,
    "thread_count": -1,
}

# Small, explicit grids — 8 combinations each, printed before the search runs.
LIGHTGBM_GRID = {
    "num_leaves": [31, 127],
    "learning_rate": [0.03, 0.08],
    "min_child_samples": [20, 60],
}
LIGHTGBM_GRID_FIXED = {"n_estimators": 900}

# l2_leaf_reg, not min_data_in_leaf — verified to change predictions here.
CATBOOST_GRID = {
    "depth": [6, 8],
    "learning_rate": [0.03, 0.08],
    "l2_leaf_reg": [3.0, 12.0],
}
CATBOOST_GRID_FIXED = {"iterations": 900}


class DistanceOnlyRegressor:
    """LightGBM on `distance` alone: the baseline every other rung must beat."""

    def __init__(self, **params: Any) -> None:
        self.params = {**LIGHTGBM_DEFAULTS, **params}
        self.model = lgb.LGBMRegressor(**self.params)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "DistanceOnlyRegressor":
        self.model.fit(X[DISTANCE_ONLY_FEATURES], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[DISTANCE_ONLY_FEATURES])


class LightGBMRegressor:
    """LightGBM on all 15 features, using its native categorical handling."""

    def __init__(self, **params: Any) -> None:
        self.params = {**LIGHTGBM_DEFAULTS, **params}
        self.model = lgb.LGBMRegressor(**self.params)
        self.feature_names: list[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LightGBMRegressor":
        self.feature_names = list(X.columns)
        categorical = [c for c in X.columns if str(X[c].dtype) == "category"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model.fit(X, y, categorical_feature=categorical)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def gain_importance(self) -> pd.DataFrame:
        gains = self.model.booster_.feature_importance(importance_type="gain")
        splits = self.model.booster_.feature_importance(importance_type="split")
        frame = pd.DataFrame({
            "feature": self.feature_names, "gain": gains, "splits": splits,
        }).sort_values("gain", ascending=False).reset_index(drop=True)
        frame["gain_pct"] = (frame["gain"] / frame["gain"].sum() * 100).round(3)
        return frame


class CatBoostWrapper:
    """CatBoost with native categoricals, materialised as strings at fit/predict time.

    The string conversion is a library requirement, not a feature difference.
    """

    def __init__(self, **params: Any) -> None:
        self.params = {**CATBOOST_DEFAULTS, **params}
        self.model = CatBoostRegressor(**self.params)
        self.categorical: list[str] = []

    @staticmethod
    def _prepare(X: pd.DataFrame, categorical: list[str]) -> pd.DataFrame:
        prepared = X.copy()
        for column in categorical:
            prepared[column] = prepared[column].astype(str).fillna("__missing__")
        return prepared

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "CatBoostWrapper":
        self.categorical = [c for c in X.columns if str(X[c].dtype) == "category"]
        prepared = self._prepare(X, self.categorical)
        self.model.fit(Pool(prepared, y, cat_features=self.categorical))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        prepared = self._prepare(X, self.categorical)
        return self.model.predict(Pool(prepared, cat_features=self.categorical))


ModelFactory = Callable[[], Any]


def distance_only_factory(**params: Any) -> ModelFactory:
    return lambda: DistanceOnlyRegressor(**params)


def lightgbm_factory(**params: Any) -> ModelFactory:
    return lambda: LightGBMRegressor(**params)


def catboost_factory(**params: Any) -> ModelFactory:
    return lambda: CatBoostWrapper(**params)


def grid_combinations(grid: dict[str, list], fixed: dict[str, Any]) -> list[dict[str, Any]]:
    keys = list(grid)
    return [
        {**fixed, **dict(zip(keys, values))}
        for values in itertools.product(*(grid[k] for k in keys))
    ]


@dataclass
class TuningResult:
    name: str
    trials: list[tuple[dict[str, Any], float]] = field(default_factory=list)
    best_params: dict[str, Any] = field(default_factory=dict)
    best_wmape: float = float("inf")
    best_result: CrossValidationResult | None = None

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([
            {**params, "cv_wmape_pct": round(score, 4)} for params, score in self.trials
        ]).sort_values("cv_wmape_pct").reset_index(drop=True)


def inert_parameters(result: TuningResult, grid: dict[str, list]) -> list[str]:
    """Grid parameters that never moved the CV score, i.e. the library ignored them.

    A silently-ignored parameter halves the search while the budget still looks matched.
    """
    inert = []
    for parameter in grid:
        others = [k for k in grid if k != parameter]
        pairs, identical = 0, 0
        for i, (params_a, score_a) in enumerate(result.trials):
            for params_b, score_b in result.trials[i + 1:]:
                if params_a[parameter] == params_b[parameter]:
                    continue
                if any(params_a[k] != params_b[k] for k in others):
                    continue
                pairs += 1
                identical += abs(score_a - score_b) < 1e-9
        if pairs and identical == pairs:
            inert.append(parameter)
    return inert


def report_inert_parameters(result: TuningResult, grid: dict[str, list]) -> int:
    """Print the effective, not merely declared, search size."""
    inert = inert_parameters(result, grid)
    effective = len(result.trials) // (2 ** len(inert)) if inert else len(result.trials)
    if inert:
        print(f"    WARNING: {result.name} parameter(s) {inert} changed nothing — the "
              f"library is ignoring them.")
        print(f"    Effective search: {effective} distinct configurations, "
              f"not {len(result.trials)}.")
    else:
        print(f"    All {len(result.trials)} combinations were distinct "
              f"(every grid parameter moved the score).")
    return effective


def tune(
    name: str,
    factory_builder: Callable[..., ModelFactory],
    grid: dict[str, list],
    fixed: dict[str, Any],
    frame: pd.DataFrame,
    folds: list,
) -> TuningResult:
    """Exhaustive grid search, selected on the same folds every rung is measured on."""
    combinations = grid_combinations(grid, fixed)
    result = TuningResult(name=name)
    for position, params in enumerate(combinations, start=1):
        started = time.perf_counter()
        cv = cross_validate(factory_builder(**params), frame=frame, folds=folds, verbose=False)
        score = cv.mean_metrics["wmape"]
        result.trials.append((params, score))
        tunable = {k: v for k, v in params.items() if k in grid}
        marker = ""
        if score < result.best_wmape:
            result.best_wmape, result.best_params, result.best_result = score, params, cv
            marker = "  <- best so far"
        print(f"    [{position}/{len(combinations)}] {tunable}  "
              f"WMAPE {score:.4f}%  ({time.perf_counter() - started:.1f}s){marker}")
    return result


def heading(title: str) -> None:
    print(f"\n{'=' * 78}\n{title.upper()}\n{'=' * 78}")


@dataclass
class Rung:
    name: str
    wmape: float
    rmse: float
    mae: float
    per_fold_wmape: list[float]
    features: int
    note: str = ""

    @property
    def spread(self) -> float:
        return max(self.per_fold_wmape) - min(self.per_fold_wmape)


def rung_from_cv(name: str, cv: CrossValidationResult, features: int, note: str = "") -> Rung:
    return Rung(
        name=name,
        wmape=cv.mean_metrics["wmape"],
        rmse=cv.mean_metrics["rmse"],
        mae=cv.mean_metrics["mae"],
        per_fold_wmape=[r.metrics["wmape"] for r in cv.fold_results],
        features=features,
        note=note,
    )


def results_frame(rungs: list[Rung]) -> pd.DataFrame:
    floor = MEAN_PREDICTOR_FLOOR["wmape"]
    return pd.DataFrame([
        {
            "model": r.name,
            "features": r.features,
            "cv_wmape_pct": round(r.wmape, 4),
            "wmape_spread": round(r.spread, 4),
            "wmape_min": round(min(r.per_fold_wmape), 4),
            "wmape_max": round(max(r.per_fold_wmape), 4),
            "rmse_usd": round(r.rmse, 2),
            "mae_usd": round(r.mae, 2),
            "vs_floor_pct_pts": round(floor - r.wmape, 4),
            "note": r.note,
        }
        for r in rungs
    ])


def per_fold_frame(rungs: list[Rung], fold_names: list[str]) -> pd.DataFrame:
    return pd.DataFrame([
        {"model": r.name,
         **{name: round(value, 4) for name, value in zip(fold_names, r.per_fold_wmape)},
         "mean": round(r.wmape, 4), "spread": round(r.spread, 4)}
        for r in rungs
    ])


def run_ladder(write: bool = True) -> tuple[pd.DataFrame, dict[str, Any]]:
    heading("setup")
    train = load_features("train")
    features = modeling_frame(train)
    folds = expanding_window_folds(train)
    fold_names = [f.name for f in folds]

    print(f"  rows: {len(train):,}   model features: {features.shape[1]}")
    print(f"  target: {LOG_TARGET} (log), scored on {TARGET} in dollars via expm1")
    print(f"  folds: {len(folds)} expanding-window "
          f"({', '.join(f.validation_span for f in folds)})")
    print("  every rung uses these identical folds through cross_validate()")
    print(f"  seed: {SEED} (estimator determinism; the folds carry no randomness)")

    rungs: list[Rung] = []
    artefacts: dict[str, Any] = {}

    # ---- Rung 1: mean predictor (carried in) ------------------------------
    heading("rung 1 — mean predictor (floor)")
    print("  Carried in from the validation harness smoke test, not rebuilt.")
    rungs.append(Rung(
        name="mean predictor",
        wmape=MEAN_PREDICTOR_FLOOR["wmape"],
        rmse=MEAN_PREDICTOR_FLOOR["rmse"],
        mae=MEAN_PREDICTOR_FLOOR["mae"],
        per_fold_wmape=MEAN_PREDICTOR_FLOOR["per_fold_wmape"],
        features=0,
        note="floor; ignores every feature",
    ))
    print(f"  CV WMAPE {MEAN_PREDICTOR_FLOOR['wmape']:.4f}%")

    # ---- Rung 2: distance only --------------------------------------------
    heading("rung 2 — distance-only baseline")
    print(f"  LightGBM on {DISTANCE_ONLY_FEATURES} alone, defaults: "
          f"n_estimators={LIGHTGBM_DEFAULTS['n_estimators']}, "
          f"learning_rate={LIGHTGBM_DEFAULTS['learning_rate']}, "
          f"num_leaves={LIGHTGBM_DEFAULTS['num_leaves']}")
    distance_cv = cross_validate(distance_only_factory(), frame=train, folds=folds)
    rungs.append(rung_from_cv("distance-only", distance_cv, 1, "single feature"))

    # ---- Rung 3: LightGBM --------------------------------------------------
    heading("rung 3 — lightgbm, all 15 features")
    print("  Defaults:")
    for key, value in LIGHTGBM_DEFAULTS.items():
        print(f"    {key}: {value}")
    print()
    lightgbm_cv = cross_validate(lightgbm_factory(), frame=train, folds=folds)
    rungs.append(rung_from_cv("LightGBM (default)", lightgbm_cv, features.shape[1]))

    lightgbm_combinations = grid_combinations(LIGHTGBM_GRID, LIGHTGBM_GRID_FIXED)
    print(f"\n  Tuning grid ({len(lightgbm_combinations)} combinations, "
          f"fixed {LIGHTGBM_GRID_FIXED}):")
    for key, values in LIGHTGBM_GRID.items():
        print(f"    {key}: {values}")
    print()
    lightgbm_tuned = tune("LightGBM", lightgbm_factory, LIGHTGBM_GRID, LIGHTGBM_GRID_FIXED,
                          train, folds)
    rungs.append(rung_from_cv("LightGBM (tuned)", lightgbm_tuned.best_result, features.shape[1],
                              note=str({k: v for k, v in lightgbm_tuned.best_params.items()
                                        if k in LIGHTGBM_GRID})))
    artefacts["lightgbm_tuning"] = lightgbm_tuned

    # ---- Rung 4: CatBoost --------------------------------------------------
    heading("rung 4 — catboost, all 15 features")
    print("  Defaults:")
    for key, value in CATBOOST_DEFAULTS.items():
        print(f"    {key}: {value}")
    print()
    catboost_cv = cross_validate(catboost_factory(), frame=train, folds=folds)
    rungs.append(rung_from_cv("CatBoost (default)", catboost_cv, features.shape[1]))

    catboost_combinations = grid_combinations(CATBOOST_GRID, CATBOOST_GRID_FIXED)
    print(f"\n  Tuning grid ({len(catboost_combinations)} combinations, "
          f"fixed {CATBOOST_GRID_FIXED}):")
    for key, values in CATBOOST_GRID.items():
        print(f"    {key}: {values}")
    print()
    catboost_tuned = tune("CatBoost", catboost_factory, CATBOOST_GRID, CATBOOST_GRID_FIXED,
                          train, folds)
    rungs.append(rung_from_cv("CatBoost (tuned)", catboost_tuned.best_result, features.shape[1],
                              note=str({k: v for k, v in catboost_tuned.best_params.items()
                                        if k in CATBOOST_GRID})))
    artefacts["catboost_tuning"] = catboost_tuned

    # ---- Budget parity -----------------------------------------------------
    heading("tuning budget parity")
    print(f"  LightGBM combinations tried: {len(lightgbm_combinations)}")
    print(f"  CatBoost combinations tried: {len(catboost_combinations)}")
    matched = len(lightgbm_combinations) == len(catboost_combinations) == TUNING_BUDGET
    print(f"  declared budget: {TUNING_BUDGET}")
    print(f"  [{'PASS' if matched else 'FAIL'}] declared budgets matched")
    if not matched:
        raise RuntimeError("tuning budgets are not matched; the comparison would be unfair")

    # A matching declared budget is not enough: a silently-ignored parameter makes
    # half the trials duplicates, so one model effectively searches less than the
    # other while the headline count still looks equal.
    print("\n  Effective (not merely declared) search size:")
    print("  LightGBM:")
    lightgbm_effective = report_inert_parameters(lightgbm_tuned, LIGHTGBM_GRID)
    print("  CatBoost:")
    catboost_effective = report_inert_parameters(catboost_tuned, CATBOOST_GRID)
    effective_matched = lightgbm_effective == catboost_effective == TUNING_BUDGET
    print(f"\n  [{'PASS' if effective_matched else 'FAIL'}] effective budgets matched "
          f"(LightGBM {lightgbm_effective}, CatBoost {catboost_effective})")
    if not effective_matched:
        print("  The comparison below is NOT budget-fair — treat it as provisional.")
    print("  Both searched an exhaustive grid over 3 parameters x 2 values, selected on")
    print("  the same 5 expanding-window folds. Neither model saw extra folds or features.")

    # ---- Results -----------------------------------------------------------
    heading("results")
    table = results_frame(rungs)
    print(table.to_string(index=False))

    heading("per-fold wmape (%) — stability check")
    print(per_fold_frame(rungs, fold_names).to_string(index=False))
    print(f"\n  Baseline spread for reference: mean predictor "
          f"{max(MEAN_PREDICTOR_FLOOR['per_fold_wmape']) - min(MEAN_PREDICTOR_FLOOR['per_fold_wmape']):.4f} pts.")
    print("  A materially wider spread means the model is unstable across time,")
    print("  not that some folds are harder.")

    # ---- Feature importance ------------------------------------------------
    heading("lightgbm feature importance (gain) — full model, all 48,000 rows")
    print("  Fitted once on the whole training frame purely to read importances.")
    print("  This is not a CV score and is not used for selection.\n")
    importance_model = LightGBMRegressor()
    importance_model.fit(features, train[LOG_TARGET].to_numpy(dtype=float))
    importance = importance_model.gain_importance()
    print(importance.to_string(index=False))
    artefacts["importance"] = importance

    if write:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        table.to_csv(RESULTS_PATH, index=False)
        per_fold_frame(rungs, fold_names).to_csv(
            RESULTS_DIR / "model_comparison_per_fold.csv", index=False)
        importance.to_csv(RESULTS_DIR / "lightgbm_gain_importance.csv", index=False)
        lightgbm_tuned.to_frame().to_csv(RESULTS_DIR / "lightgbm_tuning_trials.csv", index=False)
        catboost_tuned.to_frame().to_csv(RESULTS_DIR / "catboost_tuning_trials.csv", index=False)

    heading("summary")
    best = min(rungs, key=lambda r: r.wmape)
    print(f"  Lowest CV WMAPE: {best.name} at {best.wmape:.4f}% "
          f"({MEAN_PREDICTOR_FLOOR['wmape'] - best.wmape:.2f} pts below the floor).")
    print("  NO champion selected, nothing retrained on full data, no predictions written.")
    print("  Stopping at the comparison table for review — as scoped.")
    if write:
        print("\n  Written:")
        for name in ("model_comparison.csv", "model_comparison_per_fold.csv",
                     "lightgbm_gain_importance.csv", "lightgbm_tuning_trials.csv",
                     "catboost_tuning_trials.csv"):
            print(f"    {(RESULTS_DIR / name).relative_to(ROOT)}")

    return table, artefacts


def main() -> None:
    run_ladder(write=True)


if __name__ == "__main__":
    main()
