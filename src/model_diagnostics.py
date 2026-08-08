"""
Diagnostics on the champion candidate: curve behaviour and feature ablation.

Three tests. Extending the frozen lane into January shows whether December's dip
is the cyclical encoding wrapping toward January rather than learned behaviour.
Refitting CatBoost at a lower l2_leaf_reg shows whether its flat curve is a
regularisation artifact. Leave-one-out ablation measures four uncertain features,
including whether regions help on cities with no labelled history.

No champion is finalised and no submission file is written.

    python -m src.model_diagnostics
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .features import (CHAMPION_DROPPED_FEATURES, LOG_TARGET, TARGET,
                           VALIDATION_ONLY_CITIES, add_cyclical_dates, load_features,
                           modeling_frame)
    from .models import CatBoostWrapper, LightGBMRegressor, catboost_factory
    from .validation import cross_validate, evaluate, expanding_window_folds
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.features import (CHAMPION_DROPPED_FEATURES, LOG_TARGET, TARGET,
                              VALIDATION_ONLY_CITIES, add_cyclical_dates,
                              load_features, modeling_frame)
    from src.models import CatBoostWrapper, LightGBMRegressor, catboost_factory
    from src.validation import cross_validate, evaluate, expanding_window_folds


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
DIAGNOSTICS_DIR = ROOT / "diagnostics"

# Winning configurations from the model comparison.
LIGHTGBM_TUNED = {"n_estimators": 900, "num_leaves": 31, "learning_rate": 0.03,
                  "min_child_samples": 20}
CATBOOST_TUNED = {"iterations": 900, "depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 12.0}
# The shipped model: same config, minus the three features the ablation dropped.
CHAMPION = CATBOOST_TUNED
CATBOOST_LIGHT_REG = {**CATBOOST_TUNED, "l2_leaf_reg": 3.0}

# `distance` is excluded: 94.6% of gain, and the 1-feature baseline proved its value.
ABLATION_TARGETS: dict[str, list[str]] = {
    "coord_suspect": ["coord_suspect"],
    "weight_is_missing": ["weight_is_missing"],
    "circuity_ratio_capped": ["circuity_ratio_capped"],
    "pickup_region + delivery_region": ["pickup_region", "delivery_region"],
}

SURFACE, INK, INK_MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#dedcd6"
BLUE, ORANGE, REFERENCE = "#2a78d6", "#eb6834", "#8b8a84"


def heading(title: str) -> None:
    print(f"\n{'=' * 78}\n{title.upper()}\n{'=' * 78}")


def subheading(title: str) -> None:
    print(f"\n{'-' * 78}\n{title}\n{'-' * 78}")


def new_axes(width: float = 11.0, height: float = 5.0):
    figure, axis = plt.subplots(figsize=(width, height), dpi=170)
    figure.patch.set_facecolor(SURFACE)
    axis.set_facecolor(SURFACE)
    return figure, axis


def style(axis, *, title: str, ylabel: str = "", footnote: str = "") -> None:
    axis.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=12)
    if ylabel:
        axis.set_ylabel(ylabel, fontsize=10, color=INK_MUTED)
    axis.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(GRID)
    axis.tick_params(colors=INK_MUTED, labelsize=9)
    axis.tick_params(axis="x", rotation=35)
    if footnote:
        axis.text(0, -0.30, footnote, transform=axis.transAxes, fontsize=9, color=INK_MUTED)


def frozen_lane_frame(dates: pd.DatetimeIndex, template: pd.DataFrame) -> pd.DataFrame:
    """The December load repeated per date, with only the date varying.

    Cyclical features come from the feature-build helper, so the encoding matches training.
    """
    row = template.iloc[[0]]
    frame = pd.concat([row] * len(dates), ignore_index=True)
    frame["date"] = pd.Series(dates)
    return add_cyclical_dates(frame)


def fit_predict(estimator, X_train: pd.DataFrame, y_train: np.ndarray,
                X_predict: pd.DataFrame) -> np.ndarray:
    estimator.fit(X_train, y_train)
    return np.expm1(estimator.predict(X_predict))


def curve_summary(name: str, dates: pd.Series, values: np.ndarray) -> dict:
    return {
        "curve": name,
        "min": round(float(values.min()), 2),
        "max": round(float(values.max()), 2),
        "mean": round(float(values.mean()), 2),
        "range_usd": round(float(values.max() - values.min()), 2),
        "range_pct": round(float((values.max() / values.min() - 1) * 100), 3),
        "first": round(float(values[0]), 2),
        "last": round(float(values[-1]), 2),
        "delta_usd": round(float(values[-1] - values[0]), 2),
    }


# ==========================================================================
# 5a — January wrap
# ==========================================================================


def run_5a(train: pd.DataFrame, december: pd.DataFrame) -> dict:
    heading("5a — is lightgbm's december dip a january-wrap artifact?")
    print("  Hypothesis: the day-of-year sin/cos encoding places late December next")
    print("  to early January. January is the observed low point of the training year,")
    print("  so the model may be interpolating December DOWN toward it — an encoding")
    print("  artifact, not learned holiday behaviour.")
    print("\n  Test: same frozen lane, extended Dec 1 -> Jan 15. If the dip is a wrap,")
    print("  late-December values will run smoothly into the January values with no")
    print("  discontinuity at the year boundary.\n")

    dates = pd.date_range("2025-12-01", "2026-01-15", freq="D")
    extended = frozen_lane_frame(dates, december)

    # Tested on the shipped champion, so the finding applies to the chart that
    # ships. LightGBM is kept alongside as a second opinion.
    champion_train = train.drop(columns=CHAMPION_DROPPED_FEATURES, errors="ignore")
    champion_extended = extended.drop(columns=CHAMPION_DROPPED_FEATURES, errors="ignore")
    print("  Retraining the champion (CatBoost, 12 features) on all of Jan-Oct ...",
          flush=True)
    values = fit_predict(CatBoostWrapper(**CHAMPION),
                         modeling_frame(champion_train),
                         champion_train[LOG_TARGET].to_numpy(dtype=float),
                         modeling_frame(champion_extended))
    print("  Retraining LightGBM (tuned, 15 features) for comparison ...", flush=True)
    lightgbm_values = fit_predict(LightGBMRegressor(**LIGHTGBM_TUNED),
                                  modeling_frame(train),
                                  train[LOG_TARGET].to_numpy(dtype=float),
                                  modeling_frame(extended))

    table = pd.DataFrame({"date": dates.date, "predicted_rate": values.round(2)})
    table["day_of_year"] = dates.dayofyear
    december_mask = dates.month == 12

    subheading("Dec 26 - Jan 15 (the boundary)")
    print(table[(dates >= "2025-12-26")].to_string(index=False))

    december_values = values[december_mask]
    january_values = values[~december_mask]
    dec31, jan01 = float(december_values[-1]), float(january_values[0])
    step = jan01 - dec31

    # Compare the year-boundary step against typical day-to-day steps inside December.
    december_steps = np.abs(np.diff(december_values))
    january_steps = np.abs(np.diff(january_values))
    typical_step = float(np.median(np.concatenate([december_steps, january_steps])))
    largest_within = float(max(december_steps.max(), january_steps.max()))

    subheading("Continuity at the year boundary")
    print(f"  Dec 31 prediction:            ${dec31:,.2f}")
    print(f"  Jan  1 prediction:            ${jan01:,.2f}")
    print(f"  step across the boundary:     ${step:+,.2f}")
    print(f"  median day-to-day step:       ${typical_step:,.2f}")
    print(f"  largest step within a month:  ${largest_within:,.2f}")
    print(f"\n  December range: ${december_values.min():,.2f} - ${december_values.max():,.2f}")
    print(f"  January  range: ${january_values.min():,.2f} - ${january_values.max():,.2f}")
    print(f"  Dec 1 -> Jan 15 total drift:  ${values[-1] - values[0]:+,.2f}")

    continuous = abs(step) <= largest_within
    monotone_down = january_values.mean() < december_values.mean()
    confirmed = continuous and monotone_down

    subheading("FINDING")
    if confirmed:
        print("  CONFIRMED — the dip is a cyclical-wrap extrapolation artifact.")
        print(f"  The curve crosses the year boundary with a ${abs(step):,.2f} step, no larger")
        print(f"  than steps seen inside a single month (${largest_within:,.2f}). December and")
        print("  January form one continuous descent, which is what a day-of-year encoding")
        print("  produces when it interpolates an unobserved month toward its neighbour.")
        print("  It is NOT learned holiday behaviour: the model has never seen a December,")
        print("  and no holiday feature exists.")
    else:
        print("  NOT CONFIRMED — there is a discontinuity at the boundary, so the")
        print("  late-December movement is not purely a wrap toward January.")
        print(f"  boundary step ${abs(step):,.2f} vs largest within-month step ${largest_within:,.2f}")

    figure, axis = new_axes()
    december_dates = dates[december_mask]
    january_dates = dates[~december_mask]
    axis.plot(december_dates, december_values, color=ORANGE, linewidth=2.2, marker="o",
              markersize=4, markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=4,
              label="December 2025 (the charted month)")
    axis.plot(january_dates, january_values, color=BLUE, linewidth=2.2, marker="o",
              markersize=4, markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=4,
              linestyle="--", label="January 2026 (extrapolated past the chart)")
    axis.plot([december_dates[-1], january_dates[0]], [dec31, jan01],
              color=REFERENCE, linewidth=1.4, linestyle=":", zorder=3)
    axis.plot(dates, lightgbm_values, color=REFERENCE, linewidth=1.4, alpha=0.55,
              zorder=2, label="LightGBM, 15 features (second opinion)")
    axis.axvline(pd.Timestamp("2026-01-01"), color=REFERENCE, linewidth=1.0,
                 linestyle="--", zorder=2)
    axis.annotate("year boundary", (pd.Timestamp("2026-01-01"), axis.get_ylim()[1]),
                  color=INK_MUTED, fontsize=9, ha="center", va="top",
                  xytext=(0, -6), textcoords="offset points")
    style(axis, title="Champion: frozen lane extended past December into January",
          ylabel="Predicted rate ($)",
          footnote="Same load every day — Lexington to Fort Wayne, 360 mi, Dry Van, 32,000 lb. "
                   "Only the date changes.")
    axis.legend(frameon=False, fontsize=9.5, labelcolor=INK_MUTED, loc="lower left")
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(DIAGNOSTICS_DIR / "december_january_wrap.png", facecolor=SURFACE,
                   bbox_inches="tight")
    plt.close(figure)
    print(f"\n  chart: {(DIAGNOSTICS_DIR / 'december_january_wrap.png').relative_to(ROOT)}")

    lightgbm_step = float(lightgbm_values[~december_mask][0]
                          - lightgbm_values[december_mask][-1])
    print(f"\n  Second opinion, LightGBM (15 features): boundary step "
          f"${lightgbm_step:+,.2f}")
    return {"confirmed": confirmed, "dec31": dec31, "jan01": jan01, "step": step,
            "largest_within": largest_within, "table": table,
            "lightgbm_step": lightgbm_step}


# ==========================================================================
# 5b — CatBoost regularisation
# ==========================================================================


def run_5b(train: pd.DataFrame, december: pd.DataFrame, folds: list) -> dict:
    heading("5b — catboost regularisation: l2_leaf_reg 12.0 vs 3.0")
    print("  l2_leaf_reg=12.0 won the tuning search but produced a <1% December range.")
    print("  Question: does dropping it to 3.0 restore curve movement while keeping")
    print("  most of the CV advantage? Everything else is held fixed.\n")

    X_train, y_train = modeling_frame(train), train[LOG_TARGET].to_numpy(dtype=float)
    X_december = modeling_frame(december)
    dates = pd.to_datetime(december["date"])

    results = {}
    for label, params in (("l2_leaf_reg=12.0", CATBOOST_TUNED),
                          ("l2_leaf_reg=3.0", CATBOOST_LIGHT_REG)):
        print(f"  {label}: cross-validating on the 5 expanding-window folds ...", flush=True)
        cv = cross_validate(catboost_factory(**params), frame=train, folds=folds, verbose=False)
        print(f"    CV WMAPE {cv.mean_metrics['wmape']:.4f}%   "
              f"RMSE ${cv.mean_metrics['rmse']:,.2f}")
        print(f"  {label}: retraining on all of Jan-Oct for the December curve ...", flush=True)
        values = fit_predict(CatBoostWrapper(**params), X_train, y_train, X_december)
        results[label] = {"cv": cv, "values": values,
                          "per_fold": [r.metrics["wmape"] for r in cv.fold_results]}

    subheading("CV comparison (same folds)")
    cv_table = pd.DataFrame([
        {"config": label,
         "cv_wmape_pct": round(r["cv"].mean_metrics["wmape"], 4),
         "rmse_usd": round(r["cv"].mean_metrics["rmse"], 2),
         "mae_usd": round(r["cv"].mean_metrics["mae"], 2),
         **{f"fold_{i}": round(v, 4) for i, v in enumerate(r["per_fold"], start=1)}}
        for label, r in results.items()
    ])
    print(cv_table.to_string(index=False))
    cv_cost = (results["l2_leaf_reg=3.0"]["cv"].mean_metrics["wmape"]
               - results["l2_leaf_reg=12.0"]["cv"].mean_metrics["wmape"])
    print(f"\n  CV cost of dropping to 3.0: {cv_cost:+.4f} pts")

    subheading("December curve comparison")
    curve_table = pd.DataFrame([
        curve_summary(label, dates, r["values"]) for label, r in results.items()
    ])
    print(curve_table.to_string(index=False))

    light = results["l2_leaf_reg=3.0"]["values"]
    heavy = results["l2_leaf_reg=12.0"]["values"]
    light_range = float((light.max() / light.min() - 1) * 100)
    heavy_range = float((heavy.max() / heavy.min() - 1) * 100)
    print(f"\n  curve range: {heavy_range:.2f}% at l2=12.0 -> {light_range:.2f}% at l2=3.0 "
          f"({light_range / heavy_range:.2f}x)")

    subheading("FINDING")
    resolved = light_range >= 2.0 and cv_cost <= 0.15
    if resolved:
        print(f"  RESOLVED — l2_leaf_reg=3.0 costs only {cv_cost:+.4f} CV pts and lifts the")
        print(f"  December range to {light_range:.2f}%. The tension is largely dissolved.")
    elif light_range >= 2.0:
        print(f"  PARTIAL — the curve improves to {light_range:.2f}% range, but CV degrades by")
        print(f"  {cv_cost:+.4f} pts, which is not free. A judgement call.")
    else:
        print(f"  NOT RESOLVED — the curve stays flat ({light_range:.2f}% range) even at")
        print("  l2_leaf_reg=3.0, so the flatness is not caused by that regulariser.")
        print("  More likely the symmetric-tree structure, or simply that the date")
        print("  features carry too little signal for CatBoost to lean on them.")

    figure, axis = new_axes()
    for label, colour, style_ in (("l2_leaf_reg=12.0", BLUE, "-"), ("l2_leaf_reg=3.0", ORANGE, "-")):
        values = results[label]["values"]
        axis.plot(dates, values, color=colour, linewidth=2.2, marker="o", markersize=4,
                  markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=4,
                  linestyle=style_, label=f"CatBoost {label}")
        axis.annotate(f" {label}", (dates.iloc[-1], values[-1]), color=colour, fontsize=9.5,
                      fontweight="bold", va="center", xytext=(6, 0),
                      textcoords="offset points", zorder=5)
    style(axis, title="CatBoost December curve: heavy vs light L2 regularisation",
          ylabel="Predicted rate ($)",
          footnote="Frozen lane, only the date changes. depth=6, learning_rate=0.03, "
                   "iterations=900 held constant.")
    axis.legend(frameon=False, fontsize=9.5, labelcolor=INK_MUTED, loc="lower left")
    axis.set_xlim(dates.min() - pd.Timedelta(days=1), dates.max() + pd.Timedelta(days=6))
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    figure.savefig(DIAGNOSTICS_DIR / "catboost_regularisation.png", facecolor=SURFACE,
                   bbox_inches="tight")
    plt.close(figure)
    print(f"\n  chart: {(DIAGNOSTICS_DIR / 'catboost_regularisation.png').relative_to(ROOT)}")

    return {"results": results, "cv_cost": cv_cost, "light_range": light_range,
            "heavy_range": heavy_range, "resolved": resolved, "cv_table": cv_table,
            "curve_table": curve_table}


# ==========================================================================
# 5c — Ablation
# ==========================================================================


def cold_city_experiment(train: pd.DataFrame, folds: list, factory_builder,
                         params: dict) -> pd.DataFrame:
    """Do regions help on cities with no labelled history?

    The real unseen cities have no labels, so 8 are withheld from each fold's training.
    """
    counts = (pd.concat([train["pickup"].astype(str), train["delivery"].astype(str)])
              .value_counts())
    # Least-frequent 8: deterministic, and the closest analogue to marginal cities.
    withheld = sorted(counts.tail(8).index)
    print(f"  Withheld cities (8 least frequent in train): {', '.join(withheld)}")
    print(f"  Their combined train rows: "
          f"{int(counts[withheld].sum()):,} of {len(train) * 2:,} city slots")

    touches = (train["pickup"].astype(str).isin(withheld)
               | train["delivery"].astype(str).isin(withheld)).to_numpy()
    print(f"  Rows touching a withheld city: {int(touches.sum()):,}")

    rows = []
    for label, drop in (("with regions", []), ("without regions",
                                               ["pickup_region", "delivery_region"])):
        frame = train.drop(columns=drop) if drop else train
        features = modeling_frame(frame)
        y_log = frame[LOG_TARGET].to_numpy(dtype=float)
        y_dollars = frame[TARGET].to_numpy(dtype=float)

        per_fold = []
        for fold in folds:
            # Fold's months minus every row touching a withheld city.
            train_index = fold.train_index[~touches[fold.train_index]]
            # Score only on validation rows that touch one.
            validation_index = fold.validation_index[touches[fold.validation_index]]
            if validation_index.size == 0:
                continue
            model = factory_builder(**params)()
            model.fit(features.iloc[train_index], y_log[train_index])
            predicted = np.expm1(model.predict(features.iloc[validation_index]))
            per_fold.append(evaluate(y_dollars[validation_index], predicted))

        rows.append({
            "variant": label,
            "cold_city_wmape_pct": round(float(np.mean([m["wmape"] for m in per_fold])), 4),
            "rows_scored": int(sum(m["n"] for m in per_fold)),
            "folds": len(per_fold),
        })
    return pd.DataFrame(rows)


def run_5c(train: pd.DataFrame, folds: list, champion_label: str,
           factory_builder, params: dict) -> dict:
    heading("5c — leave-one-out feature ablation")
    print(f"  Champion candidate under test: {champion_label}")
    print(f"  Config: {params}")
    print("  `distance` is NOT ablated — 94.6% of gain, and the 1-feature baseline")
    print("  already established its value.\n")

    print("  Baseline (all 15 features) ...", flush=True)
    baseline = cross_validate(factory_builder(**params), frame=train, folds=folds, verbose=False)
    baseline_wmape = baseline.mean_metrics["wmape"]
    print(f"    CV WMAPE {baseline_wmape:.4f}%")

    rows = [{"removed": "(none — full feature set)", "features": 15,
             "cv_wmape_pct": round(baseline_wmape, 4), "delta_vs_full": 0.0,
             "verdict": "baseline"}]

    for label, columns in ABLATION_TARGETS.items():
        print(f"  Ablating {label} ...", flush=True)
        reduced = train.drop(columns=columns)
        cv = cross_validate(factory_builder(**params), frame=reduced, folds=folds, verbose=False)
        wmape = cv.mean_metrics["wmape"]
        delta = wmape - baseline_wmape
        verdict = ("SAFE TO DROP" if delta <= 0.01
                   else "marginal" if delta <= 0.05 else "KEEP")
        print(f"    CV WMAPE {wmape:.4f}%   delta {delta:+.4f} pts   [{verdict}]")
        rows.append({"removed": label, "features": 15 - len(columns),
                     "cv_wmape_pct": round(wmape, 4), "delta_vs_full": round(delta, 4),
                     "verdict": verdict})

    table = pd.DataFrame(rows)

    subheading("Ablation table")
    print(table.to_string(index=False))
    print("\n  delta <= 0 means removing the feature HELPED (it was noise).")
    print("  Interpret deltas against fold-to-fold noise, not against zero.")

    subheading("Region features on unseen cities — the requested slice")
    present = {c: int(((train["pickup"].astype(str) == c)
                       | (train["delivery"].astype(str) == c)).sum())
               for c in VALIDATION_ONLY_CITIES}
    print(f"  Requested slice: validation-fold rows featuring "
          f"{', '.join(VALIDATION_ONLY_CITIES)}")
    print(f"  Their row counts inside the training frame: {present}")
    print(f"  Total: {sum(present.values())} rows.\n")
    print("  THE REQUESTED SLICE IS EMPTY AND CANNOT BE COMPUTED.")
    print("  Those 8 cities appear only in validation.csv, which has no labels. The CV")
    print("  folds are cut from train (Jan-Oct, 64 cities), so no fold's validation")
    print("  month can contain them. There is no labelled row anywhere on which to")
    print("  measure region's value for these cities.\n")
    print("  Substituting the answerable version: withhold 8 cities from each fold's")
    print("  training data and score on the validation rows that involve them, so they")
    print("  are genuinely unseen at fit time.\n")

    cold = cold_city_experiment(train, folds, factory_builder, params)
    print()
    print(cold.to_string(index=False))
    with_regions = float(cold.loc[cold["variant"] == "with regions", "cold_city_wmape_pct"].iloc[0])
    without_regions = float(
        cold.loc[cold["variant"] == "without regions", "cold_city_wmape_pct"].iloc[0])
    cold_delta = without_regions - with_regions
    print(f"\n  Cold-city delta from removing regions: {cold_delta:+.4f} pts")
    print(f"  Overall delta from removing regions:   "
          f"{table.loc[table['removed'] == 'pickup_region + delivery_region', 'delta_vs_full'].iloc[0]:+.4f} pts")

    if cold_delta > 0.05:
        print("\n  Regions DO earn their keep on cities with no labelled history, even")
        print("  though they contribute little overall — exactly the hypothesised pattern.")
    else:
        print("\n  Regions do NOT measurably help even on cold cities. The hypothesis that")
        print("  they carry fallback signal is not supported by this test.")

    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(DIAGNOSTICS_DIR / "feature_ablation.csv", index=False)
    cold.to_csv(DIAGNOSTICS_DIR / "region_cold_city_test.csv", index=False)

    return {"table": table, "baseline": baseline_wmape, "cold": cold,
            "cold_delta": cold_delta}


# ==========================================================================
# Main
# ==========================================================================


def main() -> None:
    heading("setup")
    train = load_features("train")
    december = load_features("december")
    december["date"] = pd.to_datetime(december["date"])
    december = december.sort_values("date").reset_index(drop=True)
    folds = expanding_window_folds(train)
    print(f"  train rows {len(train):,}   folds {len(folds)}   "
          f"features {modeling_frame(train).shape[1]}")
    print(f"  December rows {len(december)} (frozen lane)")

    result_5a = run_5a(train, december)
    result_5b = run_5b(train, december, folds)

    heading("champion candidate for the ablation")
    light_cv = result_5b["results"]["l2_leaf_reg=3.0"]["cv"].mean_metrics["wmape"]
    heavy_cv = result_5b["results"]["l2_leaf_reg=12.0"]["cv"].mean_metrics["wmape"]
    if result_5b["resolved"]:
        champion_label = "CatBoost, l2_leaf_reg=3.0"
        champion_params = CATBOOST_LIGHT_REG
        print(f"  Selected: {champion_label}")
        print(f"  Reasoning: it keeps CV within {result_5b['cv_cost']:+.4f} pts of the heavily")
        print(f"  regularised version ({light_cv:.4f}% vs {heavy_cv:.4f}%) while lifting the")
        print(f"  December range from {result_5b['heavy_range']:.2f}% to "
              f"{result_5b['light_range']:.2f}%.")
    else:
        champion_label = "CatBoost, l2_leaf_reg=12.0"
        champion_params = CATBOOST_TUNED
        print(f"  Selected: {champion_label}")
        print("  Reasoning: lowering l2_leaf_reg did not buy a meaningfully better curve")
        print(f"  ({result_5b['heavy_range']:.2f}% -> {result_5b['light_range']:.2f}%), so the")
        print("  better-CV configuration is the one to ablate against.")
    print("\n  THIS IS A CANDIDATE FOR ABLATION, NOT A FINAL CHAMPION — the call is yours.")

    result_5c = run_5c(train, folds, champion_label, catboost_factory, champion_params)

    heading("summary")

    print("\n  (1) January wrap")
    if result_5a["confirmed"]:
        print(f"      CONFIRMED. Dec 31 ${result_5a['dec31']:,.2f} -> Jan 1 "
              f"${result_5a['jan01']:,.2f} is a ${abs(result_5a['step']):,.2f} step, no larger")
        print(f"      than steps within a month (${result_5a['largest_within']:,.2f}). December")
        print("      and January form one continuous descent — the dip is the cyclical")
        print("      encoding interpolating toward January, not learned holiday behaviour.")
    else:
        print("      NOT CONFIRMED — see 5a above.")

    print("\n  (2) Lightly-regularised CatBoost")
    print(f"      CV {heavy_cv:.4f}% (l2=12.0) -> {light_cv:.4f}% (l2=3.0), "
          f"cost {result_5b['cv_cost']:+.4f} pts")
    print(f"      December range {result_5b['heavy_range']:.2f}% -> "
          f"{result_5b['light_range']:.2f}%")
    print(f"      Tension {'largely resolved' if result_5b['resolved'] else 'NOT resolved'}.")

    print("\n  (3) Ablation verdict")
    for _, row in result_5c["table"].iterrows():
        if row["removed"].startswith("("):
            continue
        print(f"      {row['removed']:<32} delta {row['delta_vs_full']:+.4f} pts  "
              f"[{row['verdict']}]")
    print(f"      regions on cold cities:          delta {result_5c['cold_delta']:+.4f} pts")

    print("\n  Written:")
    for name in ("december_january_wrap.png", "catboost_regularisation.png",
                 "feature_ablation.csv", "region_cold_city_test.csv"):
        print(f"    {(DIAGNOSTICS_DIR / name).relative_to(ROOT)}")
    print("\n  NO champion finalised. NO submission predictions written. Stopping here.")


if __name__ == "__main__":
    main()
