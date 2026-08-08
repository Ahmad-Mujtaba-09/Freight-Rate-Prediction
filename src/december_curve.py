"""
Compares the December curve produced by each tuned model.

Both are retrained on all labelled data and asked for the 31 frozen December
rows. Since every input but the date is fixed, the shape is a direct readout of
what each model learned about time. Diagnostic only — no submission file is
written here.

    python -m src.december_curve
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .features import LOG_TARGET, TARGET, load_features, modeling_frame
    from .models import CatBoostWrapper, LightGBMRegressor
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.features import LOG_TARGET, TARGET, load_features, modeling_frame
    from src.models import CatBoostWrapper, LightGBMRegressor


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
PREDICTIONS_PATH = RESULTS_DIR / "december_predictions.csv"
CHART_PATH = RESULTS_DIR / "december_curve_comparison.png"

# Fixed by the assessment.
LANE = ("Lexington", "Fort Wayne")
LANE_EQUIPMENT = "Dry Van"

# Two series: categorical slots 1 and 2, legend plus direct labels.
SURFACE, INK, INK_MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#dedcd6"
BLUE, ORANGE, REFERENCE = "#2a78d6", "#eb6834", "#8b8a84"


def best_params(model: str, grid_columns: list[str]) -> dict:
    """Read the winning configuration from the recorded tuning trials.

    From disk rather than hardcoded, so it cannot drift from the comparison table.
    """
    path = RESULTS_DIR / f"{model}_tuning_trials.csv"
    if not path.is_file():
        raise SystemExit(f"missing {path}; run `python -m src.models` first")
    trials = pd.read_csv(path)
    row = trials.iloc[0]
    params = {c: row[c] for c in trials.columns if c != "cv_wmape_pct"}
    for key in ("iterations", "n_estimators", "num_leaves", "depth", "min_child_samples"):
        if key in params:
            params[key] = int(params[key])
    return params, float(row["cv_wmape_pct"]), grid_columns


def heading(title: str) -> None:
    print(f"\n{'=' * 78}\n{title.upper()}\n{'=' * 78}")


def build_chart(december: pd.DataFrame, predictions: dict[str, np.ndarray],
                anchor: float | None) -> None:
    figure, axis = plt.subplots(figsize=(11.0, 5.2), dpi=170)
    figure.patch.set_facecolor(SURFACE)
    axis.set_facecolor(SURFACE)

    dates = december["date"]
    colours = {"CatBoost (tuned)": BLUE, "LightGBM (tuned)": ORANGE}

    for name, values in predictions.items():
        axis.plot(dates, values, color=colours[name], linewidth=2.2, marker="o",
                  markersize=4, markeredgecolor=SURFACE, markeredgewidth=0.8,
                  zorder=4, label=name)
        # Direct label so identity is never colour-alone.
        axis.annotate(f" {name}", (dates.iloc[-1], values[-1]), color=colours[name],
                      fontsize=9.5, fontweight="bold", va="center", xytext=(6, 0),
                      textcoords="offset points", zorder=5)

    if anchor is not None:
        axis.axhline(anchor, color=REFERENCE, linestyle="--", linewidth=1.3, zorder=3)
        # Right-aligned to avoid the legend.
        axis.annotate(f"train mean, this lane + equipment  ${anchor:,.0f}",
                      (dates.iloc[-1], anchor), color=INK_MUTED, fontsize=9,
                      va="bottom", ha="right", xytext=(0, 5), textcoords="offset points")

    axis.set_title("December 2025 predicted rate — Lexington to Fort Wayne, 360 mi, "
                   "Dry Van, 32,000 lb", loc="left", fontsize=13, fontweight="bold",
                   color=INK, pad=12)
    axis.set_ylabel("Predicted rate ($)", fontsize=10, color=INK_MUTED)
    axis.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(GRID)
    axis.tick_params(colors=INK_MUTED, labelsize=9)
    axis.tick_params(axis="x", rotation=35)
    axis.legend(frameon=False, fontsize=9.5, labelcolor=INK_MUTED, loc="lower left")

    # Headroom so the reference line and its label are never clipped.
    lowest = min(float(v.min()) for v in predictions.values())
    highest = max([float(v.max()) for v in predictions.values()] + ([anchor] if anchor else []))
    padding = (highest - lowest) * 0.18
    axis.set_ylim(lowest - padding, highest + padding)

    axis.text(0, -0.28, "Every input is frozen except the date — the shape is purely what "
                        "each model learned about time.",
              transform=axis.transAxes, fontsize=9, color=INK_MUTED)

    # Room for the direct labels.
    axis.set_xlim(dates.min() - pd.Timedelta(days=1), dates.max() + pd.Timedelta(days=7))
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(CHART_PATH, facecolor=SURFACE, bbox_inches="tight")
    plt.close(figure)


def describe_curve(name: str, values: np.ndarray) -> dict:
    low, high = float(values.min()), float(values.max())
    return {
        "model": name,
        "min": round(low, 2),
        "max": round(high, 2),
        "mean": round(float(values.mean()), 2),
        "range_usd": round(high - low, 2),
        "range_pct_of_mean": round((high - low) / values.mean() * 100, 3),
        "first_day": round(float(values[0]), 2),
        "last_day": round(float(values[-1]), 2),
        "drift_usd": round(float(values[-1] - values[0]), 2),
    }


def main() -> None:
    heading("setup")
    train = load_features("train")
    december = load_features("december")
    december["date"] = pd.to_datetime(december["date"])
    december = december.sort_values("date").reset_index(drop=True)

    X_train = modeling_frame(train)
    y_train = train[LOG_TARGET].to_numpy(dtype=float)
    X_december = modeling_frame(december)

    print(f"  training rows: {len(train):,} (all of Jan-Oct — no fold held back)")
    print(f"  December rows: {len(december)}")
    print(f"  features: {X_train.shape[1]}")
    print(f"  target: {LOG_TARGET}, inverted with expm1 for the chart")

    heading("tuned configurations (read from the recorded tuning trials)")
    lightgbm_params, lightgbm_cv, _ = best_params("lightgbm", [])
    catboost_params, catboost_cv, _ = best_params("catboost", [])
    print(f"  LightGBM (tuned)  CV WMAPE {lightgbm_cv:.4f}%   {lightgbm_params}")
    print(f"  CatBoost (tuned)  CV WMAPE {catboost_cv:.4f}%   {catboost_params}")

    heading("retraining on all of jan-oct")
    predictions: dict[str, np.ndarray] = {}

    print("  LightGBM ...", flush=True)
    lightgbm = LightGBMRegressor(**lightgbm_params)
    lightgbm.fit(X_train, y_train)
    predictions["LightGBM (tuned)"] = np.expm1(lightgbm.predict(X_december))

    print("  CatBoost ...", flush=True)
    catboost = CatBoostWrapper(**catboost_params)
    catboost.fit(X_train, y_train)
    predictions["CatBoost (tuned)"] = np.expm1(catboost.predict(X_december))

    # CatBoost first: it leads on CV.
    predictions = {k: predictions[k] for k in ("CatBoost (tuned)", "LightGBM (tuned)")}

    heading("december predictions")
    table = pd.DataFrame({
        "date": december["date"].dt.date,
        "catboost_tuned": predictions["CatBoost (tuned)"].round(2),
        "lightgbm_tuned": predictions["LightGBM (tuned)"].round(2),
    })
    table["difference"] = (table["catboost_tuned"] - table["lightgbm_tuned"]).round(2)
    table["pct_apart"] = (table["difference"] / table["lightgbm_tuned"] * 100).round(3)
    print(table.to_string(index=False))

    heading("curve shape")
    shape = pd.DataFrame([describe_curve(name, values) for name, values in predictions.items()])
    print(shape.to_string(index=False))

    lane = train[(train["pickup"] == LANE[0]) & (train["delivery"] == LANE[1])]
    lane_equipment = lane[lane["equipment"] == LANE_EQUIPMENT]
    anchor = float(lane_equipment[TARGET].mean()) if len(lane_equipment) else None
    print(f"\n  Reference: {LANE[0]} -> {LANE[1]} in train = {len(lane)} loads; "
          f"{LANE_EQUIPMENT} only = {len(lane_equipment)} loads, mean ${anchor:,.2f}"
          if anchor else "\n  Reference: lane absent from train")
    if anchor:
        for name, values in predictions.items():
            print(f"    {name:<18} December mean ${values.mean():,.2f}  "
                  f"({(values.mean() / anchor - 1) * 100:+.1f}% vs that anchor)")

    heading("agreement between the two models")
    catboost_values = predictions["CatBoost (tuned)"]
    lightgbm_values = predictions["LightGBM (tuned)"]
    correlation = float(np.corrcoef(catboost_values, lightgbm_values)[0, 1])
    print(f"  correlation of the two curves: {correlation:+.4f}")
    print(f"  mean absolute gap: ${np.abs(catboost_values - lightgbm_values).mean():,.2f} "
          f"({np.abs(catboost_values - lightgbm_values).mean() / lightgbm_values.mean() * 100:.2f}% "
          f"of the LightGBM mean)")
    print(f"  do they agree on direction (day 1 -> day 31)? "
          f"{np.sign(catboost_values[-1] - catboost_values[0]) == np.sign(lightgbm_values[-1] - lightgbm_values[0])}")

    heading("flatness check")
    print("  December freezes every input but the date, so a flat line means the model")
    print("  learned no usable time signal. Judged against the daily variation the")
    print("  training data actually shows.\n")
    daily = train.assign(rpm=train[TARGET] / train["distance"]).groupby("date")["rpm"].mean()
    observed_variation = (daily.max() / daily.min() - 1) * 100
    print(f"  observed daily rate-per-mile variation across Jan-Oct: {observed_variation:.1f}%")
    for name, values in predictions.items():
        variation = (values.max() / values.min() - 1) * 100
        verdict = ("FLAT — carries almost no time signal" if variation < 1
                   else "muted" if variation < 5 else "responsive")
        print(f"  {name:<18} December variation {variation:5.2f}%   [{verdict}]")

    build_chart(december, predictions, anchor)
    table.to_csv(PREDICTIONS_PATH, index=False)

    heading("written")
    print(f"  {PREDICTIONS_PATH.relative_to(ROOT)}")
    print(f"  {CHART_PATH.relative_to(ROOT)}")
    print("\n  Diagnostic only — no champion selected, validation.csv not predicted.")


if __name__ == "__main__":
    main()
