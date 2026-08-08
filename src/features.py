"""
Builds model features from the cleaned data and writes data/features/.

Cyclical day-of-year and month encodings (so December sits next to its seasonal
neighbours rather than past the end of a ramp), US Census regions derived from
city NAMES, and category dtypes shared across all three files so the codes align.

Coordinates are fabricated, so nothing derived from them becomes a feature.
market_index and quote_signal are excluded too: they are absent from the
December inputs, so a model using them could not serve the December chart.

    python -m src.features
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "clean"
OUTPUT_DIR = ROOT / "data" / "features"
MANIFEST_PATH = OUTPUT_DIR / "feature_manifest.json"
CITY_REGION_PATH = OUTPUT_DIR / "city_region_map.csv"

INPUT_NAMES = {
    "train": "train_clean.csv",
    "validation": "validation_clean.csv",
    "december": "december_clean.csv",
}
OUTPUT_NAMES = {
    "train": "train_features.csv",
    "validation": "validation_features.csv",
    "december": "december_features.csv",
}
EXPECTED_ROWS = {"train": 48_000, "validation": 12_000, "december": 31}

TARGET = "posted_rate"
LOG_TARGET = "log_posted_rate"
ID_COL = "load_id"
DATE_COL = "date"

# Period 366 keeps the wrap continuous in a leap year; negligible error otherwise.
DAYS_IN_YEAR = 366.0
MONTHS_IN_YEAR = 12.0


class FeatureError(RuntimeError):
    """Raised when the feature build cannot proceed safely."""


# From city NAMES, never coordinates. Ambiguous names resolved against real
# distances rather than assumed — see AMBIGUOUS_CITIES.
CITY_STATE = {
    "Albany": "NY", "Albuquerque": "NM", "Amarillo": "TX", "Atlanta": "GA",
    "Austin": "TX", "Bakersfield": "CA", "Baltimore": "MD", "Baton Rouge": "LA",
    "Birmingham": "AL", "Boston": "MA", "Buffalo": "NY", "Charleston": "SC",
    "Chattanooga": "TN", "Cincinnati": "OH", "Columbia": "SC",
    "Corpus Christi": "TX", "Dallas": "TX", "Dayton": "OH", "Detroit": "MI",
    "El Paso": "TX", "Fort Wayne": "IN", "Fresno": "CA", "Grand Rapids": "MI",
    "Green Bay": "WI", "Greensboro": "NC", "Harrisburg": "PA", "Hartford": "CT",
    "Houston": "TX", "Indianapolis": "IN", "Jacksonville": "FL",
    "Kansas City": "MO", "Las Vegas": "NV", "Lexington": "KY",
    "Little Rock": "AR", "Los Angeles": "CA", "Louisville": "KY",
    "Lubbock": "TX", "Madison": "WI", "Memphis": "TN", "Milwaukee": "WI",
    "Mobile": "AL", "Montgomery": "AL", "Nashville": "TN", "New Orleans": "LA",
    "New York": "NY", "Oklahoma City": "OK", "Philadelphia": "PA",
    "Phoenix": "AZ", "Providence": "RI", "Raleigh": "NC", "Reno": "NV",
    "Richmond": "VA", "Salt Lake City": "UT", "San Antonio": "TX",
    "San Francisco": "CA", "Savannah": "GA", "Shreveport": "LA",
    "St. Louis": "MO", "Syracuse": "NY", "Tampa": "FL", "Toledo": "OH",
    "Tucson": "AZ", "Tulsa": "OK", "Washington": "DC",
    # Validation-only cities; without them 1,447 loads would have no region.
    "Allentown": "PA", "Charlotte": "NC", "Chicago": "IL", "Jackson": "MS",
    "Knoxville": "TN", "Laredo": "TX", "Norfolk": "VA", "San Diego": "CA",
}

# Validation-only: no labelled history, so the model leans on region and distance.
VALIDATION_ONLY_CITIES = [
    "Allentown", "Charlotte", "Chicago", "Jackson",
    "Knoxville", "Laredo", "Norfolk", "San Diego",
]

# US Census Bureau's four regions.
STATE_REGION = {
    # Northeast
    "CT": "Northeast", "ME": "Northeast", "MA": "Northeast", "NH": "Northeast",
    "RI": "Northeast", "VT": "Northeast", "NJ": "Northeast", "NY": "Northeast",
    "PA": "Northeast",
    # Midwest
    "IL": "Midwest", "IN": "Midwest", "MI": "Midwest", "OH": "Midwest",
    "WI": "Midwest", "IA": "Midwest", "KS": "Midwest", "MN": "Midwest",
    "MO": "Midwest", "NE": "Midwest", "ND": "Midwest", "SD": "Midwest",
    # South
    "DE": "South", "FL": "South", "GA": "South", "MD": "South", "NC": "South",
    "SC": "South", "VA": "South", "DC": "South", "WV": "South", "AL": "South",
    "KY": "South", "MS": "South", "TN": "South", "AR": "South", "LA": "South",
    "OK": "South", "TX": "South",
    # West
    "AZ": "West", "CO": "West", "ID": "West", "MT": "West", "NV": "West",
    "NM": "West", "UT": "West", "WY": "West", "AK": "West", "CA": "West",
    "HI": "West", "OR": "West", "WA": "West",
}

REGIONS = ["Northeast", "Midwest", "South", "West"]

# Multi-state names, resolved by testing candidate locations against the genuine
# `distance` column. Numbers are median distance/real-great-circle; ~1.18 is credible.
AMBIGUOUS_CITIES = {
    "Charleston": ("SC", "SC 1.138 vs WV 1.326 — SC is the better fit"),
    "Columbia": ("SC", "SC 1.084 vs MO 1.237 — SC is the better fit"),
    "Albany": ("NY", "NY 1.424 vs GA 1.934 — NY is the better fit"),
    "Richmond": ("VA", "VA 1.262 vs CA 0.407 — VA is the better fit"),
    "Jacksonville": ("FL", "FL 1.008 vs NC 0.982 — comparable, FL is conventional"),
    "Kansas City": ("MO", "MO 0.993 vs KS 0.991 — same metro; both are Midwest"),
    "Jackson": ("MS", "MS 1.153 vs TN 1.327 vs MI 1.017 vs WY 0.627 — MS is the best fit"),
    "Norfolk": ("VA", "VA 1.211 vs NE 1.353 — VA is the better fit"),
}


def city_region_table() -> pd.DataFrame:
    """The full city -> state -> region mapping, saved as CSV.

    Kept auditable as data because it is the one input drawn from outside knowledge.
    """
    rows = []
    for city, state in sorted(CITY_STATE.items()):
        if state not in STATE_REGION:
            raise FeatureError(f"state {state!r} (city {city!r}) has no Census region")
        note = AMBIGUOUS_CITIES[city][1] if city in AMBIGUOUS_CITIES else ""
        rows.append({
            "city": city,
            "state": state,
            "region": STATE_REGION[state],
            "in_train": city not in VALIDATION_ONLY_CITIES,
            "ambiguous_name": bool(note),
            "resolution": note,
        })
    return pd.DataFrame(rows)


CITY_REGION = {city: STATE_REGION[state] for city, state in CITY_STATE.items()}


CYCLICAL_FEATURES = ["doy_sin", "doy_cos", "month_sin", "month_cos"]
NUMERIC_FEATURES = [
    "distance", "weight", "weight_is_missing",
    "coord_suspect", "circuity_ratio", "circuity_ratio_capped",
]
CATEGORICAL_FEATURES = ["equipment", "pickup", "delivery", "pickup_region", "delivery_region"]

MODEL_FEATURES = NUMERIC_FEATURES + CYCLICAL_FEATURES + CATEGORICAL_FEATURES

# Kept in the CSVs for traceability, never model inputs.
EXCLUDED_COLUMNS = {
    "pickup_lat": "fabricated coordinate",
    "pickup_lon": "fabricated coordinate",
    "delivery_lat": "fabricated coordinate",
    "delivery_lon": "fabricated coordinate",
    "haversine_from_fake_coords": "derived from fabricated coordinates",
    "market_index": "absent from the December inputs",
    "quote_signal": "absent from the December inputs",
    DATE_COL: "consumed by the cyclical features",
    ID_COL: "key, not a feature",
    TARGET: "target",
    LOG_TARGET: "target (log scale)",
}

# Coordinate-derived substrings that must never reach the model.
COORDINATE_MARKERS = ("_lat", "_lon", "haversine", "bearing")

# Dropped from the final model on ablation evidence: removing the first two improved
# CV WMAPE, and coord_suspect showed no demonstrated contribution (0 LightGBM splits;
# its CatBoost effect was within fold noise for a flag true on 12 of 48,000 rows).
CHAMPION_DROPPED_FEATURES = ["circuity_ratio_capped", "weight_is_missing", "coord_suspect"]
CHAMPION_FEATURES = [f for f in MODEL_FEATURES if f not in CHAMPION_DROPPED_FEATURES]


@dataclass
class FeatureResult:
    frames: dict[str, pd.DataFrame]
    regions: pd.DataFrame
    categories: dict[str, list[str]] = field(default_factory=dict)
    raw_rows: dict[str, int] = field(default_factory=dict)


def heading(title: str) -> None:
    print(f"\n{'=' * 78}\n{title.upper()}\n{'=' * 78}")


def log(message: str) -> None:
    print(f"  {message}")


def add_cyclical_dates(frame: pd.DataFrame) -> pd.DataFrame:
    """Sin/cos of day-of-year and month; cyclical so December wraps toward January.

    A monotonic date feature would put December past every value the model saw.
    """
    result = frame.copy()
    dates = pd.to_datetime(result[DATE_COL], errors="coerce")
    if dates.isna().any():
        raise FeatureError(f"{int(dates.isna().sum())} unparseable dates")

    day_of_year = dates.dt.dayofyear
    month = dates.dt.month
    result["doy_sin"] = np.sin(2 * np.pi * day_of_year / DAYS_IN_YEAR)
    result["doy_cos"] = np.cos(2 * np.pi * day_of_year / DAYS_IN_YEAR)
    result["month_sin"] = np.sin(2 * np.pi * (month - 1) / MONTHS_IN_YEAR)
    result["month_cos"] = np.cos(2 * np.pi * (month - 1) / MONTHS_IN_YEAR)
    return result


def add_regions(frame: pd.DataFrame) -> pd.DataFrame:
    """Region from the city NAME; the fabricated coordinates are never consulted."""
    result = frame.copy()
    unmapped = sorted(
        (set(result["pickup"]) | set(result["delivery"])) - set(CITY_REGION)
    )
    if unmapped:
        raise FeatureError(
            "cities with no region mapping — refusing to guess:\n  " + "\n  ".join(unmapped)
        )
    result["pickup_region"] = result["pickup"].map(CITY_REGION)
    result["delivery_region"] = result["delivery"].map(CITY_REGION)
    return result


def add_log_target(frame: pd.DataFrame) -> pd.DataFrame:
    """log1p of the target, train only; the raw target is kept alongside."""
    result = frame.copy()
    if TARGET in result.columns:
        result[LOG_TARGET] = np.log1p(result[TARGET])
    return result


def shared_categories(frames: dict[str, pd.DataFrame]) -> dict[str, list[str]]:
    """One category list per column, shared by all three files.

    Mismatched categories would give the same city different codes at predict time.
    """
    categories = {}
    for column in CATEGORICAL_FEATURES:
        values = set()
        for frame in frames.values():
            if column in frame.columns:
                values |= set(frame[column].dropna().unique())
        if column in ("pickup_region", "delivery_region"):
            categories[column] = [r for r in REGIONS if r in values]
        else:
            categories[column] = sorted(values)
    return categories


def apply_categories(frame: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    result = frame.copy()
    for column, values in categories.items():
        if column in result.columns:
            result[column] = pd.Categorical(result[column], categories=values)
    return result


def order_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Order as key, targets, model features, then excluded passthrough columns."""
    leading = [c for c in (ID_COL, TARGET, LOG_TARGET) if c in frame.columns]
    features = [c for c in MODEL_FEATURES if c in frame.columns]
    trailing = [c for c in frame.columns if c not in leading + features]
    return frame[leading + features + trailing]


def verify_no_coordinate_features() -> list[str]:
    """Any coordinate-derived name that reached MODEL_FEATURES."""
    return [
        column for column in MODEL_FEATURES
        if any(marker in column.lower() for marker in COORDINATE_MARKERS)
    ]


def build_all(write: bool = True) -> FeatureResult:
    heading("loading cleaned data")
    frames = {}
    for label, name in INPUT_NAMES.items():
        path = CLEAN_DIR / name
        if not path.is_file():
            raise FeatureError(f"missing {path}; run src/clean.py first")
        frames[label] = pd.read_csv(path)
        log(f"{label:<11} {path.relative_to(ROOT)}  ({len(frames[label]):,} rows, "
            f"{frames[label].shape[1]} columns)")
    raw_rows = {label: len(frame) for label, frame in frames.items()}

    # ---- Region table, printed before use ---------------------------------
    heading("city -> state -> census region (verify before use)")
    regions = city_region_table()
    print(regions.to_string(index=False))
    log("")
    log(f"{len(regions)} cities mapped, 0 unmapped.")
    log(f"Region counts: {regions['region'].value_counts().to_dict()}")
    log(f"Ambiguous names resolved against real distances: "
        f"{', '.join(sorted(AMBIGUOUS_CITIES))}")
    log(f"Validation-only cities (absent from train, {len(VALIDATION_ONLY_CITIES)}): "
        f"{', '.join(VALIDATION_ONLY_CITIES)}")

    dataset_cities = set()
    for frame in frames.values():
        dataset_cities |= set(frame["pickup"]) | set(frame["delivery"])
    unmapped = sorted(dataset_cities - set(CITY_REGION))
    if unmapped:
        raise FeatureError("cities present in the data but absent from CITY_STATE:\n  "
                           + "\n  ".join(unmapped))
    log(f"Every city appearing in the three files is mapped ({len(dataset_cities)} distinct).")

    # ---- Build -------------------------------------------------------------
    heading("building features")
    for label, frame in frames.items():
        built = add_cyclical_dates(frame)
        built = add_regions(built)
        built = add_log_target(built)
        frames[label] = built
        log(f"{label:<11} +{len(CYCLICAL_FEATURES)} cyclical, +2 region"
            f"{', +1 log target' if LOG_TARGET in built.columns else ''} "
            f"-> {built.shape[1]} columns")

    categories = shared_categories(frames)
    for label, frame in frames.items():
        frames[label] = order_columns(apply_categories(frame, categories))

    heading("categorical cardinalities")
    cardinality = pd.DataFrame([
        {"column": column,
         "categories": len(values),
         "in_train": int(frames["train"][column].nunique()),
         "in_validation": int(frames["validation"][column].nunique()),
         "in_december": int(frames["december"][column].nunique()),
         "dtype": str(frames["train"][column].dtype)}
        for column, values in categories.items()
    ])
    print(cardinality.to_string(index=False))
    log("")
    log("Category lists are shared across all three files, so the integer codes align.")

    # ---- Integrity ---------------------------------------------------------
    for label, frame in frames.items():
        if len(frame) != raw_rows[label] or len(frame) != EXPECTED_ROWS[label]:
            raise FeatureError(
                f"{label}: row count {len(frame):,}, expected {EXPECTED_ROWS[label]:,}"
            )

    if write:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        for label, frame in frames.items():
            frame.to_csv(OUTPUT_DIR / OUTPUT_NAMES[label], index=False)
        regions.to_csv(CITY_REGION_PATH, index=False)
        MANIFEST_PATH.write_text(json.dumps({
            "model_features": MODEL_FEATURES,
            "numeric_features": NUMERIC_FEATURES,
            "cyclical_features": CYCLICAL_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "categories": categories,
            "champion_features": CHAMPION_FEATURES,
            "champion_dropped_features": CHAMPION_DROPPED_FEATURES,
            "excluded_columns": EXCLUDED_COLUMNS,
            "target": TARGET,
            "log_target": LOG_TARGET,
            "id_column": ID_COL,
            "city_region_map": CITY_REGION_PATH.name,
            "city_count": len(CITY_STATE),
            "validation_only_cities": VALIDATION_ONLY_CITIES,
        }, indent=2), encoding="utf-8")

    return FeatureResult(frames=frames, regions=regions, categories=categories, raw_rows=raw_rows)


def load_features(label: str) -> pd.DataFrame:
    """Read a feature file with category dtypes restored from the manifest.

    A CSV round-trip loses them, and per-file rebuilds would misalign the codes.
    """
    if not MANIFEST_PATH.is_file():
        raise FeatureError(f"missing {MANIFEST_PATH}; run src/features.py first")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    frame = pd.read_csv(OUTPUT_DIR / OUTPUT_NAMES[label])
    for column, values in manifest["categories"].items():
        if column in frame.columns:
            frame[column] = pd.Categorical(frame[column], categories=values)
    return frame


def modeling_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Just the model features, in canonical order."""
    return frame[[c for c in MODEL_FEATURES if c in frame.columns]]


def print_summary(result: FeatureResult) -> None:
    heading("summary")

    print(f"\nMODEL FEATURES ({len(MODEL_FEATURES)}):")
    for group, columns in (("numeric / carried forward", NUMERIC_FEATURES),
                           ("cyclical date", CYCLICAL_FEATURES),
                           ("categorical", CATEGORICAL_FEATURES)):
        print(f"  {group}:")
        for column in columns:
            print(f"    - {column}")

    print(f"\nEXCLUDED — present in the files, never model inputs ({len(EXCLUDED_COLUMNS)}):")
    for column, reason in EXCLUDED_COLUMNS.items():
        print(f"    - {column:<28} {reason}")

    print("\nRow counts:")
    for label, frame in result.frames.items():
        status = "OK" if len(frame) == EXPECTED_ROWS[label] else "MISMATCH"
        print(f"  {label:<11} {len(frame):>6,} rows (expected {EXPECTED_ROWS[label]:,})  [{status}]")

    december = result.frames["december"]
    missing = [c for c in MODEL_FEATURES if c not in december.columns]
    null_features = {
        c: int(december[c].isna().sum()) for c in MODEL_FEATURES
        if c in december.columns and december[c].isna().any()
    }
    print("\nDecember coverage:")
    print(f"  model features present: {len(MODEL_FEATURES) - len(missing)}/{len(MODEL_FEATURES)}"
          f"{'' if not missing else '  MISSING: ' + ', '.join(missing)}")
    print(f"  model features with nulls: {null_features or 'none'}")
    print(f"  every December row fully covered: "
          f"{'YES' if not missing and not null_features else 'NO'}")

    offenders = verify_no_coordinate_features()
    print("\nCoordinate safety:")
    print(f"  coordinate-derived columns in MODEL_FEATURES: {offenders or 'none'}")
    print(f"  checked against markers {COORDINATE_MARKERS}")
    print(f"  status: {'PASS' if not offenders else 'FAIL'}")

    print("\nTarget:")
    train = result.frames["train"]
    print(f"  {TARGET} retained: {TARGET in train.columns}; "
          f"{LOG_TARGET} added: {LOG_TARGET in train.columns} "
          f"(skew {train[TARGET].skew():.3f} -> {train[LOG_TARGET].skew():.3f})")
    for label in ("validation", "december"):
        present = [c for c in (TARGET, LOG_TARGET) if c in result.frames[label].columns]
        print(f"  {label}: target columns present: {present or 'none (correct)'}")

    print("\nFiles written:")
    for label in result.frames:
        print(f"  {(OUTPUT_DIR / OUTPUT_NAMES[label]).relative_to(ROOT)}")
    print(f"  {MANIFEST_PATH.relative_to(ROOT)}")
    print(f"  {CITY_REGION_PATH.relative_to(ROOT)}"
          f"  ({len(result.regions)} cities: city, state, region, in_train, "
          f"ambiguous_name, resolution)")

    print("\nFeature engineering complete. No split, no model, no tuning — as scoped.")


def main() -> None:
    print_summary(build_all(write=True))


if __name__ == "__main__":
    main()
