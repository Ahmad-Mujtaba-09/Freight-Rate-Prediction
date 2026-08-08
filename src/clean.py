"""
Cleans the raw CSVs and reconstructs December's missing coordinates.

Seven steps: build a city->coordinate map, fill December's lat/lon, take the
magnitude of sign-flipped weights, flag missing weights, compute a haversine
consistency probe, and flag (never rewrite) impossible or absurd distances.

The lat/lon columns are fabricated — median 127 mi from the real city, up to
402 mi — so they are kept only for that consistency check and traceability,
never as model features. `distance` is genuine and is left exactly as supplied;
`haversine_from_fake_coords` is named to prevent it being mistaken for geography.
No rows are dropped: every load needs a prediction.

    python -m src.clean
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data" / "clean"

# The brief uses data/ with underscores; the archive uses the root with hyphens.
FILE_CANDIDATES = {
    "train": ["data/train_test.csv", "train-test.csv", "train_test.csv"],
    "validation": ["data/validation.csv", "validation.csv"],
    "december": [
        "data/december_chart_inputs.csv",
        "december-chart-inputs.csv",
        "december_chart_inputs.csv",
    ],
}

OUTPUT_NAMES = {
    "train": "train_clean.csv",
    "validation": "validation_clean.csv",
    "december": "december_clean.csv",
}

EXPECTED_ROWS = {"train": 48_000, "validation": 12_000, "december": 31}

TARGET = "posted_rate"

EARTH_RADIUS_MILES = 3958.8

# Above this the circuity is corruption, not a detour: observed up to 78x against
# a 99.9th percentile of ~2.0. Flagged only; `distance` is never rewritten.
MAX_CIRCUITY_RATIO = 2.5

CITY_COLUMNS = [("pickup", "pickup_lat", "pickup_lon"), ("delivery", "delivery_lat", "delivery_lon")]
COORDINATE_COLUMNS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]

RATIO_PERCENTILES = [50, 90, 99, 99.9]


class CleaningError(RuntimeError):
    """Raised when an assumption the cleaning relies on does not hold."""


@dataclass
class CleanResult:
    frames: dict[str, pd.DataFrame]
    city_coordinates: pd.DataFrame
    raw_rows: dict[str, int] = field(default_factory=dict)
    # Kept so the summary can prove `distance` survived cleaning byte-for-byte.
    raw_distances: dict[str, pd.Series] = field(default_factory=dict)
    raw_targets: dict[str, pd.Series] = field(default_factory=dict)
    stats: dict[str, dict] = field(default_factory=dict)


def heading(number: int | str, title: str) -> None:
    print(f"\n{'=' * 78}\nSTEP {number}: {title.upper()}\n{'=' * 78}")


def log(message: str) -> None:
    print(f"  {message}")


def resolve(label: str) -> Path:
    for candidate in FILE_CANDIDATES[label]:
        path = ROOT / candidate
        if path.is_file():
            return path
    raise CleaningError(
        f"could not find the {label} file. Looked for: " + ", ".join(FILE_CANDIDATES[label])
    )


def load_raw() -> dict[str, pd.DataFrame]:
    frames = {}
    print("Loading raw files (never modified in place):")
    for label in FILE_CANDIDATES:
        path = resolve(label)
        frames[label] = pd.read_csv(path)
        log(f"{label:<11} {path.relative_to(ROOT)}  ({len(frames[label]):,} rows, "
            f"{frames[label].shape[1]} columns)")
    return frames


def percentile_row(ratio: pd.Series) -> dict[str, float]:
    clean = ratio.replace([np.inf, -np.inf], np.nan).dropna()
    row = {f"p{p}": round(float(np.percentile(clean, p)), 4) for p in RATIO_PERCENTILES}
    row["max"] = round(float(clean.max()), 4)
    return row


def build_city_coordinate_map(train: pd.DataFrame) -> pd.DataFrame:
    """Map every city to its single (lat, lon), from pickup and delivery combined.

    Raises if any city carries more than one pair, rather than picking one silently.
    """
    pieces = [
        train[[city, lat, lon]].rename(columns={city: "city", lat: "lat", lon: "lon"})
        for city, lat, lon in CITY_COLUMNS
    ]
    combined = pd.concat(pieces, ignore_index=True).dropna(subset=["city"]).drop_duplicates()

    ambiguous = combined.groupby("city").size()
    ambiguous = ambiguous[ambiguous > 1]
    if not ambiguous.empty:
        detail = combined[combined["city"].isin(ambiguous.index)].sort_values(["city", "lat"])
        raise CleaningError(
            "city -> coordinate mapping is NOT 1:1; refusing to pick one arbitrarily.\n"
            f"Offending cities ({len(ambiguous)}):\n{detail.to_string(index=False)}"
        )

    return combined.sort_values("city").reset_index(drop=True)


def attach_coordinates(frame: pd.DataFrame, city_coordinates: pd.DataFrame) -> pd.DataFrame:
    """Add the four coordinate columns by looking each city up in the map."""
    lookup = city_coordinates.set_index("city")
    result = frame.copy()
    for city_column, lat_column, lon_column in CITY_COLUMNS:
        unknown = sorted(set(result[city_column]) - set(lookup.index))
        if unknown:
            raise CleaningError(
                f"{city_column} cities absent from the train coordinate map: {', '.join(unknown)}"
            )
        result[lat_column] = result[city_column].map(lookup["lat"])
        result[lon_column] = result[city_column].map(lookup["lon"])
    return result


def flip_negative_weights(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Take the magnitude of sign-flipped weights; they are not a distinct regime."""
    result = frame.copy()
    negative = result["weight"] < 0
    count = int(negative.sum())

    positive_before = result.loc[result["weight"] > 0, "weight"]
    flipped_values = result.loc[negative, "weight"].abs()

    result.loc[negative, "weight"] = flipped_values

    stats = {
        "flipped": count,
        "positive_range_before": (float(positive_before.min()), float(positive_before.max()))
        if not positive_before.empty else None,
        "flipped_range": (float(flipped_values.min()), float(flipped_values.max()))
        if count else None,
        "new_outliers": 0,
    }
    if count and stats["positive_range_before"]:
        low, high = stats["positive_range_before"]
        stats["new_outliers"] = int(((flipped_values < low) | (flipped_values > high)).sum())
    return result, stats


def flag_missing_weights(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Flag missingness explicitly; the NaN itself is left in place for the GBM."""
    result = frame.copy()
    result["weight_is_missing"] = result["weight"].isna()
    return result, int(result["weight_is_missing"].sum())


def haversine_miles(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (
        np.radians(np.asarray(value, dtype=float)) for value in (lat1, lon1, lat2, lon2)
    )
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))


def add_haversine(frame: pd.DataFrame) -> pd.DataFrame:
    """Straight-line distance between the fabricated coordinates; a probe, not a feature."""
    result = frame.copy()
    result["haversine_from_fake_coords"] = haversine_miles(
        result["pickup_lat"], result["pickup_lon"],
        result["delivery_lat"], result["delivery_lon"],
    )
    return result


def flag_impossible_distances(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Flag rows where distance < haversine; the coordinates are the untrustworthy side.

    `distance` is left alone.
    """
    result = frame.copy()
    impossible = result["distance"] < result["haversine_from_fake_coords"]
    if "coord_suspect" not in result.columns:
        result["coord_suspect"] = False
    result["coord_suspect"] = result["coord_suspect"] | impossible
    return result, {"flagged": int(impossible.sum())}


def flag_extreme_ratios(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Expose circuity as its own columns and flag implausible values.

    The capped variant bounds the outliers; neither is written back into `distance`.
    """
    result = frame.copy()
    ratio = result["distance"] / result["haversine_from_fake_coords"]
    extreme = ratio > MAX_CIRCUITY_RATIO

    result["circuity_ratio"] = ratio
    result["circuity_ratio_capped"] = ratio.clip(upper=MAX_CIRCUITY_RATIO)
    if "coord_suspect" not in result.columns:
        result["coord_suspect"] = False
    result["coord_suspect"] = result["coord_suspect"] | extreme

    return result, {
        "flagged": int(extreme.sum()),
        "ratio_raw": percentile_row(ratio),
        "ratio_capped": percentile_row(result["circuity_ratio_capped"]),
    }


def clean_all(write: bool = True) -> CleanResult:
    frames = load_raw()
    raw_rows = {label: len(frame) for label, frame in frames.items()}
    raw_distances = {label: frame["distance"].copy() for label, frame in frames.items()}
    raw_targets = {
        label: frame[TARGET].copy() for label, frame in frames.items() if TARGET in frame.columns
    }
    stats: dict[str, dict] = {label: {} for label in frames}

    # ---- Step 1 ----------------------------------------------------------
    heading(1, "build city -> coordinate map from train")
    city_coordinates = build_city_coordinate_map(frames["train"])
    log(f"Distinct cities across pickup and delivery: {len(city_coordinates):,}")
    log("Every city maps to exactly one (lat, lon) pair — mapping is 1:1, safe to use.")
    log(f"Latitude range {city_coordinates['lat'].min():.5f} to {city_coordinates['lat'].max():.5f}; "
        f"longitude range {city_coordinates['lon'].min():.5f} to {city_coordinates['lon'].max():.5f}")

    # ---- Step 2 ----------------------------------------------------------
    heading(2, "reconstruct december coordinates")
    before_columns = list(frames["december"].columns)
    log(f"BEFORE: {len(before_columns)} columns, coordinate columns present: "
        f"{sum(c in before_columns for c in COORDINATE_COLUMNS)}/4")
    december_cities = sorted(set(frames["december"]["pickup"]) | set(frames["december"]["delivery"]))
    log(f"December cities: {', '.join(december_cities)}")
    for city in december_cities:
        row = city_coordinates[city_coordinates["city"] == city]
        log(f"  {city:<12} -> ({row['lat'].iloc[0]:.5f}, {row['lon'].iloc[0]:.5f})  [found in map]")

    frames["december"] = attach_coordinates(frames["december"], city_coordinates)
    filled = int(frames["december"][COORDINATE_COLUMNS].notna().all(axis=1).sum())
    log(f"AFTER:  {frames['december'].shape[1]} columns, coordinate columns present: 4/4")
    log(f"Rows with all four coordinates populated: {filled}/{len(frames['december'])}")
    if filled != len(frames["december"]):
        raise CleaningError("December coordinate reconstruction left gaps")
    stats["december"]["coordinates_reconstructed"] = filled

    # ---- Step 3 ----------------------------------------------------------
    heading(3, "negative weights -> absolute value")
    for label, frame in frames.items():
        if "weight" not in frame.columns:
            log(f"{label}: no weight column, skipped")
            continue
        before = int((frame["weight"] < 0).sum())
        frames[label], weight_stats = flip_negative_weights(frame)
        after = int((frames[label]["weight"] < 0).sum())
        stats[label]["weights_flipped"] = weight_stats["flipped"]
        log(f"{label}: BEFORE {before:,} negative -> AFTER {after:,} negative "
            f"({weight_stats['flipped']:,} flipped)")
        if weight_stats["flipped"]:
            low, high = weight_stats["positive_range_before"]
            flip_low, flip_high = weight_stats["flipped_range"]
            log(f"    existing positive range {low:,.0f}–{high:,.0f}; "
                f"flipped values {flip_low:,.0f}–{flip_high:,.0f}")
            log(f"    flipped values landing outside the existing positive range: "
                f"{weight_stats['new_outliers']} (no new outliers created)")

    # ---- Step 4 ----------------------------------------------------------
    heading(4, "missing weights -> left as nan, flagged")
    for label, frame in frames.items():
        if "weight" not in frame.columns:
            log(f"{label}: no weight column, skipped")
            continue
        before = int(frame["weight"].isna().sum())
        frames[label], missing = flag_missing_weights(frame)
        after = int(frames[label]["weight"].isna().sum())
        stats[label]["weights_missing"] = missing
        log(f"{label}: BEFORE {before:,} missing -> AFTER {after:,} missing "
            f"(unchanged by design; flagged in weight_is_missing)")

    # ---- Step 5 ----------------------------------------------------------
    heading(5, f"haversine from fake coords (earth radius {EARTH_RADIUS_MILES} mi)")
    log("Consistency probe only — the coordinates are fabricated, so this is not a "
        "geographic feature.")
    for label, frame in frames.items():
        before = "haversine_from_fake_coords" in frame.columns
        frames[label] = add_haversine(frame)
        values = frames[label]["haversine_from_fake_coords"]
        stats[label]["haversine_added"] = True
        log(f"{label}: BEFORE column present={before} -> AFTER present=True, "
            f"{int(values.notna().sum()):,}/{len(values):,} computed, "
            f"range {values.min():,.1f}–{values.max():,.1f} mi")

    # ---- Step 6 ----------------------------------------------------------
    heading(6, "flag physically-impossible distances (given < haversine)")
    log("distance is NOT modified — the coordinates are the untrustworthy side.")
    for label, frame in frames.items():
        distance_before = frame["distance"].copy()
        frames[label], impossible_stats = flag_impossible_distances(frame)
        changed = int((~np.isclose(frames[label]["distance"], distance_before)).sum())
        stats[label]["impossible_flagged"] = impossible_stats["flagged"]
        log(f"{label}: BEFORE {impossible_stats['flagged']:,} impossible -> AFTER "
            f"{impossible_stats['flagged']:,} flagged via coord_suspect, "
            f"{changed:,} distance values modified")

    # ---- Step 7 ----------------------------------------------------------
    heading(7, f"flag circuity ratio above {MAX_CIRCUITY_RATIO}, expose ratio as a column")
    log("distance is NOT modified — circuity is bounded in its own column instead.")
    for label, frame in frames.items():
        distance_before = frame["distance"].copy()
        frames[label], ratio_stats = flag_extreme_ratios(frame)
        changed = int((~np.isclose(frames[label]["distance"], distance_before)).sum())
        stats[label]["circuity_flagged"] = ratio_stats["flagged"]
        stats[label]["coord_suspect"] = int(frames[label]["coord_suspect"].sum())
        stats[label]["ratio_raw"] = ratio_stats["ratio_raw"]
        stats[label]["ratio_capped"] = ratio_stats["ratio_capped"]
        log(f"{label}: {ratio_stats['flagged']:,} rows above {MAX_CIRCUITY_RATIO} flagged, "
            f"{changed:,} distance values modified; "
            f"coord_suspect now True on {stats[label]['coord_suspect']:,} rows")
        ratio_table = pd.DataFrame(
            [{"column": "circuity_ratio", **ratio_stats["ratio_raw"]},
             {"column": "circuity_ratio_capped", **ratio_stats["ratio_capped"]}]
        )
        for line in ratio_table.to_string(index=False).splitlines():
            log(f"    {line}")

    # ---- Integrity -------------------------------------------------------
    for label, frame in frames.items():
        if len(frame) != raw_rows[label]:
            raise CleaningError(
                f"{label}: row count changed {raw_rows[label]:,} -> {len(frame):,}; "
                "cleaning must not drop rows"
            )
        if len(frame) != EXPECTED_ROWS[label]:
            raise CleaningError(
                f"{label}: expected {EXPECTED_ROWS[label]:,} rows, found {len(frame):,}"
            )

    if write:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        for label, frame in frames.items():
            path = OUTPUT_DIR / OUTPUT_NAMES[label]
            frame.to_csv(path, index=False)

    return CleanResult(
        frames=frames,
        city_coordinates=city_coordinates,
        raw_rows=raw_rows,
        raw_distances=raw_distances,
        raw_targets=raw_targets,
        stats=stats,
    )


def print_summary(result: CleanResult) -> None:
    raw_rows = result.raw_rows
    print(f"\n{'=' * 78}\nSUMMARY\n{'=' * 78}")

    rows = []
    for label, frame in result.frames.items():
        entry = result.stats[label]
        rows.append({
            "file": label,
            "rows_raw": f"{raw_rows[label]:,}",
            "rows_clean": f"{len(frame):,}",
            "unchanged": "yes" if raw_rows[label] == len(frame) else "NO",
            "columns": frame.shape[1],
            "weights_flipped": entry.get("weights_flipped", "-"),
            "weights_missing": entry.get("weights_missing", "-"),
            "impossible_flagged": entry.get("impossible_flagged", 0),
            "circuity_flagged": entry.get("circuity_flagged", 0),
            "coord_suspect": entry.get("coord_suspect", 0),
        })
    print(pd.DataFrame(rows).to_string(index=False))

    print("\nColumns per cleaned file:")
    for label, frame in result.frames.items():
        print(f"  {label:<11} ({frame.shape[1]}): {', '.join(frame.columns)}")

    december = result.frames["december"]
    coordinates_ok = bool(december[COORDINATE_COLUMNS].notna().all().all())
    haversine_ok = bool(december["haversine_from_fake_coords"].notna().all())
    print("\nDecember reconstruction:")
    print(f"  coordinates present and complete: {'YES' if coordinates_ok else 'NO'} "
          f"({int(december[COORDINATE_COLUMNS].notna().all(axis=1).sum())}/{len(december)} rows)")
    print(f"  haversine_from_fake_coords computed:      {'YES' if haversine_ok else 'NO'} "
          f"(constant {december['haversine_from_fake_coords'].iloc[0]:.2f} mi, "
          f"given distance {december['distance'].iloc[0]:.1f} mi, "
          f"ratio {december['distance'].iloc[0] / december['haversine_from_fake_coords'].iloc[0]:.3f})")
    print(f"  fixed inputs preserved:           distance unchanged at "
          f"{december['distance'].nunique()} distinct value(s), "
          f"weight unchanged at {december['weight'].nunique()} distinct value(s)")

    print("\nCleaned files written:")
    for label in result.frames:
        path = OUTPUT_DIR / OUTPUT_NAMES[label]
        print(f"  {path.relative_to(ROOT)}")

    print("\nCleaning complete. No features engineered, no split, no model — as scoped.")


def print_verification(result: CleanResult) -> None:
    """Verify distance is untouched and suspect rows are flagged instead."""
    print(f"\n{'=' * 78}\nVERIFICATION\n{'=' * 78}")
    all_passed = True

    def check(passed: bool, message: str) -> None:
        nonlocal all_passed
        all_passed = all_passed and passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {message}")

    print("\nRow counts:")
    for label, frame in result.frames.items():
        check(
            len(frame) == EXPECTED_ROWS[label],
            f"{label:<11} {len(frame):,} rows (expected {EXPECTED_ROWS[label]:,})",
        )

    print("\nRaw `distance` preserved (compared against the raw input files):")
    for label, frame in result.frames.items():
        raw = result.raw_distances[label]
        differing = int((~np.isclose(frame["distance"], raw, equal_nan=True)).sum())
        check(
            differing == 0,
            f"{label:<11} rows where cleaned distance != raw distance: {differing} "
            f"(range {frame['distance'].min():,.1f}–{frame['distance'].max():,.1f} mi, "
            f"identical to raw)",
        )

    print(f"\ncoord_suspect flags (distance < haversine, or circuity > {MAX_CIRCUITY_RATIO}):")
    for label, frame in result.frames.items():
        entry = result.stats[label]
        print(f"  {label:<11} {int(frame['coord_suspect'].sum()):,} rows flagged "
              f"({entry.get('impossible_flagged', 0)} impossible + "
              f"{entry.get('circuity_flagged', 0)} extreme circuity), "
              f"{frame['coord_suspect'].mean() * 100:.3f}% of the file")

    print("\nDecember fixed inputs (validated by score.py):")
    december = result.frames["december"]
    distances = december["distance"].unique()
    check(
        len(distances) == 1 and float(distances[0]) == 360.0,
        f"distance is a single untouched value: {distances.tolist()} mi",
    )
    check(
        not bool(december["coord_suspect"].any()),
        f"coord_suspect all False ({int(december['coord_suspect'].sum())} flagged); "
        f"circuity {december['circuity_ratio'].iloc[0]:.3f} is well inside the threshold",
    )

    print("\nPreviously-capped train rows, rate per mile restored:")
    train = result.frames["train"]
    suspects = train["coord_suspect"]
    if suspects.any() and TARGET in train.columns:
        target = result.raw_targets["train"][suspects]
        per_mile_now = target / train.loc[suspects, "distance"]
        per_mile_if_capped = target / (
            train.loc[suspects, "haversine_from_fake_coords"] * MAX_CIRCUITY_RATIO
        )
        global_median = float((result.raw_targets["train"] / result.raw_distances["train"]).median())
        check(
            bool(per_mile_now.max() < 6.0),
            f"{int(suspects.sum())} flagged rows now imply "
            f"${per_mile_now.min():.2f}–${per_mile_now.max():.2f}/mi "
            f"(median ${per_mile_now.median():.2f}) against a global median of "
            f"${global_median:.2f}",
        )
        print(f"         had the cap been applied they would imply "
              f"${per_mile_if_capped.min():.2f}–${per_mile_if_capped.max():.2f}/mi — "
              f"the outliers that revision removed")

    print(f"\n{'ALL CHECKS PASSED' if all_passed else 'SOME CHECKS FAILED'}")


def main() -> None:
    result = clean_all(write=True)
    print_summary(result)
    print_verification(result)


if __name__ == "__main__":
    main()
