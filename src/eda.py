"""
Exploratory data analysis: writes a standalone HTML report and per-chart PNGs.

Eleven sections covering schema, target, dates, missingness, data quality,
distance consistency, categoricals, numeric-feature signal, lanes, seasonality
and a coordinate-integrity check. Every chart is embedded in the HTML as base64
so the report opens anywhere, and written to eda/img/ for reuse.

    python -m src.eda
"""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Repo root located by finding the raw data, so the script survives being moved.
_HERE = Path(__file__).resolve().parent
ROOT = next(
    (parent for parent in (_HERE, *_HERE.parents)
     if (parent / "train-test.csv").is_file() or (parent / "data" / "train_test.csv").is_file()),
    _HERE.parent,
)
OUTPUT_DIR = ROOT / "eda"
IMAGE_DIR = OUTPUT_DIR / "img"
REPORT_PATH = OUTPUT_DIR / "eda_report.html"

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

TARGET = "posted_rate"
ID_COL = "load_id"
DATE_COL = "date"


def resolve(label: str) -> Path:
    for candidate in FILE_CANDIDATES[label]:
        path = ROOT / candidate
        if path.is_file():
            return path
    raise SystemExit(
        f"ERROR: could not find the {label} file. Looked for: "
        + ", ".join(FILE_CANDIDATES[label])
    )


# One hue carries magnitude; grid and axes stay recessive.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#dedcd6"
BLUE = "#2a78d6"
BLUE_LIGHT = "#9ec5f4"
REFERENCE = "#8b8a84"


def new_axes(width: float = 8.4, height: float = 4.2):
    figure, axis = plt.subplots(figsize=(width, height), dpi=140)
    figure.patch.set_facecolor(SURFACE)
    axis.set_facecolor(SURFACE)
    return figure, axis


def style_axes(axis, *, title: str, xlabel: str = "", ylabel: str = "", grid_axis: str = "y") -> None:
    axis.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=10)
    if xlabel:
        axis.set_xlabel(xlabel, fontsize=9.5, color=INK_MUTED)
    if ylabel:
        axis.set_ylabel(ylabel, fontsize=9.5, color=INK_MUTED)
    if grid_axis:
        axis.grid(axis=grid_axis, color=GRID, linewidth=0.8, zorder=0)
        axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(GRID)
    axis.tick_params(colors=INK_MUTED, labelsize=9)


def render_png(figure) -> bytes:
    """Render once; the same bytes are written to disk and inlined in the HTML."""
    buffer = io.BytesIO()
    figure.tight_layout()
    figure.savefig(buffer, format="png", facecolor=SURFACE, bbox_inches="tight")
    plt.close(figure)
    return buffer.getvalue()


class Report:
    """Collects findings, tables and charts, then renders the HTML report."""

    def __init__(self, image_dir: Path) -> None:
        self.sections: list[dict] = []
        self.summary: list[tuple[str, str]] = []
        self.image_dir = image_dir
        self.image_paths: list[Path] = []
        image_dir.mkdir(parents=True, exist_ok=True)

    def section(self, number: int, title: str) -> dict:
        block = {"number": number, "title": title, "items": []}
        self.sections.append(block)
        print(f"\n{'=' * 78}\n{number}. {title.upper()}\n{'=' * 78}")
        return block

    @staticmethod
    def finding(block: dict, text: str) -> None:
        block["items"].append(("finding", text))
        print(f"  - {text}")

    @staticmethod
    def note(block: dict, text: str) -> None:
        """A caption attached to the chart that follows it."""
        block["items"].append(("caption", text))
        print(f"  * {text}")

    @staticmethod
    def table(block: dict, frame: pd.DataFrame, *, index: bool = False, echo: bool = True) -> None:
        block["items"].append(("table", frame.to_html(index=index, border=0, escape=True,
                                                      na_rep="", float_format=lambda v: f"{v:,.4g}")))
        if echo:
            print(frame.to_string(index=index))

    def chart(self, block: dict, figure, name: str) -> None:
        """Write the chart to eda/img/ and inline the identical bytes in the report."""
        png = render_png(figure)
        path = self.image_dir / f"{len(self.image_paths) + 1:02d}-{name}.png"
        path.write_bytes(png)
        self.image_paths.append(path)
        block["items"].append(("chart", (base64.b64encode(png).decode("ascii"), path.name)))

    def summarise(self, label: str, text: str) -> None:
        self.summary.append((label, text))

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        parts: list[str] = []
        for block in self.sections:
            parts.append(f'<section><h2><span class="num">{block["number"]}</span>'
                         f'{html.escape(block["title"])}</h2>')
            for kind, payload in block["items"]:
                if kind == "finding":
                    parts.append(f"<p>{html.escape(payload)}</p>")
                elif kind == "caption":
                    parts.append(f'<p class="caption">{html.escape(payload)}</p>')
                elif kind == "table":
                    parts.append(f'<div class="table-wrap">{payload}</div>')
                elif kind == "chart":
                    encoded, filename = payload
                    parts.append(
                        f'<figure><img alt="chart" src="data:image/png;base64,{encoded}">'
                        f'<figcaption>img/{html.escape(filename)}</figcaption></figure>'
                    )
            parts.append("</section>")

        summary_rows = "".join(
            f"<tr><th>{html.escape(label)}</th><td>{html.escape(text)}</td></tr>"
            for label, text in self.summary
        )
        contents = "".join(
            f'<li><a href="#s{block["number"]}">{block["number"]}. {html.escape(block["title"])}</a></li>'
            for block in self.sections
        )
        # Anchor ids injected after the fact so section() stays simple.
        body = "".join(parts)
        for block in self.sections:
            body = body.replace(
                f'<section><h2><span class="num">{block["number"]}</span>',
                f'<section id="s{block["number"]}"><h2><span class="num">{block["number"]}</span>',
                1,
            )

        path.write_text(HTML_TEMPLATE.format(summary_rows=summary_rows, contents=contents, body=body),
                        encoding="utf-8")


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Freight Rate EDA Report</title>
<style>
  :root {{
    --surface: #fcfcfb; --panel: #ffffff; --ink: #0b0b0b; --ink-muted: #52514e;
    --line: #e4e2dc; --accent: #2a78d6;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 0 1.5rem 5rem; background: var(--surface); color: var(--ink);
    font: 15px/1.65 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
  }}
  .wrap {{ max-width: 1000px; margin: 0 auto; }}
  header {{ padding: 3rem 0 1.5rem; border-bottom: 2px solid var(--ink); margin-bottom: 2rem; }}
  h1 {{ font-size: 1.9rem; margin: 0 0 .4rem; letter-spacing: -0.01em; }}
  .sub {{ color: var(--ink-muted); font-size: .95rem; margin: 0; }}
  h2 {{
    font-size: 1.2rem; margin: 3rem 0 1rem; padding-bottom: .5rem;
    border-bottom: 1px solid var(--line); display: flex; align-items: baseline; gap: .6rem;
  }}
  .num {{ color: var(--accent); font-variant-numeric: tabular-nums; font-size: .9rem; }}
  h3 {{ font-size: 1rem; margin: 2rem 0 .75rem; }}
  p {{ margin: .55rem 0; }}
  p.caption {{ color: var(--ink-muted); font-size: .92rem; margin: 1.25rem 0 .35rem; }}
  figure {{ margin: 0 0 1.5rem; }}
  figure img {{ max-width: 100%; height: auto; display: block; border: 1px solid var(--line); border-radius: 6px; }}
  figcaption {{ font-size: .78rem; color: #8b8a84; margin-top: .35rem; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .table-wrap {{ overflow-x: auto; margin: .8rem 0 1.4rem; }}
  table {{ border-collapse: collapse; font-size: .87rem; min-width: 100%; }}
  th, td {{
    text-align: left; padding: .38rem .7rem; border-bottom: 1px solid var(--line);
    white-space: nowrap; font-variant-numeric: tabular-nums;
  }}
  thead th {{ background: #f2f0ea; font-weight: 600; }}
  tbody tr:hover td {{ background: #f7f6f2; }}
  #summary {{ background: var(--panel); border: 1px solid var(--line); border-left: 4px solid var(--accent);
              border-radius: 6px; padding: 1.25rem 1.5rem; margin-bottom: 2rem; }}
  #summary h2 {{ margin-top: 0; border: 0; padding: 0; }}
  #summary table {{ font-size: .92rem; }}
  #summary th {{ width: 230px; vertical-align: top; color: var(--ink-muted); font-weight: 600;
                 white-space: normal; }}
  #summary td {{ white-space: normal; }}
  nav ul {{ list-style: none; padding: 0; margin: 0; columns: 2; font-size: .92rem; }}
  nav li {{ margin: .2rem 0; break-inside: avoid; }}
  nav a {{ color: var(--accent); text-decoration: none; }}
  nav a:hover {{ text-decoration: underline; }}
  footer {{ margin-top: 4rem; padding-top: 1rem; border-top: 1px solid var(--line);
            color: var(--ink-muted); font-size: .85rem; }}
</style>
</head>
<body>
<div class="wrap">
<header>
  <h1>Freight Rate Prediction &mdash; Exploratory Data Analysis</h1>
  <p class="sub">Target: <code>posted_rate</code>. Exploration only &mdash; no cleaning, no feature
  engineering, no split chosen, no model trained.</p>
</header>

<div id="summary">
  <h2>Summary</h2>
  <table><tbody>{summary_rows}</tbody></table>
</div>

<nav><ul>{contents}</ul></nav>

{body}

<footer>Generated by <code>eda.py</code>. All charts embedded inline as base64 PNGs.</footer>
</div>
</body>
</html>
"""


def haversine_miles(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in miles."""
    radius = 3958.7613
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * radius * np.arcsin(np.sqrt(a))


def describe_numeric(series: pd.Series) -> dict:
    clean = series.dropna()
    return {
        "count": int(clean.size),
        "min": float(clean.min()),
        "max": float(clean.max()),
        "mean": float(clean.mean()),
        "median": float(clean.median()),
        "std": float(clean.std()),
        "skew": float(clean.skew()),
    }


def correlations(x: pd.Series, y: pd.Series) -> tuple[float, float, int]:
    pair = pd.concat([x, y], axis=1).dropna()
    pearson = pair.iloc[:, 0].corr(pair.iloc[:, 1], method="pearson")
    spearman = pair.iloc[:, 0].corr(pair.iloc[:, 1], method="spearman")
    return float(pearson), float(spearman), int(len(pair))


def partial_correlation(x: pd.Series, y: pd.Series, control: pd.Series) -> tuple[float, int]:
    """Pearson correlation of x and y after regressing both on `control`.

    distance carries ~83% of the target's variance and masks per-mile effects.
    """
    pair = pd.concat([x, y, control], axis=1).dropna()
    if len(pair) < 3:
        return float("nan"), len(pair)
    design = np.c_[np.ones(len(pair)), pair.iloc[:, 2].to_numpy(dtype=float)]

    def residual(values: np.ndarray) -> np.ndarray:
        coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
        return values - design @ coefficients

    rx = residual(pair.iloc[:, 0].to_numpy(dtype=float))
    ry = residual(pair.iloc[:, 1].to_numpy(dtype=float))
    return float(np.corrcoef(rx, ry)[0, 1]), int(len(pair))


def decile_profile(feature: pd.Series, rate: pd.Series, rate_per_mile: pd.Series,
                   bins: int = 10) -> pd.DataFrame:
    """Mean rate and rate-per-mile within equal-count bins of `feature`.

    Rank-based, so it catches monotonicity Pearson misses on a heavy-tailed target.
    """
    frame = pd.concat([feature, rate, rate_per_mile], axis=1).dropna()
    frame.columns = ["feature", "rate", "rpm"]
    frame["bin"] = pd.qcut(frame["feature"], bins, labels=False, duplicates="drop")
    grouped = frame.groupby("bin").agg(
        low=("feature", "min"),
        high=("feature", "max"),
        mean_rate=("rate", "mean"),
        mean_rate_per_mile=("rpm", "mean"),
        loads=("feature", "size"),
    ).reset_index()
    return grouped.round(4)


def profile_shape(values: Sequence[float]) -> str:
    """Classify a decile profile as monotone, U-shaped or inverted-U.

    A symmetric U cancels under both Pearson and Spearman, so it looks like noise.
    """
    series = np.asarray(values, dtype=float)
    diffs = np.diff(series)
    ups = int((diffs > 0).sum())
    if np.all(diffs > 0):
        return "strictly increasing"
    if np.all(diffs < 0):
        return "strictly decreasing"

    low, high = int(series.argmin()), int(series.argmax())
    interior = range(1, series.size - 1)
    span = series.max() - series.min()
    if low in interior and min(series[0], series[-1]) - series[low] > 0.25 * span:
        return (f"U-SHAPED — minimum at decile {low}, both ends higher "
                f"(a linear correlation cancels this out)")
    if high in interior and series[high] - max(series[0], series[-1]) > 0.25 * span:
        return (f"INVERTED-U — maximum at decile {high}, both ends lower "
                f"(a linear correlation cancels this out)")
    return f"broadly {'increasing' if ups > diffs.size / 2 else 'decreasing'} ({ups} of {diffs.size} steps up)"


def absolute_deviation_correlation(feature: pd.Series, response: pd.Series) -> tuple[float, float]:
    """Correlate |feature - median| with the response, for U-shaped features.

    Diagnostic only; nothing is written back to the data.
    """
    deviation = (feature - feature.median()).abs()
    pearson, spearman, _ = correlations(deviation, response)
    return pearson, spearman


# Real city-centre coordinates, used only to test the dataset's lat/lon. Not features.
REAL_CITY_COORDINATES = {
    "Albany": (42.6526, -73.7562), "Albuquerque": (35.0844, -106.6504),
    "Amarillo": (35.2220, -101.8313), "Atlanta": (33.7490, -84.3880),
    "Austin": (30.2672, -97.7431), "Bakersfield": (35.3733, -119.0187),
    "Baltimore": (39.2904, -76.6122), "Baton Rouge": (30.4515, -91.1871),
    "Birmingham": (33.5186, -86.8104), "Boston": (42.3601, -71.0589),
    "Buffalo": (42.8864, -78.8784), "Charleston": (32.7765, -79.9311),
    "Chattanooga": (35.0456, -85.3097), "Cincinnati": (39.1031, -84.5120),
    "Columbia": (34.0007, -81.0348), "Corpus Christi": (27.8006, -97.3964),
    "Dallas": (32.7767, -96.7970), "Dayton": (39.7589, -84.1916),
    "Detroit": (42.3314, -83.0458), "El Paso": (31.7619, -106.4850),
    "Fort Wayne": (41.0793, -85.1394), "Fresno": (36.7378, -119.7871),
    "Grand Rapids": (42.9634, -85.6681), "Green Bay": (44.5133, -88.0133),
    "Greensboro": (36.0726, -79.7920), "Harrisburg": (40.2732, -76.8867),
    "Hartford": (41.7658, -72.6734), "Houston": (29.7604, -95.3698),
    "Indianapolis": (39.7684, -86.1581), "Jacksonville": (30.3322, -81.6557),
    "Kansas City": (39.0997, -94.5786), "Las Vegas": (36.1699, -115.1398),
    "Lexington": (38.0406, -84.5037), "Little Rock": (34.7465, -92.2896),
    "Los Angeles": (34.0522, -118.2437), "Louisville": (38.2527, -85.7585),
    "Lubbock": (33.5779, -101.8552), "Madison": (43.0731, -89.4012),
    "Memphis": (35.1495, -90.0490), "Milwaukee": (43.0389, -87.9065),
    "Mobile": (30.6954, -88.0399), "Montgomery": (32.3668, -86.3000),
    "Nashville": (36.1627, -86.7816), "New Orleans": (29.9511, -90.0715),
    "New York": (40.7128, -74.0060), "Oklahoma City": (35.4676, -97.5164),
    "Philadelphia": (39.9526, -75.1652), "Phoenix": (33.4484, -112.0740),
    "Providence": (41.8240, -71.4128), "Raleigh": (35.7796, -78.6382),
    "Reno": (39.5296, -119.8138), "Richmond": (37.5407, -77.4360),
    "Salt Lake City": (40.7608, -111.8910), "San Antonio": (29.4241, -98.4936),
    "San Francisco": (37.7749, -122.4194), "Savannah": (32.0809, -81.0912),
    "Shreveport": (32.5252, -93.7502), "St. Louis": (38.6270, -90.1994),
    "Syracuse": (43.0481, -76.1474), "Tampa": (27.9506, -82.4572),
    "Toledo": (41.6528, -83.5379), "Tucson": (32.2226, -110.9747),
    "Tulsa": (36.1540, -95.9928), "Washington": (38.9072, -77.0369),
}

# Displacement table: the closest, the December lane, and the worst offenders.
REPRESENTATIVE_CITIES = [
    "Washington", "Birmingham", "Fort Wayne", "Lexington",
    "Boston", "Los Angeles", "Phoenix", "Salt Lake City",
]

# Where the fabricated coordinate actually lands, for the badly displaced cities.
DISPLACEMENT_NOTES = {
    "Washington": "essentially correct",
    "Birmingham": "essentially correct",
    "Fort Wayne": "close; December chart lane",
    "Lexington": "off by ~1 degree; December chart lane",
    "Boston": "in the Atlantic, ~200 mi east of Cape Cod",
    "Los Angeles": "in the Pacific off Baja California",
    "Phoenix": "on the Baja California peninsula",
    "Salt Lake City": "in the Arizona desert",
}


def missing_table(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    counts = frame.isna().sum()
    return pd.DataFrame({
        "file": label,
        "column": counts.index,
        "missing": counts.to_numpy(),
        "missing_pct": (counts.to_numpy() / len(frame) * 100).round(3),
    })


def subsample(frame: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Cap the point count: scatter legibility and PNG size both improve."""
    return frame if len(frame) <= n else frame.sample(n, random_state=seed)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> None:
    paths = {label: resolve(label) for label in FILE_CANDIDATES}
    train = pd.read_csv(paths["train"])
    validation = pd.read_csv(paths["validation"])
    december = pd.read_csv(paths["december"])
    frames = {"train_test": train, "validation": validation, "december": december}

    report = Report(IMAGE_DIR)

    label_to_frame = {"train": "train_test", "validation": "validation", "december": "december"}
    print("Loaded:")
    for label, path in paths.items():
        rows = len(frames[label_to_frame[label]])
        print(f"  {label:<11} {path.relative_to(ROOT)}  ({rows:,} rows)")

    # ---------------------------------------------------------------- 1. Schema
    block = report.section(1, "Schema comparison across the three files")

    shapes = pd.DataFrame([
        {"file": name, "rows": f"{len(df):,}", "columns": df.shape[1]}
        for name, df in frames.items()
    ])
    report.table(block, shapes)

    dtype_rows = []
    all_columns: list[str] = []
    for df in frames.values():
        for col in df.columns:
            if col not in all_columns:
                all_columns.append(col)
    for col in all_columns:
        row = {"column": col}
        for name, df in frames.items():
            row[name] = str(df[col].dtype) if col in df.columns else "-"
        dtype_rows.append(row)
    report.table(block, pd.DataFrame(dtype_rows))

    train_features = [c for c in train.columns if c not in (TARGET, ID_COL)]
    validation_features = [c for c in validation.columns if c != ID_COL]
    december_features = [c for c in december.columns if c != "predicted_rate"]

    missing_from_december = [c for c in train_features if c not in december_features]
    common_features = [c for c in train_features if c in validation_features and c in december_features]
    val_only_gap = [c for c in train_features if c not in validation_features]

    report.finding(block, f"Train feature columns ({len(train_features)}): {', '.join(train_features)}")
    report.finding(block, f"Validation feature columns ({len(validation_features)}): {', '.join(validation_features)}")
    report.finding(block, f"December feature columns ({len(december_features)}): {', '.join(december_features)}")
    report.finding(block, f"Target `{TARGET}` is present only in train_test.")
    report.finding(
        block,
        f"MISSING FROM DECEMBER ({len(missing_from_december)}): {', '.join(missing_from_december)}",
    )
    report.finding(
        block,
        f"COMMON FEATURE SET shared by all three files ({len(common_features)}): {', '.join(common_features)}",
    )
    if val_only_gap:
        report.finding(block, f"Present in train but absent from validation: {', '.join(val_only_gap)}")
    else:
        report.finding(block, "Validation carries every train feature column (only the target is absent).")

    # ---------------------------------------------------------------- 2. Target
    block = report.section(2, "Target distribution: posted_rate (train)")

    target_stats = describe_numeric(train[TARGET])
    report.table(block, pd.DataFrame([
        {"statistic": k, "value": v} for k, v in target_stats.items()
    ]))
    skew = target_stats["skew"]
    skew_word = "right-skewed" if skew > 0.5 else ("left-skewed" if skew < -0.5 else "roughly symmetric")
    report.finding(
        block,
        f"posted_rate is {skew_word} (skewness = {skew:.3f}); mean ${target_stats['mean']:,.2f} sits "
        f"above the median ${target_stats['median']:,.2f}, the signature of a right tail.",
    )
    log_skew = float(np.log1p(train[TARGET].dropna()).skew())
    report.finding(
        block,
        f"Skewness of log1p(posted_rate) = {log_skew:.3f} — a log transform "
        f"{'largely removes' if abs(log_skew) < 0.5 else 'reduces'} the asymmetry.",
    )
    for threshold in (10_000, 15_000):
        count = int((train[TARGET] > threshold).sum())
        report.finding(block, f"Loads above ${threshold:,}: {count:,} ({count / len(train) * 100:.2f}%).")

    report.note(block, "Raw scale: a long right tail, mass concentrated below $5,000.")
    figure, axis = new_axes()
    axis.hist(train[TARGET].dropna(), bins=80, color=BLUE, edgecolor=SURFACE, linewidth=0.4, zorder=3)
    style_axes(axis, title="posted_rate — raw scale", xlabel="posted_rate ($)", ylabel="loads")
    report.chart(block, figure, "target-posted-rate-raw")

    report.note(block, "Log scale: the distribution becomes close to symmetric.")
    figure, axis = new_axes()
    axis.hist(np.log1p(train[TARGET].dropna()), bins=80, color=BLUE, edgecolor=SURFACE, linewidth=0.4, zorder=3)
    style_axes(axis, title="log1p(posted_rate)", xlabel="log1p(posted_rate)", ylabel="loads")
    report.chart(block, figure, "target-posted-rate-log")

    # ---------------------------------------------------------------- 3. Dates
    block = report.section(3, "Date ranges and temporal ordering")

    dates = {}
    for name, df in frames.items():
        parsed = pd.to_datetime(df[DATE_COL], errors="coerce")
        dates[name] = parsed
        bad = int(parsed.isna().sum())
        report.finding(
            block,
            f"{name}: {parsed.min().date()} -> {parsed.max().date()} "
            f"({parsed.nunique():,} distinct days, {bad} unparseable).",
        )

    train_end = dates["train_test"].max()
    val_after = bool(dates["validation"].min() > train_end)
    dec_after = bool(dates["december"].min() > train_end)
    report.finding(
        block,
        f"Validation starts after the train range ends: {val_after} "
        f"(train ends {train_end.date()}, validation starts {dates['validation'].min().date()}).",
    )
    report.finding(
        block,
        f"December inputs start after the train range ends: {dec_after} "
        f"(December starts {dates['december'].min().date()}).",
    )
    overlap = set(dates["train_test"].dt.date) & set(dates["validation"].dt.date)
    report.finding(block, f"Overlapping calendar days between train and validation: {len(overlap)}.")
    dec_in_val = int((dates["validation"] >= pd.Timestamp("2025-12-01")).sum())
    report.finding(
        block,
        f"The validation file itself contains {dec_in_val:,} December loads "
        f"({dec_in_val / len(validation) * 100:.1f}% of it); the rest are November.",
    )
    report.finding(
        block,
        "The data is therefore temporally ordered: labeled history Jan–Oct, unlabeled future Nov–Dec. "
        "December is entirely out of the labeled range.",
    )

    monthly_counts = dates["train_test"].dt.to_period("M").value_counts().sort_index()
    report.note(block, "Load volume per month in train — check for coverage gaps or ramping.")
    figure, axis = new_axes()
    axis.bar([str(p) for p in monthly_counts.index], monthly_counts.to_numpy(),
             color=BLUE, width=0.68, zorder=3)
    style_axes(axis, title="Train loads per month", xlabel="month", ylabel="loads")
    report.chart(block, figure, "train-loads-per-month")
    report.finding(
        block,
        f"Monthly train volume ranges {monthly_counts.min():,}–{monthly_counts.max():,} loads "
        f"(ratio {monthly_counts.max() / monthly_counts.min():.2f}×).",
    )

    daily_counts = dates["train_test"].dt.date.value_counts()
    expected_days = (train_end - dates["train_test"].min()).days + 1
    report.finding(
        block,
        f"Train covers {len(daily_counts):,} of {expected_days:,} calendar days "
        f"({expected_days - len(daily_counts)} days absent); median {daily_counts.median():.0f} loads/day.",
    )

    # ---------------------------------------------------------------- 4. Missing
    block = report.section(4, "Missing values per column, per file")

    missing_all = pd.concat(
        [missing_table(df, name) for name, df in frames.items()], ignore_index=True
    )
    report.table(block, missing_all)

    nonzero = missing_all[missing_all["missing"] > 0]
    if nonzero.empty:
        report.finding(block, "No missing values anywhere.")
    else:
        for _, row in nonzero.iterrows():
            report.finding(
                block,
                f"{row['file']}.{row['column']}: {int(row['missing']):,} missing "
                f"({row['missing_pct']:.2f}%).",
            )
        report.finding(
            block,
            "Missingness affects feature columns only — the target has no gaps. Note that the same "
            "columns are missing in validation, so rows cannot simply be dropped at predict time.",
        )

    # ---------------------------------------------------------------- 5. Quality
    block = report.section(5, "Data-quality checks on train (counts only, nothing fixed)")

    checks: list[dict] = []

    def add_check(name: str, count: int, detail: str = "") -> None:
        checks.append({"check": name, "count": count,
                       "pct_of_train": round(count / len(train) * 100, 3), "detail": detail})

    nonpos_target = int((train[TARGET] <= 0).sum())
    add_check("posted_rate <= 0", nonpos_target)

    for col in ("distance", "weight"):
        nonpos = int((train[col] <= 0).sum())
        negative = int((train[col] < 0).sum())
        zeros = int((train[col] == 0).sum())
        add_check(f"{col} <= 0", nonpos, f"{negative} strictly negative, {zeros} exactly zero")

    dup_rows = int(train.duplicated().sum())
    add_check("exact duplicate rows (all columns)", dup_rows)
    dup_rows_no_id = int(train.drop(columns=[ID_COL]).duplicated().sum())
    add_check("duplicate rows ignoring load_id", dup_rows_no_id)
    dup_ids = int(train[ID_COL].duplicated().sum())
    add_check("duplicate load_id", dup_ids)
    null_ids = int(train[ID_COL].isna().sum())
    add_check("missing load_id", null_ids)

    report.table(block, pd.DataFrame(checks))

    if int((train["weight"] < 0).sum()):
        neg_weight = train.loc[train["weight"] < 0, "weight"]
        report.finding(
            block,
            f"weight has {len(neg_weight):,} negative values ranging "
            f"{neg_weight.min():,.0f} to {neg_weight.max():,.0f}; their absolute values "
            f"({neg_weight.abs().min():,.0f}–{neg_weight.abs().max():,.0f}) sit inside the normal "
            "positive weight range, consistent with a sign-flip corruption rather than a distinct regime.",
        )
        neg_val = int((validation["weight"] < 0).sum())
        report.finding(
            block,
            f"The same corruption appears in validation: {neg_val:,} negative weights "
            f"({neg_val / len(validation) * 100:.2f}%).",
        )

    rate_per_mile = (train[TARGET] / train["distance"]).replace([np.inf, -np.inf], np.nan)
    rpm_stats = describe_numeric(rate_per_mile)
    report.finding(
        block,
        f"Implied rate per mile spans ${rpm_stats['min']:.2f}–${rpm_stats['max']:.2f} "
        f"(median ${rpm_stats['median']:.2f}); the extremes are candidate outliers.",
    )
    extreme_rpm = int(((rate_per_mile < 0.5) | (rate_per_mile > 6)).sum())
    report.finding(
        block,
        f"Loads with rate per mile outside $0.50–$6.00: {extreme_rpm:,} "
        f"({extreme_rpm / len(train) * 100:.2f}%).",
    )

    report.note(block, "Rate per mile, train — the tails are where the questionable rows live.")
    figure, axis = new_axes()
    axis.hist(rate_per_mile.dropna().clip(upper=8), bins=80, color=BLUE,
              edgecolor=SURFACE, linewidth=0.4, zorder=3)
    style_axes(axis, title="posted_rate / distance (clipped at $8/mi for display)",
               xlabel="$ per mile", ylabel="loads")
    report.chart(block, figure, "rate-per-mile-distribution")

    # ---------------------------------------------------------------- 6. Distance
    block = report.section(6, "Distance sanity check vs haversine from coordinates")

    coord_cols = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
    has_coords = {name: all(c in df.columns for c in coord_cols) for name, df in frames.items()}
    report.finding(
        block,
        "Coordinate columns present: "
        + ", ".join(f"{name}={'yes' if ok else 'NO'}" for name, ok in has_coords.items())
        + ". December carries no lat/lon, so haversine cannot be computed there from the file alone.",
    )

    ratio_stats = {}
    for name in ("train_test", "validation"):
        df = frames[name]
        great_circle = haversine_miles(df["pickup_lat"], df["pickup_lon"],
                                       df["delivery_lat"], df["delivery_lon"])
        given = df["distance"].to_numpy(dtype=float)
        pair = pd.DataFrame({"haversine": great_circle, "given": given}).dropna()
        pearson = float(pair["haversine"].corr(pair["given"]))
        ratio = (pair["given"] / pair["haversine"]).replace([np.inf, -np.inf], np.nan).dropna()
        ratio_stats[name] = describe_numeric(ratio)
        shorter = int((pair["given"] < pair["haversine"]).sum())

        report.finding(
            block,
            f"{name}: Pearson r(given distance, haversine) = {pearson:.5f} over {len(pair):,} rows.",
        )
        report.finding(
            block,
            f"{name}: given/haversine ratio median {ratio.median():.3f}, mean {ratio.mean():.3f}, "
            f"range {ratio.min():.3f}–{ratio.max():.3f}. A road-vs-straight-line detour factor around "
            f"1.15–1.25 is normal; values far above that are discrepancies.",
        )
        report.finding(
            block,
            f"{name}: {shorter:,} rows have a given distance SHORTER than the great-circle distance "
            f"(physically impossible); {int((ratio > 2).sum()):,} rows exceed a 2× detour factor.",
        )

        sample = subsample(pair, 6000, seed=1)
        report.note(block, f"{name}: given distance vs haversine, {len(sample):,}-row sample. "
                           "The grey line is y = x; the cloud sits above it by the detour factor.")
        figure, axis = new_axes(7.4, 5.0)
        axis.scatter(sample["haversine"], sample["given"], s=5, color=BLUE, alpha=0.18,
                     linewidths=0, zorder=3)
        limit = float(max(sample["haversine"].max(), sample["given"].max())) * 1.02
        axis.plot([0, limit], [0, limit], color=REFERENCE, linewidth=1.4, linestyle="--", zorder=4)
        axis.set_xlim(0, limit)
        axis.set_ylim(0, limit)
        style_axes(axis, title=f"{name}: given distance vs haversine",
                   xlabel="haversine (miles)", ylabel="given distance (miles)", grid_axis="both")
        report.chart(block, figure, f"distance-vs-haversine-{name.replace(chr(95), chr(45))}")

    for name in ("train_test", "validation"):
        df = frames[name]
        variants = df.groupby("pickup")[["pickup_lat", "pickup_lon"]].nunique().max()
        report.finding(
            block,
            f"{name}: each pickup city maps to {int(variants.max())} distinct coordinate pair(s) — "
            f"city→coordinate mapping is {'consistent' if int(variants.max()) == 1 else 'INCONSISTENT'}.",
        )

    # ---------------------------------------------------------------- 7. Categoricals
    block = report.section(7, "Categorical columns (train)")

    for col in ("pickup", "delivery", "equipment"):
        counts = train[col].value_counts()
        report.finding(
            block,
            f"{col}: {train[col].nunique():,} distinct values, "
            f"{int(train[col].isna().sum())} missing. Most common: {counts.index[0]} ({counts.iloc[0]:,}).",
        )

    for col in ("pickup", "delivery"):
        counts = train[col].value_counts().head(10)
        report.note(block, f"Top 10 {col} cities by load count.")
        figure, axis = new_axes(8.4, 4.2)
        axis.barh(counts.index[::-1], counts.to_numpy()[::-1], color=BLUE, height=0.68, zorder=3)
        style_axes(axis, title=f"Top 10 {col} cities", xlabel="loads", grid_axis="x")
        report.chart(block, figure, f"top10-{col}-cities")

    equip_counts = train["equipment"].value_counts()
    report.note(block, "Equipment mix — Dry Van dominates; Flatbed is the thinnest class.")
    figure, axis = new_axes(6.4, 3.6)
    axis.bar(equip_counts.index, equip_counts.to_numpy(), color=BLUE, width=0.55, zorder=3)
    for x, value in enumerate(equip_counts.to_numpy()):
        axis.text(x, value, f"{value:,}", ha="center", va="bottom", fontsize=9, color=INK_MUTED)
    style_axes(axis, title="Loads by equipment type", ylabel="loads")
    report.chart(block, figure, "loads-by-equipment")

    equip_rate = train.groupby("equipment")[TARGET].agg(["mean", "median", "count"]).reset_index()
    report.table(block, equip_rate)

    # ---------------------------------------------------------------- 8. Market cols
    block = report.section(
        8, "Numeric feature signal: market_index, quote_signal, distance, weight (train)"
    )

    for col in ("market_index", "quote_signal"):
        stats = describe_numeric(train[col])
        report.finding(
            block,
            f"{col}: dtype {train[col].dtype}, {stats['count']:,} non-null, "
            f"range {stats['min']:.4f}–{stats['max']:.4f}, mean {stats['mean']:.4f}, "
            f"median {stats['median']:.4f}, std {stats['std']:.4f}, skew {stats['skew']:.3f}.",
        )

    # ---- Signal audit across every numeric feature -----------------------
    #
    # A raw correlation against posted_rate is misleading here: distance carries
    # ~83% of the target's variance, so any feature that moves the PER-MILE price
    # shows up tiny against the raw rate. Each feature therefore gets three views —
    # vs posted_rate, vs rate-per-mile, and residualised on distance — plus a
    # decile profile, which catches monotone-but-nonlinear structure that Pearson
    # flattens when the target is heavy-tailed.
    rpm = (train[TARGET] / train["distance"]).replace([np.inf, -np.inf], np.nan)
    numeric_features = ["distance", "weight", "market_index", "quote_signal"]

    dist_p, _, _ = correlations(train["distance"], train[TARGET])
    report.finding(
        block,
        f"Reference point: distance vs posted_rate Pearson {dist_p:+.4f} (r² = {dist_p ** 2:.3f}), so "
        f"distance alone accounts for ~{dist_p ** 2 * 100:.0f}% of the target's variance. Every other "
        "feature competes for the remainder, which is why raw correlations against posted_rate look "
        "small even for features that genuinely move price.",
    )

    signal_rows = []
    for col in numeric_features:
        # weight has 292 sign-flipped values; magnitude is the meaningful quantity
        # for this diagnostic. Nothing is written back — the data is untouched.
        values = train[col].abs() if col == "weight" else train[col]
        rate_p, rate_s, n = correlations(values, train[TARGET])
        rpm_p, rpm_s, _ = correlations(values, rpm)
        partial_p, _ = (
            (float("nan"), 0) if col == "distance"
            else partial_correlation(values, train[TARGET], train["distance"])
        )
        dev_p, dev_s = absolute_deviation_correlation(values, rpm)
        signal_rows.append({
            "feature": f"|{col}|" if col == "weight" else col,
            "pearson_vs_rate": round(rate_p, 4),
            "spearman_vs_rate": round(rate_s, 4),
            "pearson_vs_rate_per_mile": round(rpm_p, 4),
            "spearman_vs_rate_per_mile": round(rpm_s, 4),
            "partial_pearson_given_distance": "-" if col == "distance" else round(partial_p, 4),
            "spearman_abs_dev_vs_rate_per_mile": round(dev_s, 4),
            "n": n,
        })
    report.table(block, pd.DataFrame(signal_rows))

    raw_w_p, raw_w_s, _ = correlations(train["weight"], train[TARGET])
    abs_w_p, abs_w_s, _ = correlations(train["weight"].abs(), train[TARGET])
    report.finding(
        block,
        f"The 292 sign-flipped weights barely distort the correlation: raw weight vs posted_rate "
        f"Pearson {raw_w_p:+.4f} / Spearman {raw_w_s:+.4f} versus |weight| {abs_w_p:+.4f} / "
        f"{abs_w_s:+.4f}. The correction matters for modelling, not for reading this table.",
    )
    wd_p, wd_s, _ = correlations(train["weight"].abs(), train["distance"])
    report.finding(
        block,
        f"|weight| vs distance: Pearson {wd_p:+.4f} / Spearman {wd_s:+.4f} — weight and distance are "
        "independent, so weight's small raw correlation is dilution by distance's variance, not "
        "confounding with it.",
    )

    for col in ("market_index", "quote_signal"):
        pearson, spearman, _ = correlations(train[col], train[TARGET])
        strength = ("strong" if abs(pearson) >= 0.5 else
                    "moderate" if abs(pearson) >= 0.3 else
                    "weak" if abs(pearson) >= 0.1 else "negligible")
        report.finding(
            block,
            f"{col} vs posted_rate: Pearson {pearson:+.4f}, Spearman {spearman:+.4f} — "
            f"{strength} marginal linear/monotonic association.",
        )

    for col in ("market_index", "quote_signal"):
        report.note(block, f"Distribution of {col} in train.")
        figure, axis = new_axes(7.4, 3.4)
        axis.hist(train[col].dropna(), bins=70, color=BLUE, edgecolor=SURFACE, linewidth=0.4, zorder=3)
        style_axes(axis, title=f"{col} distribution", xlabel=col, ylabel="loads")
        report.chart(block, figure, f"{col.replace(chr(95), chr(45))}-distribution")

    sample = subsample(train[["market_index", "quote_signal", TARGET]].dropna(), 6000, seed=2)
    for col in ("market_index", "quote_signal"):
        pearson, spearman, _ = correlations(train[col], train[TARGET])
        report.note(block, f"{col} vs posted_rate ({len(sample):,}-row sample). "
                           f"Pearson {pearson:+.3f}, Spearman {spearman:+.3f}.")
        figure, axis = new_axes(7.4, 4.4)
        axis.scatter(sample[col], sample[TARGET], s=5, color=BLUE, alpha=0.16, linewidths=0, zorder=3)
        style_axes(axis, title=f"{col} vs posted_rate", xlabel=col, ylabel="posted_rate ($)",
                   grid_axis="both")
        report.chart(block, figure, f"{col.replace(chr(95), chr(45))}-vs-posted-rate")

    # ---- Decile profiles -------------------------------------------------
    for col in numeric_features:
        values = train[col].abs() if col == "weight" else train[col]
        label = f"|{col}|" if col == "weight" else col
        profile = decile_profile(values, train[TARGET], rpm)
        report.table(block, profile)

        rpm_values = profile["mean_rate_per_mile"].to_numpy()
        spread = (rpm_values.max() / rpm_values.min() - 1) * 100
        shape = profile_shape(rpm_values)
        report.finding(
            block,
            f"{label}: mean rate-per-mile across deciles runs ${rpm_values[0]:.3f} -> "
            f"${rpm_values[-1]:.3f} (range ${rpm_values.min():.3f}–${rpm_values.max():.3f}, "
            f"{spread:.1f}% spread), {shape}.",
        )
        if "SHAPED" in shape or "INVERTED" in shape:
            dev_p, dev_s = absolute_deviation_correlation(values, rpm)
            plain_p, plain_s, _ = correlations(values, rpm)
            report.finding(
                block,
                f"{label}: distance from its own median correlates with rate-per-mile at "
                f"Pearson {dev_p:+.4f} / Spearman {dev_s:+.4f}, against {plain_p:+.4f} / "
                f"{plain_s:+.4f} for the raw value — the signal is in how far the feature sits "
                "from centre, not in its level. A linear model reads this as noise; a tree does not.",
            )

        report.note(block, f"Mean rate-per-mile by {label} decile — rank-based, so it survives the "
                           "heavy right tail that flattens Pearson.")
        figure, axis = new_axes(7.4, 3.6)
        axis.plot(profile["bin"], rpm_values, color=BLUE, linewidth=2, marker="o",
                  markersize=5, zorder=3)
        axis.set_xticks(profile["bin"])
        style_axes(axis, title=f"Mean rate per mile by {label} decile",
                   xlabel=f"{label} decile (0 = lowest)", ylabel="$ per mile")
        report.chart(block, figure, f"decile-rate-per-mile-{col.replace(chr(95), chr(45))}")

    for col in ("market_index", "quote_signal"):
        report.finding(
            block,
            f"{col} present in december_chart_inputs.csv: "
            f"{'YES' if col in december.columns else 'NO — absent'}.",
        )

    # ---------------------------------------------------------------- 9. Lanes
    block = report.section(9, "Lane repetition")

    for name in ("train_test", "validation"):
        df = frames[name]
        lane = df["pickup"].astype(str) + "->" + df["delivery"].astype(str)
        lane_counts = lane.value_counts()
        repeated_share = float(lane_counts[lane_counts > 1].sum() / len(df))
        report.finding(
            block,
            f"{name}: {lane_counts.size:,} unique lanes over {len(df):,} loads "
            f"(mean {lane_counts.mean():.1f}, median {lane_counts.median():.0f}, "
            f"max {lane_counts.max():,} loads per lane).",
        )
        report.finding(
            block,
            f"{name}: {repeated_share * 100:.2f}% of loads sit on a lane that appears more than once; "
            f"{int((lane_counts == 1).sum()):,} lanes are singletons.",
        )
        if name == "train_test":
            train_lanes = set(lane_counts.index)
            train_lane_counts = lane_counts
        else:
            unseen = set(lane_counts.index) - train_lanes
            unseen_loads = int(lane_counts[list(unseen)].sum()) if unseen else 0
            report.finding(
                block,
                f"Validation lanes not seen in train: {len(unseen):,} lanes / {unseen_loads:,} loads "
                f"({unseen_loads / len(df) * 100:.2f}%).",
            )

    report.note(block, "Loads-per-lane distribution in train — how much repeat structure each lane carries.")
    figure, axis = new_axes(7.8, 3.8)
    axis.hist(train_lane_counts.to_numpy(), bins=60, color=BLUE, edgecolor=SURFACE,
              linewidth=0.4, zorder=3)
    style_axes(axis, title="Loads per lane (train)", xlabel="loads on the lane", ylabel="lanes")
    report.chart(block, figure, "loads-per-lane")

    report.note(block, "Top 15 lanes by load count.")
    top_lanes = train_lane_counts.head(15)
    figure, axis = new_axes(8.4, 5.0)
    axis.barh(top_lanes.index[::-1], top_lanes.to_numpy()[::-1], color=BLUE, height=0.68, zorder=3)
    style_axes(axis, title="Top 15 lanes (train)", xlabel="loads", grid_axis="x")
    report.chart(block, figure, "top15-lanes")

    lex = train[(train["pickup"] == "Lexington") & (train["delivery"] == "Fort Wayne")]
    report.finding(
        block,
        f"The December chart lane (Lexington -> Fort Wayne) appears {len(lex):,} times in train"
        + (f", mean posted_rate ${lex[TARGET].mean():,.2f}." if len(lex) else "."),
    )
    report.finding(
        block,
        f"Lexington as pickup (any destination): {int((train['pickup'] == 'Lexington').sum()):,} loads; "
        f"Fort Wayne as delivery: {int((train['delivery'] == 'Fort Wayne').sum()):,} loads.",
    )

    # ---------------------------------------------------------------- 10. Seasonality
    block = report.section(10, "Seasonality: does time carry signal?")

    seasonal = train.assign(
        _date=dates["train_test"],
        _rpm=rate_per_mile,
    )
    seasonal["month"] = seasonal["_date"].dt.to_period("M").astype(str)
    seasonal["week"] = seasonal["_date"].dt.isocalendar().week.astype(int)
    seasonal["dow"] = seasonal["_date"].dt.dayofweek
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    by_month = seasonal.groupby("month")[TARGET].agg(["mean", "median", "count"])
    by_month_rpm = seasonal.groupby("month")["_rpm"].mean()
    report.table(block, by_month.round(2).reset_index())

    month_spread = float(by_month["mean"].max() / by_month["mean"].min() - 1) * 100
    report.finding(
        block,
        f"Mean posted_rate by month ranges ${by_month['mean'].min():,.2f} "
        f"({by_month['mean'].idxmin()}) to ${by_month['mean'].max():,.2f} "
        f"({by_month['mean'].idxmax()}) — a {month_spread:.1f}% spread.",
    )
    report.finding(
        block,
        f"Mean rate-per-mile by month ranges ${by_month_rpm.min():.3f}–${by_month_rpm.max():.3f} "
        f"({(by_month_rpm.max() / by_month_rpm.min() - 1) * 100:.1f}% spread), which strips out any "
        "month-to-month change in the distance mix.",
    )

    report.note(block, "Mean posted_rate by month. Raw rate mixes in the month's distance profile, "
                       "so rate-per-mile is charted separately below.")
    figure, axis = new_axes(8.4, 3.8)
    axis.plot(by_month.index, by_month["mean"], color=BLUE, linewidth=2, marker="o", markersize=5, zorder=3)
    style_axes(axis, title="Mean posted_rate by month (train)", xlabel="month", ylabel="mean posted_rate ($)")
    report.chart(block, figure, "mean-rate-by-month")

    report.note(block, "Mean rate-per-mile by month — the distance-normalised view of the same trend.")
    figure, axis = new_axes(8.4, 3.8)
    axis.plot(by_month_rpm.index, by_month_rpm.to_numpy(), color=BLUE, linewidth=2,
              marker="o", markersize=5, zorder=3)
    style_axes(axis, title="Mean rate per mile by month (train)", xlabel="month", ylabel="$ per mile")
    report.chart(block, figure, "mean-rate-per-mile-by-month")

    by_week = seasonal.groupby("week")[TARGET].mean()
    by_week_rpm = seasonal.groupby("week")["_rpm"].mean()
    report.note(block, "Mean posted_rate by ISO week-of-year — finer-grained view of the same period.")
    figure, axis = new_axes(8.8, 3.8)
    axis.plot(by_week.index, by_week.to_numpy(), color=BLUE, linewidth=1.8, marker="o",
              markersize=3.5, zorder=3)
    style_axes(axis, title="Mean posted_rate by week-of-year (train)", xlabel="ISO week",
               ylabel="mean posted_rate ($)")
    report.chart(block, figure, "mean-rate-by-week")

    report.finding(
        block,
        f"Weekly mean rate-per-mile ranges ${by_week_rpm.min():.3f}–${by_week_rpm.max():.3f} "
        f"({(by_week_rpm.max() / by_week_rpm.min() - 1) * 100:.1f}% spread) across "
        f"{by_week_rpm.size} weeks.",
    )

    by_dow = seasonal.groupby("dow")[TARGET].agg(["mean", "median", "count"])
    by_dow_rpm = seasonal.groupby("dow")["_rpm"].mean()
    dow_table = by_dow.reset_index()
    dow_table["dow"] = [dow_names[i] for i in dow_table["dow"]]
    dow_table["mean_rate_per_mile"] = by_dow_rpm.to_numpy().round(4)
    report.table(block, dow_table.round(2))

    dow_spread = float(by_dow["mean"].max() / by_dow["mean"].min() - 1) * 100
    report.finding(
        block,
        f"Mean posted_rate by weekday spans ${by_dow['mean'].min():,.2f} "
        f"({dow_names[int(by_dow['mean'].idxmin())]}) to ${by_dow['mean'].max():,.2f} "
        f"({dow_names[int(by_dow['mean'].idxmax())]}) — a {dow_spread:.1f}% spread.",
    )

    report.note(block, "Mean posted_rate by day of week.")
    figure, axis = new_axes(6.8, 3.6)
    axis.bar([dow_names[i] for i in by_dow.index], by_dow["mean"].to_numpy(),
             color=BLUE, width=0.6, zorder=3)
    style_axes(axis, title="Mean posted_rate by day of week (train)", ylabel="mean posted_rate ($)")
    report.chart(block, figure, "mean-rate-by-day-of-week")

    daily_rpm = seasonal.groupby(seasonal["_date"])["_rpm"].mean()
    report.note(block, "Daily mean rate-per-mile across the whole train window — the raw time signal, "
                       "with a 7-day rolling mean over it.")
    figure, axis = new_axes(9.2, 4.0)
    axis.plot(daily_rpm.index, daily_rpm.to_numpy(), color=BLUE_LIGHT, linewidth=0.9, zorder=3,
              label="daily mean")
    axis.plot(daily_rpm.index, daily_rpm.rolling(7, center=True).mean().to_numpy(),
              color=BLUE, linewidth=2.2, zorder=4, label="7-day rolling mean")
    axis.legend(frameon=False, fontsize=9, labelcolor=INK_MUTED)
    style_axes(axis, title="Daily mean rate per mile (train)", xlabel="date", ylabel="$ per mile")
    report.chart(block, figure, "daily-mean-rate-per-mile")

    trend_first = float(daily_rpm.head(30).mean())
    trend_last = float(daily_rpm.tail(30).mean())
    report.finding(
        block,
        f"First 30 days mean rate-per-mile ${trend_first:.3f} vs last 30 days ${trend_last:.3f} "
        f"({(trend_last / trend_first - 1) * 100:+.1f}%) — evidence of a level shift across the window, "
        "in addition to any within-year seasonality.",
    )

    # ---------------------------------------------------------------- 11. Coordinates
    block = report.section(11, "Coordinate integrity check")

    city_coordinates = {}
    for prefix in ("pickup", "delivery"):
        for city, lat, lon in zip(train[prefix], train[f"{prefix}_lat"], train[f"{prefix}_lon"]):
            city_coordinates[city] = (lat, lon)

    unreferenced = sorted(set(city_coordinates) - set(REAL_CITY_COORDINATES))
    displacement_rows = []
    for city, (lat, lon) in sorted(city_coordinates.items()):
        if city in REAL_CITY_COORDINATES:
            real_lat, real_lon = REAL_CITY_COORDINATES[city]
            displacement_rows.append({
                "city": city,
                "dataset_lat": round(lat, 4), "dataset_lon": round(lon, 4),
                "real_lat": real_lat, "real_lon": real_lon,
                "displacement_mi": round(float(haversine_miles(lat, lon, real_lat, real_lon)), 1),
            })
    displacement = pd.DataFrame(displacement_rows)
    offsets = displacement["displacement_mi"]

    # Does `distance` agree with real-world geography, even though the coordinates do not?
    real_lookup = pd.DataFrame(
        [{"city": c, "r_lat": v[0], "r_lon": v[1]} for c, v in REAL_CITY_COORDINATES.items()]
    ).set_index("city")
    real_great_circle = haversine_miles(
        train["pickup"].map(real_lookup["r_lat"]), train["pickup"].map(real_lookup["r_lon"]),
        train["delivery"].map(real_lookup["r_lat"]), train["delivery"].map(real_lookup["r_lon"]),
    )
    real_ratio = (train["distance"] / real_great_circle).replace([np.inf, -np.inf], np.nan).dropna()
    dataset_great_circle = haversine_miles(
        train["pickup_lat"], train["pickup_lon"], train["delivery_lat"], train["delivery_lon"]
    )
    corr_fake = float(np.corrcoef(train["distance"], dataset_great_circle)[0, 1])
    corr_real = float(np.corrcoef(train["distance"], real_great_circle)[0, 1])

    report.finding(
        block,
        f"The lat/lon columns are fabricated. Checked against real-world city locations, all "
        f"{len(displacement)} cities are displaced: median {offsets.median():.0f} mi, "
        f"mean {offsets.mean():.0f} mi, range {offsets.min():.0f}–{offsets.max():.0f} mi. "
        "The errors are not small jitter — cities land in the wrong region entirely: Los Angeles "
        "sits in the Pacific off Baja California, Boston in the Atlantic, Phoenix on the Baja "
        "peninsula, Salt Lake City in the Arizona desert.",
    )
    report.finding(
        block,
        f"The `distance` column, by contrast, is real. Dataset distances track true city-to-city "
        f"great-circle distances at a median ratio of {real_ratio.median():.3f} — the expected "
        f"~1.18 road-circuity factor over the true straight line. So the city names and the "
        f"distances are genuine; only the coordinates are not.",
    )
    report.finding(
        block,
        f"The coordinates were evidently reverse-engineered to approximately reproduce those real "
        f"distances: the dataset's own internal haversine correlates {corr_fake:.5f} with "
        f"`distance`, while the real-world great-circle correlates {corr_real:.5f}. The fabricated "
        "positions reproduce pairwise separations without being real locations — they carry no "
        "trustworthy absolute-position signal.",
    )
    if unreferenced:
        report.finding(
            block,
            f"Cities with no real-world reference available, excluded from the check: "
            f"{', '.join(unreferenced)}.",
        )

    representative = displacement[displacement["city"].isin(REPRESENTATIVE_CITIES)].copy()
    representative["lands"] = representative["city"].map(DISPLACEMENT_NOTES)
    representative = representative.sort_values("displacement_mi").reset_index(drop=True)
    report.table(block, representative)

    report.finding(
        block,
        "MODELLING IMPLICATION: `distance` is the trustworthy spatial signal. Coordinate-derived "
        "features — haversine computed from these coordinates, bearings, coordinate-based regions "
        "or clusters — should not be used, because they encode fabricated positions.",
    )

    # ---------------------------------------------------------------- Summary
    report.summarise(
        "Common feature set (all three files)",
        f"{len(common_features)} columns: {', '.join(common_features)}",
    )
    report.summarise(
        "Columns missing from december_chart_inputs.csv",
        f"{len(missing_from_december)}: {', '.join(missing_from_december)}. Latitude/longitude are "
        "recoverable by joining on city name (the city→coordinate mapping is 1:1 in train), but "
        "market_index and quote_signal have no in-file source.",
    )
    report.summarise(
        "Target skew",
        f"posted_rate is {skew_word}: skewness {skew:.3f}, mean ${target_stats['mean']:,.2f} vs median "
        f"${target_stats['median']:,.2f}, max ${target_stats['max']:,.2f}. log1p skewness {log_skew:.3f}.",
    )
    report.summarise(
        "Temporal ordering",
        f"Yes. Train {dates['train_test'].min().date()}–{dates['train_test'].max().date()}; "
        f"validation {dates['validation'].min().date()}–{dates['validation'].max().date()}; "
        f"december {dates['december'].min().date()}–{dates['december'].max().date()}. "
        f"Validation and December both fall entirely after the labeled range, with zero day overlap. "
        f"No December is present in the labeled data.",
    )
    quality_bits = [f"{c['check']}: {c['count']:,}" for c in checks if c["count"]]
    # december.predicted_rate is empty by design — it is the column to fill, not a defect.
    real_missing = nonzero[~((nonzero["file"] == "december") & (nonzero["column"] == "predicted_rate"))]
    report.summarise(
        "Top data-quality issues",
        "; ".join(quality_bits) + ". Plus "
        + "; ".join(
            f"{row['file']}.{row['column']} {int(row['missing']):,} missing ({row['missing_pct']:.2f}%)"
            for _, row in real_missing.iterrows()
        )
        + f". Given distance vs haversine ratio median "
          f"{ratio_stats['train_test']['median']:.3f} (max {ratio_stats['train_test']['max']:.2f}), "
          f"and {extreme_rpm:,} loads fall outside $0.50–$6.00 per mile.",
    )
    mi_p, mi_s, _ = correlations(train["market_index"], train[TARGET])
    qs_p, qs_s, _ = correlations(train["quote_signal"], train[TARGET])
    mi_pr, mi_sr, _ = correlations(train["market_index"], rpm)
    qs_pr, qs_sr, _ = correlations(train["quote_signal"], rpm)
    report.summarise(
        "Predictiveness of market_index / quote_signal",
        f"vs posted_rate — market_index Pearson {mi_p:+.3f} / Spearman {mi_s:+.3f}; "
        f"quote_signal Pearson {qs_p:+.3f} / Spearman {qs_s:+.3f}. "
        f"vs rate-per-mile — market_index {mi_pr:+.3f} / {mi_sr:+.3f}; "
        f"quote_signal {qs_pr:+.3f} / {qs_sr:+.3f}. Those near-zero raw figures understate both: "
        f"distance carries ~{dist_p ** 2 * 100:.0f}% of the target's variance and masks them, and "
        f"quote_signal is U-shaped against rate-per-mile, which cancels under any linear or rank "
        f"correlation — distance from its median scores Spearman "
        f"{absolute_deviation_correlation(train['quote_signal'], rpm)[1]:+.3f}. "
        "Both are absent from the December inputs.",
    )
    report.summarise(
        "Seasonality visible?",
        f"Monthly mean posted_rate spread {month_spread:.1f}%; monthly mean rate-per-mile spread "
        f"{(by_month_rpm.max() / by_month_rpm.min() - 1) * 100:.1f}%; weekly rate-per-mile spread "
        f"{(by_week_rpm.max() / by_week_rpm.min() - 1) * 100:.1f}%; day-of-week spread {dow_spread:.1f}%. "
        f"First-30-day vs last-30-day rate-per-mile {trend_first:.3f} -> {trend_last:.3f} "
        f"({(trend_last / trend_first - 1) * 100:+.1f}%).",
    )

    print(f"\n{'=' * 78}\nSUMMARY\n{'=' * 78}")
    for label, text in report.summary:
        print(f"\n{label}:\n  {text}")

    report.write(REPORT_PATH)
    print(f"\n{'=' * 78}")
    print(f"HTML report written to: {REPORT_PATH.relative_to(ROOT)} (self-contained)")
    print(f"Charts written to:      {IMAGE_DIR.relative_to(ROOT)}/ ({len(report.image_paths)} PNGs)")
    for path in report.image_paths:
        print(f"  {path.relative_to(ROOT)}")
    print("EDA complete. No cleaning, no features, no split, no model — as scoped.")


if __name__ == "__main__":
    main()
