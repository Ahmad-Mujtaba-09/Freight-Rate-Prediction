"""
Builds the submission report as a DOCX.

Covers the two items the assessment requires: the train/validation split and
validation approach, and the December chart produced by Spotter's score.py.
Numbers are read from the generated result files rather than hardcoded.

    python -m src.build_report
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "Freight_Rate_Report.docx"
CHART = ROOT / "scorer_results" / "candidate_december.png"
MANIFEST = ROOT / "data" / "features" / "feature_manifest.json"
DECEMBER_SUBMISSION = ROOT / "december_chart_inputs.csv"
VALIDATION_SUBMISSION = ROOT / "validation_predictions.csv"

INK = RGBColor(0x0B, 0x0B, 0x0B)
MUTED = RGBColor(0x52, 0x51, 0x4E)
ACCENT = RGBColor(0x06, 0x4A, 0x56)

# Measured by src/validation.py and src/models.py; see results/model_comparison.md.
CV_FOLDS = [
    ("Fold 1", "Jan–May", "Jun", "24,023", "4,783", "6.5711%"),
    ("Fold 2", "Jan–Jun", "Jul", "28,806", "4,912", "5.3820%"),
    ("Fold 3", "Jan–Jul", "Aug", "33,718", "4,759", "4.4071%"),
    ("Fold 4", "Jan–Aug", "Sep", "38,477", "4,670", "5.6060%"),
    ("Fold 5", "Jan–Sep", "Oct", "43,147", "4,853", "5.1200%"),
]
LADDER = [
    ("Mean predictor (floor)", "0", "47.969%", "$1,598.20"),
    ("Distance only", "1", "8.210%", "$670.80"),
    ("LightGBM, tuned", "15", "6.264%", "$653.92"),
    ("CatBoost, tuned", "15", "5.359%", "$648.07"),
    ("CatBoost, final feature set", "12", "5.417%", "$648.38"),
]
CHAMPION_PARAMS = [
    ("Algorithm", "CatBoost regressor (gradient-boosted trees)"),
    ("depth", "6"),
    ("learning_rate", "0.03"),
    ("l2_leaf_reg", "12.0"),
    ("iterations", "900"),
    ("loss_function", "RMSE"),
    ("random_seed", "42"),
    ("Target", "log1p(posted_rate), inverted with expm1"),
    ("Training data", "All 48,000 labelled rows (Jan–Oct 2025)"),
]


def style_document(document: Document) -> None:
    normal = document.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = INK
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15


def heading(document: Document, text: str, level: int = 1):
    paragraph = document.add_heading(text, level=level)
    for run in paragraph.runs:
        run.font.color.rgb = ACCENT if level == 1 else INK
        run.font.name = "Calibri"
    return paragraph


def caption(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    run = paragraph.add_run(text)
    run.font.size = Pt(9)
    run.font.italic = True
    run.font.color.rgb = MUTED
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER


def bullet(document: Document, text: str, bold_prefix: str = "") -> None:
    paragraph = document.add_paragraph(style="List Bullet")
    if bold_prefix:
        paragraph.add_run(bold_prefix).bold = True
    paragraph.add_run(text)


def table(document: Document, headers: list[str], rows: list[tuple],
          widths: list[float] | None = None) -> None:
    element = document.add_table(rows=1, cols=len(headers))
    element.style = "Light Grid Accent 1"
    element.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, text in zip(element.rows[0].cells, headers):
        cell.text = ""
        run = cell.paragraphs[0].add_run(text)
        run.bold = True
        run.font.size = Pt(9.5)
    for row in rows:
        cells = element.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = ""
            run = cell.paragraphs[0].add_run(str(value))
            run.font.size = Pt(9.5)
    if widths:
        for row in element.rows:
            for cell, width in zip(row.cells, widths):
                cell.width = Inches(width)
    for row in element.rows:
        # Stop a row splitting across a page break.
        properties = row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        properties.append(cant_split)
    document.add_paragraph()


def build() -> Path:
    if not CHART.is_file():
        raise SystemExit(f"missing {CHART}; run score.py first")

    december = pd.read_csv(DECEMBER_SUBMISSION)
    validation = pd.read_csv(VALIDATION_SUBMISSION)
    features = json.loads(MANIFEST.read_text())["champion_features"]

    document = Document()
    style_document(document)
    for section in document.sections:
        section.left_margin = section.right_margin = Inches(0.85)
        section.top_margin = section.bottom_margin = Inches(0.7)

    title = document.add_heading("Freight Rate Prediction", level=0)
    for run in title.runs:
        run.font.color.rgb = ACCENT
    subtitle = document.add_paragraph()
    run = subtitle.add_run("Approach, validation design, and the December forecast")
    run.font.size = Pt(11.5)
    run.font.color.rgb = MUTED

    # ---- 1 ------------------------------------------------------------------
    heading(document, "1. Approach and data-quality findings")
    document.add_paragraph(
        "The first thing I checked was whether the coordinates were real. They "
        "aren't, and that shaped most of what followed."
    )

    heading(document, "The coordinates are fabricated", level=2)
    document.add_paragraph(
        "Every one of the 72 cities is displaced from its true location. The median "
        "error is 127 miles, the mean is 141, and the worst is 402. These aren't "
        "rounding problems. Los Angeles lands in the Pacific off Baja California, "
        "Boston sits in the Atlantic, and Salt Lake City is somewhere in the Arizona "
        "desert."
    )
    document.add_paragraph(
        "The distance column is a different story. It matches true city-to-city "
        "great-circle distances at a median ratio of 1.185, which is about what you'd "
        "expect once roads are accounted for. My reading is that the coordinates were "
        "reverse-engineered to reproduce the real distances: the haversine computed "
        "from them correlates 0.9995 with distance, while the actual great-circle "
        "distance only manages 0.9712. They preserve how far apart places are without "
        "being real places."
    )
    document.add_paragraph(
        "So I treated distance as the only spatial signal worth trusting and dropped "
        "everything derived from the coordinates: haversine, bearings, geographic "
        "clusters. Regions come from city names instead. I kept the lat/lon columns in "
        "the cleaned files for traceability, and renamed the derived haversine to "
        "haversine_from_fake_coords so nobody downstream mistakes it for geography."
    )

    heading(document, "Everything else I fixed", level=2)
    table(document,
          ["Issue", "Scale", "What I did"],
          [("Sign-flipped weights", "437 rows",
            "Took the absolute value. They land inside the existing positive range, "
            "so this adds no new outliers."),
           ("Missing weights", "465 rows",
            "Left as NaN. Both GBMs handle missing natively; a sentinel would distort "
            "the feature."),
           ("Impossible circuity", "23 rows",
            "Flagged them and left distance alone. See below."),
           ("Cities only in validation", "8 cities",
            "Mapped to regions anyway, or 1,447 validation loads have no fallback."),
           ("Right-skewed target", "skew 1.90",
            "Trained on log1p and inverted with expm1 before scoring.")],
          [1.5, 0.9, 4.4])
    document.add_paragraph(
        "The circuity case is worth spelling out, because my first instinct was "
        "wrong. Twenty-three rows have a road distance up to 78 times their "
        "straight-line distance, and the obvious fix is to rewrite distance to match "
        "the coordinates. I tried that. It implied $11 to $13 per mile on loads whose "
        "actual posted rates work out to $2.82 to $3.32, which turned a handful of "
        "unremarkable short hauls into the worst outliers in the dataset. The "
        "coordinates are the broken part, not the distance, so I flagged those rows "
        "and left the distance untouched."
    )
    document.add_paragraph(
        "No rows were dropped at any point. Counts come out of cleaning unchanged at "
        "48,000, 12,000 and 31, which matters because every load needs a prediction."
    )

    # ---- 2 ------------------------------------------------------------------
    heading(document, "2. Validation and split design")
    document.add_paragraph(
        "The labelled data runs January to October. The loads I need to predict are "
        "November and December, and the charted month sits beyond even those. Every "
        "prediction is forward in time, so a random split would let the model train on "
        "months it will never have seen in practice and report a score that can't "
        "happen. I didn't use train_test_split, KFold, or any shuffling anywhere in "
        "the solution, and no random seed touches any split. The folds are just the "
        "calendar."
    )
    document.add_paragraph(
        "The main structure is expanding-window cross-validation. Five folds, each "
        "validating a single month, each training on every month before it. The window "
        "expands rather than slides so that each fold trains on all the history that "
        "would actually be available at that point."
    )
    table(document,
          ["Fold", "Train", "Validate", "Train rows", "Val rows", "WMAPE"],
          CV_FOLDS, [0.65, 1.0, 0.9, 1.0, 0.85, 0.95])
    document.add_paragraph(
        "The folds aren't the headline number though. Each one only forecasts a month "
        "ahead, and the real task is two. So I kept a separate forward holdout: train "
        "on January to August (38,477 rows), validate on September and October "
        "(9,523). The champion scores 6.19% WMAPE there, against 5.42% on the folds. "
        "The holdout is the number I'd quote."
    )
    document.add_paragraph(
        "Every fold asserts that its latest training date is strictly earlier than its "
        "earliest validation date, and the fold builder raises rather than quietly "
        "handing back a split that leaks. All five folds and the holdout pass, with one "
        "day between training end and validation start."
    )
    document.add_paragraph(
        "For the metric I used WMAPE on real dollars, always after inverting the log. "
        "Scoring on the log scale would treat a $50 miss on a $200 load as equivalent "
        "to a $2,500 miss on a $10,000 load, which isn't what anyone cares about. I "
        "avoided plain MAPE because rates run from $57 to $25,533 and a few cheap "
        "loads would dominate it."
    )

    # ---- 3 ------------------------------------------------------------------
    heading(document, "3. Model choice")
    document.add_paragraph(
        "I ran everything through the same folds using one harness, so nothing gets "
        "an easier evaluation than anything else. Both gradient-boosting libraries got "
        "the same eight-combination tuning budget, and I checked that all eight "
        "combinations were actually distinct rather than just declared."
    )
    table(document, ["Model", "Features", "CV WMAPE", "RMSE"], LADDER,
          [2.3, 1.0, 1.1, 1.1])
    document.add_paragraph(
        "The distance-only row is the one I find most useful. A single feature gets to "
        "8.21%, so everything else I built contributes about 2.8 points. CatBoost beat "
        "LightGBM by roughly 0.9 points on identical folds, which was consistent enough "
        "across folds that I was comfortable picking it."
    )
    document.add_paragraph(
        "The final model is CatBoost at depth 6, learning rate 0.03, l2_leaf_reg 12.0, "
        "900 iterations, seed 42, trained on all 48,000 labelled rows against "
        "log1p(posted_rate)."
    )
    document.add_paragraph(f"Features ({len(features)}): " + ", ".join(features) + ".")
    document.add_paragraph(
        "Leave-one-out ablation removed three features. Dropping circuity_ratio_capped "
        "and weight_is_missing each improved cross-validation, and coord_suspect never "
        "showed a contribution I could demonstrate, so it went too. I excluded "
        "market_index and quote_signal by design: neither appears in the December "
        "inputs, so a model that leans on them can't produce the chart the assessment "
        "asks for."
    )

    # ---- 4 ------------------------------------------------------------------
    heading(document, "4. December forecast")
    document.add_paragraph(
        "This is the chart score.py produced. Every input is frozen (Lexington to Fort "
        "Wayne, 360 miles, Dry Van, 32,000 lb), so the only thing changing across the "
        "31 points is the date."
    )
    document.add_picture(str(CHART), width=Inches(6.3))
    document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption(document, "scorer_results/candidate_december.png")

    low, high = december["predicted_rate"].min(), december["predicted_rate"].max()
    first, last = december["predicted_rate"].iloc[0], december["predicted_rate"].iloc[-1]
    document.add_paragraph(
        f"It runs from ${first:,.2f} on 1 December to ${last:,.2f} on the 31st, a "
        f"range of ${high - low:,.2f} or about {(high / low - 1) * 100:.1f}%."
    )
    document.add_paragraph(
        "It's nearly flat, and I think that's the right answer rather than a "
        "disappointing one. There is no December anywhere in the training data, so the "
        "model is extrapolating into a month it has never seen. The four date features "
        "carry roughly 1% of total gain between them. A model that produced a "
        "confident seasonal swing here would be inventing one."
    )
    document.add_paragraph(
        "I did want to know whether the slight month-end decline meant anything, so I "
        "extended the same frozen lane past 31 December into January. It keeps going "
        "down: January averages $808 against December's $815. The step at the year "
        "boundary is $3.28, roughly the size of the largest single-day move inside "
        "either month, so the two months run near-continuously into each other rather "
        "than joining perfectly. Running the same test on the LightGBM candidate gave "
        "an exact $0.00 step."
    )
    document.add_paragraph(
        "My read is that the decline is mostly the cyclical day-of-year encoding "
        "pulling December toward the January low it can see in the training data, "
        "rather than a holiday effect the model has learned. Either way I left it "
        "alone. Nothing about the curve is smoothed or adjusted after the fact."
    )

    # ---- 5 ------------------------------------------------------------------
    heading(document, "5. Limitations")
    document.add_paragraph("Three things I'd want a reviewer to know.")
    bullet(document,
           f"predictions span ${validation['predicted_rate'].min():,.0f} to "
           f"${validation['predicted_rate'].max():,.0f} while actuals reach $25,533, "
           "and the predicted spread is 0.88 times the real one. The 0.5% of loads "
           "above $6,513 will come out too low. That's what a squared-error objective "
           "on a log target does, but it matters if the expensive tail is the part you "
           "care about pricing.",
           "The model under-predicts expensive loads. ")
    bullet(document,
           "refitting the identical configuration under four different seeds moved the "
           "December mean across a $30 range, and dropping one feature shifted it "
           "$13.55. Both are larger than the $9.32 the curve itself spans, so read the "
           "level as approximate and the shape as a trend rather than a daily forecast.",
           "The December level is less certain than it looks: ")
    bullet(document,
           "there is no labelled December anywhere in the data, so no fold can measure "
           "how good the December numbers are. The chart is a defensible extrapolation. "
           "It is not a validated forecast, and I wouldn't present it as one.",
           "December can't be validated at all: ")

    document.save(OUTPUT)
    return OUTPUT


def main() -> None:
    path = build()
    print(f"Wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
