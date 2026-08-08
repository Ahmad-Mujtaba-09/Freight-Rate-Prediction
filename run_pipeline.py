"""
Runs the whole pipeline in order, checking each step's outputs before the next.

Safe to re-run: every step rewrites only its own outputs and none touch the raw
CSVs. Output is unbuffered so progress is visible during the long steps.

    python run_pipeline.py                 # everything (models take ~30 min)
    python run_pipeline.py --list          # steps and whether their outputs exist
    python run_pipeline.py --check         # verify the environment, run nothing
    python run_pipeline.py --skip models   # everything except the slow step
    python run_pipeline.py --only features # a single step
    python run_pipeline.py --dry-run       # show the plan, execute nothing

Order matters on a first run: features reads data/clean/; validation, models and
model_diagnostics read data/features/; december_curve reads results/.
"""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent

@dataclass(frozen=True)
class Step:
    name: str
    module: str
    description: str
    outputs: tuple[str, ...] = ()
    minutes: str = "<1 min"
    requires: tuple[str, ...] = ()


PIPELINE: tuple[Step, ...] = (
    Step(
        name="eda",
        module="src.eda",
        description="Exploratory analysis and HTML report",
        outputs=("eda/eda_report.html", "eda/img"),
        minutes="~1 min",
        requires=("train-test.csv",),
    ),
    Step(
        name="clean",
        module="src.clean",
        description="Cleaning and December coordinate reconstruction",
        outputs=("data/clean/train_clean.csv", "data/clean/validation_clean.csv",
                 "data/clean/december_clean.csv"),
        minutes="~10 s",
        requires=("train-test.csv",),
    ),
    Step(
        name="features",
        module="src.features",
        description="Feature engineering",
        outputs=("data/features/train_features.csv", "data/features/validation_features.csv",
                 "data/features/december_features.csv", "data/features/feature_manifest.json",
                 "data/features/city_region_map.csv"),
        minutes="~15 s",
        requires=("data/clean/train_clean.csv",),
    ),
    Step(
        name="validation",
        module="src.validation",
        description="Temporal validation harness (prints folds, writes nothing)",
        outputs=(),
        minutes="~10 s",
        requires=("data/features/train_features.csv",),
    ),
    Step(
        name="models",
        module="src.models",
        description="Model ladder (SLOW: CatBoost grid dominates)",
        outputs=("results/model_comparison.csv", "results/model_comparison_per_fold.csv",
                 "results/lightgbm_gain_importance.csv"),
        minutes="~30 min",
        requires=("data/features/train_features.csv",),
    ),
    Step(
        name="december_curve",
        module="src.december_curve",
        description="December curve for both tuned models (diagnostic)",
        outputs=("results/december_predictions.csv",
                 "results/december_curve_comparison.png"),
        minutes="~3 min",
        requires=("results/lightgbm_tuning_trials.csv",),
    ),
    Step(
        name="model_diagnostics",
        module="src.model_diagnostics",
        description="January-wrap test, regularisation test, feature ablation",
        outputs=("diagnostics/december_january_wrap.png",
                 "diagnostics/catboost_regularisation.png",
                 "diagnostics/feature_ablation.csv",
                 "diagnostics/region_cold_city_test.csv"),
        minutes="~12 min",
        requires=("data/features/train_features.csv",),
    ),
    Step(
        name="predict",
        module="src.predict",
        description="Final model and submission files",
        outputs=("validation_predictions.csv", "december_chart_inputs.csv"),
        minutes="~2 min",
        requires=("data/features/train_features.csv",),
    ),
)

STEP_BY_NAME = {s.name: s for s in PIPELINE}

# Minimum versions this repo has actually been run against.
REQUIRED_PACKAGES = {
    "pandas": "2.0",
    "numpy": "1.26",
    "matplotlib": "3.8",
    "lightgbm": "4.0",
    "catboost": "1.2",
}
OPTIONAL_PACKAGES = {"nbformat": "notebook tooling, only for src/analyze_clean.ipynb"}


def heading(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}", flush=True)


def parse_version(text: str) -> tuple[int, ...]:
    parts = []
    for chunk in text.split(".")[:3]:
        digits = "".join(c for c in chunk if c.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def check_environment(verbose: bool = True) -> bool:
    """Verify the interpreter and packages before anything long-running starts."""
    if verbose:
        heading("ENVIRONMENT")
        print(f"  python      {sys.version.split()[0]}  ({sys.executable})")
        print(f"  repo root   {ROOT}")

    ok = True
    for package, minimum in REQUIRED_PACKAGES.items():
        try:
            module = importlib.import_module(package)
            version = getattr(module, "__version__", "unknown")
            good = version == "unknown" or parse_version(version) >= parse_version(minimum)
            ok = ok and good
            if verbose:
                status = "OK" if good else f"TOO OLD (need >= {minimum})"
                print(f"  {package:<12} {version:<10} [{status}]")
        except ImportError:
            ok = False
            if verbose:
                print(f"  {package:<12} {'MISSING':<10} [install: pip install {package}]")

    if verbose:
        for package, why in OPTIONAL_PACKAGES.items():
            try:
                module = importlib.import_module(package)
                print(f"  {package:<12} {getattr(module, '__version__', 'unknown'):<10} "
                      f"[optional — {why}]")
            except ImportError:
                print(f"  {package:<12} {'absent':<10} [optional — {why}]")

        raw = [c for c in ("train-test.csv", "data/train_test.csv") if (ROOT / c).is_file()]
        print(f"  raw data    {raw[0] if raw else 'NOT FOUND'}")
        ok = ok and bool(raw)

        if not ok:
            print("\n  Environment incomplete. Install with:")
            print("    pip install -r requirements-ml.txt")
    return ok


def missing_requirements(step: Step) -> list[str]:
    return [r for r in step.requires if not (ROOT / r).exists()]


def missing_outputs(step: Step) -> list[str]:
    return [o for o in step.outputs if not (ROOT / o).exists()]


@dataclass
class StepResult:
    step: Step
    status: str
    seconds: float = 0.0
    detail: str = ""


def run_step(step: Step, dry_run: bool = False) -> StepResult:
    heading(f"STEP: {step.name}  ({step.minutes})")
    print(f"  {step.description}")
    print(f"  module: {step.module}")

    absent = missing_requirements(step)
    if absent:
        print(f"  SKIPPED — missing prerequisites: {', '.join(absent)}")
        print("  Run the earlier steps first.")
        return StepResult(step, "skipped", detail=f"missing {', '.join(absent)}")

    if dry_run:
        print("  (dry run — not executed)")
        return StepResult(step, "dry-run")

    print(flush=True)
    started = time.perf_counter()
    # Subprocess: isolates module state and keeps one failure from killing the runner.
    completed = subprocess.run(
        [sys.executable, "-u", "-m", step.module],
        cwd=ROOT,
    )
    elapsed = time.perf_counter() - started

    if completed.returncode != 0:
        print(f"\n  FAILED after {elapsed:.1f}s (exit {completed.returncode})")
        return StepResult(step, "failed", elapsed, f"exit {completed.returncode}")

    absent_outputs = missing_outputs(step)
    if absent_outputs:
        print(f"\n  COMPLETED in {elapsed:.1f}s but expected outputs are missing: "
              f"{', '.join(absent_outputs)}")
        return StepResult(step, "incomplete", elapsed, f"missing {len(absent_outputs)} outputs")

    print(f"\n  OK in {elapsed:.1f}s"
          + (f" — wrote {len(step.outputs)} output(s)" if step.outputs else ""))
    return StepResult(step, "ok", elapsed)


def print_step_list() -> None:
    heading("PIPELINE STEPS")
    for step in PIPELINE:
        state = "built" if step.outputs and not missing_outputs(step) else (
            "no outputs" if not step.outputs else "not built")
        print(f"  {step.name:<18} {step.minutes:<9} {state:<11} {step.description}")
    print("\n  Order matters on a first run: clean -> features -> models -> predict.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the freight-rate pipeline end to end.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--only", nargs="+", metavar="PHASE",
                        help="run only these steps")
    parser.add_argument("--skip", nargs="+", metavar="PHASE", default=[],
                        help="run everything except these steps")
    parser.add_argument("--check", action="store_true",
                        help="verify the environment and exit")
    parser.add_argument("--list", action="store_true",
                        help="list steps and their build state, then exit")
    parser.add_argument("--dry-run", action="store_true",
                        help="show what would run without running it")
    arguments = parser.parse_args()

    if arguments.list:
        print_step_list()
        return 0

    environment_ok = check_environment()
    if arguments.check:
        return 0 if environment_ok else 1
    if not environment_ok:
        print("\nAborting: fix the environment first, or re-run with --check for detail.")
        return 1

    unknown = [
        name for name in (arguments.only or []) + arguments.skip
        if name not in STEP_BY_NAME
    ]
    if unknown:
        print(f"\nUnknown step(s): {', '.join(unknown)}. "
              f"Valid: {', '.join(STEP_BY_NAME)}")
        return 2

    selected = [
        step for step in PIPELINE
        if (arguments.only is None or step.name in arguments.only)
        and step.name not in arguments.skip
    ]
    if not selected:
        print("\nNothing selected.")
        return 0

    print(f"\n  Running {len(selected)} step(s): {', '.join(p.name for p in selected)}")
    if any(p.name == "models" for p in selected) and not arguments.dry_run:
        print("  Note: the models step takes ~30 minutes — the CatBoost grid dominates.")

    results = [run_step(step, dry_run=arguments.dry_run) for step in selected]

    heading("PIPELINE SUMMARY")
    width = max(len(r.step.name) for r in results)
    for result in results:
        line = f"  {result.step.name:<{width}}  {result.status:<10}"
        if result.seconds:
            line += f" {result.seconds:>8.1f}s"
        if result.detail:
            line += f"  ({result.detail})"
        print(line)

    total = sum(r.seconds for r in results)
    failures = [r for r in results if r.status in ("failed", "incomplete")]
    print(f"\n  total {total:.1f}s ({total / 60:.1f} min)")
    print(f"  {'ALL STEPS OK' if not failures else f'{len(failures)} STEP(S) NEEDING ATTENTION'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
