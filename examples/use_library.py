"""Practical Python usage examples for the standalone ``fitcdf`` library.

Demonstrates four core workflows ready to adapt to any tabular dataset:
1. Inspecting the native distribution catalog via ``catalog_snapshot``.
2. Running ``analyze_dataset`` on a CSV file or dataset directory without ``results_dir``
   (automatically persists outputs under ``./fit_results_<dataset_name>/``).
3. Running ``analyze_dataset`` with an explicit ``results_dir``.
4. Running in-memory ``compare_distributions`` followed by selective ``plot_distributions``.

Examples:
    python examples/use_library.py
    python examples/use_library.py --input my_data/sales.csv --column amount
    python examples/use_library.py --input my_data --file sales.csv \\
        --column amount --results my_outputs --families lognorm gamma norm
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fitcdf import (
    analyze_dataset,
    catalog_snapshot,
    compare_distributions,
    plot_distributions,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = REPO_ROOT / "examples" / "observations.csv"
DEFAULT_COLUMN_NAME = "value"
DEFAULT_FAMILIES = ("lognorm", "gamma", "norm")


def format_metric(metric_value: float | None) -> str:
    """Format a finite metric value or return a plain availability marker."""
    if metric_value is None:
        return "not available"
    return f"{metric_value:.6g}"


def extract_ranking_winner(comparison: dict[str, Any]) -> dict[str, Any] | None:
    """Return the rank-1 eligible fit from the first non-empty ranking group."""
    for ranking_group in comparison.get("rankings", []):
        group_fits = ranking_group.get("fits", [])
        if group_fits:
            return group_fits[0]
    return None


def print_catalog_summary() -> dict[str, Any]:
    """Display the native distribution catalog metadata."""
    snapshot = catalog_snapshot()
    print("=== Native Catalog Snapshot ===")
    print(
        f"Provider: {snapshot['provider']} | "
        f"Catalog version: {snapshot['catalog_version']} | "
        f"Total families: {snapshot['total_families']} "
        f"({snapshot['continuous_count']} continuous, {snapshot['discrete_count']} discrete)"
    )
    print(f"Estimation methods: {', '.join(snapshot['methods'])}")
    return snapshot


def print_comparison_summary(title: str, comparison: dict[str, Any]) -> None:
    """Print the winning model, AIC, and descriptive Kolmogorov-Smirnov distance."""
    print(f"\n=== {title} ===")
    winner = extract_ranking_winner(comparison)
    if winner is None:
        print("No eligible fit found for the requested families.")
        return

    ks_statistic = winner.get("diagnostics", {}).get("ks", {}).get("statistic")
    display_name = winner.get("name", winner["family"])
    print(f"Rank-1 model: {winner['family']} ({display_name})")
    print(f"  AIC: {format_metric(winner.get('aic'))}")
    print(f"  KS : {format_metric(ks_statistic)}")


def print_analysis_artifacts(report: dict[str, Any], column_name: str) -> None:
    """List persisted report, table, JSON, and diagnostic plot paths."""
    artifacts = report.get("artifacts")
    if not artifacts:
        print("Disk artifacts: disabled (save_artifacts=False).")
        return

    run_directory = Path(artifacts["directory"])
    feature_directory = Path(artifacts["features"][column_name])
    print(f"Run directory    : {run_directory}")
    print(f"Manifest JSON    : {artifacts['manifest']}")
    print(f"Markdown report  : {feature_directory / 'report.md'}")
    print(f"CSV summary table: {feature_directory / 'results.csv'}")
    print(f"JSON payload     : {feature_directory / 'result.json'}")
    for plot_filename in ("pdf.png", "cdf.png", "density.png", "cumulative.png"):
        plot_path = feature_directory / plot_filename
        if plot_path.exists():
            print(f"Diagnostic plot  : {plot_path}")


def run_default_directory_usage(
    input_path: Path,
    column_name: str,
    file_name: str | None,
    families: Sequence[str],
) -> dict[str, Any]:
    """Usage 1: analyze a CSV or folder without results_dir (./fit_results_<dataset_name>)."""
    report = analyze_dataset(
        input_path,
        file_name=file_name,
        columns=[column_name],
        families=list(families),
        data_type="continuous",
        method="mle",
        criterion="aic",
        seed=20261028,
        timeout=30,
        workers=1,
    )
    column_outcome = report["columns"][column_name]
    if "comparison" in column_outcome:
        print_comparison_summary(
            "Usage 1 — Dataset with automatic default output (./fit_results_<dataset_name>)",
            column_outcome["comparison"],
        )
    else:
        print(
            f"\nUsage 1 — Column '{column_name}' finished with status "
            f"'{column_outcome['status']}': {column_outcome.get('reason', '')}"
        )
    print_analysis_artifacts(report, column_name)
    return report


def run_explicit_directory_usage(
    input_path: Path,
    column_name: str,
    file_name: str | None,
    results_dir: Path,
    families: Sequence[str],
) -> dict[str, Any]:
    """Usage 2: analyze a CSV or folder writing into a user-specified results_dir."""
    report = analyze_dataset(
        input_path,
        file_name=file_name,
        columns=[column_name],
        results_dir=results_dir,
        families=list(families),
        data_type="continuous",
        method="mle",
        criterion="aic",
        seed=20261028,
        timeout=30,
        workers=1,
    )
    column_outcome = report["columns"][column_name]
    if "comparison" in column_outcome:
        print_comparison_summary(
            f"Usage 2 — Dataset with explicit results_dir ({results_dir})",
            column_outcome["comparison"],
        )
    else:
        print(
            f"\nUsage 2 — Column '{column_name}' finished with status "
            f"'{column_outcome['status']}': {column_outcome.get('reason', '')}"
        )
    print_analysis_artifacts(report, column_name)
    return report


def run_in_memory_and_plotting_usage(
    families: Sequence[str],
    plot_results_dir: Path | None = None,
) -> dict[str, Any]:
    """Usage 3: compare in-memory observations and generate selective comparison plots."""
    memory_sample = [0.4, 0.8, 1.1, 1.7, 2.1, 2.9, 3.8, 5.2, 6.4, 8.1]
    comparison = compare_distributions(
        memory_sample,
        families=list(families),
        data_type="continuous",
        method="mle",
        criterion="aic",
        seed=20261028,
        timeout=30,
        workers=1,
    )
    print_comparison_summary(
        "Usage 3 — In-memory comparison + selective plotting",
        comparison,
    )
    winner = extract_ranking_winner(comparison)
    winner_data_type = winner["data_type"] if winner is not None else None
    selected_attempts = (
        [
            attempt
            for attempt in comparison["attempts"]
            if attempt.get("data_type") == winner_data_type
        ]
        if winner_data_type is not None
        else comparison["attempts"]
    )
    plot_output = plot_distributions(
        memory_sample,
        "in_memory_sample",
        comparison,
        selected_attempts,
        results_dir=plot_results_dir,
        image_format="png",
    )
    print(f"Plot directory   : {plot_output['directory']}")
    for artifact_key, artifact_path in plot_output["files"].items():
        print(f"  {artifact_key:<11}: {artifact_path}")
    return plot_output


def build_argument_parser() -> argparse.ArgumentParser:
    """Build optional CLI arguments to run the example against any user dataset."""
    parser = argparse.ArgumentParser(
        description=(
            "Demonstrate the fitcdf Python API on CSV files, dataset directories, "
            "and in-memory numerical observations."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help=(
            "Path to a CSV file or dataset directory "
            f"(default: {DEFAULT_DATASET_PATH.relative_to(REPO_ROOT)})."
        ),
    )
    parser.add_argument(
        "--column",
        default=DEFAULT_COLUMN_NAME,
        help=f"Numeric column name to fit (default: {DEFAULT_COLUMN_NAME}).",
    )
    parser.add_argument(
        "--file",
        default=None,
        help="CSV filename when --input points to a directory with multiple CSV files.",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("custom_example_results"),
        help=(
            "Custom results directory for Usage 2 and Usage 3 plotting "
            "(default: ./custom_example_results)."
        ),
    )
    parser.add_argument(
        "--families",
        nargs="+",
        default=list(DEFAULT_FAMILIES),
        help="Candidate distribution family identifiers (default: lognorm gamma norm).",
    )
    return parser


def main(arguments: Sequence[str] | None = None) -> None:
    """Execute the catalog snapshot and the three library usage workflows."""
    options = build_argument_parser().parse_args(arguments)

    print_catalog_summary()
    run_default_directory_usage(
        input_path=options.input,
        column_name=options.column,
        file_name=options.file,
        families=options.families,
    )
    run_explicit_directory_usage(
        input_path=options.input,
        column_name=options.column,
        file_name=options.file,
        results_dir=options.results,
        families=options.families,
    )
    run_in_memory_and_plotting_usage(
        families=options.families,
        plot_results_dir=options.results,
    )


if __name__ == "__main__":
    main()
