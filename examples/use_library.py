"""Practical Python usage examples for the standalone ``fitcdf`` library.

Demonstrates four workflows ready to adapt to any tabular dataset:
1. Inspecting the native distribution catalog via ``catalog_snapshot``.
2. Running ``analyze_dataset`` on a CSV file or dataset directory without ``results_dir``
   (automatically persists outputs under ``./fit_results_<dataset_name>/``).
3. Running ``analyze_dataset`` with an explicit ``results_dir``.
4. Running in-memory ``compare_distributions`` followed by selective ``plot_distributions``.

When ``--input`` is omitted, the script generates a reproducible temporary CSV from
``Normal(loc=10.0, scale=2.5)`` (``sample_size=300``, ``seed=20261028``), writes default
artifacts to ``./fit_results_normal_demo/``, and removes the temporary CSV on exit.

Examples:
    python examples/use_library.py
    python examples/use_library.py --plot-top-k 4
    python examples/use_library.py --metrics ks
    python examples/use_library.py --metrics aic ks ad
    python examples/use_library.py --metrics all
    python examples/use_library.py --input my_data/sales.csv --column amount
    python examples/use_library.py --input my_data --file sales.csv \\
        --column amount --results my_outputs \\
        --families lognorm gamma norm --metrics all --plot-top-k 4
"""

from __future__ import annotations

import argparse
import csv
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from fitcdf import (
    analyze_dataset,
    catalog_snapshot,
    compare_distributions,
    plot_distributions,
)

DEMO_DATASET_FILENAME = "normal_demo.csv"
DEFAULT_COLUMN_NAME = "value"
DEFAULT_FAMILIES = ("lognorm", "gamma", "norm")
DEFAULT_METRICS = ("aic",)
EXAMPLE_PLOT_TOP_K = 4
METRIC_CHOICES = ("all", "aic", "aicc", "bic", "ks", "cvm", "ad", "chi_square")
METRIC_DISPLAY_NAMES: dict[str, str] = {
    "aic": "AIC",
    "aicc": "AICc",
    "bic": "BIC",
    "ks": "KS",
    "cvm": "CvM",
    "ad": "AD",
    "chi_square": "Chi-Square",
    "objective": "Objective",
    "distance": "Distance",
    "consensus": "Consensus Mean Rank",
}
DEMO_SAMPLE_SIZE = 300
DEMO_NORMAL_LOC = 10.0
DEMO_NORMAL_SCALE = 2.5
DEMO_SEED = 20261028


def generate_documented_normal_sample() -> list[float]:
    """Generate a reproducible sample from Normal(loc=10.0, scale=2.5)."""
    generator = np.random.default_rng(DEMO_SEED)
    drawn_values = generator.normal(
        DEMO_NORMAL_LOC,
        DEMO_NORMAL_SCALE,
        size=DEMO_SAMPLE_SIZE,
    )
    return [float(sample_value) for sample_value in drawn_values]


def write_demo_csv(
    target_directory: Path,
    column_name: str,
    observations: Sequence[float],
) -> Path:
    """Write observations to a temporary single-column CSV file."""
    csv_path = target_directory / DEMO_DATASET_FILENAME
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([column_name])
        for sample_value in observations:
            writer.writerow([f"{sample_value:.10g}"])
    return csv_path


def format_metric(metric_value: float | None) -> str:
    """Format a finite metric value or return a plain availability marker."""
    if metric_value is None:
        return "not available"
    return f"{metric_value:.6g}"


def format_parameters(parameters: dict[str, Any] | None) -> str:
    """Format fitted distribution parameters as a compact key-value summary."""
    if not parameters:
        return "not available"
    formatted_pairs = [
        f"{param_name}={float(param_value):.6g}" for param_name, param_value in parameters.items()
    ]
    return ", ".join(formatted_pairs)


def resolve_selected_metrics(raw_metrics: str | Sequence[str] | None) -> str | list[str]:
    """Normalize CLI --metrics values into a fitcdf metrics argument."""
    if raw_metrics is None:
        return list(DEFAULT_METRICS)
    if isinstance(raw_metrics, str):
        return raw_metrics
    metric_list = [str(item) for item in raw_metrics]
    if "all" in metric_list:
        return "all"
    return metric_list


def extract_primary_group(comparison: dict[str, Any]) -> dict[str, Any] | None:
    """Return the first ranking group with at least one eligible fit."""
    for ranking_group in comparison.get("rankings", []):
        if ranking_group.get("fits"):
            return ranking_group
    return None


def extract_ranking_winner(comparison: dict[str, Any]) -> dict[str, Any] | None:
    """Return the rank-1 eligible fit from the first non-empty ranking group."""
    primary_group = extract_primary_group(comparison)
    if primary_group is None:
        return None
    return primary_group["fits"][0]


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
    """Print the active criterion, rank-1 model, coverage, and per-metric winners."""
    print(f"\n=== {title} ===")
    primary_group = extract_primary_group(comparison)
    if primary_group is None:
        print("No eligible fit found for the requested families.")
        return

    winner = primary_group["fits"][0]
    criterion = str(primary_group.get("criterion", "aic"))
    criterion_label = METRIC_DISPLAY_NAMES.get(criterion, criterion.upper())
    primary_score = winner.get("score", winner.get(criterion))
    ks_statistic = (winner.get("diagnostics") or {}).get("ks", {}).get("statistic")
    display_name = winner.get("name", winner["family"])

    print(f"Criterion   : {criterion_label}")
    print(f"Rank-1 model: {winner['family']} ({display_name})")
    if criterion == "consensus":
        eval_count = winner.get("evaluated_metric_count")
        exp_count = winner.get("expected_metric_count")
        first_wins = winner.get("first_place_count")
        missing_metrics = list(winner.get("missing_metrics") or [])
        missing_suffix = f" (missing: {', '.join(missing_metrics)})" if missing_metrics else ""
        print(f"  Mean Rank : {format_metric(primary_score)}")
        print(
            f"  Coverage  : {eval_count}/{exp_count}{missing_suffix} | 1st-place wins: {first_wins}"
        )
        metric_ranks = winner.get("metric_ranks") or {}
        if metric_ranks:
            ranks_summary = ", ".join(
                f"{METRIC_DISPLAY_NAMES.get(metric_key, metric_key.upper())}=#{rank_pos}"
                for metric_key, rank_pos in metric_ranks.items()
            )
            print(f"  Ranks     : {ranks_summary}")
    else:
        print(f"  {criterion_label:<10}: {format_metric(primary_score)}")
    if criterion != "aic":
        print(f"  AIC       : {format_metric(winner.get('aic'))}")
    if criterion != "ks":
        print(f"  KS        : {format_metric(ks_statistic)}")
    print(f"  Parameters: {format_parameters(winner.get('parameters'))}")

    metric_rankings = primary_group.get("metric_rankings") or {}
    evaluated_metrics = list(primary_group.get("evaluated_metrics") or list(metric_rankings.keys()))
    if len(metric_rankings) > 1 or criterion == "consensus":
        winner_tokens: list[str] = []
        for metric_name in evaluated_metrics:
            ranked_fits = metric_rankings.get(metric_name) or []
            metric_label = METRIC_DISPLAY_NAMES.get(metric_name, metric_name.upper())
            if ranked_fits:
                top_fit = ranked_fits[0]
                top_score = top_fit.get("score", top_fit.get(metric_name))
                winner_tokens.append(
                    f"{metric_label}={top_fit['family']} ({format_metric(top_score)})"
                )
        if winner_tokens:
            print(f"  Per-metric Rank-1: {' | '.join(winner_tokens)}")

    unavailable_metrics = primary_group.get("unavailable_metrics") or []
    if unavailable_metrics:
        unavailable_summary = "; ".join(
            f"{item['metric']} ({item['reason']})" if isinstance(item, dict) else str(item)
            for item in unavailable_metrics
        )
        print(f"  Unavailable metrics: {unavailable_summary}")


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
    metrics: str | Sequence[str] = DEFAULT_METRICS,
    plot_top_k: int = EXAMPLE_PLOT_TOP_K,
) -> dict[str, Any]:
    """Usage 1: analyze a CSV or folder without results_dir (./fit_results_<dataset_name>)."""
    selected_metrics = resolve_selected_metrics(metrics)
    report = analyze_dataset(
        input_path,
        file_name=file_name,
        columns=[column_name],
        families=list(families),
        data_type="continuous",
        method="mle",
        metrics=selected_metrics,
        plot_top_k=plot_top_k,
        seed=DEMO_SEED,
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
    metrics: str | Sequence[str] = DEFAULT_METRICS,
    plot_top_k: int = EXAMPLE_PLOT_TOP_K,
) -> dict[str, Any]:
    """Usage 2: analyze a CSV or folder writing into a user-specified results_dir."""
    selected_metrics = resolve_selected_metrics(metrics)
    report = analyze_dataset(
        input_path,
        file_name=file_name,
        columns=[column_name],
        results_dir=results_dir,
        families=list(families),
        data_type="continuous",
        method="mle",
        metrics=selected_metrics,
        plot_top_k=plot_top_k,
        seed=DEMO_SEED,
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
    observations: Sequence[float],
    families: Sequence[str],
    plot_results_dir: Path | None = None,
    metrics: str | Sequence[str] = DEFAULT_METRICS,
) -> dict[str, Any]:
    """Usage 3: compare in-memory observations and generate selective comparison plots."""
    selected_metrics = resolve_selected_metrics(metrics)
    comparison = compare_distributions(
        observations,
        families=list(families),
        data_type="continuous",
        method="mle",
        metrics=selected_metrics,
        seed=DEMO_SEED,
        timeout=30,
        workers=1,
    )
    print_comparison_summary(
        "Usage 3 — In-memory Normal(loc=10.0, scale=2.5) comparison + selective plotting",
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
        observations,
        "in_memory_normal_sample",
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
        default=None,
        help=(
            "Path to a CSV file or dataset directory. When omitted, generates a "
            "reproducible temporary Normal(loc=10.0, scale=2.5) CSV (n=300, seed=20261028)."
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
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=list(METRIC_CHOICES),
        default=list(DEFAULT_METRICS),
        help=(
            "Goodness-of-fit metric(s) for ranking: one or more of "
            "aic, aicc, bic, ks, cvm, ad, chi_square, or 'all' for "
            "rank-based consensus (default: aic)."
        ),
    )
    parser.add_argument(
        "--plot-top-k",
        type=int,
        default=EXAMPLE_PLOT_TOP_K,
        help=(
            "Number of top-ranked fitted distributions overlaid on comparative diagnostic "
            f"plots (library default: 3; example default: {EXAMPLE_PLOT_TOP_K})."
        ),
    )
    return parser


def main(arguments: Sequence[str] | None = None) -> None:
    """Execute the catalog snapshot and the three library usage workflows."""
    options = build_argument_parser().parse_args(arguments)
    selected_metrics = resolve_selected_metrics(options.metrics)
    demo_observations = generate_documented_normal_sample()

    print_catalog_summary()
    if options.input is None:
        print(
            "\nNo --input provided; generating temporary documented Normal"
            f"(loc={DEMO_NORMAL_LOC}, scale={DEMO_NORMAL_SCALE}) CSV "
            f"(sample_size={DEMO_SAMPLE_SIZE}, seed={DEMO_SEED})."
        )
        with tempfile.TemporaryDirectory(prefix="fitcdf_normal_demo_") as temp_directory:
            demo_csv_path = write_demo_csv(
                Path(temp_directory),
                options.column,
                demo_observations,
            )
            run_default_directory_usage(
                input_path=demo_csv_path,
                column_name=options.column,
                file_name=None,
                families=options.families,
                metrics=selected_metrics,
                plot_top_k=options.plot_top_k,
            )
            run_explicit_directory_usage(
                input_path=demo_csv_path,
                column_name=options.column,
                file_name=None,
                results_dir=options.results,
                families=options.families,
                metrics=selected_metrics,
                plot_top_k=options.plot_top_k,
            )
    else:
        run_default_directory_usage(
            input_path=options.input,
            column_name=options.column,
            file_name=options.file,
            families=options.families,
            metrics=selected_metrics,
            plot_top_k=options.plot_top_k,
        )
        run_explicit_directory_usage(
            input_path=options.input,
            column_name=options.column,
            file_name=options.file,
            results_dir=options.results,
            families=options.families,
            metrics=selected_metrics,
            plot_top_k=options.plot_top_k,
        )

    run_in_memory_and_plotting_usage(
        observations=demo_observations,
        families=options.families,
        plot_results_dir=options.results,
        metrics=selected_metrics,
    )


if __name__ == "__main__":
    main()
