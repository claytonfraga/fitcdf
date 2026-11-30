"""Column-by-column univariate dataset analysis and artifact persistence orchestration."""

from __future__ import annotations

import importlib
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from fitcdf.comparison import compare_distributions
from fitcdf.data import (
    read_dataset,
    resolve_dataset_input,
    resolve_results_directory,
    summarize_observations,
)
from fitcdf.model_selection import normalize_policy
from fitcdf.ranking import normalize_metrics

__all__ = ["analyze_dataset"]


def analyze_dataset(
    path: str | Path,
    *,
    columns: Iterable[str] | None = None,
    ignore: Iterable[str] | None = None,
    separator: str | None = None,
    decimal: str = ".",
    file_name: str | None = None,
    results_dir: str | Path | None = None,
    save_artifacts: bool = True,
    plot_top_k: int = 3,
    metrics: str | Sequence[str] | None = None,
    progress: Callable[[str], None] | None = None,
    attempt_progress: Callable[[int, int, dict[str, Any]], None] | None = None,
    stage_progress: Callable[[str, str], None] | None = None,
    summary_progress: Callable[[str, dict[str, Any]], None] | None = None,
    substage_progress: Callable[[dict[str, Any]], None] | None = None,
    execution_context: dict[str, Any] | None = None,
    audit_metadata: dict[str, Any] | None = None,
    **comparison_options: Any,
) -> dict[str, Any]:
    """Analyze selected columns of a tabular CSV dataset independently.

    Parameters
    ----------
    metrics:
        Optional goodness-of-fit metric selector forwarded to
        :func:`fitcdf.comparison.compare_distributions`. Accepts a single
        selectable metric name (``"aic"``, ``"aicc"``, ``"bic"``, ``"ks"``,
        ``"cvm"``, ``"ad"``, ``"chi_square"``), ``"all"``, or a non-empty
        sequence of metric names. When ``None``, preserves backward-compatible
        ``criterion`` behavior (default ``"aic"``).
    """
    normalize_policy(
        comparison_options.get("alternative_tolerances"),
        comparison_options.get("alternative_ks_tolerance", 0.01),
    )
    normalize_metrics(metrics, criterion=comparison_options.get("criterion", "aic"))
    if isinstance(plot_top_k, bool) or not isinstance(plot_top_k, int) or plot_top_k < 1:
        raise ValueError(f"plot_top_k must be a positive integer (>= 1), got {plot_top_k!r}.")
    if columns is None or isinstance(columns, str):
        raise ValueError(
            "Explicitly provide 'columns' as a non-empty collection of column names, not a string."
        )
    selected_list = list(columns)
    if not selected_list:
        raise ValueError("Explicitly select at least one column for analysis.")
    if isinstance(ignore, str):
        raise ValueError("Pass 'ignore' as a collection of column names, not a string.")

    resolved_path = resolve_dataset_input(path, file_name=file_name)
    if stage_progress is not None:
        stage_progress("reading", str(resolved_path))

    profile, column_profiles = read_dataset(resolved_path, separator=separator, decimal=decimal)
    selected_set = set(selected_list)
    ignored_set = set(ignore or ())
    unknown_columns = (selected_set | ignored_set) - set(column_profiles)
    if unknown_columns:
        raise ValueError("Columns not found: " + ", ".join(sorted(unknown_columns)))

    active_columns = selected_set - ignored_set
    if not active_columns:
        raise ValueError("No columns remain selected after applying exclusions.")

    results: dict[str, dict[str, Any]] = {}
    samples: dict[str, list[float]] = {}
    interrupted = False

    for column_name, column_profile in column_profiles.items():
        values: list[float] = column_profile.pop("values")
        if column_name in active_columns:
            samples[column_name] = values
        column_result: dict[str, Any] = {
            "quality": column_profile,
            "numeric_observations": len(values),
        }
        results[column_name] = column_result

        if column_name in active_columns:
            column_result["summary"] = summarize_observations(values, column_profile)
            if summary_progress is not None:
                summary_progress(column_name, column_result["summary"])

        if column_name not in selected_set or column_name in ignored_set:
            column_result.update(
                status="ignored",
                reason="Column excluded by explicit configuration.",
            )
        elif interrupted:
            column_result.update(
                status="cancelled",
                reason="Analysis was interrupted before processing this column.",
            )
        elif not values and column_profile["non_numeric"] and not column_profile["non_finite"]:
            column_result.update(
                status="non_numeric",
                reason="Column contains no finite numeric observations.",
            )
        elif any(column_profile.values()):
            column_result.update(
                status="invalid_data",
                reason=(
                    "Column contains missing, non-numeric, or non-finite entries; "
                    "no rows were dropped for fitting."
                ),
            )
        elif len(values) < 2:
            column_result.update(
                status="insufficient",
                reason="At least two finite numeric observations are required.",
            )
        elif min(values) == max(values):
            column_result.update(
                status="constant",
                reason="Column has zero variability.",
            )
        else:
            if progress is not None:
                progress(column_name)
            try:
                comparison_result = compare_distributions(
                    values,
                    metrics=metrics,
                    progress=attempt_progress,
                    substage_progress=substage_progress,
                    execution_context={
                        **(execution_context or {}),
                        "column": column_name,
                        "file": str(resolved_path),
                    },
                    **comparison_options,
                )
            except ValueError as exc:
                column_result.update(status="incompatible", reason=str(exc))
                continue

            column_result["comparison"] = comparison_result
            interrupted = bool(comparison_result["interrupted"])
            has_eligible_fit = any(group["fits"] for group in comparison_result["rankings"])
            column_result["status"] = (
                "cancelled"
                if interrupted
                else ("analyzed" if has_eligible_fit else "no_eligible_fit")
            )

    report: dict[str, Any] = {
        "profile": profile,
        "columns": results,
        "interrupted": interrupted,
        "statuses": dict(Counter(item["status"] for item in results.values())),
        "warning": (
            "Independent univariate analyses per column. Column names do not determine "
            "domain semantics, target roles, identifiers, or probability laws."
        ),
    }
    if audit_metadata:
        report["audit"] = audit_metadata

    if save_artifacts:
        reports_module = importlib.import_module("fitcdf.reports")
        target_results_dir = resolve_results_directory(resolved_path, results_dir)
        if stage_progress is not None:
            stage_progress("reports", str(target_results_dir))
        report["artifacts"] = reports_module.save_reports(
            report, samples, target_results_dir, plot_top_k=plot_top_k
        )

    return report
