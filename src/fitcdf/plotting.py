"""Selective plotting API for comparing user-chosen probability distributions on observed data."""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from fitcdf.data import (
    normalize_dataset_name,
    read_dataset,
    resolve_dataset_input,
    resolve_results_directory,
)
from fitcdf.reports import (
    GRID_COLOR,
    INK_COLOR,
    LINE_STYLES,
    MODEL_PALETTE,
    configure_figure,
    draw_sample,
    extract_ks_fields,
    format_cell,
    mark_ks_distance,
    safe_name,
    style_axis,
    summarize_header,
)
from fitcdf.semantics import describe_model_metrics, describe_model_parameters

__all__ = [
    "MAX_FAMILIES",
    "load_attempts_from_result",
    "plot_distributions",
]

MAX_FAMILIES = 10


def load_attempts_from_result(
    result_path: str | Path,
    families: Sequence[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    """Load fitted attempts for requested families from a saved result.json without refitting."""
    payload = json.loads(Path(result_path).read_text(encoding="utf-8"))
    comparison = payload.get("comparison")
    if not isinstance(comparison, dict) or not comparison:
        raise ValueError("The result file does not contain a distribution comparison payload.")
    configured_method = comparison.get("method")
    if configured_method is None and isinstance(comparison.get("configuration"), dict):
        configured_method = comparison["configuration"].get("method")
    available: dict[str, dict[str, Any]] = {}
    for attempt in comparison.get("attempts", []):
        attempt_method = attempt.get("method")
        if (
            configured_method is None
            or configured_method == "all"
            or attempt_method == configured_method
        ):
            available.setdefault(str(attempt["family"]), attempt)
    found_attempts = [available[family] for family in families if family in available]
    missing_families = [family for family in families if family not in available]
    return comparison, found_attempts, missing_families


def _curve_label(
    position: int,
    attempt: dict[str, Any],
    ranked_lookup: dict[tuple[str, str], dict[str, Any]],
) -> str:
    ranked_fit = ranked_lookup.get((str(attempt["family"]), str(attempt.get("method", ""))))
    suffix = f", AIC={attempt['aic']:.4g}" if isinstance(attempt.get("aic"), (int, float)) else ""
    if ranked_fit is not None and isinstance(ranked_fit.get("akaike_weight"), (int, float)):
        suffix += f", w={100.0 * ranked_fit['akaike_weight']:.1f}%"
    if ranked_fit is None:
        suffix += ", unranked"
    return f"{position}. {attempt.get('name', attempt['family'])}{suffix}"


def _draw_pdf_panel(
    axis: Any,
    sample: np.ndarray,
    data_type: str,
    curves: list[tuple[str, Any, str, Any]],
    grid_points: np.ndarray,
    feature_name: str,
) -> None:
    draw_sample(axis, sample, data_type)
    if data_type == "continuous":
        rug_sample = (
            sample if len(sample) <= 300 else np.quantile(sample, np.linspace(0.0, 1.0, 300))
        )
        axis.plot(
            rug_sample,
            np.zeros(len(rug_sample)),
            "|",
            color="#0F172A",
            alpha=0.35,
            markersize=6,
            label="Observed sample (rug)",
        )
    for label, frozen_model, color, line_style in curves:
        if data_type == "discrete":
            integer_grid = np.unique(np.rint(grid_points))
            axis.plot(
                integer_grid,
                frozen_model.pmf(integer_grid),
                marker="o",
                markersize=4,
                linestyle=line_style,
                color=color,
                linewidth=1.5,
                label=label,
            )
        else:
            axis.plot(
                grid_points,
                frozen_model.pdf(grid_points),
                linestyle=line_style,
                color=color,
                linewidth=1.8,
                label=label,
            )
    style_axis(
        axis,
        title="Probability Density Function (PDF)"
        if data_type == "continuous"
        else "Probability Mass Function (PMF)",
        xlabel=f"Observed values of {feature_name}",
        ylabel="Density f(x)" if data_type == "continuous" else "Probability mass P(X = x)",
    )
    axis.legend(
        fontsize=10.0,
        loc="upper left",
        frameon=True,
        framealpha=0.94,
        facecolor="#FFFFFF",
        edgecolor=GRID_COLOR,
        borderpad=0.5,
        labelspacing=0.35,
    )


def _draw_cdf_panel(
    axis: Any,
    sample: np.ndarray,
    curves: list[tuple[str, Any, str, Any]],
    grid_points: np.ndarray,
    feature_name: str,
    data_type: str = "continuous",
    mark_ks: bool = True,
) -> dict[str, Any] | None:
    from fitcdf.diagnostics import compute_ks_analysis

    sample_size = len(sample)
    unique_values, counts = np.unique(sample, return_counts=True)
    empirical_cdf = np.cumsum(counts) / sample_size
    dkw_band = min(1.0, math.sqrt(math.log(2.0 / 0.05) / (2.0 * sample_size)))
    axis.fill_between(
        unique_values,
        np.clip(empirical_cdf - dkw_band, 0.0, 1.0),
        np.clip(empirical_cdf + dkw_band, 0.0, 1.0),
        step="post",
        color="#E2E8F0",
        alpha=0.7,
        label=f"95% DKW band (±{dkw_band:.3f})",
    )
    axis.step(
        unique_values,
        empirical_cdf,
        where="post",
        color=INK_COLOR,
        linewidth=1.9,
        label="Empirical CDF F_n(x)",
        zorder=5,
    )
    for label, frozen_model, color, line_style in curves:
        axis.plot(
            grid_points,
            frozen_model.cdf(grid_points),
            linestyle=line_style,
            color=color,
            linewidth=1.6,
            label=label,
        )

    closest_ks: dict[str, Any] | None = None
    if mark_ks and curves:
        best_distance = float("inf")
        best_analysis: dict[str, Any] | None = None
        best_label = ""
        for label, frozen_model, _color, _line_style in curves:
            try:
                cdf_values = np.asarray(frozen_model.cdf(sample), dtype=float)
                left_cdf_values = (
                    np.asarray(frozen_model.cdf(sample - 1.0), dtype=float)
                    if data_type == "discrete"
                    else None
                )
                raw_analysis = compute_ks_analysis(
                    sample,
                    cdf_values,
                    left_cdf_values=left_cdf_values,
                )
                fields = extract_ks_fields(raw_analysis)
                if fields is not None and fields["d_ks"] < best_distance:
                    best_distance = fields["d_ks"]
                    best_analysis = raw_analysis
                    best_label = label.split(". ", 1)[-1].split(",", 1)[0].strip()
            except (ValueError, TypeError, KeyError, IndexError, FloatingPointError) as error:
                warnings.warn(
                    f"Unable to annotate KS distance for {label}: {error}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        if best_analysis is not None:
            mark_ks_distance(
                axis,
                best_analysis,
                distribution_name=f"Closest by KS · {best_label}",
            )
            closest_ks = best_analysis

    style_axis(
        axis,
        title="Cumulative Distribution Function (CDF)",
        xlabel=f"Observed values of {feature_name}",
        ylabel="Cumulative probability F(x)",
    )
    axis.set_ylim(-0.02, 1.02)
    axis.legend(
        fontsize=10.0,
        frameon=True,
        framealpha=0.94,
        facecolor="#FFFFFF",
        edgecolor=GRID_COLOR,
        borderpad=0.5,
        labelspacing=0.35,
    )
    return closest_ks


def _write_parameters_markdown(
    output_path: Path,
    feature_name: str,
    fitted_attempts: list[dict[str, Any]],
    ranked_lookup: dict[tuple[str, str], dict[str, Any]],
    missing_families: Sequence[str],
    failed_attempts: list[dict[str, Any]],
) -> None:
    lines: list[str] = [f"# Selected Distributions — {format_cell(feature_name)}", ""]
    for attempt in fitted_attempts:
        ranked_fit = ranked_lookup.get((str(attempt["family"]), str(attempt.get("method", ""))))
        lines.extend(
            [
                f"## {attempt.get('name', attempt['family'])} (`{attempt['family']}`)",
                "",
                "| Parameter | Value | Status | Search Bounds | Statistical Meaning |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for param_item in describe_model_parameters(
            attempt.get("parameters"),
            attempt.get("parameter_bounds") or attempt.get("bounds"),
            attempt["family"],
        ):
            if param_item["lower_bound"] is not None and param_item["upper_bound"] is not None:
                bounds_cell = (
                    f"[{format_cell(param_item['lower_bound'])}; "
                    f"{format_cell(param_item['upper_bound'])}]"
                )
            else:
                bounds_cell = "—"
            lines.append(
                f"| `{param_item['name']}` | {format_cell(param_item['value'])} | "
                f"{param_item['status']} | {bounds_cell} | "
                f"{format_cell(param_item['meaning'])} |"
            )
        lines.extend(["", "| Metric | Value | Direction | Meaning |", "| --- | --- | --- | --- |"])
        for metric_item in describe_model_metrics(attempt, ranked_fit):
            lines.append(
                f"| {metric_item['label']} | {format_cell(metric_item['value'])} | "
                f"{metric_item['direction']} | {format_cell(metric_item['meaning'])} |"
            )
        lines.append("")

    for family_name in missing_families:
        lines.append(f"- `{family_name}`: absent from the saved result file; skipped.")
    for attempt in failed_attempts:
        lines.append(f"- `{attempt['family']}`: {format_cell(attempt.get('reason'))}")
    lines.extend(
        [
            "",
            "Delta values and Akaike weights are relative only to the distributions evaluated "
            "in this comparison.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def plot_distributions(
    observations: Any,
    feature_name: str,
    comparison_or_type: dict[str, Any] | str,
    attempts_or_families: Sequence[Any],
    destination: str | Path | None = None,
    image_format: str = "png",
    missing: Sequence[str] = (),
    mark_ks: bool = True,
    *,
    dataset_path: str | Path | None = None,
    file_name: str | None = None,
    results_dir: str | Path | None = None,
    separator: str | None = None,
    decimal: str = ".",
) -> dict[str, Any]:
    """Generate pdf, cdf, pdf_cdf, parameters.md, and plot.json for selected distributions."""
    if image_format not in {"png", "pdf", "svg"}:
        raise ValueError("Invalid image format; use 'png', 'pdf', or 'svg'.")
    if not isinstance(attempts_or_families, Sequence) or isinstance(
        attempts_or_families, (str, bytes)
    ):
        raise ValueError(
            "Provide a sequence of up to 10 family identifiers or pre-fitted attempt mappings."
        )

    resolved_dataset: Path | None = None
    if isinstance(observations, (str, Path)):
        resolved_dataset = resolve_dataset_input(observations, file_name=file_name)
        _profile, read_columns = read_dataset(
            resolved_dataset, separator=separator, decimal=decimal
        )
        if feature_name not in read_columns:
            raise ValueError(f"Column '{feature_name}' was not found in the CSV header.")
        column_data = read_columns[feature_name]
        if column_data["missing"] or column_data["non_numeric"] or column_data["non_finite"]:
            raise ValueError(
                f"Column '{feature_name}' contains missing, non-numeric, or non-finite values; "
                "rows are never dropped silently."
            )
        observation_values = column_data["values"]
    else:
        observation_values = observations
        if dataset_path is not None:
            resolved_dataset = resolve_dataset_input(dataset_path, file_name=file_name)

    raw_sample = np.asarray(observation_values, dtype=float)
    if raw_sample.size == 0:
        raise ValueError("Provide non-empty finite numeric observations for plotting.")
    if not np.all(np.isfinite(raw_sample)):
        raise ValueError("Observations for plotting must all be finite numeric values.")
    sample = np.sort(raw_sample)

    requested_destination = results_dir if results_dir is not None else destination
    if requested_destination is not None:
        if isinstance(requested_destination, str) and not requested_destination.strip():
            raise ValueError("Provide a valid path for the results directory.")
        effective_destination = Path(requested_destination)
    elif resolved_dataset is not None:
        effective_destination = resolve_results_directory(resolved_dataset, None)
    else:
        effective_destination = Path.cwd() / f"fit_results_{normalize_dataset_name(feature_name)}"

    if isinstance(comparison_or_type, str):
        if comparison_or_type not in {"continuous", "discrete"}:
            raise ValueError("When specifying a data type string, use 'continuous' or 'discrete'.")
        requested_families = list(attempts_or_families)
        if not requested_families or not all(
            isinstance(family_item, str) for family_item in requested_families
        ):
            raise ValueError(
                "Provide at least one explicit distribution family identifier for plotting."
            )
        if "all" in requested_families:
            raise ValueError(
                "Provide explicit distribution family identifiers; 'all' is not accepted in "
                "selective plotting."
            )
        if len(requested_families) > MAX_FAMILIES:
            raise ValueError(f"Select at most {MAX_FAMILIES} distribution families per plot.")

        from fitcdf.comparison import compare_distributions

        comparison = compare_distributions(
            observation_values,
            data_type=comparison_or_type,
            families=requested_families,
        )
        attempts = list(comparison.get("attempts", []))
        fallback_data_type = comparison_or_type
    elif isinstance(comparison_or_type, dict):
        if len(attempts_or_families) > MAX_FAMILIES:
            raise ValueError(f"Select at most {MAX_FAMILIES} distribution families per plot.")
        comparison = comparison_or_type
        attempts = list(attempts_or_families)
        fallback_data_type = str(comparison.get("data_type", "continuous"))
        if fallback_data_type not in {"continuous", "discrete"}:
            fallback_data_type = "continuous"
    else:
        raise ValueError(
            "comparison_or_type must be a comparison dictionary or 'continuous'/'discrete'."
        )

    ranked_lookup: dict[tuple[str, str], dict[str, Any]] = {
        (str(fit["family"]), str(fit.get("method", group.get("method", "")))): fit
        for group in comparison.get("rankings", [])
        for fit in group.get("fits", [])
    }
    fitted_attempts = [
        attempt
        for attempt in attempts
        if attempt.get("status") == "fitted" and attempt.get("parameters")
    ]
    failed_attempts = [attempt for attempt in attempts if attempt not in fitted_attempts]
    fitted_attempts.sort(
        key=lambda attempt: (
            attempt.get("aic") is None,
            float(attempt.get("aic") or 0.0),
            str(attempt["family"]),
        )
    )

    data_type = (
        str(fitted_attempts[0].get("data_type", fallback_data_type))
        if fitted_attempts
        else fallback_data_type
    )
    margin = 0.05 * max(float(sample[-1] - sample[0]), 1e-9)
    grid_points = np.linspace(float(sample[0]) - margin, float(sample[-1]) + margin, 600)

    from fitcdf.diagnostics import freeze_distribution

    curves: list[tuple[str, Any, str, Any]] = []
    for position, attempt in enumerate(fitted_attempts, start=1):
        frozen_model = freeze_distribution(attempt["family"], attempt["parameters"])
        curves.append(
            (
                _curve_label(position, attempt, ranked_lookup),
                frozen_model,
                MODEL_PALETTE[(position - 1) % len(MODEL_PALETTE)],
                LINE_STYLES[(position - 1) % len(LINE_STYLES)],
            )
        )

    output_dir = (
        effective_destination
        / f"plot-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}-{uuid4().hex[:8]}"
        / safe_name(feature_name)
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    subtitle = f"Feature: {feature_name}  —  {summarize_header(sample)}"
    files: dict[str, str] = {}
    closest_ks_analysis: dict[str, Any] | None = None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for panel_key, width, title in (
            ("pdf", 11.5, "Observed Data and Selected Distribution Densities"),
            ("cdf", 11.5, "Empirical CDF and Selected Distribution CDFs"),
            ("pdf_cdf", 16.5, "Observed Data with PDF and CDF of Selected Distributions"),
        ):
            figure = configure_figure(width, 6.8, title, subtitle)
            if panel_key == "pdf_cdf":
                pdf_axis, cdf_axis = figure.subplots(1, 2)
                _draw_pdf_panel(pdf_axis, sample, data_type, curves, grid_points, feature_name)
                closest_ks_analysis = _draw_cdf_panel(
                    cdf_axis,
                    sample,
                    curves,
                    grid_points,
                    feature_name,
                    data_type=data_type,
                    mark_ks=mark_ks,
                )
            elif panel_key == "pdf":
                _draw_pdf_panel(
                    figure.subplots(), sample, data_type, curves, grid_points, feature_name
                )
            else:
                closest_ks_analysis = _draw_cdf_panel(
                    figure.subplots(),
                    sample,
                    curves,
                    grid_points,
                    feature_name,
                    data_type=data_type,
                    mark_ks=mark_ks,
                )
            image_path = output_dir / f"{panel_key}.{image_format}"
            figure.savefig(image_path, dpi=200, facecolor="#FFFFFF")
            figure.clear()
            files[panel_key] = str(image_path.resolve())

    parameters_path = output_dir / "parameters.md"
    _write_parameters_markdown(
        parameters_path,
        feature_name,
        fitted_attempts,
        ranked_lookup,
        missing,
        failed_attempts,
    )
    files["parameters"] = str(parameters_path.resolve())

    plot_summary: dict[str, Any] = {
        "schema_version": "2.0",
        "feature": feature_name,
        "sample_size": int(len(sample)),
        "data_type": data_type,
        "distributions": [
            {
                "family": attempt["family"],
                "name": attempt.get("name", attempt["family"]),
                "parameters": describe_model_parameters(
                    attempt.get("parameters"),
                    attempt.get("parameter_bounds") or attempt.get("bounds"),
                    attempt["family"],
                ),
                "metrics": describe_model_metrics(
                    attempt,
                    ranked_lookup.get((str(attempt["family"]), str(attempt.get("method", "")))),
                ),
            }
            for attempt in fitted_attempts
        ],
        "missing": list(missing),
        "failed": [
            {"family": attempt["family"], "reason": attempt.get("reason")}
            for attempt in failed_attempts
        ],
        "files": files,
    }
    if closest_ks_analysis is not None:
        plot_summary["ks_analysis"] = closest_ks_analysis

    plot_json_path = output_dir / "plot.json"
    plot_json_path.write_text(
        json.dumps(plot_summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    files["plot"] = str(plot_json_path.resolve())

    return {
        "success": True,
        "directory": str(output_dir.resolve()),
        "files": files,
        "plotted": fitted_attempts,
        "failed": failed_attempts,
        "ks_analysis": closest_ks_analysis,
    }
