"""Publication-grade reports, CSV exports, and diagnostic plots per analyzed feature."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import tempfile
import unicodedata
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from fitcdf.semantics import describe_model_metrics, describe_model_parameters

__all__ = [
    "save_reports",
    "generate_results_csv",
    "draw_sample",
    "mark_ks_distance",
    "safe_name",
    "style_axis",
    "configure_figure",
    "summarize_header",
    "MODEL_PALETTE",
    "LINE_STYLES",
]

MODEL_PALETTE: tuple[str, ...] = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#882255",
    "#117733",
    "#999933",
    "#44AA99",
)
LINE_STYLES: tuple[Any, ...] = ("-", "--", "-.", ":", (0, (5, 1.5)))
INK_COLOR = "#18181B"
SUBTITLE_COLOR = "#52525B"
GRID_COLOR = "#E4E4E7"
SAMPLE_COLOR = "#94A3B8"
SAMPLE_EDGE_COLOR = "#334155"

METHOD_LABELS: dict[str, str] = {
    "mle": "Maximum Likelihood (MLE)",
    "moments": "Method of Moments",
    "quantiles": "Quantile Matching",
    "distance": "Minimum Distance",
    "spacings": "Maximum Product of Spacings",
}

METRIC_LABELS: dict[str, str] = {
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

CSV_COLUMNS: tuple[str, ...] = (
    "rank",
    "distribution_name",
    "family",
    "data_type",
    "method",
    "status",
    "eligible",
    "criterion",
    "score",
    "delta",
    "akaike_weight",
    "log_likelihood",
    "parameter_count",
    "aic",
    "aicc",
    "bic",
    "ks",
    "cvm",
    "ad",
    "chi2",
    "evaluations",
    "duration_seconds",
    "parameters",
    "reason",
    "evaluated_metrics",
    "missing_metrics",
    "mean_rank",
    "first_place_count",
)


def safe_name(name: str) -> str:
    """Build a collision-resistant filesystem-safe identifier with SHA-256 suffix."""
    normalized = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    base = re.sub(r"[^a-zA-Z0-9_-]+", "-", normalized).strip("-_")[:64] or "feature"
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]
    return f"{base}-{digest}"


def format_cell(value: Any) -> str:
    """Format a scalar value safely for Markdown table cells."""
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "N/A"
        return f"{value:.8g}"
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _format_number(value: Any, decimals: int = 6) -> str:
    if value is None or isinstance(value, bool):
        return "N/A"
    if isinstance(value, (int, float)):
        numeric = float(value)
        if not math.isfinite(numeric):
            return "non-finite"
        return f"{numeric:.{decimals}g}"
    return str(value)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _extract_diagnostic_stat(diagnostics: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        entry = diagnostics.get(key)
        if isinstance(entry, dict):
            statistic = entry.get("statistic")
            if isinstance(statistic, (int, float)) and not isinstance(statistic, bool):
                numeric = float(statistic)
                if math.isfinite(numeric):
                    return numeric
    return None


def extract_ks_fields(ks_analysis: dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalize Kolmogorov-Smirnov analysis fields across diagnostic payload variants."""
    if not isinstance(ks_analysis, dict) or not ks_analysis:
        return None
    raw_d_ks = ks_analysis.get("statistic", ks_analysis.get("d_ks"))
    raw_critical_x = next(
        (
            ks_analysis[key]
            for key in (
                "x_max",
                "critical_x",
                "critical_point_x",
                "critical_point",
                "critical_value",
            )
            if key in ks_analysis and ks_analysis[key] is not None
        ),
        None,
    )
    raw_empirical = next(
        (
            ks_analysis[key]
            for key in (
                "empirical_cdf_at_max",
                "critical_empirical",
                "empirical_critical",
                "empirical_cdf",
                "empirical_at_critical",
            )
            if key in ks_analysis and ks_analysis[key] is not None
        ),
        None,
    )
    raw_theoretical = next(
        (
            ks_analysis[key]
            for key in (
                "theoretical_cdf_at_max",
                "critical_theoretical",
                "theoretical_critical",
                "theoretical_cdf",
                "theoretical_at_critical",
            )
            if key in ks_analysis and ks_analysis[key] is not None
        ),
        None,
    )
    if (
        raw_d_ks is None
        or raw_critical_x is None
        or raw_empirical is None
        or raw_theoretical is None
    ):
        return None
    d_ks = float(raw_d_ks)
    critical_x = float(raw_critical_x)
    critical_empirical = float(raw_empirical)
    critical_theoretical = float(raw_theoretical)
    if not all(
        math.isfinite(metric)
        for metric in (d_ks, critical_x, critical_empirical, critical_theoretical)
    ):
        return None
    raw_signed = next(
        (
            ks_analysis[key]
            for key in ("signed_deviation", "signed_difference", "signed_diff")
            if key in ks_analysis and ks_analysis[key] is not None
        ),
        critical_empirical - critical_theoretical,
    )
    signed_deviation = float(raw_signed)
    step_side = str(ks_analysis.get("step_side", ks_analysis.get("side", "upper")))
    direction = str(
        ks_analysis.get(
            "direction",
            "empirical_above" if signed_deviation >= 0.0 else "theoretical_above",
        )
    )
    return {
        "d_ks": d_ks,
        "critical_x": critical_x,
        "critical_empirical": critical_empirical,
        "critical_theoretical": critical_theoretical,
        "signed_deviation": signed_deviation,
        "step_side": step_side,
        "direction": direction,
    }


def format_decision_criterion(criterion: dict[str, Any]) -> str:
    """Format a structured decision-criterion entry into objective technical English."""
    code = str(criterion.get("code") or "check")
    evidence_block = criterion.get("evidence")
    evidence_map = evidence_block if isinstance(evidence_block, dict) else {}

    def lookup(key: str) -> Any:
        if key in criterion and criterion[key] is not None:
            return criterion[key]
        return evidence_map.get(key)

    if code == "parameter_bounds":
        bounds = lookup("bounds")
        if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
            bounds_text = f"[{_format_number(bounds[0])}; {_format_number(bounds[1])}]"
        else:
            bounds_text = "N/A"
        evidence_text = (
            f"{lookup('parameter')} = {_format_number(lookup('value'))}; "
            f"search bounds {bounds_text}; "
            f"distance {_format_number(lookup('distance'))} <= "
            f"tolerance {_format_number(lookup('tolerance'))}."
        )
    elif code == "domain_support":
        evidence_text = (
            f"Endpoint {lookup('endpoint')} ({lookup('nature') or 'unknown'}): "
            f"observed {_format_number(lookup('observed'))}; "
            f"boundary {_format_number(lookup('boundary'))}; "
            f"distance {_format_number(lookup('distance'))} <= "
            f"tolerance {_format_number(lookup('tolerance'))}."
        )
    elif code == "integer_support":
        evidence_text = (
            f"{lookup('fractional_observations')} of {lookup('sample_size')} observations "
            f"are fractional; allowed threshold: {lookup('threshold')}."
        )
    elif code == "finite_log_likelihood":
        criterion_label = str(lookup("criterion") or "log-likelihood").upper()
        evidence_text = (
            f"{criterion_label} unavailable or non-finite; "
            f"sample size = {lookup('sample_size')}; "
            f"free parameters = {lookup('free_parameter_count')}."
        )
    elif code == "singular_density":
        evidence_text = (
            f"Maximum log-density difference {_format_number(lookup('max_log_difference'))} > "
            f"threshold {_format_number(lookup('log_threshold'))}; "
            f"affected observations = {lookup('affected_observations')}; "
            f"offset = {_format_number(lookup('offset'))}."
        )
    elif code == "tail_information":
        evidence_text = (
            f"Core-to-tail transition {_format_number(lookup('transition'))}; "
            f"sample range [{_format_number(lookup('minimum'))}, "
            f"{_format_number(lookup('maximum'))}]."
        )
    elif code == "optimizer_convergence":
        optimizer_message = str(lookup("optimizer_message") or "").strip()
        suffix = f" {optimizer_message}" if optimizer_message else ""
        evidence_text = (
            f"Optimizer did not confirm convergence; evaluations = {lookup('evaluations')}; "
            f"requested budget = {lookup('requested_budget')}.{suffix}"
        )
    else:
        message = criterion.get("message")
        if message:
            evidence_text = str(message)
        elif isinstance(evidence_block, str) and evidence_block:
            evidence_text = evidence_block
        elif evidence_map:
            evidence_text = ", ".join(
                f"{item_key}={_format_number(item_val)}"
                for item_key, item_val in evidence_map.items()
            )
        else:
            evidence_text = "No additional evidence recorded."

    rule_text = str(criterion.get("rule") or "No rule description recorded.")
    consequence = ""
    if "blocking" in criterion:
        consequence = (
            " Recommendation suspended by this check."
            if criterion["blocking"]
            else " Advisory note: does not exclude the model from comparison."
        )
    return f"[{code}] {evidence_text} Rule: {rule_text}{consequence}"


def style_axis(
    axis: Any,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
) -> None:
    """Apply clean publication styling to a Matplotlib axis without top or right spines."""
    axis.set_facecolor("#FFFFFF")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color("#3F3F46")
    axis.spines["bottom"].set_color("#3F3F46")
    axis.spines["left"].set_linewidth(0.8)
    axis.spines["bottom"].set_linewidth(0.8)
    axis.tick_params(colors="#27272A", labelsize=10.5)
    axis.grid(True, linestyle="--", linewidth=0.5, color=GRID_COLOR, alpha=0.85, zorder=0)
    if title:
        axis.set_title(title, fontsize=12, fontweight="bold", color=INK_COLOR, loc="left", pad=10)
    if xlabel:
        axis.set_xlabel(xlabel, fontsize=11, color="#27272A")
    if ylabel:
        axis.set_ylabel(ylabel, fontsize=11, color="#27272A")


def summarize_header(sample: np.ndarray) -> str:
    """Build the single-line descriptive statistics header displayed on diagnostic plots."""
    values = np.asarray(sample, dtype=float)
    mean_value = float(np.mean(values))
    std_value = float(np.std(values))
    quartile_25, median_value, quartile_75 = (
        float(quantile_val) for quantile_val in np.quantile(values, [0.25, 0.5, 0.75])
    )
    iqr_value = quartile_75 - quartile_25
    centered = values - mean_value
    skewness_value = float(np.mean(centered**3) / (std_value**3)) if std_value > 0 else 0.0
    excess_kurtosis = float(np.mean(centered**4) / (std_value**4) - 3.0) if std_value > 0 else 0.0
    return (
        f"n = {len(values)} | mean = {mean_value:.4g} (SD = {std_value:.4g}) | "
        f"median = {median_value:.4g} (IQR = {iqr_value:.4g}) | "
        f"skewness = {skewness_value:.3g} | excess kurtosis = {excess_kurtosis:.3g}"
    )


def configure_figure(width: float, height: float, suptitle: str, subtitle: str) -> Any:
    """Create a 200-DPI Agg-backed Matplotlib Figure with consistent publication layout."""
    if "MPLCONFIGDIR" not in os.environ:
        user_tag = str(os.getuid()) if hasattr(os, "getuid") else "user"
        cache_dir = Path(tempfile.gettempdir()) / f"fitcdf-matplotlib-{user_tag}"
        cache_dir.mkdir(mode=0o700, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(cache_dir)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(width, height), dpi=200, facecolor="#FFFFFF", layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(
        f"{suptitle}\n{subtitle}",
        fontsize=12.5,
        fontweight="bold",
        color=INK_COLOR,
        x=0.01,
        ha="left",
    )
    return figure


def _freedman_diaconis_bins(observations: np.ndarray) -> int | str:
    """Compute Freedman-Diaconis bin count with a bounded fallback for degenerate spreads."""
    sample_size = len(observations)
    if sample_size < 2:
        return "auto"
    quartile_25, quartile_75 = np.quantile(observations, [0.25, 0.75])
    iqr_value = float(quartile_75 - quartile_25)
    value_span = float(np.max(observations) - np.min(observations))
    if iqr_value <= 0.0 or value_span <= 0.0:
        return "auto"
    bin_width = 2.0 * iqr_value / (sample_size ** (1.0 / 3.0))
    if bin_width <= 0.0 or not math.isfinite(bin_width):
        return "auto"
    estimated_bins = int(math.ceil(value_span / bin_width))
    return max(5, min(estimated_bins, 120))


def draw_sample(axis: Any, observations: np.ndarray, data_type: str) -> None:
    """Render empirical density (Freedman-Diaconis histogram) or empirical PMF on an axis."""
    style_axis(axis)
    sample = np.asarray(observations, dtype=float)
    if data_type == "discrete":
        unique_values, counts = np.unique(sample, return_counts=True)
        empirical_mass = counts / len(sample)
        axis.bar(
            unique_values,
            empirical_mass,
            width=0.55,
            alpha=0.45,
            color=SAMPLE_COLOR,
            edgecolor=SAMPLE_EDGE_COLOR,
            linewidth=0.8,
            label="Empirical PMF P(X = x)",
            zorder=2,
        )
        axis.plot(
            unique_values,
            empirical_mass,
            color=INK_COLOR,
            marker="o",
            linewidth=1.2,
            label="Empirical probability mass",
        )
        axis.set_ylabel("Probability mass P(X = x)")
    else:
        bins = _freedman_diaconis_bins(sample)
        densities, bin_edges = np.histogram(sample, bins=bins, density=True)
        axis.step(
            bin_edges,
            np.r_[densities, densities[-1]],
            where="post",
            color=INK_COLOR,
            linewidth=1.3,
            label="Empirical density outline",
        )
        axis.hist(
            sample,
            bins=bin_edges,
            density=True,
            alpha=0.4,
            color=SAMPLE_COLOR,
            edgecolor=SAMPLE_EDGE_COLOR,
            linewidth=0.6,
            label="Empirical histogram (Freedman-Diaconis)",
            zorder=2,
        )
        axis.set_ylabel("Density f(x)")


def mark_ks_distance(
    axis: Any,
    ks_analysis: dict[str, Any] | None,
    distribution_name: str = "model",
    color: str = "#DC2626",
) -> None:
    """Draw the vertical maximum Kolmogorov-Smirnov distance segment and annotation on a CDF."""
    fields = extract_ks_fields(ks_analysis)
    if fields is None:
        return
    critical_x = fields["critical_x"]
    y_lower = min(fields["critical_empirical"], fields["critical_theoretical"])
    y_upper = max(fields["critical_empirical"], fields["critical_theoretical"])
    d_ks = fields["d_ks"]

    axis.plot(
        [critical_x, critical_x],
        [y_lower, y_upper],
        color=color,
        linewidth=2.2,
        solid_capstyle="round",
        marker="_",
        markersize=9,
        markeredgewidth=2.0,
        label=f"Max KS distance D_KS = {d_ks:.4f} ({distribution_name})",
        zorder=6,
    )
    axis.plot(
        [critical_x, critical_x],
        [y_lower, y_upper],
        "o",
        color=color,
        markersize=4.0,
        zorder=7,
    )

    y_midpoint = 0.5 * (y_lower + y_upper)
    callout_text = f"Max KS distance\nD_KS = {d_ks:.4f}\nat x = {critical_x:.4g}"
    axis.text(
        critical_x,
        y_midpoint,
        f"  {callout_text}",
        fontsize=7.5,
        color="#7F1D1D",
        verticalalignment="center",
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "#FEF2F2",
            "edgecolor": color,
            "alpha": 0.9,
            "linewidth": 0.8,
        },
        zorder=8,
    )


def _resolve_fit_score(fit: dict[str, Any], criterion: str) -> float | None:
    """Resolve the active ranking score for a single metric or rank-based consensus."""
    raw_score = fit.get("score")
    if raw_score is None:
        raw_score = fit.get("mean_rank") if criterion == "consensus" else fit.get(criterion)
    if raw_score is None and criterion in {"ks", "cvm", "ad", "chi_square"}:
        diagnostics = fit.get("diagnostics") or {}
        if criterion == "chi_square":
            raw_score = _extract_diagnostic_stat(diagnostics, "chi_square", "chi2")
        else:
            raw_score = _extract_diagnostic_stat(diagnostics, criterion)
    if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
        numeric = float(raw_score)
        if math.isfinite(numeric):
            return numeric
    return None


def _model_legend_label(
    position: int,
    fit: dict[str, Any],
    criterion: str,
    best_score: float | None,
    group_method: str,
) -> str:
    method_name = fit.get("method", group_method)
    score = _resolve_fit_score(fit, criterion)
    if criterion == "consensus":
        evaluated_count = fit.get("evaluated_metric_count")
        expected_count = fit.get("expected_metric_count")
        coverage_text = (
            f" ({evaluated_count}/{expected_count})"
            if isinstance(evaluated_count, int) and isinstance(expected_count, int)
            else ""
        )
        if score is not None:
            return (
                f"#{position} {fit['family']} ({method_name}, mean rank={score:.2f}{coverage_text})"
            )
        return f"#{position} {fit['family']} ({method_name}{coverage_text})"

    if score is not None and best_score is not None:
        delta_value = score - best_score
        delta_formatted = (
            f"{delta_value:.4f}" if criterion in {"ks", "cvm", "ad"} else f"{delta_value:.2f}"
        )
        delta_text = f", Δ{criterion.upper()}={delta_formatted}"
    else:
        delta_text = ""
    weight = fit.get("akaike_weight") if criterion == "aic" else None
    weight_text = (
        f", w={100.0 * weight:.1f}%"
        if isinstance(weight, (int, float)) and not isinstance(weight, bool)
        else ""
    )
    return f"#{position} {fit['family']} ({method_name}{delta_text}{weight_text})"


def _freeze_model(family: str, parameters: dict[str, Any]) -> Any:
    from fitcdf.diagnostics import freeze_distribution

    return freeze_distribution(family, parameters)


def generate_plots(
    feature_dir: str | Path,
    feature_name: str,
    observations: Any,
    comparison: dict[str, Any],
) -> dict[str, str]:
    """Generate all 9 publication-grade diagnostic PNG plots (200 DPI, Okabe-Ito)."""
    output_dir = Path(feature_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_sample = np.asarray(observations, dtype=float)
    sorted_sample = np.sort(raw_sample)
    sample_size = len(sorted_sample)
    plotting_probs = (np.arange(sample_size) + 0.5) / sample_size
    evaluation_grid = np.linspace(float(sorted_sample[0]), float(sorted_sample[-1]), 500)
    subtitle = f"Feature: {feature_name}  —  {summarize_header(sorted_sample)}"
    dkw_band = min(1.0, math.sqrt(math.log(2.0 / 0.05) / (2.0 * sample_size)))

    rankings = list(comparison.get("rankings", []))
    data_types = sorted({group.get("data_type", "continuous") for group in rankings}) or [
        "continuous"
    ]

    # 1. Density / Probability Mass Function with marginal rug plot and mean/median references
    density_figure = configure_figure(
        13.0,
        7.0,
        "Parametric Density / Probability Mass Fit",
        subtitle,
    )
    density_axes = density_figure.subplots(1, len(data_types), squeeze=False)
    axis_by_type = dict(zip(data_types, density_axes.flat, strict=False))
    sample_mean = float(np.mean(sorted_sample))
    sample_median = float(np.median(sorted_sample))
    for regime_type, density_axis in axis_by_type.items():
        draw_sample(density_axis, sorted_sample, regime_type)
        style_axis(
            density_axis,
            title=f"{regime_type.capitalize()} Regime",
            xlabel=f"Observed values of {feature_name}",
            ylabel="Probability mass P(X = x)" if regime_type == "discrete" else "Density f(x)",
        )
        density_axis.axvline(
            sample_mean,
            color="#1E293B",
            linestyle=":",
            linewidth=1.0,
            label=f"Mean ({sample_mean:.4g})",
        )
        density_axis.axvline(
            sample_median,
            color="#475569",
            linestyle="--",
            linewidth=1.0,
            label=f"Median ({sample_median:.4g})",
        )
        if regime_type == "continuous":
            rug_points = (
                sorted_sample
                if sample_size <= 300
                else np.quantile(sorted_sample, np.linspace(0.0, 1.0, 300))
            )
            density_axis.plot(
                rug_points,
                np.zeros_like(rug_points),
                "|",
                color="#0F172A",
                alpha=0.35,
                markersize=6,
                markeredgewidth=0.7,
                label="Marginal rug",
            )

    # 2. Cumulative Distribution Function (ECDF + 95% DKW band) and residual panel F_n(x) - F(x)
    cumulative_figure = configure_figure(
        13.0,
        8.0,
        "Empirical Cumulative Distribution (ECDF) and Residual Deviation",
        subtitle,
    )
    cumulative_grid = cumulative_figure.add_gridspec(2, 1, height_ratios=[2.4, 1.0])
    cdf_axis = cumulative_figure.add_subplot(cumulative_grid[0])
    cdf_residual_axis = cumulative_figure.add_subplot(cumulative_grid[1], sharex=cdf_axis)
    unique_values, counts = np.unique(sorted_sample, return_counts=True)
    empirical_cdf = np.cumsum(counts) / sample_size
    cdf_axis.fill_between(
        unique_values,
        np.clip(empirical_cdf - dkw_band, 0.0, 1.0),
        np.clip(empirical_cdf + dkw_band, 0.0, 1.0),
        step="post",
        color="#E2E8F0",
        alpha=0.7,
        label=f"95% DKW simultaneous band (±{dkw_band:.3f})",
        zorder=1,
    )
    cdf_axis.step(
        unique_values,
        empirical_cdf,
        where="post",
        color=INK_COLOR,
        linewidth=1.8,
        label="Empirical CDF F_n(x)",
        zorder=4,
    )
    style_axis(cdf_axis, "Global Cumulative Comparison", "", "Cumulative probability F(x)")
    cdf_residual_axis.axhline(0.0, color=INK_COLOR, linewidth=1.0, linestyle="-")
    cdf_residual_axis.axhline(dkw_band, color="#94A3B8", linewidth=0.8, linestyle="--")
    cdf_residual_axis.axhline(-dkw_band, color="#94A3B8", linewidth=0.8, linestyle="--")
    style_axis(
        cdf_residual_axis,
        "Cumulative Probability Residual: F_n(x) - F_hat(x)",
        f"Observed values of {feature_name}",
        "Residual F_n - F_hat",
    )

    # 3. Classic Q-Q + Detrended Worm Plot
    quantiles_figure = configure_figure(
        13.5,
        7.0,
        "Quantile-Quantile (Q-Q) Diagnostic and Detrended Worm Plot",
        subtitle,
    )
    qq_axis, worm_axis = quantiles_figure.subplots(1, 2)
    qq_axis.plot(
        [sorted_sample[0], sorted_sample[-1]],
        [sorted_sample[0], sorted_sample[-1]],
        "--",
        color="#64748B",
        linewidth=1.1,
        label="1:1 identity",
    )
    style_axis(
        qq_axis,
        "Classic Q-Q Plot",
        "Theoretical quantile F^-1(p)",
        "Observed sample quantile",
    )
    worm_axis.axhline(0.0, color="#64748B", linestyle="--", linewidth=1.1)
    style_axis(
        worm_axis,
        "Detrended Worm Plot (Vertical Deviation)",
        "Theoretical quantile F^-1(p)",
        "Observed - Theoretical",
    )

    # 4. Classic P-P + Detrended P-P
    probabilities_figure = configure_figure(
        13.5,
        7.0,
        "Probability-Probability (P-P) Diagnostic and Deviation Profile",
        subtitle,
    )
    pp_axis, pp_residual_axis = probabilities_figure.subplots(1, 2)
    pp_axis.plot([0.0, 1.0], [0.0, 1.0], "--", color="#64748B", linewidth=1.1, label="1:1 identity")
    pp_axis.fill_between(
        [0.0, 1.0],
        np.clip(np.array([0.0, 1.0]) - dkw_band, 0.0, 1.0),
        np.clip(np.array([0.0, 1.0]) + dkw_band, 0.0, 1.0),
        color="#F1F5F9",
        alpha=0.8,
        label="95% DKW band",
    )
    style_axis(
        pp_axis,
        "Classic P-P Plot",
        "Theoretical probability F_hat(x)",
        "Empirical probability (rank - 0.5) / n",
    )
    pp_residual_axis.axhline(0.0, color="#64748B", linestyle="--", linewidth=1.1)
    pp_residual_axis.axhline(dkw_band, color="#CBD5E1", linestyle=":", linewidth=0.9)
    pp_residual_axis.axhline(-dkw_band, color="#CBD5E1", linestyle=":", linewidth=0.9)
    style_axis(
        pp_residual_axis,
        "Detrended P-P Deviation",
        "Empirical probability p_i",
        "Empirical - Theoretical",
    )

    # 5. Log-Scale Survival Function S(x) = P(X > x)
    survival_figure = configure_figure(
        13.0,
        7.0,
        "Log-Scale Survival Function S(x) — Right-Tail Behavior",
        subtitle,
    )
    survival_axis = survival_figure.subplots()
    hazen_survival = (sample_size - np.cumsum(counts) + 0.5) / (sample_size + 1.0)
    survival_axis.step(
        unique_values,
        hazen_survival,
        where="post",
        color=INK_COLOR,
        linewidth=1.8,
        label="Empirical survival S_n(x) (Hazen)",
        zorder=4,
    )
    survival_axis.set_yscale("log")
    for tail_prob, tail_label in ((0.10, "P90"), (0.05, "P95"), (0.01, "P99")):
        if sample_size * tail_prob >= 1.0:
            survival_axis.axhline(tail_prob, color="#CBD5E1", linestyle=":", linewidth=0.8)
            survival_axis.text(
                float(sorted_sample[0]),
                tail_prob * 1.12,
                f"{tail_label} (S={tail_prob:.2f})",
                fontsize=7.5,
                color=SUBTITLE_COLOR,
            )
    style_axis(
        survival_axis,
        "Asymptotic Right-Tail Decay",
        f"Observed values of {feature_name}",
        "Exceedance probability P(X > x) [log]",
    )

    # Subsample quantiles for readability on large samples
    qq_indices = (
        np.arange(sample_size)
        if sample_size <= 400
        else np.unique(np.linspace(0, sample_size - 1, 400, dtype=int))
    )
    qq_sample = sorted_sample[qq_indices]
    qq_probs = plotting_probs[qq_indices]
    qq_empirical = (qq_indices + 1.0) / sample_size

    attempt_lookup = {
        (attempt["family"], attempt.get("method", ""), attempt.get("data_type", "continuous")): (
            attempt
        )
        for attempt in comparison.get("attempts", [])
    }

    smallest_ks = float("inf")
    ks_highlight: tuple[dict[str, Any], str] | None = None
    for group in rankings:
        top_fits = group.get("fits", [])[:5]
        criterion = group.get("criterion", "aic")
        best_score = _resolve_fit_score(top_fits[0], criterion) if top_fits else None
        group_method = group.get("method", "mle")
        group_type = group.get("data_type", "continuous")
        for position, fit in enumerate(top_fits, start=1):
            color = MODEL_PALETTE[(position - 1) % len(MODEL_PALETTE)]
            line_style = LINE_STYLES[(position - 1) % len(LINE_STYLES)]
            legend_label = _model_legend_label(position, fit, criterion, best_score, group_method)
            parameters = fit.get("parameters") or {}
            try:
                frozen_model = _freeze_model(fit["family"], parameters)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    fit_type = fit.get("data_type", group_type)
                    target_axis = axis_by_type.get(fit_type, next(iter(axis_by_type.values())))
                    if fit_type == "discrete":
                        discrete_grid = np.unique(np.rint(evaluation_grid))
                        target_axis.plot(
                            discrete_grid,
                            frozen_model.pmf(discrete_grid),
                            marker="o",
                            markersize=4,
                            linestyle=line_style,
                            color=color,
                            linewidth=1.5,
                            label=legend_label,
                            zorder=3 + (5 - position),
                        )
                    else:
                        target_axis.plot(
                            evaluation_grid,
                            frozen_model.pdf(evaluation_grid),
                            linestyle=line_style,
                            color=color,
                            linewidth=1.8,
                            label=legend_label,
                            zorder=3 + (5 - position),
                        )

                    cdf_grid = frozen_model.cdf(evaluation_grid)
                    sf_grid = np.maximum(frozen_model.sf(evaluation_grid), 1e-12)
                    theoretical_quantiles = frozen_model.ppf(qq_probs)
                    sample_cdf = frozen_model.cdf(qq_sample)

                    cdf_axis.plot(
                        evaluation_grid,
                        cdf_grid,
                        linestyle=line_style,
                        color=color,
                        linewidth=1.6,
                        label=legend_label,
                    )
                    attempt_record = attempt_lookup.get(
                        (fit["family"], fit.get("method", group_method), fit_type),
                        fit,
                    )
                    ks_raw = (attempt_record.get("diagnostics") or {}).get("ks_analysis")
                    ks_fields = extract_ks_fields(ks_raw)
                    if ks_fields is not None and ks_fields["d_ks"] < smallest_ks:
                        smallest_ks = ks_fields["d_ks"]
                        display_name = fit.get("name", fit["family"])
                        ks_label = f"Closest by KS · {display_name} ({group_method}/{fit_type})"
                        ks_highlight = (ks_fields, ks_label)

                    cdf_residual_axis.plot(
                        qq_sample,
                        qq_empirical - sample_cdf,
                        linestyle=line_style,
                        color=color,
                        linewidth=1.3,
                        label=legend_label,
                    )
                    survival_axis.plot(
                        evaluation_grid,
                        sf_grid,
                        linestyle=line_style,
                        color=color,
                        linewidth=1.6,
                        label=legend_label,
                    )
                    qq_axis.plot(
                        theoretical_quantiles,
                        qq_sample,
                        ".",
                        color=color,
                        markersize=3.5,
                        alpha=0.8,
                        label=legend_label,
                    )
                    worm_axis.plot(
                        theoretical_quantiles,
                        qq_sample - theoretical_quantiles,
                        ".-",
                        color=color,
                        markersize=2.8,
                        linewidth=1.0,
                        alpha=0.85,
                        label=legend_label,
                    )
                    pp_axis.plot(
                        sample_cdf,
                        qq_probs,
                        ".",
                        color=color,
                        markersize=3.5,
                        alpha=0.8,
                        label=legend_label,
                    )
                    pp_residual_axis.plot(
                        qq_probs,
                        qq_probs - sample_cdf,
                        "-",
                        color=color,
                        linewidth=1.3,
                        alpha=0.85,
                        label=legend_label,
                    )
            except (ValueError, FloatingPointError, OverflowError, KeyError):
                continue

    if ks_highlight is not None:
        ks_info, ks_label = ks_highlight
        mark_ks_distance(cdf_axis, ks_info, distribution_name=ks_label)
        critical_x = ks_info["critical_x"]
        signed_dev = ks_info["signed_deviation"]
        cdf_residual_axis.axvline(
            critical_x, color="#DC2626", linestyle=":", linewidth=1.2, zorder=6
        )
        cdf_residual_axis.plot(
            [critical_x], [signed_dev], "o", color="#DC2626", markersize=4.5, zorder=7
        )

    # 6. Model Selection Criteria and Empirical Goodness-of-Fit Comparison
    non_empty_groups = [group for group in rankings if group.get("fits")]
    criteria_height = max(7.0, len(non_empty_groups) * 4.2)
    criteria_figure = configure_figure(
        13.5,
        criteria_height,
        "Model Ranking by Criterion and Empirical Goodness-of-Fit Discrepancies",
        subtitle,
    )
    criteria_axes = criteria_figure.subplots(max(1, len(non_empty_groups)), 2, squeeze=False)
    for row_index, group in enumerate(non_empty_groups):
        left_axis = criteria_axes[row_index, 0]
        right_axis = criteria_axes[row_index, 1]
        top_fits = group["fits"][:5]
        criterion = group["criterion"]
        group_method = group["method"]
        group_type = group["data_type"]
        labels = [f"#{rank_idx} {fit['family']}" for rank_idx, fit in enumerate(top_fits, start=1)]
        scores = [
            resolved if (resolved := _resolve_fit_score(fit, criterion)) is not None else 0.0
            for fit in top_fits
        ]
        bar_colors = [
            MODEL_PALETTE[color_idx % len(MODEL_PALETTE)] for color_idx in range(len(top_fits))
        ]
        bars = left_axis.barh(labels, scores, color=bar_colors, alpha=0.85, height=0.55, zorder=3)
        left_axis.invert_yaxis()
        score_axis_label = (
            "Score (CONSENSUS MEAN RANK) — lower is better"
            if criterion == "consensus"
            else f"Score ({criterion.upper()}) — lower is better"
        )
        style_axis(
            left_axis,
            f"Ranking ({group_method} / {group_type})",
            score_axis_label,
            "",
        )
        min_score = min(scores)
        max_score = max(scores)
        span_floor = (
            0.5
            if criterion == "consensus"
            else (1.0 if criterion in {"aic", "aicc", "bic", "chi_square"} else 1e-3)
        )
        score_span = max(max_score - min_score, abs(min_score) * 0.05, span_floor)
        padding_ratio = 0.55 if criterion == "consensus" else 0.35
        left_axis.set_xlim(min(0.0, min_score), max_score + score_span * padding_ratio)
        for bar_patch, fit, score_value in zip(bars, top_fits, scores, strict=False):
            delta_value = score_value - min_score
            if criterion == "consensus":
                evaluated_count = fit.get("evaluated_metric_count", 0)
                expected_count = fit.get("expected_metric_count", 0)
                first_wins = fit.get("first_place_count", 0)
                bar_annotation = (
                    f"{score_value:.2f} (Δ={delta_value:.2g}, "
                    f"cov={evaluated_count}/{expected_count}, 1st={first_wins})"
                )
            else:
                weight = fit.get("akaike_weight") if criterion == "aic" else None
                weight_suffix = (
                    f" | w={100.0 * weight:.1f}%"
                    if isinstance(weight, (int, float)) and not isinstance(weight, bool)
                    else ""
                )
                bar_annotation = f"{score_value:.4g} (Δ={delta_value:.2g}{weight_suffix})"
            left_axis.text(
                score_value + score_span * 0.02,
                bar_patch.get_y() + bar_patch.get_height() / 2.0,
                bar_annotation,
                va="center",
                fontsize=8,
                color=INK_COLOR,
            )

        y_positions = np.arange(len(top_fits))
        ks_values = np.asarray(
            [
                _resolve_fit_metric(fit, attempt_lookup, group_method, group_type, "ks")
                for fit in top_fits
            ],
            dtype=float,
        )
        cvm_values = np.asarray(
            [
                _resolve_fit_metric(fit, attempt_lookup, group_method, group_type, "cvm")
                for fit in top_fits
            ],
            dtype=float,
        )
        right_axis.barh(
            y_positions - 0.18,
            np.nan_to_num(ks_values, nan=0.0),
            height=0.32,
            color="#0072B2",
            alpha=0.85,
            label="KS distance (D)",
            zorder=3,
        )
        right_axis.barh(
            y_positions + 0.18,
            np.nan_to_num(cvm_values, nan=0.0),
            height=0.32,
            color="#D55E00",
            alpha=0.85,
            label="Cramér-von Mises (W^2)",
            zorder=3,
        )
        right_axis.set_yticks(y_positions)
        right_axis.set_yticklabels(labels)
        right_axis.invert_yaxis()
        style_axis(
            right_axis,
            "Descriptive Goodness-of-Fit Discrepancies",
            "Raw statistic (KS and CvM have distinct scales)",
            "",
        )
        right_axis.legend(fontsize=8, frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COLOR)

    if not non_empty_groups:
        style_axis(criteria_axes[0, 0], "Ranking Unavailable")
        style_axis(criteria_axes[0, 1], "Discrepancies Unavailable")
        criteria_axes[0, 0].text(0.5, 0.5, "No eligible model fitted", ha="center", va="center")
        criteria_axes[0, 1].text(0.5, 0.5, "No eligible model fitted", ha="center", va="center")

    # 7. Observation Order Series + Moving Average + Marginal Boxplot
    series_figure = configure_figure(
        13.5,
        6.8,
        "Observation Order Trajectory and Marginal Dispersion",
        subtitle,
    )
    series_grid = series_figure.add_gridspec(1, 2, width_ratios=[4.2, 1.0])
    series_axis = series_figure.add_subplot(series_grid[0])
    boxplot_axis = series_figure.add_subplot(series_grid[1], sharey=series_axis)
    order_indices = np.arange(1, sample_size + 1)
    stride = max(1, sample_size // 1500)
    series_axis.plot(
        order_indices[::stride],
        raw_sample[::stride],
        color="#64748B",
        linewidth=0.75,
        alpha=0.75,
        label="Observations in input order",
    )
    raw_mean = float(np.mean(raw_sample))
    raw_std = float(np.std(raw_sample))
    series_axis.axhline(
        raw_mean,
        color="#0072B2",
        linewidth=1.2,
        label=f"Global mean ({raw_mean:.4g})",
    )
    series_axis.fill_between(
        [1, sample_size],
        raw_mean - raw_std,
        raw_mean + raw_std,
        color="#E0F2FE",
        alpha=0.55,
        label="±1 SD band",
    )
    if sample_size >= 20:
        window = max(5, min(200, sample_size // 20))
        kernel = np.ones(window) / window
        moving_average = np.convolve(raw_sample, kernel, mode="valid")
        series_axis.plot(
            np.arange(window, sample_size + 1),
            moving_average,
            color="#D55E00",
            linewidth=1.5,
            label=f"Moving average (window = {window})",
        )
    style_axis(
        series_axis,
        "Trajectory by Observation Index",
        "Observation index",
        f"Value of {feature_name}",
    )
    series_axis.legend(
        fontsize=8, loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COLOR
    )
    boxplot_axis.boxplot(
        raw_sample,
        widths=0.45,
        patch_artist=True,
        boxprops={"facecolor": "#CBD5E1", "edgecolor": "#334155", "linewidth": 1.0},
        medianprops={"color": "#D55E00", "linewidth": 1.6},
        whiskerprops={"color": "#334155", "linewidth": 1.0},
        capprops={"color": "#334155", "linewidth": 1.0},
        flierprops={"marker": ".", "markersize": 3, "alpha": 0.35, "markeredgecolor": "#475569"},
    )
    style_axis(boxplot_axis, "Dispersion", "Summary", "")
    boxplot_axis.set_xticks([1])
    boxplot_axis.set_xticklabels(["Quartiles"])

    for density_axis in axis_by_type.values():
        handles, _labels = density_axis.get_legend_handles_labels()
        if handles:
            density_axis.legend(
                fontsize=7.5, frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COLOR
            )
    for legend_axis in (
        cdf_axis,
        qq_axis,
        worm_axis,
        pp_axis,
        pp_residual_axis,
        survival_axis,
    ):
        handles, _labels = legend_axis.get_legend_handles_labels()
        if handles:
            legend_axis.legend(
                fontsize=7.5, frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COLOR
            )

    figure_map = {
        "density": density_figure,
        "cumulative": cumulative_figure,
        "quantiles": quantiles_figure,
        "probabilities": probabilities_figure,
        "survival": survival_figure,
        "criteria": criteria_figure,
        "series": series_figure,
    }
    alias_map = {"density": "pdf", "cumulative": "cdf"}
    saved_paths: dict[str, str] = {}
    for plot_key, figure in figure_map.items():
        primary_path = output_dir / f"{plot_key}.png"
        figure.savefig(primary_path, dpi=200, facecolor="#FFFFFF")
        saved_paths[plot_key] = str(primary_path.resolve())
        alias_key = alias_map.get(plot_key)
        if alias_key is not None:
            alias_path = output_dir / f"{alias_key}.png"
            figure.savefig(alias_path, dpi=200, facecolor="#FFFFFF")
            saved_paths[alias_key] = str(alias_path.resolve())
        figure.clear()
    return saved_paths


def _resolve_fit_metric(
    fit: dict[str, Any],
    attempt_lookup: dict[tuple[str, str, str], dict[str, Any]],
    group_method: str,
    group_type: str,
    metric_key: str,
) -> float:
    direct_value = fit.get(metric_key)
    if isinstance(direct_value, (int, float)) and not isinstance(direct_value, bool):
        return float(direct_value)
    attempt = attempt_lookup.get(
        (fit["family"], fit.get("method", group_method), fit.get("data_type", group_type)),
        fit,
    )
    diagnostics = attempt.get("diagnostics") or {}
    extracted = _extract_diagnostic_stat(diagnostics, metric_key)
    return extracted if extracted is not None else float("nan")


def generate_results_csv(comparison: dict[str, Any]) -> str:
    """Generate a semicolon-delimited CSV table of all evaluated attempts in English."""
    ranked_lookup: dict[tuple[str, str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    for group in comparison.get("rankings", []):
        group_method = str(group.get("method", ""))
        group_type = str(group.get("data_type", ""))
        for fit in group.get("fits", []):
            key = (
                str(fit["family"]),
                str(fit.get("method", group_method)),
                str(fit.get("data_type", group_type)),
            )
            ranked_lookup[key] = (group, fit)

    attempts = list(comparison.get("attempts", []))

    def sort_key(attempt: dict[str, Any]) -> tuple[int, int, str]:
        lookup_key = (
            str(attempt["family"]),
            str(attempt.get("method", "")),
            str(attempt.get("data_type", "")),
        )
        ranked_entry = ranked_lookup.get(lookup_key)
        if ranked_entry is not None and ranked_entry[1].get("rank") is not None:
            return (0, int(ranked_entry[1]["rank"]), str(attempt["family"]))
        return (1, 999999, str(attempt["family"]))

    attempts.sort(key=sort_key)

    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=";", lineterminator="\n")
    writer.writerow(CSV_COLUMNS)

    default_criterion = comparison.get("criterion", "")
    for attempt in attempts:
        lookup_key = (
            str(attempt["family"]),
            str(attempt.get("method", "")),
            str(attempt.get("data_type", "")),
        )
        ranked_entry = ranked_lookup.get(lookup_key)
        group = ranked_entry[0] if ranked_entry is not None else None
        fit = ranked_entry[1] if ranked_entry is not None else None
        diagnostics = attempt.get("diagnostics") or {}
        ks_fields = extract_ks_fields(diagnostics.get("ks_analysis"))

        criterion_name = group.get("criterion", default_criterion) if group else default_criterion
        score_value = (
            _resolve_fit_score(fit, str(criterion_name))
            if fit is not None
            else attempt.get("criterion_value")
        )
        rank_value = fit.get("rank") if fit is not None else ""
        delta_value = fit.get("delta") if fit is not None else ""
        akaike_weight = (
            fit.get("akaike_weight") if fit is not None and criterion_name == "aic" else ""
        )

        ks_value = (
            ks_fields["d_ks"]
            if ks_fields is not None
            else _extract_diagnostic_stat(diagnostics, "ks")
        )
        cvm_value = _extract_diagnostic_stat(diagnostics, "cvm")
        ad_value = _extract_diagnostic_stat(diagnostics, "ad")
        chi2_value = _extract_diagnostic_stat(diagnostics, "chi2", "chi_square")

        parameter_count = (
            attempt.get("free_parameter_count")
            if attempt.get("free_parameter_count") is not None
            else attempt.get("parameter_count")
        )
        parameters_map = attempt.get("parameters")
        if isinstance(parameters_map, dict):
            parameters_text = ", ".join(
                f"{param_name}={param_value}" for param_name, param_value in parameters_map.items()
            )
        else:
            parameters_text = ""

        if criterion_name == "consensus" and fit is not None:
            eval_count = fit.get("evaluated_metric_count")
            exp_count = fit.get("expected_metric_count")
            evaluated_metrics_cell: Any = (
                f"{eval_count}/{exp_count}"
                if eval_count is not None and exp_count is not None
                else ""
            )
            missing_list = fit.get("missing_metrics") or []
            missing_metrics_cell = ",".join(str(item) for item in missing_list)
            mean_rank_cell = fit.get("mean_rank") if fit.get("mean_rank") is not None else ""
            first_place_cell = (
                fit.get("first_place_count") if fit.get("first_place_count") is not None else ""
            )
        else:
            evaluated_metrics_cell = ""
            missing_metrics_cell = ""
            mean_rank_cell = ""
            first_place_cell = ""

        row = [
            rank_value if rank_value is not None else "",
            attempt.get("name", attempt["family"]),
            attempt["family"],
            attempt.get("data_type", ""),
            attempt.get("method", ""),
            attempt.get("status", ""),
            attempt.get("eligible", False),
            criterion_name if criterion_name is not None else "",
            score_value if score_value is not None else "",
            delta_value if delta_value is not None else "",
            akaike_weight if akaike_weight is not None else "",
            attempt.get("log_likelihood") if attempt.get("log_likelihood") is not None else "",
            parameter_count if parameter_count is not None else "",
            attempt.get("aic") if attempt.get("aic") is not None else "",
            attempt.get("aicc") if attempt.get("aicc") is not None else "",
            attempt.get("bic") if attempt.get("bic") is not None else "",
            ks_value if ks_value is not None else "",
            cvm_value if cvm_value is not None else "",
            ad_value if ad_value is not None else "",
            chi2_value if chi2_value is not None else "",
            attempt.get("evaluations") if attempt.get("evaluations") is not None else "",
            attempt.get("duration_seconds") if attempt.get("duration_seconds") is not None else "",
            parameters_text,
            attempt.get("reason") or "",
            evaluated_metrics_cell,
            missing_metrics_cell,
            mean_rank_cell,
            first_place_cell,
        ]
        writer.writerow(row)

    return buffer.getvalue()


def _extract_configuration(comparison: dict[str, Any]) -> dict[str, Any]:
    if isinstance(comparison.get("configuration"), dict):
        return comparison["configuration"]
    config_keys = (
        "schema_version",
        "sample_size",
        "integer_observations",
        "selected_data_types",
        "data_type",
        "method",
        "methods",
        "criterion",
        "metrics",
        "seed",
        "budget",
        "workers",
        "timeout",
        "requested_timeout",
        "accelerator",
        "gof_replicates",
    )
    return {key: comparison[key] for key in config_keys if key in comparison}


def build_semantics(comparison: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Build machine-readable parameter and metric descriptions for all evaluated attempts."""
    if not comparison:
        return []
    ranked_lookup = {
        (
            fit["family"],
            fit.get("method", group["method"]),
            fit.get("data_type", group["data_type"]),
        ): (fit)
        for group in comparison.get("rankings", [])
        for fit in group.get("fits", [])
    }
    return [
        {
            "family": attempt["family"],
            "method": attempt.get("method"),
            "data_type": attempt.get("data_type"),
            "parameters": describe_model_parameters(
                attempt.get("parameters"),
                attempt.get("parameter_bounds") or attempt.get("bounds"),
                attempt["family"],
            ),
            "metrics": describe_model_metrics(
                attempt,
                ranked_lookup.get(
                    (
                        attempt["family"],
                        attempt.get("method"),
                        attempt.get("data_type"),
                    )
                ),
            )
            if attempt.get("status") == "fitted"
            else [],
        }
        for attempt in comparison.get("attempts", [])
    ]


def write_report(
    feature_dir: str | Path,
    feature_name: str,
    column_result: dict[str, Any],
    profile: dict[str, Any],
    plots: dict[str, str],
    exclusive_models: list[dict[str, Any]],
) -> Path:
    """Write the comprehensive technical-English Markdown report for a single feature."""
    from fitcdf.exclusive_plots import selection_markdown

    target_dir = Path(feature_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    report_path = target_dir / "report.md"

    lines: list[str] = [
        f"# Feature Analysis: {format_cell(feature_name)}",
        "",
        f"**Status:** {column_result.get('status', 'analyzed')}",
        "",
        f"**Dataset:** `{format_cell(profile.get('file', 'dataset.csv'))}`",
        "",
        "Univariate analysis for this feature; no other column determines its fitted distribution.",
        "Continuous and discrete families are evaluated in separate rankings. Density-based AIC "
        "is not directly comparable to probability-mass AIC; integer observations or finite "
        "criteria do not prove the true data-generating distribution.",
        "",
        "## Data Quality and Summary",
        "",
        "```json",
        json.dumps(
            {
                key: column_result[key]
                for key in ("quality", "numeric_observations", "summary", "reason")
                if key in column_result
            },
            ensure_ascii=False,
            indent=2,
        ),
        "```",
        "",
    ]

    audit_info = column_result.get("audit")
    if isinstance(audit_info, dict) and audit_info:
        run_id = audit_info.get("run_id") or audit_info.get("execution_id") or "N/A"
        log_file = audit_info.get("file") or audit_info.get("log_file") or "N/A"
        lines.extend(
            [
                "## Execution Audit",
                "",
                f"- Run identifier: `{format_cell(run_id)}`",
                f"- JSONL audit log: `{format_cell(log_file)}`",
                "",
            ]
        )

    if exclusive_models:
        lines.extend(["## Selection References", ""])
        for reference, doi in (
            ("AIC proximity: Wagenmakers and Farrell (2004)", "10.3758/BF03206482"),
            ("Parsimony: Arnold (2010)", "10.2193/2009-367"),
            ("Small-sample AICc: Hurvich and Tsai (1989)", "10.1093/biomet/76.2.297"),
            (
                "KS with estimated parameters: Lilliefors (1967)",
                "10.1080/01621459.1967.10482916",
            ),
            ("Observed solver effort: Dolan and Moré (2002)", "10.1007/s101070100263"),
        ):
            lines.append(f"- {reference}, DOI [{doi}](https://doi.org/{doi}).")
        lines.extend(
            [
                "",
                "Delta AIC/AICc <= 2 is a convention of relative support among evaluated models; "
                "KS tolerance and observed-effort rules are configurable operational policies "
                "that do not prove statistical equivalence.",
                "",
            ]
        )

    comparison = column_result.get("comparison")
    if isinstance(comparison, dict) and comparison:
        lines.extend(
            [
                "## Reproducible Configuration",
                "",
                "```json",
                json.dumps(_extract_configuration(comparison), ensure_ascii=False, indent=2),
                "```",
                "",
                "## Model Rankings",
                "",
            ]
        )

        attempt_lookup = {
            (
                attempt["family"],
                attempt.get("method", ""),
                attempt.get("data_type", "continuous"),
            ): attempt
            for attempt in comparison.get("attempts", [])
        }

        for group in comparison.get("rankings", []):
            group_method = str(group.get("method", "mle"))
            group_type = str(group.get("data_type", "continuous"))
            criterion = str(group.get("criterion", "aic"))
            method_display = METHOD_LABELS.get(group_method, group_method)
            selection = group.get("selection")
            if isinstance(selection, dict):
                group_artifacts = [
                    artifact
                    for artifact in exclusive_models
                    if artifact.get("method") == group_method
                    and artifact.get("data_type") == group_type
                ]
                lines.extend([selection_markdown(group, selection, group_artifacts), ""])

            fits = group.get("fits", [])
            metric_rankings = group.get("metric_rankings") or {}
            evaluated_metrics = list(
                group.get("evaluated_metrics")
                or (list(metric_rankings.keys()) if isinstance(metric_rankings, dict) else [])
            )
            selected_metrics = list(group.get("selected_metrics") or [])

            if criterion == "consensus":
                consensus_headers = [
                    "Rank",
                    "Family",
                    "Coverage",
                    "Mean Rank",
                    "Rank Sum",
                    "1st-Place Wins",
                    *[
                        f"{METRIC_LABELS.get(metric_name, metric_name.upper())} Rank"
                        for metric_name in evaluated_metrics
                    ],
                ]
                lines.extend(
                    [
                        f"### {method_display} / {group_type} — Rank-Based Consensus Ranking",
                        "",
                        "Rank-based consensus aggregates ordinal positions across evaluated "
                        "metrics without summing or normalizing raw values from distinct "
                        "statistical scales. Complete-coverage models rank ahead of "
                        "partial-coverage models, and missing metrics are listed explicitly.",
                        "",
                        "| " + " | ".join(consensus_headers) + " |",
                        "|" + " --- |" * len(consensus_headers),
                    ]
                )
                for position, fit in enumerate(fits, start=1):
                    eval_count = fit.get("evaluated_metric_count")
                    exp_count = fit.get("expected_metric_count")
                    missing_metrics = list(fit.get("missing_metrics") or [])
                    if eval_count is not None and exp_count is not None:
                        coverage_cell = f"{eval_count}/{exp_count}"
                        if missing_metrics:
                            coverage_cell = (
                                f"{coverage_cell} (missing: "
                                f"{', '.join(str(item) for item in missing_metrics)})"
                            )
                    else:
                        coverage_cell = "N/A"
                    metric_ranks = fit.get("metric_ranks") or {}
                    per_metric_cells = [
                        f"#{metric_ranks[metric_name]}" if metric_name in metric_ranks else "—"
                        for metric_name in evaluated_metrics
                    ]
                    consensus_cells = [
                        format_cell(fit.get("rank", position)),
                        format_cell(fit["family"]),
                        format_cell(coverage_cell),
                        format_cell(fit.get("mean_rank", _resolve_fit_score(fit, criterion))),
                        format_cell(fit.get("rank_sum")),
                        format_cell(fit.get("first_place_count")),
                        *per_metric_cells,
                    ]
                    lines.append("| " + " | ".join(consensus_cells) + " |")
                if not fits:
                    empty_cells = ["—", "No eligible model"] + ["—"] * (len(consensus_headers) - 2)
                    lines.append("| " + " | ".join(empty_cells) + " |")
                lines.append("")
            else:
                lines.extend(
                    [
                        f"### {method_display} / {group_type} — {criterion.upper()}",
                        "",
                        "| Rank | Family | Score | Delta | Akaike Weight | Log-Likelihood | k | "
                        "KS | CvM | AD | Chi-Square |",
                        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
                    ]
                )
                for position, fit in enumerate(fits, start=1):
                    attempt = attempt_lookup.get(
                        (fit["family"], fit.get("method", group_method), group_type), fit
                    )
                    diagnostics = attempt.get("diagnostics") or {}
                    score_value = _resolve_fit_score(fit, criterion)
                    param_count = fit.get(
                        "free_parameter_count",
                        fit.get("parameter_count", attempt.get("free_parameter_count")),
                    )
                    akaike_cell = fit.get("akaike_weight") if criterion == "aic" else None
                    lines.append(
                        "| "
                        + " | ".join(
                            format_cell(cell_val)
                            for cell_val in (
                                fit.get("rank", position),
                                fit["family"],
                                score_value,
                                fit.get("delta"),
                                akaike_cell,
                                fit.get("log_likelihood", attempt.get("log_likelihood")),
                                param_count,
                                fit.get("ks", _extract_diagnostic_stat(diagnostics, "ks")),
                                fit.get("cvm", _extract_diagnostic_stat(diagnostics, "cvm")),
                                fit.get("ad", _extract_diagnostic_stat(diagnostics, "ad")),
                                fit.get(
                                    "chi2",
                                    _extract_diagnostic_stat(diagnostics, "chi2", "chi_square"),
                                ),
                            )
                        )
                        + " |"
                    )
                if not fits:
                    lines.append("| — | No eligible model | — | — | — | — | — | — | — | — | — |")
                lines.append("")

            show_per_metric = (
                isinstance(metric_rankings, dict)
                and bool(evaluated_metrics)
                and (
                    len(metric_rankings) > 1
                    or len(selected_metrics) > 1
                    or criterion == "consensus"
                )
            )
            if show_per_metric:
                lines.extend(["#### Per-Metric Rankings", ""])
                for metric_name in evaluated_metrics:
                    metric_fits = metric_rankings.get(metric_name) or []
                    metric_label = METRIC_LABELS.get(metric_name, metric_name.upper())
                    lines.append(f"##### {metric_label} (`{metric_name}`)")
                    lines.append("")
                    if metric_name == "aic":
                        lines.extend(
                            [
                                "| Rank | Family | AIC | Delta | Akaike Weight | k |",
                                "| --- | --- | --- | --- | --- | --- |",
                            ]
                        )
                    else:
                        lines.extend(
                            [
                                f"| Rank | Family | {metric_label} | Delta | k |",
                                "| --- | --- | --- | --- | --- |",
                            ]
                        )
                    for metric_pos, metric_fit in enumerate(metric_fits, start=1):
                        attempt = attempt_lookup.get(
                            (
                                metric_fit["family"],
                                metric_fit.get("method", group_method),
                                group_type,
                            ),
                            metric_fit,
                        )
                        metric_score = _resolve_fit_score(metric_fit, metric_name)
                        param_count = metric_fit.get(
                            "free_parameter_count",
                            metric_fit.get("parameter_count", attempt.get("free_parameter_count")),
                        )
                        if metric_name == "aic":
                            row_values: tuple[Any, ...] = (
                                metric_fit.get("rank", metric_pos),
                                metric_fit["family"],
                                metric_score,
                                metric_fit.get("delta"),
                                metric_fit.get("akaike_weight"),
                                param_count,
                            )
                        else:
                            row_values = (
                                metric_fit.get("rank", metric_pos),
                                metric_fit["family"],
                                metric_score,
                                metric_fit.get("delta"),
                                param_count,
                            )
                        lines.append(
                            "| "
                            + " | ".join(format_cell(cell_val) for cell_val in row_values)
                            + " |"
                        )
                    if not metric_fits:
                        empty_width = 6 if metric_name == "aic" else 5
                        empty_row = ["—", "No eligible model"] + ["—"] * (empty_width - 2)
                        lines.append("| " + " | ".join(empty_row) + " |")
                    lines.append("")

            unavailable_metrics = group.get("unavailable_metrics") or []
            if unavailable_metrics:
                lines.extend(["#### Unavailable Metrics", ""])
                for unavailable_item in unavailable_metrics:
                    if isinstance(unavailable_item, dict):
                        metric_name = format_cell(unavailable_item.get("metric", "unknown"))
                        reason_text = format_cell(unavailable_item.get("reason", "Not evaluable."))
                        lines.append(f"- `{metric_name}`: {reason_text}")
                    else:
                        lines.append(f"- `{format_cell(unavailable_item)}`")
                lines.append("")

        ks_entries: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for attempt in comparison.get("attempts", []):
            if attempt.get("status") == "fitted" and attempt.get("eligible", True):
                ks_fields = extract_ks_fields((attempt.get("diagnostics") or {}).get("ks_analysis"))
                if ks_fields is not None:
                    ks_entries.append((attempt, ks_fields))
        ks_entries.sort(key=lambda pair: (pair[1]["d_ks"], str(pair[0]["family"])))

        if ks_entries:
            lines.extend(
                [
                    "### Descriptive Kolmogorov-Smirnov Summary",
                    "",
                    "Uniform CDF discrepancy $D_{KS} = \\sup_x |F_n(x) - \\hat{F}(x)|$ and "
                    "critical point $x^*$. Ordering by KS is descriptive and does not substitute "
                    "for calibrated goodness-of-fit testing.",
                    "",
                    "| KS Rank | Family / Method | $D_{KS}$ | Critical Point $x^*$ | "
                    "$F_n(x^*)$ | $\\hat{F}(x^*)$ | Step Side |",
                    "| --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for ks_rank, (attempt, ks_fields) in enumerate(ks_entries, start=1):
                lines.append(
                    f"| {ks_rank} | {attempt['family']} / {attempt.get('method', '')} | "
                    f"{format_cell(ks_fields['d_ks'])} | "
                    f"{format_cell(ks_fields['critical_x'])} | "
                    f"{format_cell(ks_fields['critical_empirical'])} | "
                    f"{format_cell(ks_fields['critical_theoretical'])} | "
                    f"{format_cell(ks_fields['step_side'])} |"
                )
            lines.append("")

        lines.extend(
            [
                "## All Evaluated Attempts and Metrics",
                "",
                "| Family / Method | Data Type | Status | Eligible | log L | AIC | AICc | "
                "BIC | KS | AD | CvM | Chi-Square |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for attempt in comparison.get("attempts", []):
            diagnostics = attempt.get("diagnostics") or {}
            metric_cells = [
                attempt.get("log_likelihood"),
                attempt.get("aic"),
                attempt.get("aicc"),
                attempt.get("bic"),
                _extract_diagnostic_stat(diagnostics, "ks"),
                _extract_diagnostic_stat(diagnostics, "ad"),
                _extract_diagnostic_stat(diagnostics, "cvm"),
                _extract_diagnostic_stat(diagnostics, "chi2", "chi_square"),
            ]
            lines.append(
                f"| {attempt['family']} / {attempt.get('method', '')} | "
                f"{attempt.get('data_type', '')} | {attempt.get('status', '')} | "
                f"{format_cell(attempt.get('eligible', False))} | "
                + " | ".join(format_cell(cell_val) for cell_val in metric_cells)
                + " |"
            )
        lines.append("")

        excluded_attempts = [
            attempt
            for attempt in comparison.get("attempts", [])
            if attempt.get("status") != "fitted" or not attempt.get("eligible", True)
        ]
        if excluded_attempts:
            lines.extend(["## Exclusions, Failures, and Incompatibilities", ""])
            for attempt in excluded_attempts:
                lines.append(
                    f"- **{attempt.get('name', attempt['family'])}** (`{attempt['family']}` / "
                    f"{attempt.get('method', '')}, `{attempt.get('status', '')}`): "
                    f"{format_cell(attempt.get('reason'))}"
                )
                for criterion_item in attempt.get("decision_criteria") or []:
                    formatted_check = format_cell(format_decision_criterion(criterion_item))
                    lines.append(f"  - Decision check: {formatted_check}")
            lines.append("")

        ranked_lookup = {
            (
                fit["family"],
                fit.get("method", group["method"]),
                fit.get("data_type", group["data_type"]),
            ): fit
            for group in comparison.get("rankings", [])
            for fit in group.get("fits", [])
        }
        lines.extend(
            [
                "## Parameters and Metrics by Distribution",
                "",
                "Each evaluated distribution lists its estimated parameters (value, search "
                "bounds, fixed/free status, and statistical meaning) alongside all computed "
                "metrics and their technical interpretations.",
                "",
            ]
        )
        for attempt in comparison.get("attempts", []):
            ranked_fit = ranked_lookup.get(
                (
                    attempt["family"],
                    attempt.get("method", ""),
                    attempt.get("data_type", "continuous"),
                )
            )
            rank_status = f"rank {ranked_fit['rank']}" if ranked_fit is not None else "not ranked"
            lines.extend(
                [
                    f"### {attempt.get('name', attempt['family'])} "
                    f"(`{attempt['family']}`) / {attempt.get('method', '')}",
                    "",
                    f"**Status:** {attempt.get('status', '')} — {rank_status}. "
                    f"{format_cell(attempt.get('reason'))}",
                    "",
                ]
            )
            for warning_text in attempt.get("warnings") or []:
                lines.append(f"> Warning: {format_cell(warning_text)}")
            for criterion_item in attempt.get("decision_criteria") or []:
                lines.append(
                    f"> Decision check: {format_cell(format_decision_criterion(criterion_item))}"
                )
            if (attempt.get("warnings") or []) or (attempt.get("decision_criteria") or []):
                lines.append("")

            parameter_descriptions = describe_model_parameters(
                attempt.get("parameters"),
                attempt.get("parameter_bounds") or attempt.get("bounds"),
                attempt["family"],
            )
            if parameter_descriptions:
                lines.extend(
                    [
                        "| Parameter | Value | Search Bounds | Status | Statistical Meaning |",
                        "| --- | --- | --- | --- | --- |",
                    ]
                )
                for param_item in parameter_descriptions:
                    if (
                        param_item["lower_bound"] is not None
                        and param_item["upper_bound"] is not None
                    ):
                        bounds_cell = (
                            f"[{format_cell(param_item['lower_bound'])}; "
                            f"{format_cell(param_item['upper_bound'])}]"
                        )
                    else:
                        bounds_cell = "—"
                    lines.append(
                        f"| `{param_item['name']}` | {format_cell(param_item['value'])} | "
                        f"{bounds_cell} | {param_item['status']} | "
                        f"{format_cell(param_item['meaning'])} |"
                    )
                lines.append("")

            if attempt.get("status") == "fitted":
                lines.extend(
                    [
                        "| Metric | Value | Direction | Meaning |",
                        "| --- | --- | --- | --- |",
                    ]
                )
                for metric_item in describe_model_metrics(attempt, ranked_fit):
                    lines.append(
                        f"| {metric_item['label']} | {format_cell(metric_item['value'])} | "
                        f"{metric_item['direction']} | {format_cell(metric_item['meaning'])} |"
                    )
                lines.append("")

            lines.extend(
                [
                    "<details><summary>Complete attempt JSON</summary>",
                    "",
                    "```json",
                    json.dumps(attempt, ensure_ascii=False, indent=2),
                    "```",
                    "",
                    "</details>",
                    "",
                ]
            )

    lines.extend(["## Diagnostic Plots", ""])
    if plots:
        for plot_key, plot_path in plots.items():
            plot_filename = Path(plot_path).name
            lines.extend([f"![{plot_key}]({plot_filename})", ""])
    else:
        lines.extend(
            ["Diagnostic plots were not generated: feature is invalid, constant, or skipped.", ""]
        )

    lines.extend(
        [
            "## Interpretation and Limitations",
            "",
            "- Lower AIC, AICc, or BIC indicates better relative balance between fit and "
            "parsimony among the evaluated candidates. Akaike weights measure relative support "
            "within the candidate set, not the probability that a model is true.",
            "- KS, Cramér-von Mises, Anderson-Darling, and chi-square values are descriptive "
            "discrepancies: lower values indicate closer empirical agreement without substituting "
            "for calibrated hypothesis tests. Absent p-values do not imply model acceptance.",
            "- Rounding, ties, and parameter estimation from the same sample invalidate standard "
            "fixed-parameter null tables; discrete Q-Q and P-P plots are descriptive diagnostics.",
            "- Censoring, truncation beyond the explicit truncated Weibull families, and complex "
            "sampling weights are not modeled in this univariate workflow.",
            "",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def save_reports(
    report: dict[str, Any],
    samples: dict[str, Any],
    destination: str | Path,
) -> dict[str, Any]:
    """Persist a timestamped, non-overwriting report directory with all per-feature artifacts."""
    from fitcdf.exclusive_plots import generate_exclusive_plots
    from fitcdf.model_selection import evaluate_alternatives

    root_dir = Path(destination)
    root_dir.mkdir(parents=True, exist_ok=True)
    run_folder_name = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}-{uuid4().hex[:12]}"
    run_dir = root_dir / run_folder_name
    run_dir.mkdir(parents=False, exist_ok=False)

    features_map: dict[str, str] = {}
    feature_files_map: dict[str, dict[str, Any]] = {}

    for feature_name, observations in samples.items():
        feature_dir = run_dir / safe_name(feature_name)
        feature_dir.mkdir(parents=False, exist_ok=False)
        column_result = report["columns"][feature_name]
        if report.get("audit"):
            column_result["audit"] = report["audit"]

        plots: dict[str, str] = {}
        exclusive_models: list[dict[str, Any]] = []
        csv_path_str: str | None = None

        comparison = column_result.get("comparison")
        if isinstance(comparison, dict) and comparison:
            plots = generate_plots(feature_dir, feature_name, observations, comparison)
            for group in comparison.get("rankings", []):
                selection = group.get("selection")
                if selection is None:
                    selection = evaluate_alternatives(group)
                    group["selection"] = selection
                exclusive_models.extend(
                    generate_exclusive_plots(
                        feature_dir, feature_name, observations, group, selection
                    )
                )
            column_result["exclusive_models"] = exclusive_models
            csv_content = generate_results_csv(comparison)
            csv_file = feature_dir / "results.csv"
            csv_file.write_text(csv_content, encoding="utf-8")
            csv_path_str = str(csv_file.resolve())

        result_json_path = feature_dir / "result.json"
        _write_json(
            result_json_path,
            {
                "schema_version": "2.0",
                "feature": feature_name,
                **column_result,
                "semantics": build_semantics(comparison if isinstance(comparison, dict) else None),
            },
        )
        report_md_path = write_report(
            feature_dir,
            feature_name,
            column_result,
            report.get("profile") or {},
            plots,
            exclusive_models,
        )

        features_map[feature_name] = str(feature_dir.resolve())
        feature_files_map[feature_name] = {
            "report": str(report_md_path.resolve()),
            "json": str(result_json_path.resolve()),
            "csv": csv_path_str,
            "plots": plots,
            "exclusive_models": exclusive_models,
        }

    manifest_path = run_dir / "manifest.json"
    artifacts: dict[str, Any] = {
        "directory": str(run_dir.resolve()),
        "manifest": str(manifest_path.resolve()),
        "features": features_map,
        "feature_files": feature_files_map,
    }
    _write_json(
        manifest_path,
        {
            "schema_version": "2.0",
            "artifacts": artifacts,
            "profile": report.get("profile") or {},
            "audit": report.get("audit"),
        },
    )
    return artifacts
