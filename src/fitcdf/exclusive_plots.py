"""Individual PDF/PMF, CDF, and Markdown reports for selected winning and alternative models."""

from __future__ import annotations

import json
import math
import re
import textwrap
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np

from fitcdf.reports import (
    METHOD_LABELS,
    METRIC_LABELS,
    MODEL_PALETTE,
    configure_figure,
    draw_sample,
    format_cell,
    mark_ks_distance,
    style_axis,
)
from fitcdf.semantics import describe_model_parameters

__all__ = ["generate_exclusive_plots", "model_role_label", "selection_markdown"]


def model_role_label(role: str) -> str:
    """Return the standardized English role badge for a model selection outcome."""
    if role == "winner":
        return "Winner (1st by criterion)"
    if role == "alternative":
        return "Alternative (lower observed estimation effort)"
    if role == "excluded":
        return "Not selected"
    return str(role)


def _safe_segment(value: Any) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", str(value)).strip("-_") or "model"


def _format_precise_number(value: Any) -> str:
    """Format finite numbers without rounding tiny positive values down to zero."""
    if value is None or isinstance(value, bool):
        return "not reported"
    if not isinstance(value, (int, float)):
        return str(value)
    numeric = float(value)
    if not math.isfinite(numeric):
        return "non-finite"
    if numeric != 0.0 and (abs(numeric) < 1e-6 or abs(numeric) >= 1e15):
        return format(Decimal(str(numeric)), "f")
    rendered = f"{numeric:.9f}".rstrip("0").rstrip(".")
    return rendered or "0"


def _format_duration(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return "not reported"
    return format(Decimal(str(value)), "f")


def _format_check_outcome(passed: Any) -> str:
    if passed is None:
        return "not demonstrated"
    return "satisfied" if passed else "not satisfied"


def _escape_markdown(text: Any) -> str:
    return (
        str(text)
        .replace("\\", "\\\\")
        .replace("*", "\\*")
        .replace("_", "\\_")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace("|", "\\|")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _criterion_display_name(criterion: str) -> str:
    return METRIC_LABELS.get(criterion, criterion.upper())


def _resolve_score(fit: dict[str, Any], criterion: str) -> Any:
    score_val = fit.get("score")
    if score_val is not None:
        return score_val
    if criterion == "consensus":
        return fit.get("mean_rank")
    direct_val = fit.get(criterion)
    if direct_val is not None:
        return direct_val
    diagnostics = fit.get("diagnostics") or {}
    diag_keys = ("chi_square", "chi2") if criterion == "chi_square" else (criterion,)
    for diag_key in diag_keys:
        entry = diagnostics.get(diag_key)
        if isinstance(entry, dict) and entry.get("statistic") is not None:
            return entry.get("statistic")
    return None


def _policy_rules(group: dict[str, Any], selection: dict[str, Any]) -> list[str]:
    criterion_tol = selection.get("criterion_tolerance")
    limit_text = _format_precise_number(criterion_tol) if criterion_tol is not None else "not set"
    ks_tol = selection.get("ks_tolerance")
    method_label = METHOD_LABELS.get(str(group.get("method", "")), str(group.get("method", "")))
    criterion_name = str(group.get("criterion", "aic"))
    criterion_label = _criterion_display_name(criterion_name)
    evaluated_metrics = group.get("evaluated_metrics") or []
    metrics_suffix = (
        f" ({', '.join(str(item) for item in evaluated_metrics)})"
        if criterion_name == "consensus" and evaluated_metrics
        else ""
    )
    rules = [
        f"Group: {group.get('data_type', 'continuous')} · {method_label} · "
        f"criterion {criterion_label}{metrics_suffix}.",
        f"Criterion proximity: absolute difference <= {limit_text}; "
        f"absolute KS statistic difference <= {_format_precise_number(ks_tol)}.",
        "Alternative selection requires ALL conditions against every higher-ranked model: "
        "close criterion AND close KS AND strictly lower observed duration AND strictly fewer "
        "objective evaluations AND free parameter count not exceeding the higher-ranked model.",
        "Duration is the total observed wall-clock time for the attempt, including initialization, "
        "fitting, diagnostics, and any requested bootstrap; queue wait time is excluded. "
        "Concurrency and hardware affect observed timing.",
        "Objective evaluations and free parameter counts reflect observed effort and model "
        "dimension, not intrinsic mathematical difficulty, conditioning, or identifiability. "
        "Missing values are never treated as zero; zero applies only to recorded analytical fits.",
        "Operational proximity does not demonstrate statistical equivalence, universal "
        "superiority, or absolute goodness-of-fit: two closely ranked fits can both be poor. "
        "Differences between KS statistics are not distances between CDFs, equivalence tests, "
        "or p-values.",
        "The winner holds the lowest score among eligible candidates in this group. "
        "Alternatives are evaluated only across ranks 2 through 4; the primary ranking is "
        "never modified.",
    ]
    warning_text = str(selection.get("warning") or "").strip()
    if warning_text:
        rules.append(warning_text)
    return rules


def _pair_checks(
    comparison: dict[str, Any],
    selection: dict[str, Any],
) -> list[tuple[str, str, str, str, str]]:
    criterion_tol = selection.get("criterion_tolerance")
    limit_text = _format_precise_number(criterion_tol) if criterion_tol is not None else "not set"
    return [
        (
            "Criterion delta",
            f"abs diff {_format_precise_number(comparison.get('criterion_delta'))}",
            "<=",
            limit_text,
            "criterion_close",
        ),
        (
            "KS difference",
            f"abs diff {_format_precise_number(comparison.get('ks_difference'))}",
            "<=",
            _format_precise_number(selection.get("ks_tolerance")),
            "ks_close",
        ),
        (
            "Observed duration (s)",
            _format_precise_number(comparison.get("candidate_duration")),
            "<",
            _format_precise_number(comparison.get("superior_duration")),
            "duration_lower",
        ),
        (
            "Objective evaluations",
            _format_precise_number(comparison.get("candidate_evaluations")),
            "<",
            _format_precise_number(comparison.get("superior_evaluations")),
            "evaluations_lower",
        ),
        (
            "Free parameters",
            _format_precise_number(comparison.get("candidate_parameters")),
            "<=",
            _format_precise_number(comparison.get("superior_parameters")),
            "parameters_not_higher",
        ),
    ]


def selection_markdown(
    group: dict[str, Any],
    selection: dict[str, Any],
    artifacts: Sequence[dict[str, Any]] = (),
) -> str:
    """Render the audited model-selection policy, pairwise checks, and individual report links."""
    lines: list[str] = ["### Selected Individual Models", ""]
    candidates = list(selection.get("evaluated_candidates") or [])
    summary_items = _policy_rules(group, selection)
    if not any(item.get("selected") and item.get("role") == "winner" for item in candidates):
        summary_items.append("No eligible candidate leads this ranking group.")
    if not any(item.get("selected") and item.get("role") == "alternative" for item in candidates):
        summary_items.append("No operational alternative was selected in this group.")
    for candidate in candidates:
        role_text = model_role_label(str(candidate.get("role", "")))
        summary_items.append(
            f"Rank {candidate.get('rank')}: {candidate.get('family')} — {role_text}."
        )
        for reason in candidate.get("reasons") or []:
            summary_items.append(f"Reason: {reason}")
    lines.extend(f"- {_escape_markdown(entry)}" for entry in summary_items)

    for candidate in candidates:
        for comparison in candidate.get("comparisons") or []:
            header_note = (
                f"Comparison against rank {comparison.get('superior_rank')}: "
                f"{comparison.get('superior')} "
                "(candidate values on the left, higher-ranked values on the right)."
            )
            lines.extend(
                [
                    "",
                    f"**Rank {candidate.get('rank')}: "
                    f"{_escape_markdown(candidate.get('family'))}** — "
                    f"{_escape_markdown(header_note)}",
                    "",
                    "| Check | Numerical Evidence | Outcome |",
                    "| --- | --- | --- |",
                ]
            )
            for label, left_val, operator, right_val, flag_key in _pair_checks(
                comparison, selection
            ):
                evidence_cell = _escape_markdown(f"{left_val} {operator} {right_val}")
                outcome_cell = _format_check_outcome(comparison.get(flag_key))
                lines.append(f"| {label} | {evidence_cell} | {outcome_cell} |")

    for artifact in artifacts:
        family_md = _escape_markdown(artifact.get("family"))
        role_badge = model_role_label(str(artifact.get("role", "")))
        report_link = quote(str(artifact["report"]), safe="/")
        lines.extend(
            [
                "",
                f"#### Rank {artifact.get('rank')}: {family_md} — {role_badge}",
                "",
                f"Directory: `{_escape_markdown(artifact.get('directory'))}`",
                "",
                f"[Individual model report]({report_link})",
                "",
            ]
        )
        for asset_key, asset_label in (("pdf", "PDF / PMF"), ("cdf", "CDF")):
            asset_link = quote(str(artifact[asset_key]), safe="/")
            lines.extend(
                [
                    f"[{asset_label}]({asset_link})",
                    "",
                    f"![{asset_label} of {family_md}]({asset_link})",
                    "",
                ]
            )

    return "\n".join(lines).rstrip() + "\n"


def _evaluation_grid(observations: np.ndarray, data_type: str) -> np.ndarray:
    lower_val = float(np.min(observations))
    upper_val = float(np.max(observations))
    margin = max((upper_val - lower_val) * 0.05, 0.5 if data_type == "discrete" else 0.1)
    if data_type == "discrete":
        start = math.floor(lower_val - margin)
        stop = math.ceil(upper_val + margin)
        grid_size = int(min(stop - start + 1, 800))
        return np.unique(np.floor(np.linspace(start, stop, max(grid_size, 2))))
    return np.linspace(lower_val - margin, upper_val + margin, 800)


def _draw_exclusive_cdf(
    axis: Any,
    observations: np.ndarray,
    frozen_model: Any,
    data_type: str,
    ks_analysis: dict[str, Any] | None,
    family: str,
) -> None:
    """Plot the full ECDF, fitted CDF, and precomputed KS distance marker."""
    grid_points = _evaluation_grid(observations, data_type)
    unique_values, counts = np.unique(observations, return_counts=True)
    axis.step(
        np.r_[grid_points[0], unique_values, grid_points[-1]],
        np.r_[0.0, np.cumsum(counts) / len(observations), 1.0],
        where="post",
        color="#18181B",
        linewidth=1.4,
        label="Empirical CDF (original data)",
    )
    axis.plot(
        grid_points,
        frozen_model.cdf(grid_points),
        color=MODEL_PALETTE[0],
        linewidth=1.7,
        drawstyle="steps-post" if data_type == "discrete" else "default",
        label=f"Fitted CDF: {family}",
    )
    mark_ks_distance(axis, ks_analysis, distribution_name=family)
    axis.set_ylim(-0.03, 1.07)
    style_axis(
        axis,
        title="Cumulative Distribution Function (CDF)",
        xlabel="Observed value (original scale)",
        ylabel="Cumulative probability F(x)",
    )


def _metrics_summary(fit: dict[str, Any], criterion: str) -> str:
    ks_stat = ((fit.get("diagnostics") or {}).get("ks") or {}).get("statistic")
    if ks_stat is None:
        ks_stat = fit.get("ks")
    score_val = _resolve_score(fit, criterion)
    free_params = fit.get("free_parameter_count", fit.get("parameter_count"))
    criterion_label = _criterion_display_name(criterion)
    parts: list[str] = [f"{criterion_label} (lower is better) = {format_cell(score_val)}"]
    if criterion == "consensus":
        eval_count = fit.get("evaluated_metric_count")
        exp_count = fit.get("expected_metric_count")
        if eval_count is not None and exp_count is not None:
            parts.append(f"Coverage = {eval_count}/{exp_count}")
        first_wins = fit.get("first_place_count")
        if first_wins is not None:
            parts.append(f"1st-place wins = {first_wins}")
    if criterion != "ks":
        parts.append(f"KS (lower is better) = {format_cell(ks_stat)}")
    parts.extend(
        [
            f"Duration = {_format_duration(fit.get('duration_seconds'))} s",
            f"Objective evaluations (nfev) = {format_cell(fit.get('evaluations'))}",
            f"Free parameters = {format_cell(free_params)}",
        ]
    )
    return " | ".join(parts)


def _comparison_cell(key: str, value: Any) -> str:
    if value is None:
        return "not reported"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if key in {"criterion_delta", "ks_difference"}:
        return str(abs(float(value)))
    if key in {"candidate_duration", "superior_duration"}:
        return _format_duration(value)
    return str(value).replace("|", "\\|")


def _decision_narrative(
    decision: dict[str, Any],
    selection: dict[str, Any],
    criterion: str,
) -> str:
    criterion_label = _criterion_display_name(criterion)
    if decision.get("role") == "winner":
        if criterion == "consensus":
            text = (
                "Ranked 1st by rank-based consensus (lowest mean rank with complete metric "
                "coverage prioritized) in this group. Absolute goodness-of-fit still requires "
                "independent diagnostic evidence."
            )
        else:
            text = (
                f"Ranked 1st by lowest {criterion_label} in this group. "
                "Absolute goodness-of-fit still requires independent diagnostic evidence."
            )
    else:
        text = (
            "Operational alternative: lower observed estimation effort in this run, without "
            "inferring intrinsic mathematical simplicity. Compared against all higher-ranked "
            f"models: absolute {criterion_label} delta <= "
            f"{selection.get('criterion_tolerance')}; "
            f"absolute KS difference <= {selection.get('ks_tolerance')}."
        )
    warning_text = str(selection.get("warning") or "").strip()
    return f"{text} {warning_text}".strip()


def _write_model_report(
    report_path: Path,
    feature_name: str,
    fit: dict[str, Any],
    group: dict[str, Any],
    decision: dict[str, Any],
    selection: dict[str, Any],
) -> None:
    criterion = str(group.get("criterion", "aic"))
    criterion_label = _criterion_display_name(criterion)
    method_label = METHOD_LABELS.get(str(group.get("method", "")), str(group.get("method", "")))
    data_type = str(group.get("data_type", "continuous"))
    role_badge = model_role_label(str(decision.get("role", "")))

    lines: list[str] = [
        f"# {feature_name}: {fit.get('name', fit['family'])}",
        "",
        f"Role: **{role_badge}**; rank: {decision.get('rank')}; "
        f"method: {method_label}; data type: {data_type}; criterion: {criterion_label}.",
        "",
        _decision_narrative(decision, selection, criterion),
        "",
        _metrics_summary(fit, criterion),
        "",
    ]
    if criterion == "consensus" and isinstance(fit.get("metric_ranks"), dict):
        ranks_text = ", ".join(
            f"{_criterion_display_name(str(metric_key))}=#{rank_pos}"
            for metric_key, rank_pos in fit["metric_ranks"].items()
        )
        missing_list = list(fit.get("missing_metrics") or [])
        missing_suffix = (
            f" | Missing metrics: {', '.join(str(item) for item in missing_list)}"
            if missing_list
            else ""
        )
        lines.extend([f"Per-metric ranks: {ranks_text}{missing_suffix}.", ""])
    lines.extend(
        [
            "Duration and objective evaluation counts measure observed estimation effort in this "
            "run; they do not estimate mathematical difficulty.",
            "",
            "[Individual PDF/PMF](pdf.png) · [Individual CDF](cdf.png) · "
            "[Feature report, full comparison, and references](../../../../report.md)",
            "",
            "## Parameters",
            "",
            "| Parameter | Value | Status | Search Bounds | Statistical Meaning |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for param_info in describe_model_parameters(
        fit.get("parameters"),
        fit.get("parameter_bounds") or fit.get("bounds"),
        fit["family"],
    ):
        if param_info["lower_bound"] is not None and param_info["upper_bound"] is not None:
            bounds_cell = (
                f"[{format_cell(param_info['lower_bound'])}; "
                f"{format_cell(param_info['upper_bound'])}]"
            )
        else:
            bounds_cell = "—"
        lines.append(
            f"| `{param_info['name']}` | {format_cell(param_info['value'])} | "
            f"{param_info['status']} | {bounds_cell} | "
            f"{format_cell(param_info['meaning'])} |"
        )

    lines.extend(["", "## Decision and Configured Tolerances", ""])
    lines.extend(f"- {reason}" for reason in decision.get("reasons") or [])
    lines.extend(
        [
            "",
            f"Criterion tolerance: {selection.get('criterion_tolerance')}; "
            f"KS tolerance: {selection.get('ks_tolerance')}.",
            "",
            "## Pairwise Comparisons Against Higher-Ranked Models",
            "",
            "Criterion delta and KS difference are absolute differences between candidate and "
            "higher-ranked models; smaller values indicate closer agreement. Duration and "
            "objective evaluations reflect observed run measurements.",
            "",
            "| Higher-Ranked Model | Rank | Abs Criterion Delta | Abs KS Difference | "
            "Candidate Duration (s) | Higher-Ranked Duration (s) | Candidate nfev | "
            "Higher-Ranked nfev | Candidate Params | Higher-Ranked Params | Criterion Close | "
            "KS Close | Lower Duration | Fewer nfev | Params Not Higher |",
            "|" + " --- |" * 15,
        ]
    )
    comparison_columns = (
        "superior",
        "superior_rank",
        "criterion_delta",
        "ks_difference",
        "candidate_duration",
        "superior_duration",
        "candidate_evaluations",
        "superior_evaluations",
        "candidate_parameters",
        "superior_parameters",
        "criterion_close",
        "ks_close",
        "duration_lower",
        "evaluations_lower",
        "parameters_not_higher",
    )
    comparisons = list(decision.get("comparisons") or [])
    for comparison in comparisons:
        lines.append(
            "| "
            + " | ".join(
                _comparison_cell(col_key, comparison.get(col_key)) for col_key in comparison_columns
            )
            + " |"
        )
    if not comparisons:
        lines.extend(["", "This model holds rank 1 in this ranking group."])

    lines.extend(
        [
            "",
            "### Auditable Selection Record",
            "",
            "```json",
            json.dumps(decision, ensure_ascii=False, indent=2, allow_nan=False),
            "```",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")


def generate_exclusive_plots(
    feature_dir: str | Path,
    feature_name: str,
    observations: Any,
    group: dict[str, Any],
    selection: dict[str, Any],
) -> list[dict[str, Any]]:
    """Generate individual pdf.png, cdf.png, and report.md for winner and selected alternatives."""
    from fitcdf.diagnostics import freeze_distribution

    root_dir = Path(feature_dir)
    sample = np.asarray(observations, dtype=float)
    fits_by_family = {fit["family"]: fit for fit in group.get("fits", [])}
    method_name = str(group.get("method", "mle"))
    data_type = str(group.get("data_type", "continuous"))
    criterion = str(group.get("criterion", "aic"))
    method_label = METHOD_LABELS.get(method_name, method_name)

    artifacts: list[dict[str, Any]] = []
    for decision in selection.get("evaluated_candidates") or []:
        if not decision.get("selected"):
            continue
        family = str(decision["family"])
        fit = fits_by_family.get(family)
        if fit is None:
            continue
        rank = int(decision["rank"])
        role = str(decision["role"])
        model_dir = (
            root_dir
            / "models"
            / _safe_segment(method_name)
            / _safe_segment(data_type)
            / f"{rank:02d}_{_safe_segment(family)}"
        )
        model_dir.mkdir(parents=True, exist_ok=True)
        frozen_model = freeze_distribution(family, fit.get("parameters") or {})
        role_badge = model_role_label(role)
        criterion_label = _criterion_display_name(criterion)
        title = (
            f"{feature_name} — {fit.get('name', family)} ({family})\n"
            f"{role_badge} · rank {rank} · {method_label} · {data_type} · {criterion_label}"
        )
        subtitle = _metrics_summary(fit, criterion)
        footer = (
            f"{_decision_narrative(decision, selection, criterion)} "
            "See the model report.md and the feature report.md for full comparisons."
        )

        for modality in ("pdf", "cdf"):
            figure = configure_figure(13.0, 8.4, title, subtitle)
            axis = figure.subplots()
            if modality == "pdf":
                draw_sample(axis, sample, data_type)
                grid_points = _evaluation_grid(sample, data_type)
                density_fn = frozen_model.pmf if data_type == "discrete" else frozen_model.pdf
                axis.plot(
                    grid_points,
                    density_fn(grid_points),
                    color=MODEL_PALETTE[0],
                    linewidth=1.7,
                    marker="o" if data_type == "discrete" else None,
                    markersize=3,
                    label=f"Fitted {'PMF' if data_type == 'discrete' else 'PDF'}: {family}",
                )
                style_axis(
                    axis,
                    title="Probability Mass Function (PMF)"
                    if data_type == "discrete"
                    else "Probability Density Function (PDF)",
                    xlabel="Observed value (original scale)",
                    ylabel="P(X = x)" if data_type == "discrete" else "f(x)",
                )
            else:
                _draw_exclusive_cdf(
                    axis,
                    sample,
                    frozen_model,
                    data_type,
                    (fit.get("diagnostics") or {}).get("ks_analysis"),
                    family,
                )
            axis.legend(
                loc="best",
                fontsize=10.5,
                frameon=True,
                framealpha=0.95,
                facecolor="#FFFFFF",
                edgecolor="#E2E8F0",
                borderpad=0.5,
                labelspacing=0.35,
            )
            figure.supxlabel(
                textwrap.fill(footer, 108),
                fontsize=10.0,
                ha="left",
                x=0.015,
                color="#475569",
            )
            figure.savefig(model_dir / f"{modality}.png", dpi=200, bbox_inches="tight")
            figure.clear()

        _write_model_report(model_dir / "report.md", feature_name, fit, group, decision, selection)
        artifacts.append(
            {
                "family": family,
                "rank": rank,
                "role": role,
                "method": method_name,
                "data_type": data_type,
                "directory": model_dir.relative_to(root_dir).as_posix(),
                "pdf": (model_dir / "pdf.png").relative_to(root_dir).as_posix(),
                "cdf": (model_dir / "cdf.png").relative_to(root_dir).as_posix(),
                "report": (model_dir / "report.md").relative_to(root_dir).as_posix(),
            }
        )
    return artifacts
