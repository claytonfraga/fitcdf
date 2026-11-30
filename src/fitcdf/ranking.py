"""Stable single- and multi-metric ranking of comparable fitted models."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

__all__ = [
    "SELECTABLE_METRICS",
    "LIKELIHOOD_METRICS",
    "CONSENSUS_CRITERION",
    "normalize_metrics",
    "extract_metric_value",
    "calculate_criteria",
    "rank_fits",
    "build_rank_consensus",
]

SELECTABLE_METRICS: tuple[str, ...] = ("aic", "aicc", "bic", "ks", "cvm", "ad", "chi_square")
LIKELIHOOD_METRICS: tuple[str, ...] = ("aic", "aicc", "bic")
CONSENSUS_CRITERION: str = "consensus"
_ROOT_METRICS: frozenset[str] = frozenset(
    {"aic", "aicc", "bic", "objective", "distance", "score", "mean_rank"}
)


def _coerce_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric_value = float(value)
    return numeric_value if math.isfinite(numeric_value) else None


def normalize_metrics(
    metrics: str | Sequence[str] | None,
    *,
    criterion: str = "aic",
) -> tuple[str, ...]:
    """Validate and normalize requested ranking metrics without altering declared order."""
    if metrics is None:
        if criterion not in LIKELIHOOD_METRICS:
            raise ValueError("criterion must be 'aic', 'aicc', or 'bic'.")
        return (criterion,)
    if criterion != "aic":
        raise ValueError("Specify either 'metrics' or a non-default 'criterion', not both.")
    if isinstance(metrics, str):
        cleaned = metrics.strip()
        if not cleaned:
            raise ValueError("Metric name must be a non-empty string.")
        if cleaned == "all":
            return SELECTABLE_METRICS
        if cleaned in SELECTABLE_METRICS:
            return (cleaned,)
        raise ValueError(
            f"Unknown metric '{metrics}'. Choose from {', '.join(SELECTABLE_METRICS)} or 'all'."
        )
    if isinstance(metrics, Sequence) and not isinstance(metrics, (bytes, bytearray)):
        if not metrics:
            raise ValueError("Provide at least one metric name or 'all'.")
        normalized: list[str] = []
        seen: set[str] = set()
        for entry in metrics:
            if not isinstance(entry, str):
                raise ValueError(
                    f"Each metric must be a string from {', '.join(SELECTABLE_METRICS)} or 'all'."
                )
            cleaned = entry.strip()
            if not cleaned:
                raise ValueError("Metric names must be non-empty strings.")
            if cleaned == "all":
                for selectable in SELECTABLE_METRICS:
                    if selectable not in seen:
                        seen.add(selectable)
                        normalized.append(selectable)
            elif cleaned in SELECTABLE_METRICS:
                if cleaned not in seen:
                    seen.add(cleaned)
                    normalized.append(cleaned)
            else:
                raise ValueError(
                    f"Unknown metric '{entry}'. Choose from "
                    f"{', '.join(SELECTABLE_METRICS)} or 'all'."
                )
        return tuple(normalized)
    raise ValueError(
        "metrics must be a metric name, 'all', or a non-empty sequence of metric names."
    )


def extract_metric_value(attempt: dict[str, Any], metric: str) -> float | None:
    """Extract a finite numeric metric value from root attempt fields or nested diagnostics."""
    if metric in _ROOT_METRICS:
        return _coerce_finite_float(attempt.get(metric))
    diagnostics = attempt.get("diagnostics")
    diag_map = diagnostics if isinstance(diagnostics, dict) else {}
    diag_entry = diag_map.get(metric)
    if diag_entry is None and metric == "chi_square":
        diag_entry = diag_map.get("chi2")
    if isinstance(diag_entry, dict):
        return _coerce_finite_float(diag_entry.get("statistic"))
    if diag_entry is not None:
        return _coerce_finite_float(diag_entry)
    return _coerce_finite_float(attempt.get(metric))


def calculate_criteria(
    log_likelihood: float,
    parameter_count: int,
    sample_size: int,
) -> dict[str, float | None]:
    """Compute AIC, finite-sample corrected AICc, and BIC from log-likelihood."""
    aic = 2 * parameter_count - 2 * log_likelihood
    denominator = sample_size - parameter_count - 1
    return {
        "aic": aic,
        "aicc": aic + 2 * parameter_count * (parameter_count + 1) / denominator
        if denominator > 0
        else None,
        "bic": math.log(sample_size) * parameter_count - 2 * log_likelihood,
    }


def rank_fits(attempts: list[dict[str, Any]], criterion: str) -> list[dict[str, Any]]:
    """Rank eligible fitted attempts in ascending order of the selected metric."""
    scored_attempts: list[tuple[float, dict[str, Any]]] = []
    for attempt in attempts:
        if attempt.get("status") != "fitted" or not attempt.get("eligible", True):
            continue
        metric_value = extract_metric_value(attempt, criterion)
        if metric_value is None:
            continue
        ranked_copy = dict(attempt)
        if criterion != "aic":
            ranked_copy.pop("akaike_weight", None)
        scored_attempts.append((metric_value, ranked_copy))
    scored_attempts.sort(key=lambda entry: (entry[0], entry[1]["family"]))
    if not scored_attempts:
        return []
    best_score = scored_attempts[0][0]
    weights = (
        [math.exp(-0.5 * (value - best_score)) for value, _attempt in scored_attempts]
        if criterion == "aic"
        else []
    )
    total_weight = math.fsum(weights)
    ranked_fits: list[dict[str, Any]] = []
    for position, (metric_value, ranked_attempt) in enumerate(scored_attempts, start=1):
        ranked_attempt["rank"] = position
        ranked_attempt["score"] = metric_value
        ranked_attempt["delta"] = metric_value - best_score
        if weights:
            ranked_attempt["akaike_weight"] = weights[position - 1] / total_weight
        ranked_fits.append(ranked_attempt)
    return ranked_fits


def build_rank_consensus(
    metric_rankings: dict[str, list[dict[str, Any]]],
    evaluated_metrics: Sequence[str],
) -> list[dict[str, Any]]:
    """Aggregate independent per-metric rankings into a deterministic rank consensus."""
    active_metrics = list(evaluated_metrics)
    if not active_metrics:
        return []

    base_entries: dict[str, dict[str, Any]] = {}
    ranks_by_family: dict[str, dict[str, int]] = {}
    for metric_name in active_metrics:
        for position, ranked_fit in enumerate(metric_rankings.get(metric_name, []), start=1):
            family_name = str(ranked_fit["family"])
            rank_position = int(ranked_fit.get("rank", position))
            ranks_by_family.setdefault(family_name, {})[metric_name] = rank_position
            if family_name not in base_entries:
                base_copy = dict(ranked_fit)
                base_copy.pop("akaike_weight", None)
                base_entries[family_name] = base_copy

    if not base_entries:
        return []

    expected_metric_count = len(active_metrics)
    consensus_entries: list[dict[str, Any]] = []
    for family_name, base_entry in base_entries.items():
        metric_ranks = ranks_by_family[family_name]
        missing_metrics = [
            metric_name for metric_name in active_metrics if metric_name not in metric_ranks
        ]
        evaluated_metric_count = len(metric_ranks)
        complete_coverage = evaluated_metric_count == expected_metric_count
        rank_sum = sum(metric_ranks.values())
        mean_rank = rank_sum / evaluated_metric_count
        first_place_count = sum(1 for position in metric_ranks.values() if position == 1)
        coverage_ratio = evaluated_metric_count / expected_metric_count

        base_entry["metric_ranks"] = metric_ranks
        base_entry["missing_metrics"] = missing_metrics
        base_entry["evaluated_metric_count"] = evaluated_metric_count
        base_entry["expected_metric_count"] = expected_metric_count
        base_entry["complete_coverage"] = complete_coverage
        base_entry["rank_sum"] = rank_sum
        base_entry["mean_rank"] = mean_rank
        base_entry["first_place_count"] = first_place_count
        base_entry["consensus"] = mean_rank
        base_entry["coverage_ratio"] = coverage_ratio
        consensus_entries.append(base_entry)

    consensus_entries.sort(
        key=lambda item: (
            not item["complete_coverage"],
            item["mean_rank"],
            -item["first_place_count"],
            -item["evaluated_metric_count"],
            item["family"],
        )
    )
    best_mean_rank = consensus_entries[0]["mean_rank"]
    for position, item in enumerate(consensus_entries, start=1):
        item["rank"] = position
        item["score"] = item["mean_rank"]
        item["delta"] = item["mean_rank"] - best_mean_rank
    return consensus_entries
