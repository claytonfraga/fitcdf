"""Stable ranking of comparable fitted models without fabricated probabilities."""

import math
from typing import Any

__all__ = ["calculate_criteria", "rank_fits"]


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
    """Rank eligible fitted attempts in ascending order of the selected criterion."""
    eligible = [
        dict(attempt)
        for attempt in attempts
        if attempt["status"] == "fitted"
        and attempt.get("eligible", True)
        and attempt.get(criterion) is not None
        and math.isfinite(attempt[criterion])
    ]
    eligible.sort(key=lambda attempt: (attempt[criterion], attempt["family"]))
    if not eligible:
        return []
    best_score = eligible[0][criterion]
    weights = (
        [math.exp(-0.5 * (attempt[criterion] - best_score)) for attempt in eligible]
        if criterion == "aic"
        else []
    )
    total_weight = math.fsum(weights)
    for rank, attempt in enumerate(eligible, start=1):
        attempt["rank"] = rank
        attempt["score"] = attempt[criterion]
        attempt["delta"] = attempt[criterion] - best_score
        if weights:
            attempt["akaike_weight"] = weights[rank - 1] / total_weight
    return eligible
