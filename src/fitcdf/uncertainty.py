"""Reproducible nonparametric bootstrap with explicit failures."""

import random
from typing import Any

from fitcdf.inference import estimate_parameters

__all__ = ["resample_parameter_uncertainty"]


def interpolate_percentile(ordered_estimates: list[float], probability: float) -> float:
    """Linearly interpolate a quantile from ascending parameter estimates."""
    fractional_position = (len(ordered_estimates) - 1) * probability
    lower_index = int(fractional_position)
    upper_index = min(lower_index + 1, len(ordered_estimates) - 1)
    return ordered_estimates[lower_index] + (fractional_position - lower_index) * (
        ordered_estimates[upper_index] - ordered_estimates[lower_index]
    )


def resample_parameter_uncertainty(
    observations: list[float],
    family: str,
    criterion: str,
    repetitions: int,
    seed: int,
) -> dict[str, Any]:
    if repetitions < 20:
        raise ValueError("Use at least 20 bootstrap repetitions.")
    # Deterministic statistical resampling; does not generate credentials.
    generator = random.Random(seed)  # nosec B311
    baseline = estimate_parameters(observations, family, criterion)
    parameter_samples: dict[str, list[float]] = {name: [] for name in baseline.parameters}
    failed_repetitions = 0
    for _repetition_index in range(repetitions):
        resampled_observations = generator.choices(observations, k=len(observations))
        try:
            fitted_model = estimate_parameters(resampled_observations, family, criterion)
        except (ValueError, OverflowError):
            failed_repetitions += 1
            continue
        for parameter_name, parameter_value in fitted_model.parameters.items():
            parameter_samples[parameter_name].append(parameter_value)
    valid_repetitions = repetitions - failed_repetitions
    if valid_repetitions < 2:
        raise ValueError("Too few valid bootstrap estimates to construct intervals.")
    intervals = {}
    for parameter_name, estimates in parameter_samples.items():
        # Exact empirical interpolation at the requested 2.5 and 97.5 percentiles.
        ordered_estimates = sorted(estimates)

        intervals[parameter_name] = [
            interpolate_percentile(ordered_estimates, 0.025),
            interpolate_percentile(ordered_estimates, 0.975),
        ]
    return {
        "method": "nonparametric_percentile",
        "confidence_level": 0.95,
        "seed": seed,
        "requested_repetitions": repetitions,
        "valid_repetitions": valid_repetitions,
        "failed_repetitions": failed_repetitions,
        "intervals": intervals,
        "warning": "Coverage has not been calibrated; failures may bias intervals.",
    }
