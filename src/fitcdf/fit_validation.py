"""Separate domain, estimated support, and numerical alerts without certifying regularity."""

import math
from typing import Any

import numpy as np

from fitcdf.distributions.truncated_weibull import TRUNCATED_WEIBULL_FAMILIES

__all__ = ["describe_support", "evaluate_constraints"]


def _resolve_support_endpoints(
    distribution: Any,
    shapes: list[float],
    parameters: dict[str, float],
) -> tuple[float, float]:
    """Compute support endpoints from either distribution.support(...) or standard_support."""
    location = float(parameters.get("loc", 0.0))
    scale = float(parameters["scale"]) if "scale" in parameters else None
    support_method = getattr(distribution, "support", None)
    if callable(support_method):
        kwargs: dict[str, float] = {}
        if "loc" in parameters:
            kwargs["loc"] = location
        if scale is not None:
            kwargs["scale"] = scale
        raw_endpoints = support_method(*shapes, **kwargs)
        return (float(raw_endpoints[0]), float(raw_endpoints[1]))
    standard_support = getattr(distribution, "standard_support", None)
    if standard_support is not None:
        raw_lower, raw_upper = standard_support
        scale_factor = 1.0 if scale is None else scale
        lower_value = (
            float(raw_lower)
            if not math.isfinite(float(raw_lower))
            else location + scale_factor * float(raw_lower)
        )
        upper_value = (
            float(raw_upper)
            if not math.isfinite(float(raw_upper))
            else location + scale_factor * float(raw_upper)
        )
        return (lower_value, upper_value)
    raise AttributeError(
        "Distribution object must define either a callable 'support' method or 'standard_support'."
    )


def describe_support(
    distribution: Any,
    parameters: dict[str, float],
    bounds: dict[str, tuple[float, float]],
) -> dict[str, dict[str, Any]]:
    """Classify support endpoints as unbounded, fixed, estimated, or indeterminate."""
    shape_names = [name for name in parameters if name not in {"loc", "scale"}]
    shapes = [parameters[name] for name in shape_names]
    endpoints = _resolve_support_endpoints(distribution, shapes, parameters)
    free_parameters = {name for name, interval in bounds.items() if interval[0] != interval[1]}
    distribution_name = getattr(distribution, "name", None)
    is_truncated = distribution_name in TRUNCATED_WEIBULL_FAMILIES
    constant_default_support = bool(getattr(distribution, "has_constant_standard_support", False))
    location = float(parameters.get("loc", 0.0))
    scale = float(parameters.get("scale", 1.0))
    description: dict[str, dict[str, Any]] = {}
    for index, endpoint in enumerate(("lower", "upper")):
        value = float(endpoints[index])
        related: list[str] = []
        if not math.isfinite(value):
            nature = "unbounded"
        elif is_truncated:
            if endpoint == "upper":
                related = ["trunc_right"] if "trunc_right" in free_parameters else []
            elif getattr(distribution, "direction", None) == "right":
                related = ["loc"] if "loc" in free_parameters else []
            else:
                related = [name for name in ("loc", "trunc_left") if name in free_parameters]
            nature = "estimated" if related else "fixed"
        else:
            if "loc" in free_parameters:
                related.append("loc")
            standardized = (value - location) / scale
            if "scale" in free_parameters and standardized != 0:
                related.append("scale")
            if related:
                nature = "estimated"
            elif constant_default_support or not (free_parameters & set(shape_names)):
                nature = "fixed"
            else:
                # A shape parameter may alter support outside the fitted neighborhood.
                # Absence of local variation does not prove globally fixed support.
                nature = "indeterminate"
        description[endpoint] = {
            "value": value if math.isfinite(value) else None,
            "nature": nature,
            "related_parameters": related,
        }
    return description


def evaluate_constraints(
    distribution: Any,
    sample: np.ndarray,
    parameters: dict[str, float],
    bounds: dict[str, tuple[float, float]],
    data_type: str,
    log_probabilities: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Evaluate search bounds, support contact, singular density spikes, and tail information."""
    criteria: list[dict[str, Any]] = []
    support = describe_support(distribution, parameters, bounds)
    for name, value in parameters.items():
        lower, upper = bounds[name]
        if lower == upper:
            continue
        distance = min(abs(value - lower), abs(upper - value))
        tolerance = 1e-4 * (upper - lower)
        if distance <= tolerance:
            criteria.append(
                {
                    "code": "parameter_bounds",
                    "severity": "warning",
                    "blocking": False,
                    "heuristic": True,
                    "passed": False,
                    "rule": (
                        "Relative proximity to a search bound is a numerical screening check; "
                        "investigate sensitivity to wider bounds without automatic exclusion."
                    ),
                    "message": "Parameter estimate is close to a configured search bound.",
                    "evidence": {
                        "parameter": name,
                        "value": value,
                        "bounds": [lower, upper],
                        "distance": distance,
                        "tolerance": tolerance,
                    },
                    "parameter": name,
                    "value": value,
                    "bounds": [lower, upper],
                    "distance": distance,
                    "tolerance": tolerance,
                }
            )
    support_tolerance = 1e-4 * max(float(np.ptp(sample)), 1.0)
    if data_type == "continuous":
        for endpoint, observed in (
            ("lower", float(np.min(sample))),
            ("upper", float(np.max(sample))),
        ):
            endpoint_info = support[endpoint]
            boundary = endpoint_info["value"]
            if endpoint_info["nature"] in {"fixed", "unbounded"}:
                continue
            if boundary is not None and abs(observed - boundary) <= support_tolerance:
                distance = abs(observed - boundary)
                criteria.append(
                    {
                        "code": "domain_support",
                        "severity": "warning",
                        "blocking": False,
                        "heuristic": True,
                        "passed": False,
                        "rule": (
                            "Proximity to an estimated or indeterminately dependent support "
                            "boundary requires inspecting the parameterization; it neither "
                            "proves irregularity nor excludes the model."
                        ),
                        "message": "Check information-criterion regularity for this family.",
                        "evidence": {
                            "nature": endpoint_info["nature"],
                            "endpoint": endpoint,
                            "observed": observed,
                            "boundary": boundary,
                            "distance": distance,
                            "tolerance": support_tolerance,
                        },
                        "nature": endpoint_info["nature"],
                        "endpoint": endpoint,
                        "observed": observed,
                        "boundary": boundary,
                        "distance": distance,
                        "tolerance": support_tolerance,
                    }
                )
        shapes = [value for name, value in parameters.items() if name not in {"loc", "scale"}]
        kwargs = {"loc": parameters["loc"], "scale": parameters["scale"]}
        offset = 1e-7 * max(float(np.ptp(sample)), 1.0)
        neighbor_logpdf = np.maximum(
            distribution.logpdf(sample - offset, *shapes, **kwargs),
            distribution.logpdf(sample + offset, *shapes, **kwargs),
        )
        finite_mask = np.isfinite(neighbor_logpdf)
        differences = log_probabilities[finite_mask] - neighbor_logpdf[finite_mask]
        if np.any(differences > math.log(100)):
            max_log_difference = float(np.max(differences))
            log_threshold = math.log(100)
            affected_observations = int(np.sum(differences > log_threshold))
            criteria.append(
                {
                    "code": "singular_density",
                    "severity": "error",
                    "blocking": True,
                    "heuristic": True,
                    "passed": False,
                    "rule": (
                        "Suspend recommendation when density at an observation exceeds 100 times "
                        "the maximum density at its immediate neighbors. This is an operational "
                        "heuristic safeguard, not a proof of mathematical singularity."
                    ),
                    "message": "Extreme local density variation requires investigation.",
                    "evidence": {
                        "max_log_difference": max_log_difference,
                        "log_threshold": log_threshold,
                        "offset": offset,
                        "affected_observations": affected_observations,
                    },
                    "max_log_difference": max_log_difference,
                    "log_threshold": log_threshold,
                    "offset": offset,
                    "affected_observations": affected_observations,
                }
            )
    if getattr(distribution, "name", None) == "crystalball":
        transition = parameters["loc"] - parameters["beta"] * parameters["scale"]
        sample_min, sample_max = float(np.min(sample)), float(np.max(sample))
        if transition < sample_min or transition > sample_max:
            criteria.append(
                {
                    "code": "tail_information",
                    "severity": "warning",
                    "blocking": False,
                    "heuristic": False,
                    "passed": False,
                    "rule": (
                        "A transition outside the observed range limits tail information; "
                        "it does not demonstrate exact equivalence to the Normal distribution "
                        "or non-identifiability."
                    ),
                    "message": (
                        "The core-to-tail transition lies outside the observed sample range."
                    ),
                    "evidence": {
                        "transition": transition,
                        "minimum": sample_min,
                        "maximum": sample_max,
                    },
                    "transition": transition,
                    "minimum": sample_min,
                    "maximum": sample_max,
                }
            )
    return criteria, support
