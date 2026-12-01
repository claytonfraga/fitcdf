"""Standalone statistical parameter estimators for fitcdf.

Implements five estimation methods (maximum likelihood, method of moments,
quantile matching, minimum Cramer-von Mises distance, and maximum product of
spacings) using analytical closed-form solutions and bounded numerical
optimization via scipy.optimize, with zero scipy.stats or scikit-learn imports.
"""

from __future__ import annotations

import math
import time
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import optimize, special

from fitcdf.diagnostics import evaluate_diagnostics
from fitcdf.distributions import get_distribution
from fitcdf.distributions.base import DistributionModel, clip_initial_guess
from fitcdf.distributions.truncated_weibull import (
    TRUNCATED_WEIBULL_FAMILIES,
    TruncatedWeibullDistribution,
)
from fitcdf.fit_validation import evaluate_constraints
from fitcdf.ranking import calculate_criteria

__all__ = [
    "prepare_bounds",
    "fit_family",
    "mean_log_spacings",
]

_VALID_METHODS: tuple[str, ...] = ("mle", "moments", "quantiles", "distance", "spacings")
_GL_NODES_64, _GL_WEIGHTS_64 = special.roots_legendre(64)
_GL_PROBS_64: np.ndarray = 0.5 * (_GL_NODES_64 + 1.0)
_GL_WEIGHTS_SCALED_64: np.ndarray = 0.5 * _GL_WEIGHTS_64
_BOUNDED_SHAPE_DEFAULTS: dict[str, tuple[float, float]] = {
    "tukeylambda": (-5.0, 10.0),
    "genextreme": (-5.0, 5.0),
    "genpareto": (-5.0, 5.0),
    "skewnorm": (-50.0, 50.0),
}


def mean_log_spacings(cdf_values: np.ndarray) -> float:
    """Compute mean log spacing (1/(n+1)) * sum(log(D_i)) for ascending CDF values.

    Higher (less negative) values indicate spacings closer to uniform.
    Returns -inf if any spacing is non-positive or non-finite.
    """
    ordered_cdfs = np.asarray(cdf_values, dtype=float)
    if ordered_cdfs.ndim != 1 or ordered_cdfs.size == 0:
        return -math.inf
    if not np.all(np.isfinite(ordered_cdfs)):
        return -math.inf
    spacings = np.diff(np.concatenate(([0.0], ordered_cdfs, [1.0])))
    if not np.all(np.isfinite(spacings) & (spacings > 0.0)):
        return -math.inf
    return float(np.mean(np.log(spacings)))


def _probe_standard_lower_support(distribution: Any) -> float:
    """Inspect standard lower support endpoint for a DistributionModel."""
    if not hasattr(distribution, "standard_support"):
        return -math.inf
    probe_shapes: dict[str, float] = {}
    for spec in distribution.param_info():
        if spec.name in {"loc", "scale"}:
            continue
        domain_low, domain_high = spec.domain
        if spec.integrality:
            if math.isfinite(domain_low):
                probe_shapes[spec.name] = float(max(1, math.ceil(domain_low)))
            else:
                probe_shapes[spec.name] = 1.0
        elif math.isfinite(domain_low) and math.isfinite(domain_high):
            probe_shapes[spec.name] = 0.5 * (domain_low + domain_high)
        elif math.isfinite(domain_low):
            probe_shapes[spec.name] = domain_low + 1.0
        elif math.isfinite(domain_high):
            probe_shapes[spec.name] = domain_high - 1.0
        else:
            probe_shapes[spec.name] = 0.1
    try:
        std_low, _std_high = distribution.standard_support(**probe_shapes)
        return float(std_low)
    except Exception:
        return -math.inf


def prepare_bounds(
    distribution: Any,
    observations: Any,
    supplied_bounds: dict[str, tuple[float, float]] | None = None,
) -> dict[str, tuple[float, float]]:
    """Build finite, data-aware search intervals for all parameters of a distribution."""
    sample = np.asarray(observations, dtype=float)
    if sample.ndim != 1 or sample.size == 0 or not np.all(np.isfinite(sample)):
        raise ValueError("observations must be a non-empty finite 1D numeric array.")

    sample_min = float(np.min(sample))
    sample_max = float(np.max(sample))
    raw_span = max(float(np.ptp(sample)), float(np.std(sample)))
    magnitude = max(abs(sample_min), abs(sample_max))
    sample_span = raw_span if raw_span > 0.0 else (magnitude * 1e-6 if magnitude > 0.0 else 1.0)
    sample_span = max(sample_span, 1e-300)
    max_abs = max(magnitude, 1.0)

    supplied = dict(supplied_bounds or {})
    param_specs = distribution.param_info()
    valid_names = {spec.name for spec in param_specs}
    unknown_names = set(supplied) - valid_names
    if unknown_names:
        raise ValueError(
            "Supplied bounds contain unknown parameters for this family: "
            + ", ".join(sorted(unknown_names))
        )

    family_id = getattr(distribution, "identifier", getattr(distribution, "name", ""))
    is_truncated = isinstance(distribution, TruncatedWeibullDistribution) or (
        family_id in TRUNCATED_WEIBULL_FAMILIES
    )
    three_parameters = bool(getattr(distribution, "three_parameters", False))
    if is_truncated and not three_parameters and sample_min <= 0.0:
        raise ValueError(
            "2-parameter truncated Weibull requires strictly positive observations (loc=0)."
        )

    is_discrete = getattr(distribution, "data_type", "continuous") == "discrete"
    std_lower = (
        -math.inf if (is_truncated or is_discrete) else _probe_standard_lower_support(distribution)
    )

    bounds: dict[str, tuple[float, float]] = {}
    for spec in param_specs:
        domain_low, domain_high = spec.domain
        if spec.name == "loc":
            if is_truncated and three_parameters:
                interval = (sample_min - 2.0 * sample_span, sample_min - 1e-5 * sample_span)
            elif is_truncated:
                interval = (0.0, 0.0)
            elif is_discrete or getattr(spec, "default_fixed", False):
                interval = (0.0, 0.0)
            elif family_id == "uniform":
                interval = (sample_min - 2.0 * sample_span, sample_max + 2.0 * sample_span)
            elif math.isfinite(std_lower) and std_lower >= 0.0:
                interval = (0.0, 0.0)
            else:
                interval = (sample_min - 2.0 * sample_span, sample_max + 2.0 * sample_span)
        elif spec.name == "scale":
            scale_low = max(sample_span * 1e-6, 1e-300)
            upper_scale = max(sample_span * 100.0, magnitude * 100.0, scale_low * 1e6)
            interval = (scale_low, upper_scale)
        elif spec.name == "trunc_left":
            if three_parameters:
                interval = (sample_min - 2.0 * sample_span, sample_min)
            else:
                interval = (0.0, sample_min)
        elif spec.name == "trunc_right":
            interval = (sample_max, sample_max + 5.0 * sample_span)
        elif is_truncated and spec.name == "c":
            interval = (0.05, 50.0)
        elif spec.integrality:
            if family_id == "randint" and spec.name == "low":
                margin = max(10, int(math.ceil(sample_span)))
                interval = (float(math.floor(sample_min) - margin), float(math.floor(sample_min)))
            elif family_id == "randint" and spec.name == "high":
                margin = max(10, int(math.ceil(sample_span)))
                interval = (
                    float(math.ceil(sample_max) + 1),
                    float(math.ceil(sample_max) + margin + 1),
                )
            elif family_id in {"binom", "betabinom"} and spec.name == "n":
                min_trials = max(1, int(math.ceil(sample_max)))
                max_trials = max(min_trials + 100, int(math.ceil(4.0 * max_abs)))
                interval = (float(min_trials), float(max_trials))
            elif family_id == "hypergeom":
                min_count = max(
                    int(math.ceil(domain_low)) if math.isfinite(domain_low) else 0,
                    int(math.ceil(sample_max)),
                )
                max_count = max(min_count + 200, int(math.ceil(6.0 * max_abs)))
                interval = (float(min_count), float(max_count))
            else:
                generic_limit = max(100.0, 2.0 * max_abs)
                interval = (
                    max(domain_low, -generic_limit),
                    min(domain_high, generic_limit),
                )
        else:
            if family_id in _BOUNDED_SHAPE_DEFAULTS and not (
                math.isfinite(domain_low) or math.isfinite(domain_high)
            ):
                interval = _BOUNDED_SHAPE_DEFAULTS[family_id]
            elif math.isfinite(domain_low) and math.isfinite(domain_high):
                span = domain_high - domain_low
                inset = min(1e-6 * span, 1e-6)
                interval = (domain_low + inset, domain_high - inset)
            elif math.isfinite(domain_low):
                upper_shape = max(100.0, 4.0 * max_abs)
                interval = (domain_low + 1e-4, upper_shape)
            elif math.isfinite(domain_high):
                lower_shape = -max(100.0, 4.0 * max_abs)
                interval = (lower_shape, domain_high - 1e-4)
            else:
                interval = (-100.0, 100.0)

        if spec.name in supplied:
            raw_pair = supplied[spec.name]
            if (
                not isinstance(raw_pair, (list, tuple))
                or len(raw_pair) != 2
                or not all(
                    isinstance(val, (int, float))
                    and not isinstance(val, bool)
                    and math.isfinite(val)
                    for val in raw_pair
                )
            ):
                raise ValueError(
                    f"Bound for parameter '{spec.name}' must be a pair of finite numbers."
                )
            interval = (float(raw_pair[0]), float(raw_pair[1]))

        clamped_low = max(float(domain_low), float(interval[0]))
        clamped_high = min(float(domain_high), float(interval[1]))
        if spec.integrality:
            clamped_low = float(math.ceil(clamped_low))
            clamped_high = float(math.floor(clamped_high))

        if (
            clamped_low > clamped_high
            or not math.isfinite(clamped_low)
            or not math.isfinite(clamped_high)
        ):
            raise ValueError(
                f"Bounds for parameter '{spec.name}' are incompatible with its domain."
            )
        bounds[spec.name] = (clamped_low, clamped_high)

    return bounds


def _split_parameter_args(
    param_names: tuple[str, ...],
    parameters: dict[str, float],
    data_type: str,
) -> tuple[list[float], dict[str, float]]:
    """Split a parameter mapping into positional shapes and loc/scale keyword arguments."""
    shapes = [float(parameters[name]) for name in param_names if name not in {"loc", "scale"}]
    kwargs: dict[str, float] = {"loc": float(parameters["loc"])}
    if data_type == "continuous":
        kwargs["scale"] = float(parameters["scale"])
    return shapes, kwargs


def _eval_log_density(
    distribution: Any,
    values: np.ndarray,
    param_names: tuple[str, ...],
    parameters: dict[str, float],
    data_type: str,
) -> np.ndarray:
    """Evaluate logpdf (continuous) or logpmf (discrete) with positional shapes."""
    shapes, kwargs = _split_parameter_args(param_names, parameters, data_type)
    if data_type == "continuous":
        return np.asarray(distribution.logpdf(values, *shapes, **kwargs), dtype=float)
    return np.asarray(distribution.logpmf(values, *shapes, **kwargs), dtype=float)


def _eval_cdf(
    distribution: Any,
    values: np.ndarray,
    param_names: tuple[str, ...],
    parameters: dict[str, float],
    data_type: str,
) -> np.ndarray:
    """Evaluate cumulative distribution function with positional shapes."""
    shapes, kwargs = _split_parameter_args(param_names, parameters, data_type)
    return np.asarray(distribution.cdf(values, *shapes, **kwargs), dtype=float)


def _eval_ppf(
    distribution: Any,
    probabilities: np.ndarray,
    param_names: tuple[str, ...],
    parameters: dict[str, float],
    data_type: str,
) -> np.ndarray:
    """Evaluate quantile function with positional shapes."""
    shapes, kwargs = _split_parameter_args(param_names, parameters, data_type)
    return np.asarray(distribution.ppf(probabilities, *shapes, **kwargs), dtype=float)


def _support_contains_sample(
    distribution: Any,
    sample_min: float,
    sample_max: float,
    param_names: tuple[str, ...],
    parameters: dict[str, float],
    data_type: str,
) -> bool:
    """Fast support check rejecting out-of-support candidates before costly evaluations."""
    shapes, kwargs = _split_parameter_args(param_names, parameters, data_type)
    try:
        low, high = distribution.support(*shapes, **kwargs)
    except Exception:
        return False
    if math.isnan(low) or math.isnan(high):
        return False
    return bool(sample_min >= low and sample_max <= high)


def _has_finite_moments(family_id: str, params: dict[str, float], order: int) -> bool:
    """Verify analytical existence of moments up to `order` for heavy-tailed families."""
    threshold = float(order)
    if family_id == "t":
        return params["df"] > threshold
    if family_id == "pareto":
        return params["b"] > threshold
    if family_id in {"lomax", "fisk"}:
        return params["c"] > threshold
    if family_id == "burr12":
        return params["c"] * params["d"] > threshold
    if family_id == "invgamma":
        return params["a"] > threshold
    if family_id == "f":
        return params["dfd"] > 2.0 * threshold
    if family_id == "genpareto":
        return params["c"] < 1.0 / threshold
    if family_id == "genextreme":
        return params["c"] > -1.0 / threshold
    if family_id == "tukeylambda":
        return params["lam"] > -1.0 / threshold
    if family_id == "crystalball":
        return params["m"] > threshold + 1.0
    return True


def _validate_discrete_support(
    family_id: str,
    sample_min: float,
    sample_max: float,
    bounds: dict[str, tuple[float, float]],
) -> str | None:
    """Reject out-of-support discrete samples before invoking numerical optimizers."""
    loc_low, loc_high = bounds.get("loc", (0.0, 0.0))
    if family_id == "bernoulli":
        if sample_min < loc_low or sample_max > loc_high + 1.0:
            return (
                "Bernoulli requires binary observations in {loc, loc + 1}; "
                "sample contains out-of-support values."
            )
        return None
    if family_id in {"geom", "logser", "zipf"}:
        if sample_min < loc_low + 1.0:
            return (
                f"Family '{family_id}' requires integer observations >= loc + 1; "
                "sample contains values below its support."
            )
        return None
    if family_id in {
        "poisson",
        "binom",
        "nbinom",
        "betabinom",
        "hypergeom",
        "planck",
        "poisson_binomial",
    }:
        if sample_min < loc_low:
            return (
                f"Family '{family_id}' requires integer observations >= loc; "
                "sample contains values below its support."
            )
    return None


def _within_bounds_and_domain(
    distribution: Any,
    candidate: dict[str, float],
    bounds: dict[str, tuple[float, float]],
) -> bool:
    """Check that all candidate parameters lie inside both configured bounds and strict domains."""
    for spec in distribution.param_info():
        if spec.name not in candidate:
            return False
        value = float(candidate[spec.name])
        if not math.isfinite(value):
            return False
        bound_low, bound_high = bounds[spec.name]
        bound_tol = max(1e-12 * max(abs(bound_low), abs(bound_high)), 1e-300)
        if value < bound_low - bound_tol or value > bound_high + bound_tol:
            return False
        domain_low, domain_high = spec.domain
        if spec.integrality:
            if abs(value - round(value)) > 1e-12:
                return False
            if value < domain_low or value > domain_high:
                return False
        else:
            if math.isfinite(domain_low) and domain_low != domain_high and value <= domain_low:
                return False
            if math.isfinite(domain_high) and domain_low != domain_high and value >= domain_high:
                return False
    return True


def _try_analytical_mle(
    family_id: str,
    distribution: Any,
    sample: np.ndarray,
    bounds: dict[str, tuple[float, float]],
    param_names: tuple[str, ...],
    data_type: str,
) -> dict[str, float] | None:
    """Compute exact closed-form MLE when bounds do not conflict with the analytical solution."""
    loc_low, loc_high = bounds["loc"]
    loc_fixed = loc_low == loc_high
    candidate: dict[str, float] | None = None

    if family_id == "norm":
        scale_low, scale_high = bounds["scale"]
        scale_fixed = scale_low == scale_high
        if not loc_fixed and not scale_fixed:
            mean_val = float(np.mean(sample))
            std_val = float(np.std(sample, ddof=0))
            candidate = {"loc": mean_val, "scale": std_val}
        elif loc_fixed and not scale_fixed:
            rms_val = float(math.sqrt(float(np.mean(np.square(sample - loc_low)))))
            candidate = {"loc": loc_low, "scale": rms_val}
        elif not loc_fixed and scale_fixed:
            candidate = {"loc": float(np.mean(sample)), "scale": scale_low}
    elif family_id == "expon":
        scale_low, scale_high = bounds["scale"]
        if scale_low != scale_high:
            if loc_fixed:
                if float(np.min(sample)) >= loc_low:
                    candidate = {"loc": loc_low, "scale": float(np.mean(sample - loc_low))}
            else:
                sample_min = float(np.min(sample))
                candidate = {"loc": sample_min, "scale": float(np.mean(sample - sample_min))}
    elif family_id == "uniform":
        scale_low, scale_high = bounds["scale"]
        if scale_low != scale_high:
            sample_min = float(np.min(sample))
            sample_max = float(np.max(sample))
            if loc_fixed:
                if sample_min >= loc_low and sample_max > loc_low:
                    candidate = {"loc": loc_low, "scale": sample_max - loc_low}
            else:
                if sample_max > sample_min:
                    candidate = {"loc": sample_min, "scale": sample_max - sample_min}
    elif family_id == "laplace":
        scale_low, scale_high = bounds["scale"]
        if scale_low != scale_high:
            loc_est = loc_low if loc_fixed else float(np.median(sample))
            scale_est = float(np.mean(np.abs(sample - loc_est)))
            candidate = {"loc": loc_est, "scale": scale_est}
    elif family_id == "lognorm":
        scale_low, scale_high = bounds["scale"]
        shape_low, shape_high = bounds["s"]
        if loc_fixed and scale_low != scale_high and shape_low != shape_high:
            if float(np.min(sample)) > loc_low:
                log_shifted = np.log(sample - loc_low)
                sigma_est = float(np.std(log_shifted, ddof=0))
                scale_est = float(math.exp(float(np.mean(log_shifted))))
                candidate = {"s": sigma_est, "loc": loc_low, "scale": scale_est}
    elif family_id == "rayleigh":
        scale_low, scale_high = bounds["scale"]
        if loc_fixed and scale_low != scale_high and float(np.min(sample)) >= loc_low:
            shifted = sample - loc_low
            scale_est = float(math.sqrt(0.5 * float(np.mean(np.square(shifted)))))
            candidate = {"loc": loc_low, "scale": scale_est}
    elif family_id == "halfnorm":
        scale_low, scale_high = bounds["scale"]
        if loc_fixed and scale_low != scale_high and float(np.min(sample)) >= loc_low:
            shifted = sample - loc_low
            scale_est = float(math.sqrt(float(np.mean(np.square(shifted)))))
            candidate = {"loc": loc_low, "scale": scale_est}
    elif family_id == "bernoulli" and loc_fixed:
        shifted = sample - loc_low
        if np.all((shifted == 0.0) | (shifted == 1.0)):
            prob_est = float(np.mean(shifted))
            candidate = {"p": prob_est, "loc": loc_low}
    elif family_id == "poisson" and loc_fixed:
        shifted = sample - loc_low
        if np.all(shifted >= 0.0) and np.all(shifted == np.floor(shifted)):
            rate_est = float(np.mean(shifted))
            candidate = {"mu": rate_est, "loc": loc_low}
    elif family_id == "geom" and loc_fixed:
        shifted = sample - loc_low
        if np.all(shifted >= 1.0) and np.all(shifted == np.floor(shifted)):
            mean_val = float(np.mean(shifted))
            if mean_val > 1.0:
                candidate = {"p": 1.0 / mean_val, "loc": loc_low}
    elif family_id == "planck" and loc_fixed:
        shifted = sample - loc_low
        if np.all(shifted >= 0.0) and np.all(shifted == np.floor(shifted)):
            mean_val = float(np.mean(shifted))
            if mean_val > 0.0:
                candidate = {"lambda_": math.log1p(1.0 / mean_val), "loc": loc_low}
    elif family_id == "randint" and loc_fixed:
        shifted = sample - loc_low
        if np.all(shifted == np.floor(shifted)):
            low_est = float(math.floor(float(np.min(shifted))))
            high_est = float(math.ceil(float(np.max(shifted))) + 1)
            candidate = {"low": low_est, "high": high_est, "loc": loc_low}

    if candidate is None:
        return None

    ordered_candidate = {name: float(candidate[name]) for name in param_names}
    if not _within_bounds_and_domain(distribution, ordered_candidate, bounds):
        return None
    log_probs = _eval_log_density(distribution, sample, param_names, ordered_candidate, data_type)
    if not np.all(np.isfinite(log_probs)):
        return None
    return ordered_candidate


def _initial_guess_for_distribution(
    distribution: Any,
    sample: np.ndarray,
    bounds: dict[str, tuple[float, float]],
) -> dict[str, float]:
    """Produce a bound-clipped starting parameter estimate for any catalog model."""
    if isinstance(distribution, DistributionModel):
        return distribution.initial_guess(sample, bounds)

    # Tailored starting values for TruncatedWeibullDistribution
    sample_min = float(np.min(sample))
    sample_max = float(np.max(sample))
    raw_span = max(float(np.ptp(sample)), float(np.std(sample)))
    sample_span = max(raw_span if raw_span > 0.0 else 1.0, 1e-300)
    loc_low, loc_high = bounds["loc"]
    if loc_low == loc_high:
        loc_guess = loc_low
    else:
        loc_guess = min(max(sample_min - 0.1 * sample_span, loc_low), loc_high)

    shifted = np.maximum(sample - loc_guess, max(sample_span * 1e-9, 1e-300))
    sorted_shifted = np.sort(shifted)
    ranks = (np.arange(1, sorted_shifted.size + 1, dtype=float) - 0.5) / float(sorted_shifted.size)
    log_vals = np.log(sorted_shifted)
    weibull_y = np.log(-np.log1p(-np.clip(ranks, 1e-6, 1.0 - 1e-6)))
    if float(np.var(log_vals)) > 1e-12:
        slope = float(np.cov(log_vals, weibull_y, ddof=0)[0, 1] / np.var(log_vals))
        intercept = float(np.mean(weibull_y) - slope * np.mean(log_vals))
        shape_guess = min(max(slope, 0.2), 20.0)
        scale_guess = float(math.exp(-intercept / shape_guess))
    else:
        shape_guess = 1.5
        scale_guess = max(float(np.mean(shifted)), 1e-3)

    proposed: dict[str, float] = {
        "c": shape_guess,
        "loc": loc_guess,
        "scale": scale_guess,
    }
    threshold_name = getattr(distribution, "threshold_name", "trunc_left")
    if threshold_name == "trunc_left":
        proposed["trunc_left"] = max(loc_guess, sample_min - 0.01 * sample_span)
    else:
        proposed["trunc_right"] = sample_max + 0.05 * sample_span

    param_specs = tuple(distribution.param_info())
    return clip_initial_guess(proposed, bounds, param_specs)


def _interior_optimizer_bounds(
    distribution: Any,
    bounds: dict[str, tuple[float, float]],
    free_names: list[str],
) -> list[tuple[float, float]]:
    """Construct strict interior search intervals for continuous free parameters."""
    spec_map = {spec.name: spec for spec in distribution.param_info()}
    result: list[tuple[float, float]] = []
    for name in free_names:
        low, high = bounds[name]
        spec = spec_map[name]
        domain_low, domain_high = spec.domain
        span = high - low
        margin = min(1e-6 * span, 1e-9) if span > 0.0 else 0.0
        adj_low = low + margin if (math.isfinite(domain_low) and low <= domain_low) else low
        adj_high = high - margin if (math.isfinite(domain_high) and high >= domain_high) else high
        if adj_low >= adj_high:
            mid = 0.5 * (low + high)
            result.append((mid, mid))
        else:
            result.append((adj_low, adj_high))
    return result


def _build_start_vectors(
    base_guess: dict[str, float],
    free_names: list[str],
    free_bounds: list[tuple[float, float]],
    rng: np.random.Generator,
    extra_starts: int = 5,
) -> list[np.ndarray]:
    """Generate deterministic multi-start initial vectors strictly inside free_bounds."""
    base_vector = np.array([base_guess[name] for name in free_names], dtype=float)
    lows = np.array([pair[0] for pair in free_bounds], dtype=float)
    highs = np.array([pair[1] for pair in free_bounds], dtype=float)
    clipped_base = np.clip(base_vector, lows, highs)
    starts: list[np.ndarray] = [clipped_base]

    spans = np.maximum(highs - lows, 1e-300)
    for start_index in range(extra_starts):
        candidate = clipped_base.copy()
        for dim_index in range(len(free_names)):
            dim_low = lows[dim_index]
            dim_high = highs[dim_index]
            if start_index == extra_starts - 1:
                # Include one broader quasi-uniform exploration point inside the box.
                if dim_low > 0.0 and dim_high / max(dim_low, 1e-300) > 50.0:
                    log_draw = rng.uniform(math.log(dim_low), math.log(dim_high))
                    candidate[dim_index] = math.exp(log_draw)
                else:
                    candidate[dim_index] = rng.uniform(dim_low, dim_high)
            else:
                if dim_low > 0.0 and candidate[dim_index] > 0.0:
                    factor = math.exp(float(rng.normal(0.0, 0.35)))
                    candidate[dim_index] = candidate[dim_index] * factor
                else:
                    step_scale = min(0.15 * spans[dim_index], max(abs(candidate[dim_index]), 1.0))
                    candidate[dim_index] = candidate[dim_index] + float(rng.normal(0.0, step_scale))
        starts.append(np.clip(candidate, lows, highs))
    return starts


def _fit_binom_mle(
    distribution: Any,
    unique_values: np.ndarray,
    unique_counts: np.ndarray,
    sample_mean: float,
    sample_max: float,
    bounds: dict[str, tuple[float, float]],
    budget: int,
) -> tuple[dict[str, float] | None, float, bool, int]:
    """Exact profile-likelihood integer search for Binomial (n, p)."""
    loc_fixed = bounds["loc"][0]
    shifted_unique = unique_values - loc_fixed
    shifted_max = sample_max - loc_fixed
    shifted_mean = sample_mean - loc_fixed
    if np.any(shifted_unique < 0.0) or np.any(shifted_unique != np.floor(shifted_unique)):
        return None, math.inf, False, 0

    n_low = max(int(math.ceil(bounds["n"][0])), int(math.ceil(shifted_max)), 1)
    n_high = int(math.floor(bounds["n"][1]))
    if n_low > n_high:
        return None, math.inf, False, 0

    prob_low, prob_high = bounds["p"]
    prob_fixed = prob_low == prob_high
    prob_eps = 1e-9
    evaluations = 0
    cache: dict[int, tuple[float, float]] = {}

    def eval_trials(trial_count: int) -> tuple[float, float]:
        nonlocal evaluations
        if trial_count in cache:
            return cache[trial_count]
        evaluations += 1
        if prob_fixed:
            prob_val = prob_low
        else:
            raw_prob = shifted_mean / float(trial_count)
            eff_low = max(prob_low, prob_eps)
            eff_high = min(prob_high, 1.0 - prob_eps)
            prob_val = min(max(raw_prob, eff_low), eff_high)
        log_masses = np.asarray(
            distribution.logpmf(unique_values, float(trial_count), prob_val, loc=loc_fixed),
            dtype=float,
        )
        if not np.all(np.isfinite(log_masses)):
            cache[trial_count] = (math.inf, prob_val)
            return math.inf, prob_val
        nll = -float(np.dot(unique_counts, log_masses))
        cache[trial_count] = (nll, prob_val)
        return nll, prob_val

    # Evaluate dense region near shifted_max plus geometric grid up to n_high.
    candidates: list[int] = list(range(n_low, min(n_high, n_low + 80) + 1))
    cursor = n_low + 80
    step = 2
    while cursor < n_high and len(candidates) < max(120, budget // 3):
        cursor = min(n_high, cursor + step)
        candidates.append(cursor)
        step = max(step + 1, int(step * 1.25))

    best_n = n_low
    best_nll = math.inf
    best_prob = 0.5
    for candidate_n in candidates:
        if evaluations >= budget:
            break
        nll, prob_val = eval_trials(candidate_n)
        if nll < best_nll:
            best_nll = nll
            best_n = candidate_n
            best_prob = prob_val

    # Local integer hill-climb around best_n to verify exact integer optimum.
    converged = False
    while evaluations < budget:
        improved = False
        for delta in (-1, 1, -2, 2, -5, 5):
            neighbor_n = best_n + delta
            if neighbor_n < n_low or neighbor_n > n_high:
                continue
            if evaluations >= budget:
                break
            nll, prob_val = eval_trials(neighbor_n)
            if nll < best_nll - 1e-12:
                best_nll = nll
                best_n = neighbor_n
                best_prob = prob_val
                improved = True
        if not improved:
            converged = math.isfinite(best_nll)
            break

    if not math.isfinite(best_nll):
        return None, math.inf, False, evaluations
    return (
        {"n": float(best_n), "p": float(best_prob), "loc": float(loc_fixed)},
        best_nll,
        converged,
        evaluations,
    )


def _fit_hypergeom_mle(
    distribution: Any,
    unique_values: np.ndarray,
    unique_counts: np.ndarray,
    sample_min: float,
    sample_max: float,
    sample_mean: float,
    bounds: dict[str, tuple[float, float]],
    budget: int,
) -> tuple[dict[str, float] | None, float, bool, int]:
    """Moment-guided integer grid plus coordinate ascent for Hypergeometric (M, n, N)."""
    loc_fixed = bounds["loc"][0]
    shifted_unique = unique_values - loc_fixed
    if np.any(shifted_unique < 0.0) or np.any(shifted_unique != np.floor(shifted_unique)):
        return None, math.inf, False, 0

    min_obs = int(round(sample_min - loc_fixed))
    max_obs = int(round(sample_max - loc_fixed))
    mean_obs = float(sample_mean - loc_fixed)

    pop_low = max(int(math.ceil(bounds["M"][0])), max_obs, 1)
    pop_high = int(math.floor(bounds["M"][1]))
    succ_low = max(int(math.ceil(bounds["n"][0])), max_obs, 0)
    succ_high = int(math.floor(bounds["n"][1]))
    draw_low = max(int(math.ceil(bounds["N"][0])), max_obs, 0)
    draw_high = int(math.floor(bounds["N"][1]))
    if pop_low > pop_high or succ_low > succ_high or draw_low > draw_high:
        return None, math.inf, False, 0

    evaluations = 0
    cache: dict[tuple[int, int, int], float] = {}

    def eval_triple(pop_size: int, succ_count: int, draw_count: int) -> float:
        nonlocal evaluations
        if (
            pop_size < pop_low
            or pop_size > pop_high
            or succ_count < succ_low
            or succ_count > succ_high
            or draw_count < draw_low
            or draw_count > draw_high
            or succ_count > pop_size
            or draw_count > pop_size
            or pop_size < succ_count + draw_count - min_obs
        ):
            return math.inf
        key = (pop_size, succ_count, draw_count)
        if key in cache:
            return cache[key]
        evaluations += 1
        log_masses = np.asarray(
            distribution.logpmf(
                unique_values,
                float(pop_size),
                float(succ_count),
                float(draw_count),
                loc=loc_fixed,
            ),
            dtype=float,
        )
        nll = (
            -float(np.dot(unique_counts, log_masses))
            if np.all(np.isfinite(log_masses))
            else math.inf
        )
        cache[key] = nll
        return nll

    # Moment-guided candidate generation around feasible (n, N) pairs.
    max_scan = min(35, max(10, int(math.sqrt(max(budget // 6, 16)))))
    succ_end = min(succ_high, succ_low + max_scan)
    draw_end = min(draw_high, draw_low + max_scan)
    top_candidates: list[tuple[float, tuple[int, int, int]]] = []

    for succ_cand in range(succ_low, succ_end + 1):
        for draw_cand in range(draw_low, draw_end + 1):
            if evaluations >= int(budget * 0.65):
                break
            min_feasible_pop = max(pop_low, succ_cand, draw_cand, succ_cand + draw_cand - min_obs)
            if min_feasible_pop > pop_high:
                continue
            if mean_obs > 1e-6:
                moment_pop = int(round(float(succ_cand * draw_cand) / mean_obs))
            else:
                moment_pop = min_feasible_pop
            center_pop = min(max(moment_pop, min_feasible_pop), pop_high)
            for pop_offset in (-2, -1, 0, 1, 2):
                pop_cand = center_pop + pop_offset
                if pop_cand < min_feasible_pop or pop_cand > pop_high:
                    continue
                nll = eval_triple(pop_cand, succ_cand, draw_cand)
                if math.isfinite(nll):
                    top_candidates.append((nll, (pop_cand, succ_cand, draw_cand)))
        if evaluations >= int(budget * 0.65):
            break

    if not top_candidates:
        return None, math.inf, False, evaluations

    top_candidates.sort(key=lambda pair: pair[0])
    best_nll, best_triple = top_candidates[0]

    # Discrete coordinate ascent from best seed to confirm local integer maximum.
    converged = False
    step_offsets = (
        (1, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (0, -1, 0),
        (0, 0, 1),
        (0, 0, -1),
        (1, 1, 0),
        (-1, -1, 0),
        (1, 0, 1),
        (-1, 0, -1),
        (2, 1, 1),
        (-2, -1, -1),
        (0, 1, -1),
        (0, -1, 1),
    )
    while evaluations < budget:
        improved = False
        cur_pop, cur_succ, cur_draw = best_triple
        for delta_pop, delta_succ, delta_draw in step_offsets:
            if evaluations >= budget:
                break
            cand_triple = (cur_pop + delta_pop, cur_succ + delta_succ, cur_draw + delta_draw)
            nll = eval_triple(*cand_triple)
            if nll < best_nll - 1e-12:
                best_nll = nll
                best_triple = cand_triple
                improved = True
        if not improved:
            converged = math.isfinite(best_nll)
            break

    pop_opt, succ_opt, draw_opt = best_triple
    return (
        {
            "M": float(pop_opt),
            "n": float(succ_opt),
            "N": float(draw_opt),
            "loc": float(loc_fixed),
        },
        best_nll,
        converged,
        evaluations,
    )


def _fit_betabinom_mle(
    distribution: Any,
    unique_values: np.ndarray,
    unique_counts: np.ndarray,
    sample_max: float,
    bounds: dict[str, tuple[float, float]],
    budget: int,
) -> tuple[dict[str, float] | None, float, bool, int]:
    """Integer trial scan combined with continuous L-BFGS-B for Beta-Binomial (n, a, b)."""
    loc_fixed = bounds["loc"][0]
    shifted_unique = unique_values - loc_fixed
    if np.any(shifted_unique < 0.0) or np.any(shifted_unique != np.floor(shifted_unique)):
        return None, math.inf, False, 0

    n_low = max(int(math.ceil(bounds["n"][0])), int(math.ceil(sample_max - loc_fixed)), 1)
    n_high = int(math.floor(bounds["n"][1]))
    if n_low > n_high:
        return None, math.inf, False, 0

    alpha_bounds = bounds["a"]
    beta_bounds = bounds["b"]
    evaluations = 0

    def optimize_ab(trial_count: int, max_evals: int) -> tuple[float, float, float, bool]:
        nonlocal evaluations
        best_local_nll = math.inf
        best_alpha = min(max(1.0, alpha_bounds[0] + 1e-4), alpha_bounds[1] - 1e-4)
        best_beta = min(max(1.0, beta_bounds[0] + 1e-4), beta_bounds[1] - 1e-4)

        def ab_objective(pair: np.ndarray) -> float:
            nonlocal evaluations
            evaluations += 1
            alpha_val = float(pair[0])
            beta_val = float(pair[1])
            log_masses = np.asarray(
                distribution.logpmf(
                    unique_values, float(trial_count), alpha_val, beta_val, loc=loc_fixed
                ),
                dtype=float,
            )
            if not np.all(np.isfinite(log_masses)):
                return 1e15
            return -float(np.dot(unique_counts, log_masses))

        if alpha_bounds[0] == alpha_bounds[1] and beta_bounds[0] == beta_bounds[1]:
            val = ab_objective(np.array([alpha_bounds[0], beta_bounds[0]], dtype=float))
            return val, alpha_bounds[0], beta_bounds[0], math.isfinite(val) and val < 1e14

        opt = optimize.minimize(
            ab_objective,
            x0=np.array([best_alpha, best_beta], dtype=float),
            method="L-BFGS-B",
            bounds=[
                (max(alpha_bounds[0], 1e-6), alpha_bounds[1]),
                (max(beta_bounds[0], 1e-6), beta_bounds[1]),
            ],
            options={"maxfun": max(20, max_evals)},
        )
        cand_alpha = float(opt.x[0])
        cand_beta = float(opt.x[1])
        log_masses = np.asarray(
            distribution.logpmf(
                unique_values, float(trial_count), cand_alpha, cand_beta, loc=loc_fixed
            ),
            dtype=float,
        )
        if np.all(np.isfinite(log_masses)):
            best_local_nll = -float(np.dot(unique_counts, log_masses))
            best_alpha = cand_alpha
            best_beta = cand_beta
            return best_local_nll, best_alpha, best_beta, bool(opt.success)
        return math.inf, best_alpha, best_beta, False

    trial_candidates = list(range(n_low, min(n_high, n_low + 25) + 1))
    per_trial_budget = max(40, budget // max(len(trial_candidates), 1))
    best_n = n_low
    best_a = 1.0
    best_b = 1.0
    best_nll = math.inf
    best_converged = False

    for trial_cand in trial_candidates:
        if evaluations >= budget:
            break
        nll, alpha_opt, beta_opt, ok = optimize_ab(
            trial_cand, min(per_trial_budget, budget - evaluations)
        )
        if nll < best_nll:
            best_nll = nll
            best_n = trial_cand
            best_a = alpha_opt
            best_b = beta_opt
            best_converged = ok

    if not math.isfinite(best_nll):
        return None, math.inf, False, evaluations
    return (
        {"n": float(best_n), "a": float(best_a), "b": float(best_b), "loc": float(loc_fixed)},
        best_nll,
        best_converged,
        evaluations,
    )


def _optimize_continuous_objective(
    objective_fn: Callable[[np.ndarray], float],
    raw_feasible_fn: Callable[[np.ndarray], float],
    start_vectors: list[np.ndarray],
    free_bounds: list[tuple[float, float]],
    budget: int,
    rng: np.random.Generator,
    progress_ping: Callable[[int], None] | None = None,
) -> tuple[np.ndarray | None, float, bool, int]:
    """Deterministic multi-start L-BFGS-B + Nelder-Mead/Powell + DE fallback within budget."""
    evaluations = 0
    best_vector: np.ndarray | None = None
    best_exact_value = math.inf
    best_converged = False
    last_ping = time.monotonic()

    def counted_objective(vector: np.ndarray) -> float:
        nonlocal evaluations, best_vector, best_exact_value, last_ping
        evaluations += 1
        exact_val = raw_feasible_fn(vector)
        if math.isfinite(exact_val):
            if exact_val < best_exact_value:
                best_exact_value = exact_val
                best_vector = np.array(vector, dtype=float, copy=True)
            result_val = exact_val
        else:
            result_val = objective_fn(vector)
        if progress_ping is not None and time.monotonic() - last_ping >= 1.0:
            progress_ping(evaluations)
            last_ping = time.monotonic()
        return result_val

    lows = np.array([pair[0] for pair in free_bounds], dtype=float)
    highs = np.array([pair[1] for pair in free_bounds], dtype=float)

    # Phase 1: Deterministic multi-start L-BFGS-B
    phase1_cap = max(100, int(budget * 0.55))
    per_start_cap = max(40, phase1_cap // max(len(start_vectors), 1))
    for start_vec in start_vectors:
        if evaluations >= phase1_cap:
            break
        remaining = max(10, min(per_start_cap, budget - evaluations))
        try:
            opt_result = optimize.minimize(
                counted_objective,
                x0=start_vec,
                method="L-BFGS-B",
                bounds=free_bounds,
                options={"maxfun": remaining, "ftol": 1e-11, "gtol": 1e-8},
            )
            opt_vec = np.clip(np.asarray(opt_result.x, dtype=float), lows, highs)
            exact_val = raw_feasible_fn(opt_vec)
            if math.isfinite(exact_val) and (
                exact_val < best_exact_value - 1e-12
                or (
                    abs(exact_val - best_exact_value) <= 1e-12
                    and bool(opt_result.success)
                    and not best_converged
                )
            ):
                best_exact_value = exact_val
                best_vector = opt_vec
                best_converged = bool(opt_result.success)
            elif (
                math.isfinite(exact_val)
                and best_vector is not None
                and abs(exact_val - best_exact_value) <= 1e-9
                and bool(opt_result.success)
            ):
                best_converged = True
        except (ValueError, RuntimeError, ArithmeticError, FloatingPointError):
            best_converged = best_converged

    # Phase 2: Derivative-free Nelder-Mead refinement from best feasible point
    if best_vector is not None and evaluations < int(budget * 0.85):
        refine_cap = max(40, min(int(budget * 0.30), budget - evaluations))
        try:
            nm_result = optimize.minimize(
                counted_objective,
                x0=best_vector,
                method="Nelder-Mead",
                bounds=free_bounds,
                options={"maxfev": refine_cap, "xatol": 1e-7, "fatol": 1e-8},
            )
            nm_vec = np.clip(np.asarray(nm_result.x, dtype=float), lows, highs)
            exact_val = raw_feasible_fn(nm_vec)
            if math.isfinite(exact_val):
                if exact_val < best_exact_value - 1e-12:
                    best_exact_value = exact_val
                    best_vector = nm_vec
                    best_converged = bool(nm_result.success)
                elif abs(exact_val - best_exact_value) <= 1e-9 and bool(nm_result.success):
                    best_converged = True
        except (ValueError, RuntimeError, ArithmeticError, FloatingPointError):
            best_converged = best_converged

    # Phase 3: Bounded Differential Evolution fallback if still infeasible or unconverged
    if (best_vector is None or not best_converged) and evaluations < budget - 30:
        remaining = budget - evaluations
        dim_count = max(1, len(free_bounds))
        pop_mult = max(1, min(6, remaining // (4 * dim_count)))
        pop_size = max(5, pop_mult * dim_count)
        max_iter = max(1, (remaining // max(pop_size, 1)) - 2)
        try:
            de_result = optimize.differential_evolution(
                counted_objective,
                bounds=free_bounds,
                rng=rng,
                popsize=pop_mult,
                maxiter=max_iter,
                polish=False,
                tol=1e-6,
            )
            de_vec = np.clip(np.asarray(de_result.x, dtype=float), lows, highs)
            exact_val = raw_feasible_fn(de_vec)
            if math.isfinite(exact_val):
                if exact_val < best_exact_value - 1e-12:
                    best_exact_value = exact_val
                    best_vector = de_vec
                    best_converged = bool(de_result.success)
                elif abs(exact_val - best_exact_value) <= 1e-9 and bool(de_result.success):
                    best_converged = True
        except (ValueError, RuntimeError, ArithmeticError, FloatingPointError):
            best_converged = best_converged

        # Final short local polish after DE if budget allows
        if best_vector is not None and not best_converged and evaluations < budget - 15:
            try:
                polish_result = optimize.minimize(
                    counted_objective,
                    x0=best_vector,
                    method="Nelder-Mead",
                    bounds=free_bounds,
                    options={"maxfev": max(15, budget - evaluations), "xatol": 1e-6, "fatol": 1e-7},
                )
                pol_vec = np.clip(np.asarray(polish_result.x, dtype=float), lows, highs)
                exact_val = raw_feasible_fn(pol_vec)
                if math.isfinite(exact_val):
                    if exact_val < best_exact_value - 1e-12:
                        best_exact_value = exact_val
                        best_vector = pol_vec
                        best_converged = bool(polish_result.success)
                    elif abs(exact_val - best_exact_value) <= 1e-8 and bool(polish_result.success):
                        best_converged = True
            except (ValueError, RuntimeError, ArithmeticError, FloatingPointError):
                best_converged = best_converged

    return best_vector, best_exact_value, best_converged, evaluations


def _build_non_fitted_attempt(
    family_id: str,
    display_name: str,
    data_type: str,
    method: str,
    status: str,
    reason: str,
    parameter_count: int,
    started_monotonic: float,
    decision_criteria: list[dict[str, Any]],
    parameter_bounds: dict[str, tuple[float, float]] | None = None,
    evaluations: int = 0,
) -> dict[str, Any]:
    """Create a canonical attempt dictionary for incompatible, unavailable, or failed fits."""
    bounds_map = dict(parameter_bounds or {})
    fixed_map = {
        name: interval[0] for name, interval in bounds_map.items() if interval[0] == interval[1]
    }
    free_count = sum(1 for low, high in bounds_map.values() if low != high)
    return {
        "family": family_id,
        "name": display_name,
        "data_type": data_type,
        "method": method,
        "status": status,
        "eligible": False,
        "reason": reason,
        "parameters": {},
        "parameter_bounds": bounds_map,
        "parameter_count": parameter_count,
        "free_parameter_count": free_count,
        "fixed_parameters": fixed_map,
        "log_likelihood": None,
        "aic": None,
        "aicc": None,
        "bic": None,
        "objective": None,
        "distance": None,
        "criterion_value": None,
        "converged": False,
        "analytical": False,
        "evaluations": evaluations,
        "duration_seconds": time.monotonic() - started_monotonic,
        "diagnostics": None,
        "support": None,
        "warnings": [],
        "decision_criteria": decision_criteria,
    }


def _check_fixed_loc_shift_warning(
    family_id: str,
    sample: np.ndarray,
    fixed_parameters: dict[str, float],
    diagnostics_report: dict[str, Any] | None,
) -> str | None:
    """Warn when a fixed location parameter lies far below the observed sample support."""
    if "loc" not in fixed_parameters or sample.size == 0:
        return None
    loc_value = float(fixed_parameters["loc"])
    sample_min = float(np.min(sample))
    shift = sample_min - loc_value
    if shift <= 0.0:
        return None
    sample_std = float(np.std(sample))
    if sample_std <= 0.0:
        return None
    standardized_shift = shift / sample_std
    ks_block = (diagnostics_report or {}).get("ks") or {}
    ks_raw = ks_block.get("statistic")
    ks_stat = (
        float(ks_raw)
        if isinstance(ks_raw, (int, float))
        and not isinstance(ks_raw, bool)
        and math.isfinite(ks_raw)
        else None
    )
    if standardized_shift > 0.5 and (
        (ks_stat is not None and ks_stat >= 0.05) or standardized_shift > 2.0
    ):
        ks_suffix = f" (KS = {ks_stat:.4f})" if ks_stat is not None else ""
        return (
            f"Fixed location parameter loc={loc_value:g} lies well below min(x)={sample_min:.6g}"
            f"{ks_suffix}. If the data are shifted above {loc_value:g}, pass explicit bounds "
            f"such as bounds={{{family_id!r}: {{'loc': ({loc_value:g}, {sample_min:.6g})}}}}."
        )
    return None


def fit_family(
    family_identifier: str,
    observations: Any,
    *,
    method: str = "mle",
    bounds: dict[str, tuple[float, float]] | None = None,
    seed: int = 20261028,
    budget: int = 6000,
    gof_replicates: int = 0,
    accelerator: str = "auto",
    substage_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Fit a registered univariate distribution family using one of five standalone methods."""
    started = time.monotonic()
    if method not in _VALID_METHODS:
        raise ValueError(f"Unknown estimation method '{method}'. Expected one of {_VALID_METHODS}.")
    if accelerator not in {"auto", "cpu", "gpu"}:
        raise ValueError("accelerator must be 'auto', 'cpu', or 'gpu'.")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValueError("budget must be a positive integer.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    if (
        isinstance(gof_replicates, bool)
        or not isinstance(gof_replicates, int)
        or gof_replicates < 0
    ):
        raise ValueError("gof_replicates must be a non-negative integer.")

    distribution = get_distribution(family_identifier)
    family_id = getattr(distribution, "identifier", family_identifier)
    display_name = getattr(distribution, "display_name", family_id)
    data_type = getattr(distribution, "data_type", "continuous")
    param_specs = distribution.param_info()
    param_count = len(param_specs)

    def notify(stage: str, **payload: Any) -> None:
        if substage_callback is not None:
            substage_callback(
                {
                    "stage": stage,
                    "family": family_id,
                    "name": display_name,
                    "method": method,
                    **payload,
                }
            )

    sample = np.asarray(observations, dtype=float)
    if sample.ndim != 1 or sample.size < 2 or not np.all(np.isfinite(sample)):
        raise ValueError("observations must contain at least two finite numeric values.")

    sample_size = int(sample.size)
    sorted_sample = np.sort(sample)
    unique_values, inverse_indices, unique_counts = np.unique(
        sorted_sample, return_inverse=True, return_counts=True
    )

    if method not in getattr(distribution, "available_methods", _VALID_METHODS):
        reason = (
            f"Estimation method '{method}' is not available for family '{family_id}' ({data_type})."
        )
        return _build_non_fitted_attempt(
            family_id,
            display_name,
            data_type,
            method,
            "method_unavailable",
            reason,
            param_count,
            started,
            [
                {
                    "code": "method_unavailable",
                    "blocking": True,
                    "severity": "error",
                    "passed": False,
                    "rule": "Selected estimation method must be supported for the family.",
                    "evidence": reason,
                }
            ],
        )

    # Constitution Section II: discrete families strictly reject fractional observations.
    if data_type == "discrete" and np.any(sample != np.floor(sample)):
        fractional_count = int(np.sum(sample != np.floor(sample)))
        reason = (
            "This family has integer support and the sample contains fractional values; "
            "observations are never rounded."
        )
        return _build_non_fitted_attempt(
            family_id,
            display_name,
            data_type,
            method,
            "incompatible",
            reason,
            param_count,
            started,
            [
                {
                    "code": "integer_support",
                    "blocking": True,
                    "severity": "error",
                    "passed": False,
                    "rule": (
                        "Discrete families require integer observations; the count of "
                        "fractional values must be zero."
                    ),
                    "evidence": (
                        "The sample contains fractional observations; data were preserved "
                        "without rounding."
                    ),
                    "fractional_observations": fractional_count,
                    "sample_size": sample_size,
                    "threshold": 0,
                }
            ],
        )

    # Constitution Section II: spacings requires continuous observations without ties.
    if method == "spacings":
        if data_type == "discrete":
            reason = (
                "Maximum product of spacings is incompatible with discrete distributions; "
                "it requires continuous observations without ties."
            )
            return _build_non_fitted_attempt(
                family_id,
                display_name,
                data_type,
                method,
                "incompatible",
                reason,
                param_count,
                started,
                [
                    {
                        "code": "spacings_continuous_only",
                        "blocking": True,
                        "severity": "error",
                        "passed": False,
                        "rule": (
                            "Maximum product of spacings is defined only for continuous "
                            "distributions on samples without ties."
                        ),
                        "evidence": reason,
                    }
                ],
            )
        if unique_values.size < sample_size:
            tie_count = int(sample_size - unique_values.size)
            reason = (
                "Sample contains ties; maximum product of spacings requires continuous "
                "observations without ties."
            )
            return _build_non_fitted_attempt(
                family_id,
                display_name,
                data_type,
                method,
                "incompatible",
                reason,
                param_count,
                started,
                [
                    {
                        "code": "spacings_no_ties",
                        "blocking": True,
                        "severity": "error",
                        "passed": False,
                        "rule": (
                            "Maximum product of spacings requires strictly distinct "
                            "continuous observations (zero ties)."
                        ),
                        "evidence": reason,
                        "ties": tie_count,
                        "sample_size": sample_size,
                    }
                ],
            )

    try:
        effective_bounds = prepare_bounds(distribution, sample, bounds)
    except ValueError as exc:
        reason = str(exc)
        return _build_non_fitted_attempt(
            family_id,
            display_name,
            data_type,
            method,
            "incompatible",
            reason,
            param_count,
            started,
            [
                {
                    "code": "incompatible_bounds_or_support",
                    "blocking": True,
                    "severity": "error",
                    "passed": False,
                    "rule": (
                        "Observations and parameter bounds must be compatible with family support."
                    ),
                    "evidence": reason,
                }
            ],
        )

    param_names = tuple(effective_bounds.keys())
    fixed_parameters = {
        name: interval[0]
        for name, interval in effective_bounds.items()
        if interval[0] == interval[1]
    }
    free_parameter_count = sum(1 for low, high in effective_bounds.values() if low != high)
    notify(
        "prepare_bounds",
        bounds=dict(effective_bounds),
        expected_parameters=list(param_names),
    )

    sample_min = float(sorted_sample[0])
    sample_max = float(sorted_sample[-1])
    if data_type == "discrete":
        discrete_support_reason = _validate_discrete_support(
            family_id, sample_min, sample_max, effective_bounds
        )
        if discrete_support_reason is not None:
            return _build_non_fitted_attempt(
                family_id,
                display_name,
                data_type,
                method,
                "incompatible",
                discrete_support_reason,
                param_count,
                started,
                [
                    {
                        "code": "discrete_support_incompatible",
                        "blocking": True,
                        "severity": "error",
                        "passed": False,
                        "rule": "Discrete observations must lie inside the family support.",
                        "evidence": discrete_support_reason,
                        "sample_min": sample_min,
                        "sample_max": sample_max,
                    }
                ],
            )
    sample_mean = float(np.mean(sample))
    rng = np.random.default_rng(seed)

    estimated_params: dict[str, float] | None = None
    objective_value: float | None = None
    converged = False
    analytical = False
    evaluations = 0
    reason = ""

    with warnings.catch_warnings(record=True) as captured_warnings:
        warnings.simplefilter("always")
        notify("estimation" if free_parameter_count > 0 else "fixed_parameters")

        if free_parameter_count == 0:
            estimated_params = {name: interval[0] for name, interval in effective_bounds.items()}
            converged = True
            analytical = True
            evaluations = 0
            reason = "All parameters were fixed by supplied bounds; evaluated without optimization."
        elif method == "mle":
            analytical_solution = _try_analytical_mle(
                family_id, distribution, sample, effective_bounds, param_names, data_type
            )
            if analytical_solution is not None:
                estimated_params = analytical_solution
                converged = True
                analytical = True
                evaluations = 0
                reason = "Exact closed-form maximum likelihood solution."
            elif hasattr(distribution, "fit") and callable(distribution.fit):
                custom_fit = distribution.fit(
                    sample, bounds=effective_bounds, seed=seed, budget=budget
                )
                estimated_params = {
                    name: float(custom_fit["parameters"][name]) for name in param_names
                }
                converged = bool(custom_fit.get("converged", False))
                evaluations = int(custom_fit.get("evaluations", 0))
                objective_value = custom_fit.get("objective")
                reason = str(
                    custom_fit.get(
                        "reason",
                        "Numerical convergence confirmed."
                        if converged
                        else "Optimizer did not confirm convergence.",
                    )
                )
            elif family_id == "binom":
                estimated_params, nll_opt, converged, evaluations = _fit_binom_mle(
                    distribution,
                    unique_values,
                    unique_counts,
                    sample_mean,
                    sample_max,
                    effective_bounds,
                    budget,
                )
                objective_value = nll_opt if math.isfinite(nll_opt) else None
                reason = (
                    "Integer profile likelihood optimum confirmed."
                    if converged
                    else "Discrete optimizer did not confirm convergence within budget."
                )
            elif family_id == "hypergeom":
                estimated_params, nll_opt, converged, evaluations = _fit_hypergeom_mle(
                    distribution,
                    unique_values,
                    unique_counts,
                    sample_min,
                    sample_max,
                    sample_mean,
                    effective_bounds,
                    budget,
                )
                objective_value = nll_opt if math.isfinite(nll_opt) else None
                reason = (
                    "Discrete coordinate ascent confirmed local integer optimum."
                    if converged
                    else "Discrete optimizer did not confirm convergence within budget."
                )
            elif family_id == "betabinom":
                estimated_params, nll_opt, converged, evaluations = _fit_betabinom_mle(
                    distribution,
                    unique_values,
                    unique_counts,
                    sample_max,
                    effective_bounds,
                    budget,
                )
                objective_value = nll_opt if math.isfinite(nll_opt) else None
                reason = (
                    "Numerical convergence confirmed for Beta-Binomial MLE."
                    if converged
                    else "Optimizer did not confirm convergence within budget."
                )
            else:
                reparam_3p_left = family_id == "weibull_3p_left_trunc" and "trunc_left" not in (
                    bounds or {}
                )
                search_bounds = dict(effective_bounds)
                if reparam_3p_left:
                    search_bounds["trunc_left"] = (0.0, 1.0)
                free_names = [
                    name for name in param_names if search_bounds[name][0] != search_bounds[name][1]
                ]
                opt_bounds = _interior_optimizer_bounds(distribution, search_bounds, free_names)
                base_guess = _initial_guess_for_distribution(distribution, sample, effective_bounds)
                if reparam_3p_left:
                    gap = max(sample_min - base_guess["loc"], 1e-9)
                    base_guess["trunc_left"] = min(
                        max((base_guess["trunc_left"] - base_guess["loc"]) / gap, 0.01), 0.99
                    )
                start_vectors = _build_start_vectors(base_guess, free_names, opt_bounds, rng)

                def decode_mle(vector: np.ndarray) -> dict[str, float]:
                    params_dict = {name: search_bounds[name][0] for name in param_names}
                    for name, value in zip(free_names, vector, strict=True):
                        params_dict[name] = float(value)
                    if reparam_3p_left:
                        params_dict["trunc_left"] = params_dict["loc"] + params_dict[
                            "trunc_left"
                        ] * (sample_min - params_dict["loc"])
                    return params_dict

                def exact_nll(vector: np.ndarray) -> float:
                    cand_params = decode_mle(vector)
                    if not _support_contains_sample(
                        distribution, sample_min, sample_max, param_names, cand_params, data_type
                    ):
                        return math.inf
                    log_vals = _eval_log_density(
                        distribution, unique_values, param_names, cand_params, data_type
                    )
                    if not np.all(np.isfinite(log_vals)):
                        return math.inf
                    nll_val = -float(np.dot(unique_counts, log_vals))
                    return nll_val if math.isfinite(nll_val) else math.inf

                def penalized_nll(vector: np.ndarray) -> float:
                    cand_params = decode_mle(vector)
                    log_vals = _eval_log_density(
                        distribution, unique_values, param_names, cand_params, data_type
                    )
                    finite_mask = np.isfinite(log_vals)
                    if np.all(finite_mask):
                        val = -float(np.dot(unique_counts, log_vals))
                        return val if math.isfinite(val) else 1e15
                    bad_count = float(np.sum(unique_counts[~finite_mask]))
                    good_part = (
                        -float(np.dot(unique_counts[finite_mask], log_vals[finite_mask]))
                        if np.any(finite_mask)
                        else 0.0
                    )
                    return good_part + bad_count * 1e12 + 1e13

                best_vec, best_obj, converged, evaluations = _optimize_continuous_objective(
                    penalized_nll,
                    exact_nll,
                    start_vectors,
                    opt_bounds,
                    budget,
                    rng,
                    progress_ping=lambda count: notify(
                        "estimation", evaluations=count, requested_budget=budget
                    ),
                )
                if best_vec is not None and math.isfinite(best_obj):
                    estimated_params = decode_mle(best_vec)
                    objective_value = best_obj
                reason = (
                    "Numerical convergence confirmed by the optimizer."
                    if converged
                    else "Optimizer did not confirm convergence within the supplied budget."
                )
        else:
            # Non-MLE continuous methods: moments, quantiles, distance, spacings
            reparam_3p_left = family_id == "weibull_3p_left_trunc" and "trunc_left" not in (
                bounds or {}
            )
            search_bounds = dict(effective_bounds)
            if reparam_3p_left:
                search_bounds["trunc_left"] = (0.0, 1.0)
            free_names = [
                name for name in param_names if search_bounds[name][0] != search_bounds[name][1]
            ]
            opt_bounds = _interior_optimizer_bounds(distribution, search_bounds, free_names)
            base_guess = _initial_guess_for_distribution(distribution, sample, effective_bounds)
            if reparam_3p_left:
                gap = max(sample_min - base_guess["loc"], 1e-9)
                base_guess["trunc_left"] = min(
                    max((base_guess["trunc_left"] - base_guess["loc"]) / gap, 0.01), 0.99
                )
            start_vectors = _build_start_vectors(base_guess, free_names, opt_bounds, rng)

            def decode_non_mle(vector: np.ndarray) -> dict[str, float]:
                params_dict = {name: search_bounds[name][0] for name in param_names}
                for name, value in zip(free_names, vector, strict=True):
                    params_dict[name] = float(value)
                if reparam_3p_left:
                    params_dict["trunc_left"] = params_dict["loc"] + params_dict["trunc_left"] * (
                        sample_min - params_dict["loc"]
                    )
                return params_dict

            emp_var = float(np.var(sample, ddof=0))
            emp_std = math.sqrt(max(emp_var, 1e-18))
            centered = (sample - sample_mean) / emp_std
            emp_skew = float(np.mean(np.power(centered, 3)))
            emp_kurt = float(np.mean(np.power(centered, 4)))
            moment_order_count = min(4, max(2, free_parameter_count))

            quantile_grid = (
                np.array([0.1, 0.25, 0.5, 0.75, 0.9], dtype=float)
                if free_parameter_count <= 2
                else np.linspace(0.1, 0.9, 9, dtype=float)
            )
            emp_quantiles = np.quantile(sample, quantile_grid)
            cvm_targets = (np.arange(1, sample_size + 1, dtype=float) - 0.5) / float(sample_size)

            def exact_method_loss(vector: np.ndarray) -> float:
                cand_params = decode_non_mle(vector)
                if not _support_contains_sample(
                    distribution, sample_min, sample_max, param_names, cand_params, data_type
                ):
                    return math.inf
                if method == "moments":
                    if not _has_finite_moments(family_id, cand_params, moment_order_count):
                        return math.inf
                    quantiles = _eval_ppf(
                        distribution, _GL_PROBS_64, param_names, cand_params, data_type
                    )
                    if not np.all(np.isfinite(quantiles)):
                        return math.inf
                    model_mean = float(np.dot(_GL_WEIGHTS_SCALED_64, quantiles))
                    diffs = quantiles - model_mean
                    model_var = float(np.dot(_GL_WEIGHTS_SCALED_64, np.square(diffs)))
                    if not math.isfinite(model_var) or model_var <= 1e-18:
                        return math.inf
                    loss = ((model_mean - sample_mean) / max(abs(sample_mean), emp_std, 1.0)) ** 2
                    loss += ((model_var - emp_var) / max(emp_var, 1e-12)) ** 2
                    if moment_order_count >= 3:
                        model_std = math.sqrt(model_var)
                        normed = diffs / model_std
                        model_skew = float(np.dot(_GL_WEIGHTS_SCALED_64, np.power(normed, 3)))
                        loss += ((model_skew - emp_skew) / max(abs(emp_skew), 1.0)) ** 2
                        if moment_order_count >= 4:
                            model_kurt = float(np.dot(_GL_WEIGHTS_SCALED_64, np.power(normed, 4)))
                            loss += ((model_kurt - emp_kurt) / max(abs(emp_kurt), 3.0)) ** 2
                    return float(loss) if math.isfinite(loss) else math.inf
                if method == "quantiles":
                    theo_quantiles = _eval_ppf(
                        distribution, quantile_grid, param_names, cand_params, data_type
                    )
                    if not np.all(np.isfinite(theo_quantiles)):
                        return math.inf
                    sse = float(np.sum(np.square(emp_quantiles - theo_quantiles)))
                    return sse if math.isfinite(sse) else math.inf
                if method == "distance":
                    unique_cdfs = _eval_cdf(
                        distribution, unique_values, param_names, cand_params, data_type
                    )
                    if not np.all(np.isfinite(unique_cdfs)):
                        return math.inf
                    full_cdfs = np.clip(unique_cdfs[inverse_indices], 0.0, 1.0)
                    cvm_val = 1.0 / (12.0 * float(sample_size)) + float(
                        np.sum(np.square(full_cdfs - cvm_targets))
                    )
                    return cvm_val if math.isfinite(cvm_val) else math.inf
                # method == "spacings" (continuous without ties)
                cdf_vals = _eval_cdf(
                    distribution, sorted_sample, param_names, cand_params, data_type
                )
                mls = mean_log_spacings(cdf_vals)
                return -mls if math.isfinite(mls) else math.inf

            def penalized_method_loss(vector: np.ndarray) -> float:
                val = exact_method_loss(vector)
                return val if math.isfinite(val) else 1e15

            best_vec, best_obj, converged, evaluations = _optimize_continuous_objective(
                penalized_method_loss,
                exact_method_loss,
                start_vectors,
                opt_bounds,
                budget,
                rng,
                progress_ping=lambda count: notify(
                    "estimation", evaluations=count, requested_budget=budget
                ),
            )
            if best_vec is not None and math.isfinite(best_obj):
                estimated_params = decode_non_mle(best_vec)
                objective_value = best_obj
            reason = (
                "Numerical convergence confirmed by the optimizer."
                if converged
                else "Optimizer did not confirm convergence within the supplied budget."
            )

    if estimated_params is None:
        return _build_non_fitted_attempt(
            family_id,
            display_name,
            data_type,
            method,
            "failed",
            reason
            or (
                "No feasible parameter estimate assigning positive probability "
                "to the sample was found."
            ),
            param_count,
            started,
            [
                {
                    "code": "no_feasible_estimate",
                    "blocking": True,
                    "severity": "error",
                    "passed": False,
                    "rule": "Estimator must locate finite parameters within support.",
                    "evidence": reason
                    or "All evaluated candidates produced non-finite likelihood.",
                }
            ],
            parameter_bounds=effective_bounds,
            evaluations=evaluations,
        )

    estimated_params = {name: float(estimated_params[name]) for name in param_names}
    notify("parameters_obtained", parameters=dict(estimated_params))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        log_probabilities = _eval_log_density(
            distribution, sample, param_names, estimated_params, data_type
        )
        log_likelihood = float(np.sum(log_probabilities))

    if not math.isfinite(log_likelihood):
        fail_reason = "Estimated parameters do not assign finite probability to all observations."
        return _build_non_fitted_attempt(
            family_id,
            display_name,
            data_type,
            method,
            "failed",
            fail_reason,
            param_count,
            started,
            [
                {
                    "code": "non_finite_log_likelihood",
                    "blocking": True,
                    "severity": "error",
                    "passed": False,
                    "rule": "Fitted model must yield a finite total log-likelihood.",
                    "evidence": fail_reason,
                }
            ],
            parameter_bounds=effective_bounds,
            evaluations=evaluations,
        )

    if objective_value is None:
        if method == "mle":
            objective_value = -log_likelihood
        elif method == "spacings":
            cdf_vals = _eval_cdf(
                distribution, sorted_sample, param_names, estimated_params, data_type
            )
            mls_val = mean_log_spacings(cdf_vals)
            objective_value = -mls_val if math.isfinite(mls_val) else None

    cvm_distance: float | None = None
    if data_type == "continuous":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            unique_cdfs = _eval_cdf(
                distribution, unique_values, param_names, estimated_params, data_type
            )
        if np.all(np.isfinite(unique_cdfs)):
            full_cdfs = np.clip(unique_cdfs[inverse_indices], 0.0, 1.0)
            positions = np.arange(1, sample_size + 1, dtype=float)
            raw_cvm = 1.0 / (12.0 * float(sample_size)) + float(
                np.sum(np.square(full_cdfs - (positions - 0.5) / float(sample_size)))
            )
            if math.isfinite(raw_cvm):
                cvm_distance = raw_cvm
        if method == "distance" and objective_value is None:
            objective_value = cvm_distance

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decision_criteria, support_description = evaluate_constraints(
            distribution,
            sample,
            estimated_params,
            effective_bounds,
            data_type,
            log_probabilities,
        )

    warnings_list: list[str] = []
    if captured_warnings:
        warnings_list.append("Numerical warnings were emitted during parameter estimation.")
    for criterion_item in decision_criteria:
        item_message = criterion_item.get("message") or str(criterion_item.get("evidence", ""))
        if item_message:
            warnings_list.append(str(item_message))

    if not converged:
        decision_criteria.append(
            {
                "code": "convergence_not_confirmed",
                "severity": "error",
                "blocking": True,
                "passed": False,
                "rule": (
                    "Optimizer must confirm successful convergence; a finite objective "
                    "alone does not certify convergence."
                ),
                "evidence": reason,
                "evaluations": evaluations,
                "requested_budget": budget,
            }
        )

    if method == "mle":
        info_criteria = calculate_criteria(log_likelihood, free_parameter_count, sample_size)
    else:
        info_criteria = {"aic": None, "aicc": None, "bic": None}

    eligible = bool(converged and not any(item.get("blocking") for item in decision_criteria))
    status = "fitted" if converged else "failed"

    if method == "mle":
        criterion_value = info_criteria["aic"]
    elif method == "spacings":
        criterion_value = objective_value
    else:
        criterion_value = cvm_distance if cvm_distance is not None else objective_value

    notify("diagnostics", parameters=dict(estimated_params))

    def bootstrap_refitter(synthetic_sample: np.ndarray, replicate_seed: int) -> dict[str, Any]:
        return fit_family(
            family_id,
            synthetic_sample,
            method=method,
            bounds=bounds,
            seed=replicate_seed,
            budget=budget,
            gof_replicates=0,
            accelerator=accelerator,
        )

    diagnostics_report = evaluate_diagnostics(
        distribution,
        estimated_params,
        sample,
        data_type,
        gof_replicates=gof_replicates if (eligible and status == "fitted") else 0,
        seed=seed,
        accelerator=accelerator,
        fit_callable=bootstrap_refitter if (gof_replicates > 0 and eligible) else None,
        free_parameter_count=free_parameter_count,
        progress_callback=lambda event: notify(**event),
    )

    if status == "fitted":
        shift_warning = _check_fixed_loc_shift_warning(
            family_id, sample, fixed_parameters, diagnostics_report
        )
        if shift_warning is not None:
            warnings_list.append(shift_warning)

    return {
        "family": family_id,
        "name": display_name,
        "data_type": data_type,
        "method": method,
        "status": status,
        "eligible": eligible,
        "reason": reason,
        "parameters": estimated_params,
        "parameter_bounds": effective_bounds,
        "parameter_count": param_count,
        "free_parameter_count": free_parameter_count,
        "fixed_parameters": fixed_parameters,
        "log_likelihood": log_likelihood,
        "aic": info_criteria["aic"],
        "aicc": info_criteria["aicc"],
        "bic": info_criteria["bic"],
        "objective": (
            float(objective_value)
            if objective_value is not None and math.isfinite(objective_value)
            else None
        ),
        "distance": cvm_distance,
        "criterion_value": (
            float(criterion_value)
            if criterion_value is not None and math.isfinite(criterion_value)
            else None
        ),
        "converged": converged,
        "analytical": analytical,
        "evaluations": evaluations,
        "duration_seconds": time.monotonic() - started,
        "diagnostics": diagnostics_report,
        "support": support_description,
        "warnings": warnings_list,
        "decision_criteria": decision_criteria,
        "regularity": {
            "status": "not_certified",
            "reasons": [
                "Numerical checks do not certify AIC regularity or absolute model adequacy."
            ],
        },
        "optimization": {
            "analytical": analytical,
            "converged": converged,
            "requested_budget": budget,
            "observations": sample_size,
            "unique_values": int(unique_values.size),
        },
    }
