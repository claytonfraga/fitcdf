"""Base statistical distribution abstractions for the standalone fitcdf core.

Provides parameter descriptors, frozen parameterized models, generic continuous
and discrete probability evaluation with location/scale transformations, numeric
quantile inversion via bracketed root finding, and inverse-transform sampling.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import optimize

__all__ = [
    "ALL_METHODS",
    "CONTINUOUS_METHODS",
    "DISCRETE_METHODS",
    "ParameterSpec",
    "FrozenDistribution",
    "DistributionModel",
    "clip_initial_guess",
    "numeric_continuous_ppf",
    "numeric_discrete_ppf",
]

ALL_METHODS: tuple[str, ...] = ("mle", "moments", "quantiles", "distance", "spacings")
CONTINUOUS_METHODS: tuple[str, ...] = ALL_METHODS
DISCRETE_METHODS: tuple[str, ...] = ("mle", "spacings")


@dataclass(frozen=True)
class ParameterSpec:
    """Descriptor for a univariate distribution parameter."""

    name: str
    domain: tuple[float, float]
    integrality: bool = False
    default_fixed: bool = False


def _prepare_array(values: Any) -> tuple[np.ndarray, tuple[int, ...], bool]:
    """Convert scalar or array-like input into a flat float64 vector plus shape metadata."""
    raw = np.asarray(values, dtype=float)
    is_scalar = raw.ndim == 0
    original_shape = raw.shape
    flat = np.ravel(raw).astype(float, copy=False)
    return flat, original_shape, is_scalar


def _restore_output(flat: np.ndarray, original_shape: tuple[int, ...], is_scalar: bool) -> Any:
    """Restore scalar float or original ndarray shape from a flat evaluation vector."""
    if is_scalar:
        return float(flat[0])
    return flat.reshape(original_shape)


def clip_initial_guess(
    guess: dict[str, float],
    bounds: dict[str, tuple[float, float]],
    parameter_specs: tuple[ParameterSpec, ...],
) -> dict[str, float]:
    """Clip proposed starting parameters cleanly inside search bounds and domains."""
    result: dict[str, float] = {}
    for spec in parameter_specs:
        lower, upper = bounds.get(spec.name, spec.domain)
        lower_val = float(lower)
        upper_val = float(upper)
        raw_value = float(guess.get(spec.name, 0.0))
        if lower_val == upper_val:
            result[spec.name] = lower_val
            continue
        if not math.isfinite(raw_value):
            if math.isfinite(lower_val) and math.isfinite(upper_val):
                raw_value = 0.5 * (lower_val + upper_val)
            elif math.isfinite(lower_val):
                raw_value = lower_val + 1.0
            elif math.isfinite(upper_val):
                raw_value = upper_val - 1.0
            else:
                raw_value = 0.0
        if spec.integrality:
            int_low = math.ceil(lower_val) if math.isfinite(lower_val) else -(10**9)
            int_high = math.floor(upper_val) if math.isfinite(upper_val) else 10**9
            if int_low > int_high:
                clipped_int = round(0.5 * (lower_val + upper_val))
            else:
                clipped_int = min(max(round(raw_value), int_low), int_high)
            result[spec.name] = float(clipped_int)
            continue
        margin_low = lower_val
        margin_high = upper_val
        if math.isfinite(lower_val) and math.isfinite(upper_val):
            span = upper_val - lower_val
            inset = min(1e-6 * span, 1e-6)
            margin_low = lower_val + inset
            margin_high = upper_val - inset
        else:
            if math.isfinite(lower_val) and lower_val == spec.domain[0]:
                margin_low = lower_val + 1e-6
            if math.isfinite(upper_val) and upper_val == spec.domain[1]:
                margin_high = upper_val - 1e-6
        if margin_low > margin_high:
            result[spec.name] = 0.5 * (lower_val + upper_val)
        else:
            result[spec.name] = min(max(raw_value, margin_low), margin_high)
    return result


def numeric_continuous_ppf(
    cdf_scalar: Callable[[float], float],
    support_lower: float,
    support_upper: float,
    probabilities: np.ndarray,
) -> np.ndarray:
    """Invert a monotone continuous CDF on [support_lower, support_upper] via bracketed brentq."""
    output = np.full(probabilities.shape, np.nan, dtype=float)
    lower_finite = math.isfinite(support_lower)
    upper_finite = math.isfinite(support_upper)
    for index, prob_raw in enumerate(probabilities):
        probability = float(prob_raw)
        if not math.isfinite(probability) or probability < 0.0 or probability > 1.0:
            output[index] = math.nan
            continue
        if probability == 0.0:
            output[index] = support_lower
            continue
        if probability == 1.0:
            output[index] = support_upper
            continue

        def residual(candidate: float, target: float = probability) -> float:
            return cdf_scalar(candidate) - target

        if lower_finite and upper_finite:
            left = support_lower
            right = support_upper
            if residual(left) >= 0.0:
                output[index] = left
                continue
            if residual(right) <= 0.0:
                output[index] = right
                continue
        elif lower_finite:
            left = support_lower
            if residual(left) >= 0.0:
                output[index] = left
                continue
            step = 1.0
            right = left + step
            while residual(right) < 0.0 and step < 1e150:
                left = right
                step *= 2.0
                right = support_lower + step
            if residual(right) < 0.0:
                output[index] = right
                continue
        elif upper_finite:
            right = support_upper
            if residual(right) <= 0.0:
                output[index] = right
                continue
            step = 1.0
            left = right - step
            while residual(left) > 0.0 and step < 1e150:
                right = left
                step *= 2.0
                left = support_upper - step
            if residual(left) > 0.0:
                output[index] = left
                continue
        else:
            origin_residual = residual(0.0)
            if origin_residual == 0.0:
                output[index] = 0.0
                continue
            if origin_residual < 0.0:
                left = 0.0
                step = 1.0
                right = step
                while residual(right) < 0.0 and step < 1e150:
                    left = right
                    step *= 2.0
                    right = step
                if residual(right) < 0.0:
                    output[index] = right
                    continue
            else:
                right = 0.0
                step = 1.0
                left = -step
                while residual(left) > 0.0 and step < 1e150:
                    right = left
                    step *= 2.0
                    left = -step
                if residual(left) > 0.0:
                    output[index] = left
                    continue

        output[index] = float(
            optimize.brentq(residual, left, right, xtol=1e-12, rtol=1e-12, maxiter=200)
        )
    return output


def numeric_discrete_ppf(
    cdf_scalar: Callable[[int], float],
    support_lower: float,
    support_upper: float,
    probabilities: np.ndarray,
) -> np.ndarray:
    """Invert a discrete CDF on integer support via exponential bracketing and binary search."""
    output = np.full(probabilities.shape, np.nan, dtype=float)
    lower_finite = math.isfinite(support_lower)
    upper_finite = math.isfinite(support_upper)
    lower_int = int(round(support_lower)) if lower_finite else 0
    upper_int = int(round(support_upper)) if upper_finite else 10**12
    for index, prob_raw in enumerate(probabilities):
        probability = float(prob_raw)
        if not math.isfinite(probability) or probability < 0.0 or probability > 1.0:
            output[index] = math.nan
            continue
        if probability == 0.0:
            output[index] = (support_lower - 1.0) if lower_finite else -math.inf
            continue
        if probability == 1.0:
            output[index] = support_upper
            continue
        if lower_finite:
            low = lower_int
            if cdf_scalar(low) >= probability:
                output[index] = float(low)
                continue
            step = 1
            high = min(low + step, upper_int) if upper_finite else low + step
            while cdf_scalar(high) < probability and high < upper_int:
                low = high
                step *= 2
                high = min(lower_int + step, upper_int) if upper_finite else lower_int + step
        else:
            origin_cdf = cdf_scalar(0)
            if origin_cdf < probability:
                low = 0
                step = 1
                high = min(step, upper_int) if upper_finite else step
                while cdf_scalar(high) < probability and high < upper_int:
                    low = high
                    step *= 2
                    high = min(step, upper_int) if upper_finite else step
            else:
                high = 0
                step = 1
                low = -step
                while cdf_scalar(low) >= probability and step < 10**12:
                    high = low
                    step *= 2
                    low = -step
        while low < high:
            midpoint = (low + high) // 2
            if cdf_scalar(midpoint) >= probability:
                high = midpoint
            else:
                low = midpoint + 1
        output[index] = float(low)
    return output


class FrozenDistribution:
    """Concrete parameterized univariate distribution bound to a DistributionModel."""

    def __init__(self, model: DistributionModel, parameters: dict[str, float]) -> None:
        self.model = model
        self.parameters = {name: float(value) for name, value in parameters.items()}

    def pdf(self, values: Any) -> Any:
        return self.model.pdf(values, **self.parameters)

    def pmf(self, values: Any) -> Any:
        return self.model.pmf(values, **self.parameters)

    def logpdf(self, values: Any) -> Any:
        return self.model.logpdf(values, **self.parameters)

    def logpmf(self, values: Any) -> Any:
        return self.model.logpmf(values, **self.parameters)

    def cdf(self, values: Any) -> Any:
        return self.model.cdf(values, **self.parameters)

    def logcdf(self, values: Any) -> Any:
        return self.model.logcdf(values, **self.parameters)

    def sf(self, values: Any) -> Any:
        return self.model.sf(values, **self.parameters)

    def logsf(self, values: Any) -> Any:
        return self.model.logsf(values, **self.parameters)

    def ppf(self, probabilities: Any) -> Any:
        return self.model.ppf(probabilities, **self.parameters)

    def rvs(
        self,
        size: int | tuple[int, ...] = 1,
        random_state: Any = None,
    ) -> Any:
        return self.model.rvs(size=size, random_state=random_state, **self.parameters)

    def support(self) -> tuple[float, float]:
        return self.model.support(**self.parameters)


class DistributionModel:
    """Standalone analytical univariate probability distribution model."""

    def __init__(
        self,
        *,
        identifier: str,
        display_name: str,
        data_type: Literal["continuous", "discrete"],
        parameter_specs: tuple[ParameterSpec, ...],
        available_methods: tuple[str, ...],
        has_constant_standard_support: bool,
        citation: str,
        standard_support_fn: Callable[[dict[str, float]], tuple[float, float]],
        standard_logpdf_fn: Callable[[np.ndarray, dict[str, float]], np.ndarray] | None = None,
        standard_logpmf_fn: Callable[[np.ndarray, dict[str, float]], np.ndarray] | None = None,
        standard_cdf_fn: Callable[[np.ndarray, dict[str, float]], np.ndarray] | None = None,
        standard_sf_fn: Callable[[np.ndarray, dict[str, float]], np.ndarray] | None = None,
        standard_logcdf_fn: Callable[[np.ndarray, dict[str, float]], np.ndarray] | None = None,
        standard_logsf_fn: Callable[[np.ndarray, dict[str, float]], np.ndarray] | None = None,
        standard_ppf_fn: Callable[[np.ndarray, dict[str, float]], np.ndarray] | None = None,
        standard_rvs_fn: (
            Callable[[dict[str, float], int | tuple[int, ...], np.random.Generator], np.ndarray]
            | None
        ) = None,
        initial_guess_fn: (
            Callable[[np.ndarray, dict[str, tuple[float, float]]], dict[str, float]] | None
        ) = None,
        validate_shapes_fn: Callable[[dict[str, float]], bool] | None = None,
        strict_lower_support: bool = False,
        strict_upper_support: bool = False,
        additional_configuration: bool = False,
        notes: str = "",
    ) -> None:
        self.identifier = identifier
        self.display_name = display_name
        self.data_type = data_type
        self.parameter_specs = parameter_specs
        self.available_methods = available_methods
        self.has_constant_standard_support = has_constant_standard_support
        self.citation = citation
        self.additional_configuration = additional_configuration
        self.notes = notes
        self._standard_support_fn = standard_support_fn
        self._standard_logpdf_fn = standard_logpdf_fn
        self._standard_logpmf_fn = standard_logpmf_fn
        self._standard_cdf_fn = standard_cdf_fn
        self._standard_sf_fn = standard_sf_fn
        self._standard_logcdf_fn = standard_logcdf_fn
        self._standard_logsf_fn = standard_logsf_fn
        self._standard_ppf_fn = standard_ppf_fn
        self._standard_rvs_fn = standard_rvs_fn
        self._initial_guess_fn = initial_guess_fn
        self._validate_shapes_fn = validate_shapes_fn
        self._strict_lower_support = strict_lower_support
        self._strict_upper_support = strict_upper_support
        self._shape_specs = tuple(
            spec for spec in parameter_specs if spec.name not in {"loc", "scale"}
        )
        self._shape_names = tuple(spec.name for spec in self._shape_specs)

    @property
    def name(self) -> str:
        """Canonical family identifier (compatibility alias for identifier)."""
        return self.identifier

    def param_info(self) -> list[ParameterSpec]:
        """Return ordered parameter descriptors."""
        return list(self.parameter_specs)

    def _param_info(self) -> list[ParameterSpec]:
        """Compatibility alias returning ordered parameter descriptors."""
        return list(self.parameter_specs)

    def _parse_parameters(
        self,
        positional_shapes: tuple[Any, ...],
        keyword_parameters: dict[str, Any],
    ) -> tuple[dict[str, float], float, float]:
        if len(positional_shapes) > len(self._shape_names):
            raise TypeError(
                f"{self.identifier} accepts at most {len(self._shape_names)} positional shape "
                f"parameters, got {len(positional_shapes)}."
            )
        remaining = dict(keyword_parameters)
        shapes: dict[str, float] = {}
        for index, shape_name in enumerate(self._shape_names):
            if index < len(positional_shapes):
                if shape_name in remaining:
                    raise TypeError(
                        f"{self.identifier} received duplicate parameter '{shape_name}'."
                    )
                shapes[shape_name] = float(positional_shapes[index])
            elif shape_name in remaining:
                shapes[shape_name] = float(remaining.pop(shape_name))
            else:
                raise TypeError(
                    f"{self.identifier} is missing required shape parameter '{shape_name}'."
                )
        loc = float(remaining.pop("loc", 0.0))
        if self.data_type == "continuous":
            scale = float(remaining.pop("scale", 1.0))
        else:
            if "scale" in remaining:
                raise TypeError(f"Discrete distribution {self.identifier} does not accept 'scale'.")
            scale = 1.0
        if remaining:
            unexpected = ", ".join(sorted(remaining))
            raise TypeError(f"{self.identifier} received unexpected parameters: {unexpected}.")
        return shapes, loc, scale

    def _validate_parameters(self, shapes: dict[str, float], loc: float, scale: float) -> bool:
        if not math.isfinite(loc):
            return False
        if self.data_type == "continuous" and (not math.isfinite(scale) or scale <= 0.0):
            return False
        for spec in self._shape_specs:
            value = shapes[spec.name]
            if not math.isfinite(value):
                return False
            lower, upper = spec.domain
            if spec.integrality:
                if abs(value - round(value)) > 1e-12:
                    return False
                if value < lower or value > upper:
                    return False
            else:
                if math.isfinite(lower) and value <= lower:
                    return False
                if math.isfinite(upper) and value >= upper:
                    return False
        if self._validate_shapes_fn is not None:
            return bool(self._validate_shapes_fn(shapes))
        return True

    def standard_support(self, *shapes: float, **keyword_shapes: float) -> tuple[float, float]:
        """Return standard support endpoints (loc=0, scale=1)."""
        parsed_shapes, _, _ = self._parse_parameters(shapes, keyword_shapes)
        if not self._validate_parameters(parsed_shapes, 0.0, 1.0):
            return (math.nan, math.nan)
        return self._standard_support_fn(parsed_shapes)

    def support(self, *shapes: float, **parameters: float) -> tuple[float, float]:
        """Return transformed support endpoints for the given parameters."""
        parsed_shapes, loc, scale = self._parse_parameters(shapes, parameters)
        if not self._validate_parameters(parsed_shapes, loc, scale):
            return (math.nan, math.nan)
        std_low, std_high = self._standard_support_fn(parsed_shapes)
        if self.data_type == "continuous":
            low = loc + scale * std_low if math.isfinite(std_low) else std_low
            high = loc + scale * std_high if math.isfinite(std_high) else std_high
            return (float(low), float(high))
        low = loc + std_low if math.isfinite(std_low) else std_low
        high = loc + std_high if math.isfinite(std_high) else std_high
        return (float(low), float(high))

    def freeze(self, *shapes: float, **parameters: float) -> FrozenDistribution:
        """Bind concrete parameters to return a FrozenDistribution instance."""
        parsed_shapes, loc, scale = self._parse_parameters(shapes, parameters)
        concrete = dict(parsed_shapes)
        concrete["loc"] = loc
        if self.data_type == "continuous":
            concrete["scale"] = scale
        return FrozenDistribution(self, concrete)

    def __call__(self, *shapes: float, **parameters: float) -> FrozenDistribution:
        """Callable alias for freeze()."""
        return self.freeze(*shapes, **parameters)

    def initial_guess(
        self,
        observations: np.ndarray,
        bounds: dict[str, tuple[float, float]],
    ) -> dict[str, float]:
        """Return an informed, bound-clipped starting parameter dictionary."""
        sample = np.asarray(observations, dtype=float)
        if self._initial_guess_fn is not None:
            proposed = self._initial_guess_fn(sample, bounds)
        else:
            sample_mean = float(np.mean(sample)) if sample.size else 0.0
            sample_std = float(np.std(sample)) if sample.size else 1.0
            proposed = {"loc": sample_mean}
            if self.data_type == "continuous":
                proposed["scale"] = max(sample_std, 1e-3)
        return clip_initial_guess(proposed, bounds, self.parameter_specs)

    def _in_continuous_support(
        self,
        standardized: np.ndarray,
        std_low: float,
        std_high: float,
    ) -> np.ndarray:
        finite_mask = np.isfinite(standardized)
        lower_ok = (
            standardized > std_low
            if self._strict_lower_support and math.isfinite(std_low)
            else standardized >= std_low
        )
        upper_ok = (
            standardized < std_high
            if self._strict_upper_support and math.isfinite(std_high)
            else standardized <= std_high
        )
        return finite_mask & lower_ok & upper_ok

    def logpdf(self, values: Any, *shapes: float, **parameters: float) -> Any:
        """Evaluate the log probability density function for continuous models."""
        if self.data_type != "continuous" or self._standard_logpdf_fn is None:
            raise TypeError(f"logpdf is only defined for continuous distributions ({self.name}).")
        flat, original_shape, is_scalar = _prepare_array(values)
        parsed_shapes, loc, scale = self._parse_parameters(shapes, parameters)
        output = np.full(flat.shape, -np.inf, dtype=float)
        if not self._validate_parameters(parsed_shapes, loc, scale):
            return _restore_output(output, original_shape, is_scalar)
        std_low, std_high = self._standard_support_fn(parsed_shapes)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            standardized = (flat - loc) / scale
            valid_mask = self._in_continuous_support(standardized, std_low, std_high)
            nan_mask = np.isnan(flat)
            if np.any(nan_mask):
                output[nan_mask] = np.nan
            if np.any(valid_mask):
                output[valid_mask] = self._standard_logpdf_fn(
                    standardized[valid_mask], parsed_shapes
                ) - math.log(scale)
        return _restore_output(output, original_shape, is_scalar)

    def pdf(self, values: Any, *shapes: float, **parameters: float) -> Any:
        """Evaluate the probability density function for continuous models."""
        log_values = self.logpdf(values, *shapes, **parameters)
        with np.errstate(over="ignore", under="ignore"):
            if isinstance(log_values, float):
                return (
                    float(math.exp(log_values))
                    if math.isfinite(log_values)
                    else (0.0 if log_values == -math.inf else math.nan)
                )
            return np.exp(log_values)

    def logpmf(self, values: Any, *shapes: float, **parameters: float) -> Any:
        """Evaluate the log probability mass function for discrete models."""
        if self.data_type != "discrete" or self._standard_logpmf_fn is None:
            raise TypeError(f"logpmf is only defined for discrete distributions ({self.name}).")
        flat, original_shape, is_scalar = _prepare_array(values)
        parsed_shapes, loc, scale = self._parse_parameters(shapes, parameters)
        output = np.full(flat.shape, -np.inf, dtype=float)
        if not self._validate_parameters(parsed_shapes, loc, scale):
            return _restore_output(output, original_shape, is_scalar)
        std_low, std_high = self._standard_support_fn(parsed_shapes)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            shifted = flat - loc
            nan_mask = np.isnan(flat)
            if np.any(nan_mask):
                output[nan_mask] = np.nan
            rounded = np.round(shifted)
            valid_mask = (
                np.isfinite(shifted)
                & np.isclose(shifted, rounded, atol=1e-12, rtol=0.0)
                & (rounded >= std_low)
                & (rounded <= std_high)
            )
            if np.any(valid_mask):
                output[valid_mask] = self._standard_logpmf_fn(rounded[valid_mask], parsed_shapes)
        return _restore_output(output, original_shape, is_scalar)

    def pmf(self, values: Any, *shapes: float, **parameters: float) -> Any:
        """Evaluate the probability mass function for discrete models."""
        log_values = self.logpmf(values, *shapes, **parameters)
        with np.errstate(over="ignore", under="ignore"):
            if isinstance(log_values, float):
                return (
                    float(math.exp(log_values))
                    if math.isfinite(log_values)
                    else (0.0 if log_values == -math.inf else math.nan)
                )
            return np.exp(log_values)

    def cdf(self, values: Any, *shapes: float, **parameters: float) -> Any:
        """Evaluate the cumulative distribution function."""
        flat, original_shape, is_scalar = _prepare_array(values)
        parsed_shapes, loc, scale = self._parse_parameters(shapes, parameters)
        if not self._validate_parameters(parsed_shapes, loc, scale):
            return _restore_output(
                np.full(flat.shape, np.nan, dtype=float), original_shape, is_scalar
            )
        std_low, std_high = self._standard_support_fn(parsed_shapes)
        output = np.zeros(flat.shape, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            nan_mask = np.isnan(flat)
            if np.any(nan_mask):
                output[nan_mask] = np.nan
            if self.data_type == "continuous":
                standardized = (flat - loc) / scale
                upper_mask = (~nan_mask) & (standardized >= std_high)
                output[upper_mask] = 1.0
                mid_mask = (~nan_mask) & (standardized > std_low) & (standardized < std_high)
                if np.any(mid_mask) and self._standard_cdf_fn is not None:
                    output[mid_mask] = np.clip(
                        self._standard_cdf_fn(standardized[mid_mask], parsed_shapes),
                        0.0,
                        1.0,
                    )
            else:
                floored = np.floor(flat - loc)
                upper_mask = (~nan_mask) & (floored >= std_high)
                output[upper_mask] = 1.0
                mid_mask = (~nan_mask) & (floored >= std_low) & (floored < std_high)
                if np.any(mid_mask) and self._standard_cdf_fn is not None:
                    output[mid_mask] = np.clip(
                        self._standard_cdf_fn(floored[mid_mask], parsed_shapes),
                        0.0,
                        1.0,
                    )
        return _restore_output(output, original_shape, is_scalar)

    def sf(self, values: Any, *shapes: float, **parameters: float) -> Any:
        """Evaluate the survival function (1 - CDF) with upper-tail precision."""
        flat, original_shape, is_scalar = _prepare_array(values)
        parsed_shapes, loc, scale = self._parse_parameters(shapes, parameters)
        if not self._validate_parameters(parsed_shapes, loc, scale):
            return _restore_output(
                np.full(flat.shape, np.nan, dtype=float), original_shape, is_scalar
            )
        if self._standard_sf_fn is None:
            cdf_values = self.cdf(values, *shapes, **parameters)
            if isinstance(cdf_values, float):
                return (
                    float(min(max(1.0 - cdf_values, 0.0), 1.0))
                    if math.isfinite(cdf_values)
                    else math.nan
                )
            return np.clip(1.0 - cdf_values, 0.0, 1.0)
        std_low, std_high = self._standard_support_fn(parsed_shapes)
        output = np.ones(flat.shape, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            nan_mask = np.isnan(flat)
            if np.any(nan_mask):
                output[nan_mask] = np.nan
            if self.data_type == "continuous":
                standardized = (flat - loc) / scale
                upper_mask = (~nan_mask) & (standardized >= std_high)
                output[upper_mask] = 0.0
                mid_mask = (~nan_mask) & (standardized > std_low) & (standardized < std_high)
                if np.any(mid_mask):
                    output[mid_mask] = np.clip(
                        self._standard_sf_fn(standardized[mid_mask], parsed_shapes),
                        0.0,
                        1.0,
                    )
            else:
                floored = np.floor(flat - loc)
                upper_mask = (~nan_mask) & (floored >= std_high)
                output[upper_mask] = 0.0
                mid_mask = (~nan_mask) & (floored >= std_low) & (floored < std_high)
                if np.any(mid_mask):
                    output[mid_mask] = np.clip(
                        self._standard_sf_fn(floored[mid_mask], parsed_shapes),
                        0.0,
                        1.0,
                    )
        return _restore_output(output, original_shape, is_scalar)

    def logcdf(self, values: Any, *shapes: float, **parameters: float) -> Any:
        """Evaluate the natural logarithm of the cumulative distribution function."""
        flat, original_shape, is_scalar = _prepare_array(values)
        parsed_shapes, loc, scale = self._parse_parameters(shapes, parameters)
        if not self._validate_parameters(parsed_shapes, loc, scale):
            return _restore_output(
                np.full(flat.shape, np.nan, dtype=float), original_shape, is_scalar
            )
        if self._standard_logcdf_fn is not None:
            std_low, std_high = self._standard_support_fn(parsed_shapes)
            output = np.full(flat.shape, -np.inf, dtype=float)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
                nan_mask = np.isnan(flat)
                if np.any(nan_mask):
                    output[nan_mask] = np.nan
                if self.data_type == "continuous":
                    coord = (flat - loc) / scale
                    upper_mask = (~nan_mask) & (coord >= std_high)
                    output[upper_mask] = 0.0
                    mid_mask = (~nan_mask) & (coord > std_low) & (coord < std_high)
                else:
                    coord = np.floor(flat - loc)
                    upper_mask = (~nan_mask) & (coord >= std_high)
                    output[upper_mask] = 0.0
                    mid_mask = (~nan_mask) & (coord >= std_low) & (coord < std_high)
                if np.any(mid_mask):
                    output[mid_mask] = self._standard_logcdf_fn(coord[mid_mask], parsed_shapes)
            return _restore_output(output, original_shape, is_scalar)
        cdf_values = self.cdf(values, *shapes, **parameters)
        with np.errstate(divide="ignore", invalid="ignore"):
            if isinstance(cdf_values, float):
                if math.isnan(cdf_values):
                    return math.nan
                return -math.inf if cdf_values <= 0.0 else math.log(cdf_values)
            return np.log(cdf_values)

    def logsf(self, values: Any, *shapes: float, **parameters: float) -> Any:
        """Evaluate the natural logarithm of the survival function."""
        flat, original_shape, is_scalar = _prepare_array(values)
        parsed_shapes, loc, scale = self._parse_parameters(shapes, parameters)
        if not self._validate_parameters(parsed_shapes, loc, scale):
            return _restore_output(
                np.full(flat.shape, np.nan, dtype=float), original_shape, is_scalar
            )
        if self._standard_logsf_fn is not None:
            std_low, std_high = self._standard_support_fn(parsed_shapes)
            output = np.zeros(flat.shape, dtype=float)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
                nan_mask = np.isnan(flat)
                if np.any(nan_mask):
                    output[nan_mask] = np.nan
                if self.data_type == "continuous":
                    coord = (flat - loc) / scale
                    upper_mask = (~nan_mask) & (coord >= std_high)
                    output[upper_mask] = -np.inf
                    mid_mask = (~nan_mask) & (coord > std_low) & (coord < std_high)
                else:
                    coord = np.floor(flat - loc)
                    upper_mask = (~nan_mask) & (coord >= std_high)
                    output[upper_mask] = -np.inf
                    mid_mask = (~nan_mask) & (coord >= std_low) & (coord < std_high)
                if np.any(mid_mask):
                    output[mid_mask] = self._standard_logsf_fn(coord[mid_mask], parsed_shapes)
            return _restore_output(output, original_shape, is_scalar)
        sf_values = self.sf(values, *shapes, **parameters)
        with np.errstate(divide="ignore", invalid="ignore"):
            if isinstance(sf_values, float):
                if math.isnan(sf_values):
                    return math.nan
                return -math.inf if sf_values <= 0.0 else math.log(sf_values)
            return np.log(sf_values)

    def ppf(self, probabilities: Any, *shapes: float, **parameters: float) -> Any:
        """Evaluate the percent point (quantile) function."""
        flat, original_shape, is_scalar = _prepare_array(probabilities)
        parsed_shapes, loc, scale = self._parse_parameters(shapes, parameters)
        if not self._validate_parameters(parsed_shapes, loc, scale):
            return _restore_output(
                np.full(flat.shape, np.nan, dtype=float), original_shape, is_scalar
            )
        std_low, std_high = self._standard_support_fn(parsed_shapes)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            if self._standard_ppf_fn is not None:
                std_quantiles = np.full(flat.shape, np.nan, dtype=float)
                zero_mask = flat == 0.0
                one_mask = flat == 1.0
                mid_mask = (flat > 0.0) & (flat < 1.0) & np.isfinite(flat)
                if self.data_type == "continuous":
                    std_quantiles[zero_mask] = std_low
                    std_quantiles[one_mask] = std_high
                else:
                    std_quantiles[zero_mask] = (
                        std_low - 1.0 if math.isfinite(std_low) else -math.inf
                    )
                    std_quantiles[one_mask] = std_high
                if np.any(mid_mask):
                    std_quantiles[mid_mask] = self._standard_ppf_fn(flat[mid_mask], parsed_shapes)
            elif self.data_type == "continuous":
                continuous_cdf_func = self._standard_cdf_fn
                if continuous_cdf_func is None:
                    raise RuntimeError(f"Distribution '{self.identifier}' has no CDF defined.")

                def continuous_cdf_scalar(candidate: float) -> float:
                    if candidate <= std_low:
                        return 0.0
                    if candidate >= std_high:
                        return 1.0
                    return float(
                        continuous_cdf_func(np.array([candidate], dtype=float), parsed_shapes)[0]
                    )

                std_quantiles = numeric_continuous_ppf(
                    continuous_cdf_scalar, std_low, std_high, flat
                )
            else:
                discrete_cdf_func = self._standard_cdf_fn
                if discrete_cdf_func is None:
                    raise RuntimeError(f"Distribution '{self.identifier}' has no CDF defined.")

                def discrete_cdf_scalar(candidate: int) -> float:
                    if candidate < std_low:
                        return 0.0
                    if candidate >= std_high:
                        return 1.0
                    return float(
                        discrete_cdf_func(np.array([float(candidate)], dtype=float), parsed_shapes)[
                            0
                        ]
                    )

                std_quantiles = numeric_discrete_ppf(discrete_cdf_scalar, std_low, std_high, flat)
            if self.data_type == "continuous":
                transformed = np.where(
                    np.isfinite(std_quantiles),
                    loc + scale * std_quantiles,
                    std_quantiles,
                )
            else:
                transformed = np.where(
                    np.isfinite(std_quantiles),
                    loc + std_quantiles,
                    std_quantiles,
                )
        return _restore_output(transformed, original_shape, is_scalar)

    def rvs(
        self,
        *shapes: float,
        size: int | tuple[int, ...] = 1,
        random_state: Any = None,
        **parameters: float,
    ) -> Any:
        """Draw reproducible random variates using numpy.random.default_rng."""
        parsed_shapes, loc, scale = self._parse_parameters(shapes, parameters)
        if not self._validate_parameters(parsed_shapes, loc, scale):
            raise ValueError(f"Invalid parameter values for {self.identifier}.")
        generator = (
            random_state
            if isinstance(random_state, np.random.Generator)
            else np.random.default_rng(random_state)
        )
        if self._standard_rvs_fn is not None:
            std_draws = self._standard_rvs_fn(parsed_shapes, size, generator)
            if self.data_type == "continuous":
                return loc + scale * std_draws
            return loc + std_draws
        uniforms = generator.uniform(1e-12, 1.0 - 1e-12, size=size)
        return self.ppf(uniforms, *shapes, **parameters)
