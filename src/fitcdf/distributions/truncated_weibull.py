"""Truncated Weibull distributions (2P and 3P, left- and right-truncated) [R7, R8, R9]."""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import special

__all__ = [
    "TRUNCATED_WEIBULL_FAMILIES",
    "ParameterInfo",
    "FrozenTruncatedWeibullModel",
    "TruncatedWeibullDistribution",
    "get_truncated_weibull",
]


@dataclass(frozen=True)
class ParameterInfo:
    """Parameter descriptor matching the SciPy _param_info interface."""

    name: str
    integrality: bool = False
    domain: tuple[float, float] = (-math.inf, math.inf)


class FrozenTruncatedWeibullModel:
    """Frozen parameterized model compatible with SciPy's rv_frozen interface."""

    def __init__(
        self,
        distribution: "TruncatedWeibullDistribution",
        shape: float,
        threshold: float,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> None:
        self.distribution = distribution
        self.shape = float(shape)
        self.threshold = float(threshold)
        self.loc = float(loc)
        self.scale = float(scale)
        self.parameters: dict[str, float] = {
            "c": self.shape,
            self.distribution.threshold_name: self.threshold,
            "loc": self.loc,
            "scale": self.scale,
        }

    def pdf(self, values: Any) -> Any:
        return self.distribution.pdf(
            values, self.shape, self.threshold, loc=self.loc, scale=self.scale
        )

    def logpdf(self, values: Any) -> Any:
        return self.distribution.logpdf(
            values, self.shape, self.threshold, loc=self.loc, scale=self.scale
        )

    def cdf(self, values: Any) -> Any:
        return self.distribution.cdf(
            values, self.shape, self.threshold, loc=self.loc, scale=self.scale
        )

    def logcdf(self, values: Any) -> Any:
        return self.distribution.logcdf(
            values, self.shape, self.threshold, loc=self.loc, scale=self.scale
        )

    def sf(self, values: Any) -> Any:
        return self.distribution.sf(
            values, self.shape, self.threshold, loc=self.loc, scale=self.scale
        )

    def logsf(self, values: Any) -> Any:
        return self.distribution.logsf(
            values, self.shape, self.threshold, loc=self.loc, scale=self.scale
        )

    def ppf(self, quantiles: Any) -> Any:
        return self.distribution.ppf(
            quantiles, self.shape, self.threshold, loc=self.loc, scale=self.scale
        )

    def support(self) -> tuple[float, float]:
        return self.distribution.support(self.shape, self.threshold, loc=self.loc, scale=self.scale)

    def rvs(self, size: int | tuple[int, ...] = 1, random_state: Any = None) -> Any:
        return self.distribution.rvs(
            self.shape,
            self.threshold,
            loc=self.loc,
            scale=self.scale,
            size=size,
            random_state=random_state,
        )


class TruncatedWeibullDistribution:
    """Analytical implementation of 2P and 3P left- or right-truncated Weibull families.

    Primary references:
    - Mittal, M. M.; Dahiya, R. C. (1989), DOI 10.1080/03610928908830020 [R7]
    - McEwen, R. P.; Parresol, B. R. (1991), DOI 10.1080/03610929108830570 [R8]
    - Crenin, F. (2015), DOI 10.2139/ssrn.2690255 [R9]
    """

    def __init__(
        self,
        identifier: str,
        display_name: str,
        direction: str,
        three_parameters: bool,
    ) -> None:
        self.identifier = identifier
        self.name = identifier
        self.display_name = display_name
        self.data_type = "continuous"
        self.available_methods = ("mle", "moments", "quantiles", "distance", "spacings")
        self.has_constant_standard_support = False
        self.additional_configuration = False
        self.citation = (
            "Mittal & Dahiya (1989), Commun. Stat. Theory Methods 18(6), 2027-2042; "
            "McEwen & Parresol (1991), Commun. Stat. Theory Methods 20(4), 1361-1372; "
            "Crenin (2015), SSRN 2690255"
        )
        self.notes = (
            "Unidirectional truncated Weibull distribution conditioned on truncated support."
        )
        self.direction = direction  # "left" or "right"
        self.three_parameters = three_parameters
        self.threshold_name = "trunc_left" if direction == "left" else "trunc_right"
        self.support_lower = -math.inf if three_parameters else 0.0
        self.support_upper = math.inf

    def param_info(self) -> list[ParameterInfo]:
        return self._param_info()

    def _param_info(self) -> list[ParameterInfo]:
        threshold_domain = (-math.inf, math.inf) if self.three_parameters else (0.0, math.inf)
        loc_domain = (-math.inf, math.inf) if self.three_parameters else (0.0, 0.0)
        return [
            ParameterInfo("c", False, (0.0, math.inf)),
            ParameterInfo(self.threshold_name, False, threshold_domain),
            ParameterInfo("loc", False, loc_domain),
            ParameterInfo("scale", False, (0.0, math.inf)),
        ]

    def freeze(
        self, shape: float | None = None, **parameters: float
    ) -> FrozenTruncatedWeibullModel:
        return self.__call__(shape, **parameters)

    def __call__(
        self, shape: float | None = None, **parameters: float
    ) -> FrozenTruncatedWeibullModel:
        if shape is None:
            if "c" in parameters:
                shape = parameters.pop("c")
            else:
                shape = parameters.pop("shape")
        threshold = parameters.pop(self.threshold_name)
        loc = parameters.pop("loc", 0.0)
        scale = parameters.pop("scale", 1.0)
        return FrozenTruncatedWeibullModel(self, shape, threshold, loc=loc, scale=scale)

    def support(
        self,
        shape: float,
        threshold: float,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> tuple[float, float]:
        del shape, scale
        loc_value = float(loc)
        threshold_value = float(threshold)
        if self.direction == "left":
            return (max(loc_value, threshold_value), math.inf)
        return (loc_value, threshold_value)

    def _validate_scalars(
        self,
        shape: float,
        threshold: float,
        loc: float,
        scale: float,
    ) -> bool:
        shape_val = float(shape)
        threshold_val = float(threshold)
        loc_val = float(loc)
        scale_val = float(scale)
        if not (
            math.isfinite(shape_val)
            and math.isfinite(threshold_val)
            and math.isfinite(loc_val)
            and math.isfinite(scale_val)
            and shape_val > 0.0
            and scale_val > 0.0
        ):
            return False
        if not self.three_parameters and threshold_val < 0.0:
            return False
        if self.direction == "left":
            return threshold_val >= loc_val
        return threshold_val > loc_val

    def logpdf(
        self,
        values: Any,
        shape: float,
        threshold: float,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> Any:
        array = np.asarray(values, dtype=float)
        is_scalar = array.ndim == 0
        array_1d = np.atleast_1d(array)
        output = np.full(array_1d.shape, -np.inf, dtype=float)
        if not self._validate_scalars(shape, threshold, loc, scale):
            return float(output[0]) if is_scalar else output
        shape_val = float(shape)
        threshold_val = float(threshold)
        loc_val = float(loc)
        scale_val = float(scale)
        if self.direction == "left":
            lower_bound = max(loc_val, threshold_val)
            mask = (array_1d >= lower_bound) & (array_1d > loc_val)
            if np.any(mask):
                standardized = (array_1d[mask] - loc_val) / scale_val
                standardized_left = max(0.0, (threshold_val - loc_val) / scale_val)
                output[mask] = (
                    math.log(shape_val)
                    - math.log(scale_val)
                    + (shape_val - 1.0) * np.log(standardized)
                    - (np.power(standardized, shape_val) - (standardized_left**shape_val))
                )
        else:
            standardized_right = (threshold_val - loc_val) / scale_val
            denominator = -math.expm1(-(standardized_right**shape_val))
            if denominator <= 0.0 or not math.isfinite(denominator):
                return float(output[0]) if is_scalar else output
            log_denominator = math.log(denominator)
            mask = (array_1d > loc_val) & (array_1d <= threshold_val)
            if np.any(mask):
                standardized = (array_1d[mask] - loc_val) / scale_val
                output[mask] = (
                    math.log(shape_val)
                    - math.log(scale_val)
                    + (shape_val - 1.0) * np.log(standardized)
                    - np.power(standardized, shape_val)
                    - log_denominator
                )
        return float(output[0]) if is_scalar else output

    def pdf(
        self,
        values: Any,
        shape: float,
        threshold: float,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> Any:
        return np.exp(self.logpdf(values, shape, threshold, loc=loc, scale=scale))

    def cdf(
        self,
        values: Any,
        shape: float,
        threshold: float,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> Any:
        array = np.asarray(values, dtype=float)
        is_scalar = array.ndim == 0
        array_1d = np.atleast_1d(array)
        output = np.zeros(array_1d.shape, dtype=float)
        if not self._validate_scalars(shape, threshold, loc, scale):
            return float("nan") if is_scalar else np.full(array_1d.shape, np.nan)
        shape_val = float(shape)
        threshold_val = float(threshold)
        loc_val = float(loc)
        scale_val = float(scale)
        if self.direction == "left":
            lower_bound = max(loc_val, threshold_val)
            mask = array_1d > lower_bound
            if np.any(mask):
                standardized = (array_1d[mask] - loc_val) / scale_val
                standardized_left = max(0.0, (threshold_val - loc_val) / scale_val)
                delta = np.maximum(
                    0.0, np.power(standardized, shape_val) - (standardized_left**shape_val)
                )
                output[mask] = -np.expm1(-delta)
        else:
            standardized_right = (threshold_val - loc_val) / scale_val
            denominator = -math.expm1(-(standardized_right**shape_val))
            if denominator <= 0.0:
                return float("nan") if is_scalar else np.full(array_1d.shape, np.nan)
            output[array_1d >= threshold_val] = 1.0
            mask = (array_1d > loc_val) & (array_1d < threshold_val)
            if np.any(mask):
                standardized = (array_1d[mask] - loc_val) / scale_val
                output[mask] = np.clip(
                    -np.expm1(-np.power(standardized, shape_val)) / denominator, 0.0, 1.0
                )
        return float(output[0]) if is_scalar else output

    def sf(
        self,
        values: Any,
        shape: float,
        threshold: float,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> Any:
        array = np.asarray(values, dtype=float)
        is_scalar = array.ndim == 0
        array_1d = np.atleast_1d(array)
        if not self._validate_scalars(shape, threshold, loc, scale):
            return float("nan") if is_scalar else np.full(array_1d.shape, np.nan)
        shape_val = float(shape)
        threshold_val = float(threshold)
        loc_val = float(loc)
        scale_val = float(scale)
        if self.direction == "left":
            output = np.ones(array_1d.shape, dtype=float)
            mask = array_1d > threshold_val
            if np.any(mask):
                standardized = (array_1d[mask] - loc_val) / scale_val
                standardized_left = max(0.0, (threshold_val - loc_val) / scale_val)
                delta = np.power(standardized, shape_val) - (standardized_left**shape_val)
                output[mask] = np.exp(-np.maximum(delta, 0.0))
            return float(output[0]) if is_scalar else output
        cdf_vals = self.cdf(values, shape, threshold, loc=loc, scale=scale)
        return (
            float(max(0.0, 1.0 - float(cdf_vals))) if is_scalar else np.maximum(0.0, 1.0 - cdf_vals)
        )

    def logcdf(
        self,
        values: Any,
        shape: float,
        threshold: float,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> Any:
        cdf_vals = self.cdf(values, shape, threshold, loc=loc, scale=scale)
        array = np.asarray(cdf_vals, dtype=float)
        is_scalar = array.ndim == 0
        array_1d = np.atleast_1d(array)
        output = np.full(array_1d.shape, -np.inf, dtype=float)
        nan_mask = np.isnan(array_1d)
        pos_mask = array_1d > 0.0
        output[nan_mask] = np.nan
        if np.any(pos_mask):
            output[pos_mask] = np.log(array_1d[pos_mask])
        return float(output[0]) if is_scalar else output

    def logsf(
        self,
        values: Any,
        shape: float,
        threshold: float,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> Any:
        array = np.asarray(values, dtype=float)
        is_scalar = array.ndim == 0
        array_1d = np.atleast_1d(array)
        if not self._validate_scalars(shape, threshold, loc, scale):
            return float("nan") if is_scalar else np.full(array_1d.shape, np.nan)
        if self.direction == "left":
            shape_val = float(shape)
            threshold_val = float(threshold)
            loc_val = float(loc)
            scale_val = float(scale)
            output = np.zeros(array_1d.shape, dtype=float)
            mask = array_1d > threshold_val
            if np.any(mask):
                standardized = (array_1d[mask] - loc_val) / scale_val
                standardized_left = max(0.0, (threshold_val - loc_val) / scale_val)
                delta = np.power(standardized, shape_val) - (standardized_left**shape_val)
                output[mask] = -np.maximum(delta, 0.0)
            return float(output[0]) if is_scalar else output
        sf_vals = np.asarray(self.sf(values, shape, threshold, loc=loc, scale=scale), dtype=float)
        sf_1d = np.atleast_1d(sf_vals)
        output = np.full(sf_1d.shape, -np.inf, dtype=float)
        nan_mask = np.isnan(sf_1d)
        pos_mask = sf_1d > 0.0
        output[nan_mask] = np.nan
        if np.any(pos_mask):
            output[pos_mask] = np.log(sf_1d[pos_mask])
        return float(output[0]) if is_scalar else output

    def ppf(
        self,
        quantiles: Any,
        shape: float,
        threshold: float,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> Any:
        array = np.asarray(quantiles, dtype=float)
        is_scalar = array.ndim == 0
        array_1d = np.atleast_1d(array)
        if not self._validate_scalars(shape, threshold, loc, scale):
            return float("nan") if is_scalar else np.full(array_1d.shape, np.nan)
        shape_val = float(shape)
        threshold_val = float(threshold)
        loc_val = float(loc)
        scale_val = float(scale)
        output = np.full(array_1d.shape, np.nan, dtype=float)
        zero_mask = array_1d == 0.0
        one_mask = array_1d == 1.0
        interior_mask = (array_1d > 0.0) & (array_1d < 1.0)
        if self.direction == "left":
            output[zero_mask] = threshold_val
            output[one_mask] = np.inf
            if np.any(interior_mask):
                standardized_left = max(0.0, (threshold_val - loc_val) / scale_val)
                output[interior_mask] = loc_val + scale_val * np.power(
                    (standardized_left**shape_val) - np.log1p(-array_1d[interior_mask]),
                    1.0 / shape_val,
                )
        else:
            output[zero_mask] = loc_val
            output[one_mask] = threshold_val
            if np.any(interior_mask):
                standardized_right = (threshold_val - loc_val) / scale_val
                cdf_right = -math.expm1(-(standardized_right**shape_val))
                output[interior_mask] = loc_val + scale_val * np.power(
                    -np.log1p(-array_1d[interior_mask] * cdf_right),
                    1.0 / shape_val,
                )
        return float(output[0]) if is_scalar else output

    def moment(
        self,
        order: int,
        shape: float,
        threshold: float,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> float:
        nodes, weights = special.roots_legendre(32)
        probabilities = 0.5 * (nodes + 1.0)
        quantiles = self.ppf(probabilities, shape, threshold, loc=loc, scale=scale)
        return float(0.5 * np.sum(weights * np.power(quantiles, int(order))))

    def rvs(
        self,
        shape: float,
        threshold: float,
        loc: float = 0.0,
        scale: float = 1.0,
        size: int | tuple[int, ...] = 1,
        random_state: Any = None,
    ) -> Any:
        generator = (
            random_state
            if isinstance(random_state, np.random.Generator)
            else np.random.default_rng(random_state)
        )
        uniforms = generator.uniform(1e-12, 1.0 - 1e-12, size=size)
        return self.ppf(uniforms, shape, threshold, loc=loc, scale=scale)


TRUNCATED_WEIBULL_FAMILIES: dict[str, TruncatedWeibullDistribution] = {
    "weibull_2p_left_trunc": TruncatedWeibullDistribution(
        "weibull_2p_left_trunc",
        "2-Parameter Left-Truncated Weibull",
        direction="left",
        three_parameters=False,
    ),
    "weibull_2p_right_trunc": TruncatedWeibullDistribution(
        "weibull_2p_right_trunc",
        "2-Parameter Right-Truncated Weibull",
        direction="right",
        three_parameters=False,
    ),
    "weibull_3p_left_trunc": TruncatedWeibullDistribution(
        "weibull_3p_left_trunc",
        "3-Parameter Left-Truncated Weibull",
        direction="left",
        three_parameters=True,
    ),
    "weibull_3p_right_trunc": TruncatedWeibullDistribution(
        "weibull_3p_right_trunc",
        "3-Parameter Right-Truncated Weibull",
        direction="right",
        three_parameters=True,
    ),
}


def get_truncated_weibull(identifier: str) -> TruncatedWeibullDistribution | None:
    """Return a truncated Weibull family instance by canonical identifier, or None."""
    return TRUNCATED_WEIBULL_FAMILIES.get(identifier)
