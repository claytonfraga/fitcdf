"""Forty standalone continuous univariate probability distributions.

Analytical probability density, cumulative distribution, survival, and quantile
functions grounded in Balakrishnan & Nevzorov (2003), Thomopoulos (2017), and
primary statistical references, implemented using only math, numpy,
scipy.special, and scipy.optimize.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import optimize, special

from fitcdf.distributions.base import (
    CONTINUOUS_METHODS,
    DistributionModel,
    ParameterSpec,
)

__all__ = ["CONTINUOUS_DISTRIBUTIONS"]

_LOG_TWO_PI = math.log(2.0 * math.pi)
_HALF_LOG_TWO_PI = 0.5 * _LOG_TWO_PI
_SQRT_TWO = math.sqrt(2.0)
_LOC_SPEC = ParameterSpec("loc", (-math.inf, math.inf))
_SCALE_SPEC = ParameterSpec("scale", (0.0, math.inf))
_NO_MOMENTS_CONTINUOUS_METHODS: tuple[str, ...] = ("mle", "quantiles", "distance", "spacings")


def _sample_stats(sample: np.ndarray) -> tuple[float, float, float, float]:
    """Return robust (mean, std, minimum, maximum) for initial parameter guesses."""
    if sample.size == 0:
        return (0.0, 1.0, 0.0, 1.0)
    mean_val = float(np.mean(sample))
    std_val = float(np.std(sample))
    min_val = float(np.min(sample))
    max_val = float(np.max(sample))
    if not math.isfinite(std_val) or std_val <= 0.0:
        span = max_val - min_val
        std_val = span / 4.0 if span > 0.0 else max(abs(mean_val), 1.0) * 1e-3
    return (mean_val, std_val, min_val, max_val)


def _positive_loc_guess(
    sample: np.ndarray, bounds: dict[str, tuple[float, float]]
) -> tuple[float, np.ndarray]:
    """Choose a valid starting location below the sample minimum when loc is free."""
    _, std_val, min_val, _ = _sample_stats(sample)
    loc_bounds = bounds.get("loc", (-math.inf, math.inf))
    if loc_bounds[0] == loc_bounds[1]:
        loc_guess = float(loc_bounds[0])
    else:
        eps_gap = max(std_val * 1e-6, 1e-300)
        proposed = min_val - 0.05 * std_val
        loc_guess = min(max(proposed, loc_bounds[0]), min(loc_bounds[1], min_val - eps_gap))
    shifted = np.maximum(sample - loc_guess, max(std_val * 1e-9, 1e-300))
    return loc_guess, shifted


# ---------------------------------------------------------------------------
# 1. Normal
# ---------------------------------------------------------------------------
def _norm_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return -_HALF_LOG_TWO_PI - 0.5 * np.square(values)


def _norm_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return special.ndtr(values)


def _norm_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return special.ndtr(-values)


def _norm_logcdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return special.log_ndtr(values)


def _norm_logsf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return special.log_ndtr(-values)


def _norm_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return special.ndtri(probabilities)


def _norm_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    del bounds
    mean_val, std_val, _, _ = _sample_stats(sample)
    return {"loc": mean_val, "scale": std_val}


# ---------------------------------------------------------------------------
# 2. Log-Normal
# ---------------------------------------------------------------------------
def _lognorm_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    sigma = shapes["s"]
    log_values = np.log(values)
    return -log_values - math.log(sigma) - _HALF_LOG_TWO_PI - 0.5 * np.square(log_values / sigma)


def _lognorm_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.ndtr(np.log(values) / shapes["s"])


def _lognorm_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.ndtr(-np.log(values) / shapes["s"])


def _lognorm_logcdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.log_ndtr(np.log(values) / shapes["s"])


def _lognorm_logsf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.log_ndtr(-np.log(values) / shapes["s"])


def _lognorm_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.exp(shapes["s"] * special.ndtri(probabilities))


def _lognorm_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, shifted = _positive_loc_guess(sample, bounds)
    log_sample = np.log(shifted)
    sigma_guess = max(float(np.std(log_sample)), 0.1)
    scale_guess = math.exp(float(np.mean(log_sample)))
    return {"s": sigma_guess, "loc": loc_guess, "scale": scale_guess}


# ---------------------------------------------------------------------------
# 3. Exponential
# ---------------------------------------------------------------------------
def _expon_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return -values


def _expon_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return -np.expm1(-values)


def _expon_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return np.exp(-values)


def _expon_logsf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return -values


def _expon_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return -np.log1p(-probabilities)


def _expon_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, shifted = _positive_loc_guess(sample, bounds)
    return {"loc": loc_guess, "scale": max(float(np.mean(shifted)), 1e-3)}


# ---------------------------------------------------------------------------
# 4. Gamma & 37. Erlang
# ---------------------------------------------------------------------------
def _gamma_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    shape = shapes["a"]
    return special.xlogy(shape - 1.0, values) - values - special.gammaln(shape)


def _gamma_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.gammainc(shapes["a"], values)


def _gamma_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.gammaincc(shapes["a"], values)


def _gamma_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.gammaincinv(shapes["a"], probabilities)


def _gamma_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, shifted = _positive_loc_guess(sample, bounds)
    mean_val = float(np.mean(shifted))
    var_val = max(float(np.var(shifted)), 1e-6)
    shape_guess = max((mean_val**2) / var_val, 0.2)
    scale_guess = max(var_val / max(mean_val, 1e-6), 1e-3)
    return {"a": shape_guess, "loc": loc_guess, "scale": scale_guess}


# ---------------------------------------------------------------------------
# 5. Weibull Minimum
# ---------------------------------------------------------------------------
def _weibull_min_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    shape = shapes["c"]
    return math.log(shape) + special.xlogy(shape - 1.0, values) - np.power(values, shape)


def _weibull_min_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return -np.expm1(-np.power(values, shapes["c"]))


def _weibull_min_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.exp(-np.power(values, shapes["c"]))


def _weibull_min_logsf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return -np.power(values, shapes["c"])


def _weibull_min_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.power(-np.log1p(-probabilities), 1.0 / shapes["c"])


def _weibull_min_guess(
    sample: np.ndarray, bounds: dict[str, tuple[float, float]]
) -> dict[str, float]:
    loc_guess, shifted = _positive_loc_guess(sample, bounds)
    log_std = float(np.std(np.log(shifted)))
    shape_guess = max(min(math.pi / (math.sqrt(6.0) * max(log_std, 1e-3)), 20.0), 0.2)
    scale_guess = max(float(np.quantile(shifted, 0.6321205588)), 1e-3)
    return {"c": shape_guess, "loc": loc_guess, "scale": scale_guess}


# ---------------------------------------------------------------------------
# 6. Weibull Maximum
# ---------------------------------------------------------------------------
def _weibull_max_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    shape = shapes["c"]
    negated = -values
    return math.log(shape) + special.xlogy(shape - 1.0, negated) - np.power(negated, shape)


def _weibull_max_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.exp(-np.power(-values, shapes["c"]))


def _weibull_max_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return -np.expm1(-np.power(-values, shapes["c"]))


def _weibull_max_logcdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return -np.power(-values, shapes["c"])


def _weibull_max_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return -np.power(-np.log(probabilities), 1.0 / shapes["c"])


def _weibull_max_guess(
    sample: np.ndarray, bounds: dict[str, tuple[float, float]]
) -> dict[str, float]:
    _, std_val, _, max_val = _sample_stats(sample)
    loc_bounds = bounds.get("loc", (-math.inf, math.inf))
    if loc_bounds[0] == loc_bounds[1]:
        loc_guess = float(loc_bounds[0])
    else:
        loc_guess = max(max_val + 0.05 * std_val, loc_bounds[0])
    reflected = np.maximum(loc_guess - sample, 1e-9)
    log_std = float(np.std(np.log(reflected)))
    shape_guess = max(min(math.pi / (math.sqrt(6.0) * max(log_std, 1e-3)), 20.0), 0.2)
    scale_guess = max(float(np.quantile(reflected, 0.6321205588)), 1e-3)
    return {"c": shape_guess, "loc": loc_guess, "scale": scale_guess}


# ---------------------------------------------------------------------------
# 7. Uniform
# ---------------------------------------------------------------------------
def _uniform_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return np.zeros_like(values, dtype=float)


def _uniform_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return values


def _uniform_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return 1.0 - values


def _uniform_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return probabilities


def _uniform_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    del bounds
    _, _, min_val, max_val = _sample_stats(sample)
    span = max(max_val - min_val, 1e-3)
    return {"loc": min_val, "scale": span}


# ---------------------------------------------------------------------------
# 8. Beta
# ---------------------------------------------------------------------------
def _beta_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    alpha = shapes["a"]
    beta_val = shapes["b"]
    return (
        special.xlogy(alpha - 1.0, values)
        + special.xlog1py(beta_val - 1.0, -values)
        - special.betaln(alpha, beta_val)
    )


def _beta_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.betainc(shapes["a"], shapes["b"], values)


def _beta_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.betainc(shapes["b"], shapes["a"], 1.0 - values)


def _beta_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.betaincinv(shapes["a"], shapes["b"], probabilities)


def _beta_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    _, std_val, min_val, max_val = _sample_stats(sample)
    loc_bounds = bounds.get("loc", (-math.inf, math.inf))
    scale_bounds = bounds.get("scale", (0.0, math.inf))
    if loc_bounds[0] == loc_bounds[1] and scale_bounds[0] == scale_bounds[1]:
        loc_guess = float(loc_bounds[0])
        scale_guess = float(scale_bounds[0])
    else:
        span = max(max_val - min_val, std_val, 1e-3)
        margin = 0.05 * span
        loc_guess = min_val - margin
        scale_guess = span + 2.0 * margin
    unit = np.clip((sample - loc_guess) / max(scale_guess, 1e-9), 1e-4, 1.0 - 1e-4)
    unit_mean = float(np.mean(unit))
    unit_var = max(float(np.var(unit)), 1e-4)
    common = max(unit_mean * (1.0 - unit_mean) / unit_var - 1.0, 0.5)
    return {
        "a": max(unit_mean * common, 0.2),
        "b": max((1.0 - unit_mean) * common, 0.2),
        "loc": loc_guess,
        "scale": scale_guess,
    }


# ---------------------------------------------------------------------------
# 9. Birnbaum-Saunders (fatiguelife)
# ---------------------------------------------------------------------------
def _fatiguelife_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    shape = shapes["c"]
    root = np.sqrt(values)
    normal_coord = (root - 1.0 / root) / shape
    return (
        np.log1p(values)
        - math.log(2.0 * shape)
        - 1.5 * np.log(values)
        - _HALF_LOG_TWO_PI
        - 0.5 * np.square(normal_coord)
    )


def _fatiguelife_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    root = np.sqrt(values)
    return special.ndtr((root - 1.0 / root) / shapes["c"])


def _fatiguelife_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    root = np.sqrt(values)
    return special.ndtr(-(root - 1.0 / root) / shapes["c"])


def _fatiguelife_logcdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    root = np.sqrt(values)
    return special.log_ndtr((root - 1.0 / root) / shapes["c"])


def _fatiguelife_logsf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    root = np.sqrt(values)
    return special.log_ndtr(-(root - 1.0 / root) / shapes["c"])


def _fatiguelife_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    shape = shapes["c"]
    scaled_z = shape * special.ndtri(probabilities)
    discriminant = np.hypot(scaled_z, 2.0)
    root = np.where(
        scaled_z >= 0.0,
        0.5 * (scaled_z + discriminant),
        2.0 / (discriminant - scaled_z),
    )
    return np.square(root)


def _fatiguelife_guess(
    sample: np.ndarray, bounds: dict[str, tuple[float, float]]
) -> dict[str, float]:
    loc_guess, shifted = _positive_loc_guess(sample, bounds)
    arith_mean = float(np.mean(shifted))
    harm_mean = 1.0 / max(float(np.mean(1.0 / shifted)), 1e-12)
    scale_guess = math.sqrt(max(arith_mean * harm_mean, 1e-6))
    ratio = max(arith_mean / max(scale_guess, 1e-9) - 1.0, 0.02)
    shape_guess = math.sqrt(2.0 * ratio)
    return {"c": max(shape_guess, 0.1), "loc": loc_guess, "scale": scale_guess}


# ---------------------------------------------------------------------------
# 10. Tukey-Lambda
# ---------------------------------------------------------------------------
def _tukeylambda_support(shapes: dict[str, float]) -> tuple[float, float]:
    lam = shapes["lam"]
    if lam > 0.0:
        bound = 1.0 / lam
        return (-bound, bound)
    return (-math.inf, math.inf)


def _tukeylambda_q_from_logit(logit_val: float, lam: float) -> float:
    """Evaluate Q(expit(logit_val)) accurately without catastrophic cancellation."""
    if abs(lam) < 1e-12:
        return logit_val
    log_p = (
        -math.log1p(math.exp(-logit_val))
        if logit_val >= 0.0
        else (logit_val - math.log1p(math.exp(logit_val)))
    )
    log_one_minus_p = (
        -logit_val - math.log1p(math.exp(-logit_val))
        if logit_val >= 0.0
        else (-math.log1p(math.exp(logit_val)))
    )
    return (math.expm1(lam * log_p) - math.expm1(lam * log_one_minus_p)) / lam


def _tukeylambda_invert_logits(values: np.ndarray, lam: float) -> np.ndarray:
    """Invert z = Q(expit(s)) into logit coordinates s for all standardized values."""
    if abs(lam) < 1e-12:
        return values.astype(float, copy=True)
    logits = np.empty(values.shape, dtype=float)
    for index, raw_val in enumerate(values):
        val = float(raw_val)
        if val == 0.0:
            logits[index] = 0.0
            continue
        sign = 1.0 if val > 0.0 else -1.0
        target = abs(val)
        if lam > 0.0:
            limit = 1.0 / lam
            if target >= limit:
                logits[index] = sign * math.inf
                continue
            left = 0.0
            gap = max(1.0 - lam * target, 1e-300)
            right = min(700.0, max(1.0, -math.log(gap) / lam + 2.0))
            while _tukeylambda_q_from_logit(right, lam) < target and right < 700.0:
                left = right
                right = min(700.0, right * 2.0)
            if _tukeylambda_q_from_logit(right, lam) < target:
                logits[index] = sign * right
                continue
        else:
            abs_lam = -lam
            max_logit = min(700.0, 690.0 / abs_lam)
            left = 0.0
            right = min(max_logit, max(1.0, math.log1p(abs_lam * target) / abs_lam + 2.0))
            while _tukeylambda_q_from_logit(right, lam) < target and right < max_logit:
                left = right
                right = min(max_logit, right * 2.0)
            if _tukeylambda_q_from_logit(right, lam) < target:
                logits[index] = sign * right
                continue

        def residual(candidate: float, goal: float = target) -> float:
            return _tukeylambda_q_from_logit(candidate, lam) - goal

        root = float(optimize.brentq(residual, left, right, xtol=1e-13, rtol=1e-13, maxiter=200))
        logits[index] = sign * root
    return logits


def _tukeylambda_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    lam = shapes["lam"]
    if abs(lam) < 1e-12:
        abs_val = np.abs(values)
        return -abs_val - 2.0 * np.log1p(np.exp(-abs_val))
    logits = _tukeylambda_invert_logits(values, lam)
    log_p = -np.logaddexp(0.0, -logits)
    log_one_minus_p = -np.logaddexp(0.0, logits)
    power = lam - 1.0
    return -np.logaddexp(power * log_p, power * log_one_minus_p)


def _tukeylambda_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.expit(_tukeylambda_invert_logits(values, shapes["lam"]))


def _tukeylambda_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.expit(-_tukeylambda_invert_logits(values, shapes["lam"]))


def _tukeylambda_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    lam = shapes["lam"]
    if abs(lam) < 1e-12:
        return special.logit(probabilities)
    log_p = np.log(probabilities)
    log_one_minus_p = np.log1p(-probabilities)
    return (np.expm1(lam * log_p) - np.expm1(lam * log_one_minus_p)) / lam


def _tukeylambda_guess(
    sample: np.ndarray, bounds: dict[str, tuple[float, float]]
) -> dict[str, float]:
    del bounds
    mean_val, std_val, _, _ = _sample_stats(sample)
    return {"lam": 0.14, "loc": mean_val, "scale": max(std_val / 1.46, 1e-3)}


# ---------------------------------------------------------------------------
# 11. Cauchy
# ---------------------------------------------------------------------------
def _cauchy_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return -math.log(math.pi) - np.log1p(np.square(values))


def _cauchy_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return np.arctan2(1.0, -values) / math.pi


def _cauchy_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return np.arctan2(1.0, values) / math.pi


def _cauchy_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return np.tan(math.pi * (probabilities - 0.5))


def _cauchy_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    del bounds
    if sample.size == 0:
        return {"loc": 0.0, "scale": 1.0}
    median_val = float(np.median(sample))
    iqr = float(np.quantile(sample, 0.75) - np.quantile(sample, 0.25))
    return {"loc": median_val, "scale": max(0.5 * iqr, 1e-3)}


# ---------------------------------------------------------------------------
# 12. Laplace
# ---------------------------------------------------------------------------
def _laplace_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return -math.log(2.0) - np.abs(values)


def _laplace_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return np.where(values <= 0.0, 0.5 * np.exp(values), 1.0 - 0.5 * np.exp(-values))


def _laplace_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return np.where(values <= 0.0, 1.0 - 0.5 * np.exp(values), 0.5 * np.exp(-values))


def _laplace_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return np.where(
        probabilities <= 0.5,
        np.log(2.0 * probabilities),
        -np.log(2.0 * (1.0 - probabilities)),
    )


def _laplace_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    del bounds
    if sample.size == 0:
        return {"loc": 0.0, "scale": 1.0}
    median_val = float(np.median(sample))
    mad = float(np.mean(np.abs(sample - median_val)))
    return {"loc": median_val, "scale": max(mad, 1e-3)}


# ---------------------------------------------------------------------------
# 13. Logistic
# ---------------------------------------------------------------------------
def _logistic_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    abs_val = np.abs(values)
    return -abs_val - 2.0 * np.log1p(np.exp(-abs_val))


def _logistic_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return special.expit(values)


def _logistic_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return special.expit(-values)


def _logistic_logcdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return -np.logaddexp(0.0, -values)


def _logistic_logsf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return -np.logaddexp(0.0, values)


def _logistic_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return special.logit(probabilities)


def _logistic_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    del bounds
    mean_val, std_val, _, _ = _sample_stats(sample)
    return {"loc": mean_val, "scale": max(std_val * math.sqrt(3.0) / math.pi, 1e-3)}


# ---------------------------------------------------------------------------
# 14. Fisk (Log-Logistic)
# ---------------------------------------------------------------------------
def _fisk_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    shape = shapes["c"]
    result = np.full(values.shape, -np.inf, dtype=float)
    positive = values > 0.0
    if np.any(positive):
        log_val = np.log(values[positive])
        scaled = shape * log_val
        result[positive] = (
            math.log(shape) - log_val - np.logaddexp(0.0, -scaled) - np.logaddexp(0.0, scaled)
        )
    zero_mask = values == 0.0
    if np.any(zero_mask):
        if shape == 1.0:
            result[zero_mask] = 0.0
        elif shape < 1.0:
            result[zero_mask] = math.inf
    return result


def _fisk_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.expit(shapes["c"] * np.log(values))


def _fisk_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.expit(-shapes["c"] * np.log(values))


def _fisk_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.exp(special.logit(probabilities) / shapes["c"])


def _fisk_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, shifted = _positive_loc_guess(sample, bounds)
    log_sample = np.log(shifted)
    scale_guess = math.exp(float(np.median(log_sample)))
    log_std = max(float(np.std(log_sample)), 0.1)
    shape_guess = max(math.pi / (math.sqrt(3.0) * log_std), 0.5)
    return {"c": shape_guess, "loc": loc_guess, "scale": max(scale_guess, 1e-3)}


# ---------------------------------------------------------------------------
# 15. Pareto (Type I)
# ---------------------------------------------------------------------------
def _pareto_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    shape = shapes["b"]
    return math.log(shape) - (shape + 1.0) * np.log(values)


def _pareto_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return -np.expm1(-shapes["b"] * np.log(values))


def _pareto_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.exp(-shapes["b"] * np.log(values))


def _pareto_logsf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return -shapes["b"] * np.log(values)


def _pareto_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.exp(-np.log1p(-probabilities) / shapes["b"])


def _pareto_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    _, std_val, min_val, _ = _sample_stats(sample)
    loc_bounds = bounds.get("loc", (-math.inf, math.inf))
    if loc_bounds[0] == loc_bounds[1]:
        loc_guess = float(loc_bounds[0])
        scale_guess = max(min_val - loc_guess, 1e-3)
    else:
        scale_guess = max(std_val, 1e-3)
        loc_guess = min_val - scale_guess
    ratios = np.maximum((sample - loc_guess) / max(scale_guess, 1e-9), 1.0 + 1e-9)
    mean_log = max(float(np.mean(np.log(ratios))), 0.05)
    return {"b": max(1.0 / mean_log, 0.2), "loc": loc_guess, "scale": scale_guess}


# ---------------------------------------------------------------------------
# 16. Lomax (Pareto Type II)
# ---------------------------------------------------------------------------
def _lomax_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    shape = shapes["c"]
    return math.log(shape) - (shape + 1.0) * np.log1p(values)


def _lomax_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return -np.expm1(-shapes["c"] * np.log1p(values))


def _lomax_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.exp(-shapes["c"] * np.log1p(values))


def _lomax_logsf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return -shapes["c"] * np.log1p(values)


def _lomax_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.expm1(-np.log1p(-probabilities) / shapes["c"])


def _lomax_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, shifted = _positive_loc_guess(sample, bounds)
    mean_val = max(float(np.mean(shifted)), 1e-3)
    return {"c": 2.0, "loc": loc_guess, "scale": mean_val}


# ---------------------------------------------------------------------------
# 17. Generalized Pareto
# ---------------------------------------------------------------------------
def _genpareto_support(shapes: dict[str, float]) -> tuple[float, float]:
    shape = shapes["c"]
    if shape < 0.0:
        return (0.0, -1.0 / shape)
    return (0.0, math.inf)


def _genpareto_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    shape = shapes["c"]
    if abs(shape) < 1e-8:
        return -values * (1.0 + shape - 0.5 * shape * values)
    return special.xlog1py(-(1.0 + 1.0 / shape), shape * values)


def _genpareto_neg_log_sf(values: np.ndarray, shape: float) -> np.ndarray:
    if abs(shape) < 1e-8:
        return values * (1.0 - 0.5 * shape * values + (shape * values) ** 2 / 3.0)
    return np.log1p(shape * values) / shape


def _genpareto_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return -np.expm1(-_genpareto_neg_log_sf(values, shapes["c"]))


def _genpareto_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.exp(-_genpareto_neg_log_sf(values, shapes["c"]))


def _genpareto_logsf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return -_genpareto_neg_log_sf(values, shapes["c"])


def _genpareto_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    shape = shapes["c"]
    neg_log = -np.log1p(-probabilities)
    if abs(shape) < 1e-8:
        return neg_log * (1.0 + 0.5 * shape * neg_log + (shape * neg_log) ** 2 / 6.0)
    return np.expm1(shape * neg_log) / shape


def _genpareto_guess(
    sample: np.ndarray, bounds: dict[str, tuple[float, float]]
) -> dict[str, float]:
    loc_guess, shifted = _positive_loc_guess(sample, bounds)
    mean_val = max(float(np.mean(shifted)), 1e-3)
    return {"c": 0.1, "loc": loc_guess, "scale": mean_val}


# ---------------------------------------------------------------------------
# 18. Gumbel Right (Maxima)
# ---------------------------------------------------------------------------
def _gumbel_r_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return -values - np.exp(-values)


def _gumbel_r_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return np.exp(-np.exp(-values))


def _gumbel_r_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return -np.expm1(-np.exp(-values))


def _gumbel_r_logcdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return -np.exp(-values)


def _gumbel_r_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return -np.log(-np.log(probabilities))


def _gumbel_r_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    del bounds
    mean_val, std_val, _, _ = _sample_stats(sample)
    scale_guess = max(std_val * math.sqrt(6.0) / math.pi, 1e-3)
    euler_gamma = 0.5772156649015329
    return {"loc": mean_val - euler_gamma * scale_guess, "scale": scale_guess}


# ---------------------------------------------------------------------------
# 19. Gumbel Left (Minima)
# ---------------------------------------------------------------------------
def _gumbel_l_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return values - np.exp(values)


def _gumbel_l_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return -np.expm1(-np.exp(values))


def _gumbel_l_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return np.exp(-np.exp(values))


def _gumbel_l_logsf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return -np.exp(values)


def _gumbel_l_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return np.log(-np.log1p(-probabilities))


def _gumbel_l_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    del bounds
    mean_val, std_val, _, _ = _sample_stats(sample)
    scale_guess = max(std_val * math.sqrt(6.0) / math.pi, 1e-3)
    euler_gamma = 0.5772156649015329
    return {"loc": mean_val + euler_gamma * scale_guess, "scale": scale_guess}


# ---------------------------------------------------------------------------
# 20. Generalized Extreme Value (genextreme, sign convention y = 1 - c * z)
# ---------------------------------------------------------------------------
def _genextreme_support(shapes: dict[str, float]) -> tuple[float, float]:
    shape = shapes["c"]
    if shape > 0.0:
        return (-math.inf, 1.0 / shape)
    if shape < 0.0:
        return (1.0 / shape, math.inf)
    return (-math.inf, math.inf)


def _genextreme_log_t(values: np.ndarray, shape: float) -> np.ndarray:
    if abs(shape) < 1e-8:
        return -values * (1.0 + 0.5 * shape * values + (shape * values) ** 2 / 3.0)
    return np.log1p(-shape * values) / shape


def _genextreme_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    shape = shapes["c"]
    log_t = _genextreme_log_t(values, shape)
    t_val = np.exp(log_t)
    if abs(shape) < 1e-8:
        return log_t - np.log1p(-shape * values) - t_val
    return special.xlog1py(1.0 / shape - 1.0, -shape * values) - t_val


def _genextreme_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.exp(-np.exp(_genextreme_log_t(values, shapes["c"])))


def _genextreme_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return -np.expm1(-np.exp(_genextreme_log_t(values, shapes["c"])))


def _genextreme_logcdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return -np.exp(_genextreme_log_t(values, shapes["c"]))


def _genextreme_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    shape = shapes["c"]
    log_neg_log = np.log(-np.log(probabilities))
    if abs(shape) < 1e-8:
        return -log_neg_log * (1.0 + 0.5 * shape * log_neg_log + (shape * log_neg_log) ** 2 / 6.0)
    return -np.expm1(shape * log_neg_log) / shape


def _genextreme_guess(
    sample: np.ndarray, bounds: dict[str, tuple[float, float]]
) -> dict[str, float]:
    gumbel = _gumbel_r_guess(sample, bounds)
    return {"c": 0.0, "loc": gumbel["loc"], "scale": gumbel["scale"]}


# ---------------------------------------------------------------------------
# 21. Rayleigh
# ---------------------------------------------------------------------------
def _rayleigh_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return np.where(values > 0.0, np.log(values) - 0.5 * np.square(values), -np.inf)


def _rayleigh_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return -np.expm1(-0.5 * np.square(values))


def _rayleigh_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return np.exp(-0.5 * np.square(values))


def _rayleigh_logsf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return -0.5 * np.square(values)


def _rayleigh_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return np.sqrt(-2.0 * np.log1p(-probabilities))


def _rayleigh_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, shifted = _positive_loc_guess(sample, bounds)
    scale_guess = math.sqrt(max(0.5 * float(np.mean(np.square(shifted))), 1e-6))
    return {"loc": loc_guess, "scale": scale_guess}


# ---------------------------------------------------------------------------
# 22. Chi-Squared
# ---------------------------------------------------------------------------
def _chi2_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    half_df = 0.5 * shapes["df"]
    return (
        special.xlogy(half_df - 1.0, values)
        - 0.5 * values
        - half_df * math.log(2.0)
        - special.gammaln(half_df)
    )


def _chi2_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.gammainc(0.5 * shapes["df"], 0.5 * values)


def _chi2_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.gammaincc(0.5 * shapes["df"], 0.5 * values)


def _chi2_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return 2.0 * special.gammaincinv(0.5 * shapes["df"], probabilities)


def _chi2_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, shifted = _positive_loc_guess(sample, bounds)
    mean_val = float(np.mean(shifted))
    var_val = max(float(np.var(shifted)), 1e-6)
    df_guess = max(2.0 * (mean_val**2) / var_val, 1.0)
    scale_guess = max(mean_val / df_guess, 1e-3)
    return {"df": df_guess, "loc": loc_guess, "scale": scale_guess}


# ---------------------------------------------------------------------------
# 23. Student's t
# ---------------------------------------------------------------------------
def _t_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    df = shapes["df"]
    return (
        special.gammaln(0.5 * (df + 1.0))
        - special.gammaln(0.5 * df)
        - 0.5 * math.log(math.pi * df)
        - 0.5 * (df + 1.0) * np.log1p(np.square(values) / df)
    )


def _t_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.stdtr(shapes["df"], values)


def _t_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.stdtr(shapes["df"], -values)


def _t_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.stdtrit(shapes["df"], probabilities)


def _t_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    del bounds
    mean_val, std_val, _, _ = _sample_stats(sample)
    return {"df": 5.0, "loc": mean_val, "scale": max(std_val * 0.8, 1e-3)}


# ---------------------------------------------------------------------------
# 24. Snedecor's F
# ---------------------------------------------------------------------------
def _f_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    dfn = shapes["dfn"]
    dfd = shapes["dfd"]
    half_num = 0.5 * dfn
    half_den = 0.5 * dfd
    scaled = dfn * values
    log_sum = np.where(
        scaled <= dfd,
        math.log(dfd) + np.log1p(scaled / dfd),
        math.log(dfn) + np.log(values) + np.log1p(dfd / scaled),
    )
    return (
        half_num * math.log(dfn)
        + half_den * math.log(dfd)
        + special.xlogy(half_num - 1.0, values)
        - (half_num + half_den) * log_sum
        - special.betaln(half_num, half_den)
    )


def _f_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    dfn = shapes["dfn"]
    dfd = shapes["dfd"]
    scaled = dfn * values
    ratio = scaled / (scaled + dfd)
    return special.betainc(0.5 * dfn, 0.5 * dfd, ratio)


def _f_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    dfn = shapes["dfn"]
    dfd = shapes["dfd"]
    ratio = dfd / (dfn * values + dfd)
    return special.betainc(0.5 * dfd, 0.5 * dfn, ratio)


def _f_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    dfn = shapes["dfn"]
    dfd = shapes["dfd"]
    beta_q = special.betaincinv(0.5 * dfn, 0.5 * dfd, probabilities)
    return (dfd * beta_q) / (dfn * (1.0 - beta_q))


def _f_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, shifted = _positive_loc_guess(sample, bounds)
    scale_guess = max(float(np.median(shifted)), 1e-3)
    return {"dfn": 5.0, "dfd": 10.0, "loc": loc_guess, "scale": scale_guess}


# ---------------------------------------------------------------------------
# 25. Inverse Gaussian (Wald)
# ---------------------------------------------------------------------------
def _invgauss_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    mu = shapes["mu"]
    return (
        -_HALF_LOG_TWO_PI - 1.5 * np.log(values) - np.square(values - mu) / (2.0 * (mu**2) * values)
    )


def _invgauss_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    mu = shapes["mu"]
    inv_root = 1.0 / np.sqrt(values)
    ratio = values / mu
    first_term = special.ndtr((ratio - 1.0) * inv_root)
    second_term = np.exp(2.0 / mu + special.log_ndtr(-(ratio + 1.0) * inv_root))
    return np.clip(first_term + second_term, 0.0, 1.0)


def _invgauss_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    mu = shapes["mu"]
    inv_root = 1.0 / np.sqrt(values)
    ratio = values / mu
    first_term = special.ndtr(-(ratio - 1.0) * inv_root)
    second_term = np.exp(2.0 / mu + special.log_ndtr(-(ratio + 1.0) * inv_root))
    return np.clip(first_term - second_term, 0.0, 1.0)


def _invgauss_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, shifted = _positive_loc_guess(sample, bounds)
    mean_val = max(float(np.mean(shifted)), 1e-3)
    inv_diff = max(float(np.mean(1.0 / shifted)) - 1.0 / mean_val, 1e-4)
    scale_guess = max(1.0 / inv_diff, 1e-3)
    mu_guess = max(mean_val / scale_guess, 0.05)
    return {"mu": mu_guess, "loc": loc_guess, "scale": scale_guess}


# ---------------------------------------------------------------------------
# 26. Inverse Gamma
# ---------------------------------------------------------------------------
def _invgamma_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    shape = shapes["a"]
    return -(shape + 1.0) * np.log(values) - 1.0 / values - special.gammaln(shape)


def _invgamma_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.gammaincc(shapes["a"], 1.0 / values)


def _invgamma_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.gammainc(shapes["a"], 1.0 / values)


def _invgamma_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return 1.0 / special.gammainccinv(shapes["a"], probabilities)


def _invgamma_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, shifted = _positive_loc_guess(sample, bounds)
    recip = 1.0 / shifted
    mean_recip = float(np.mean(recip))
    var_recip = max(float(np.var(recip)), 1e-6)
    shape_guess = max((mean_recip**2) / var_recip, 0.5)
    scale_guess = max(shape_guess / max(mean_recip, 1e-6), 1e-3)
    return {"a": shape_guess, "loc": loc_guess, "scale": scale_guess}


# ---------------------------------------------------------------------------
# 27. Triangular
# ---------------------------------------------------------------------------
def _triang_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    mode = shapes["c"]
    output = np.full(values.shape, -np.inf, dtype=float)
    left_mask = (values > 0.0) & (values < mode)
    right_mask = (values > mode) & (values < 1.0)
    peak_mask = values == mode
    if np.any(left_mask):
        output[left_mask] = math.log(2.0) + np.log(values[left_mask]) - math.log(mode)
    if np.any(right_mask):
        output[right_mask] = math.log(2.0) + np.log1p(-values[right_mask]) - math.log1p(-mode)
    if np.any(peak_mask):
        output[peak_mask] = math.log(2.0)
    return output


def _triang_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    mode = shapes["c"]
    return np.where(
        values <= mode,
        np.square(values) / mode,
        1.0 - np.square(1.0 - values) / (1.0 - mode),
    )


def _triang_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    mode = shapes["c"]
    return np.where(
        values <= mode,
        1.0 - np.square(values) / mode,
        np.square(1.0 - values) / (1.0 - mode),
    )


def _triang_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    mode = shapes["c"]
    return np.where(
        probabilities <= mode,
        np.sqrt(mode * probabilities),
        1.0 - np.sqrt((1.0 - mode) * (1.0 - probabilities)),
    )


def _triang_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    del bounds
    mean_val, _, min_val, max_val = _sample_stats(sample)
    span = max(max_val - min_val, 1e-3)
    mode_guess = min(max((3.0 * mean_val - 2.0 * min_val - max_val) / span, 0.05), 0.95)
    return {"c": mode_guess, "loc": min_val, "scale": span}


# ---------------------------------------------------------------------------
# 28. Half-Normal
# ---------------------------------------------------------------------------
def _halfnorm_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return 0.5 * math.log(2.0 / math.pi) - 0.5 * np.square(values)


def _halfnorm_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return special.erf(values / _SQRT_TWO)


def _halfnorm_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return special.erfc(values / _SQRT_TWO)


def _halfnorm_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return special.ndtri(0.5 + 0.5 * probabilities)


def _halfnorm_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, shifted = _positive_loc_guess(sample, bounds)
    scale_guess = math.sqrt(max(float(np.mean(np.square(shifted))), 1e-6))
    return {"loc": loc_guess, "scale": scale_guess}


# ---------------------------------------------------------------------------
# 29. Half-Cauchy
# ---------------------------------------------------------------------------
def _halfcauchy_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return math.log(2.0 / math.pi) - np.log1p(np.square(values))


def _halfcauchy_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return (2.0 / math.pi) * np.arctan(values)


def _halfcauchy_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return (2.0 / math.pi) * np.arctan2(1.0, values)


def _halfcauchy_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return np.tan(0.5 * math.pi * probabilities)


def _halfcauchy_guess(
    sample: np.ndarray, bounds: dict[str, tuple[float, float]]
) -> dict[str, float]:
    loc_guess, shifted = _positive_loc_guess(sample, bounds)
    return {"loc": loc_guess, "scale": max(float(np.median(shifted)), 1e-3)}


# ---------------------------------------------------------------------------
# 30. Exponentially Modified Normal (exponnorm)
# ---------------------------------------------------------------------------
def _exponnorm_log_tail_component(values: np.ndarray, shape: float) -> np.ndarray:
    """Compute log(K * f(z)) stably for all K > 0 and all z via erfcx / log_ndtr."""
    inv_shape = 1.0 / shape
    shift = values - inv_shape
    output = np.empty(values.shape, dtype=float)
    left_mask = shift < 0.0
    if np.any(left_mask):
        z_left = values[left_mask]
        arg = (inv_shape - z_left) / _SQRT_TWO
        output[left_mask] = -math.log(2.0) - 0.5 * np.square(z_left) + np.log(special.erfcx(arg))
    right_mask = ~left_mask
    if np.any(right_mask):
        z_right = values[right_mask]
        output[right_mask] = (
            0.5 * inv_shape * inv_shape
            - z_right * inv_shape
            + special.log_ndtr(z_right - inv_shape)
        )
    return output


def _exponnorm_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    shape = shapes["K"]
    return _exponnorm_log_tail_component(values, shape) - math.log(shape)


def _exponnorm_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    tail = np.exp(_exponnorm_log_tail_component(values, shapes["K"]))
    return np.clip(special.ndtr(values) - tail, 0.0, 1.0)


def _exponnorm_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    tail = np.exp(_exponnorm_log_tail_component(values, shapes["K"]))
    return np.clip(special.ndtr(-values) + tail, 0.0, 1.0)


def _exponnorm_guess(
    sample: np.ndarray, bounds: dict[str, tuple[float, float]]
) -> dict[str, float]:
    del bounds
    mean_val, std_val, _, _ = _sample_stats(sample)
    scale_guess = max(std_val / math.sqrt(2.0), 1e-3)
    return {"K": 1.0, "loc": mean_val - scale_guess, "scale": scale_guess}


# ---------------------------------------------------------------------------
# 31. Skew-Normal (Azzalini)
# ---------------------------------------------------------------------------
def _skewnorm_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    alpha = shapes["a"]
    return (
        math.log(2.0)
        - _HALF_LOG_TWO_PI
        - 0.5 * np.square(values)
        + special.log_ndtr(alpha * values)
    )


def _skewnorm_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.clip(special.ndtr(values) - 2.0 * special.owens_t(values, shapes["a"]), 0.0, 1.0)


def _skewnorm_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.clip(special.ndtr(-values) + 2.0 * special.owens_t(values, shapes["a"]), 0.0, 1.0)


def _skewnorm_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    del bounds
    mean_val, std_val, _, _ = _sample_stats(sample)
    centered = (sample - mean_val) / max(std_val, 1e-9)
    skewness = float(np.mean(centered**3)) if sample.size > 2 else 0.0
    alpha_guess = min(max(2.0 * skewness, -5.0), 5.0)
    return {"a": alpha_guess, "loc": mean_val, "scale": std_val}


# ---------------------------------------------------------------------------
# 32. Generalized Normal (Subbotin)
# ---------------------------------------------------------------------------
def _gennorm_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    beta_val = shapes["beta"]
    return (
        math.log(beta_val)
        - math.log(2.0)
        - special.gammaln(1.0 / beta_val)
        - np.power(np.abs(values), beta_val)
    )


def _gennorm_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    beta_val = shapes["beta"]
    tail = 0.5 * special.gammaincc(1.0 / beta_val, np.power(np.abs(values), beta_val))
    return np.where(values < 0.0, tail, 1.0 - tail)


def _gennorm_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    beta_val = shapes["beta"]
    tail = 0.5 * special.gammaincc(1.0 / beta_val, np.power(np.abs(values), beta_val))
    return np.where(values < 0.0, 1.0 - tail, tail)


def _gennorm_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    beta_val = shapes["beta"]
    inv_beta = 1.0 / beta_val
    tail_prob = np.where(probabilities < 0.5, 2.0 * probabilities, 2.0 * (1.0 - probabilities))
    radius = np.power(special.gammainccinv(inv_beta, tail_prob), inv_beta)
    return np.where(probabilities < 0.5, -radius, radius)


def _gennorm_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    del bounds
    mean_val, std_val, _, _ = _sample_stats(sample)
    return {"beta": 2.0, "loc": mean_val, "scale": max(std_val * _SQRT_TWO, 1e-3)}


# ---------------------------------------------------------------------------
# 33. Burr Type XII
# ---------------------------------------------------------------------------
def _burr12_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    shape_c = shapes["c"]
    shape_d = shapes["d"]
    result = np.full(values.shape, -np.inf, dtype=float)
    positive = values > 0.0
    if np.any(positive):
        log_val = np.log(values[positive])
        result[positive] = (
            math.log(shape_c)
            + math.log(shape_d)
            + (shape_c - 1.0) * log_val
            - (shape_d + 1.0) * np.logaddexp(0.0, shape_c * log_val)
        )
    zero_mask = values == 0.0
    if np.any(zero_mask):
        if shape_c == 1.0:
            result[zero_mask] = math.log(shape_d)
        elif shape_c < 1.0:
            result[zero_mask] = math.inf
    return result


def _burr12_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return -np.expm1(-shapes["d"] * np.logaddexp(0.0, shapes["c"] * np.log(values)))


def _burr12_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.exp(-shapes["d"] * np.logaddexp(0.0, shapes["c"] * np.log(values)))


def _burr12_logsf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return -shapes["d"] * np.logaddexp(0.0, shapes["c"] * np.log(values))


def _burr12_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.power(np.expm1(-np.log1p(-probabilities) / shapes["d"]), 1.0 / shapes["c"])


def _burr12_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, shifted = _positive_loc_guess(sample, bounds)
    scale_guess = max(float(np.median(shifted)), 1e-3)
    return {"c": 2.0, "d": 2.0, "loc": loc_guess, "scale": scale_guess}


# ---------------------------------------------------------------------------
# 34. Gompertz
# ---------------------------------------------------------------------------
def _gompertz_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    shape = shapes["c"]
    return math.log(shape) + values - shape * np.expm1(values)


def _gompertz_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return -np.expm1(-shapes["c"] * np.expm1(values))


def _gompertz_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.exp(-shapes["c"] * np.expm1(values))


def _gompertz_logsf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return -shapes["c"] * np.expm1(values)


def _gompertz_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.log1p(-np.log1p(-probabilities) / shapes["c"])


def _gompertz_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, shifted = _positive_loc_guess(sample, bounds)
    return {"c": 1.0, "loc": loc_guess, "scale": max(float(np.mean(shifted)), 1e-3)}


# ---------------------------------------------------------------------------
# 35. Maxwell-Boltzmann
# ---------------------------------------------------------------------------
def _maxwell_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return np.where(
        values > 0.0,
        0.5 * math.log(2.0 / math.pi) + 2.0 * np.log(values) - 0.5 * np.square(values),
        -np.inf,
    )


def _maxwell_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return special.gammainc(1.5, 0.5 * np.square(values))


def _maxwell_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return special.gammaincc(1.5, 0.5 * np.square(values))


def _maxwell_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return np.sqrt(2.0 * special.gammaincinv(1.5, probabilities))


def _maxwell_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, shifted = _positive_loc_guess(sample, bounds)
    scale_guess = math.sqrt(max(float(np.mean(np.square(shifted))) / 3.0, 1e-6))
    return {"loc": loc_guess, "scale": scale_guess}


# ---------------------------------------------------------------------------
# 36. Nakagami
# ---------------------------------------------------------------------------
def _nakagami_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    nu = shapes["nu"]
    return (
        math.log(2.0)
        + nu * math.log(nu)
        - special.gammaln(nu)
        + special.xlogy(2.0 * nu - 1.0, values)
        - nu * np.square(values)
    )


def _nakagami_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    nu = shapes["nu"]
    return special.gammainc(nu, nu * np.square(values))


def _nakagami_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    nu = shapes["nu"]
    return special.gammaincc(nu, nu * np.square(values))


def _nakagami_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    nu = shapes["nu"]
    return np.sqrt(special.gammaincinv(nu, probabilities) / nu)


def _nakagami_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, shifted = _positive_loc_guess(sample, bounds)
    sq = np.square(shifted)
    omega = max(float(np.mean(sq)), 1e-6)
    var_sq = max(float(np.var(sq)), 1e-6)
    nu_guess = max((omega**2) / var_sq, 0.5)
    return {"nu": nu_guess, "loc": loc_guess, "scale": math.sqrt(omega)}


# ---------------------------------------------------------------------------
# 38. Raised Cosine
# ---------------------------------------------------------------------------
def _cosine_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    half_cos = np.abs(np.cos(0.5 * values))
    return np.where(half_cos > 0.0, 2.0 * np.log(half_cos) - math.log(math.pi), -np.inf)


def _cosine_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return (values + math.pi + np.sin(values)) / (2.0 * math.pi)


def _cosine_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return (math.pi - values - np.sin(values)) / (2.0 * math.pi)


def _cosine_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    del bounds
    mean_val, std_val, _, _ = _sample_stats(sample)
    std_cosine = math.sqrt((math.pi**2) / 3.0 - 2.0)
    return {"loc": mean_val, "scale": max(std_val / std_cosine, 1e-3)}


# ---------------------------------------------------------------------------
# 39. Anglit
# ---------------------------------------------------------------------------
def _anglit_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    cos_val = np.cos(2.0 * values)
    return np.where(cos_val > 0.0, np.log(cos_val), -np.inf)


def _anglit_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return np.square(np.sin(values + 0.25 * math.pi))


def _anglit_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return np.square(np.cos(values + 0.25 * math.pi))


def _anglit_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    del shapes
    return np.arcsin(np.sqrt(probabilities)) - 0.25 * math.pi


def _anglit_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    del bounds
    mean_val, std_val, _, _ = _sample_stats(sample)
    std_anglit = math.sqrt((math.pi**2) / 16.0 - 0.5)
    return {"loc": mean_val, "scale": max(std_val / std_anglit, 1e-3)}


# ---------------------------------------------------------------------------
# 40. Crystal Ball
# ---------------------------------------------------------------------------
def _crystalball_constants(beta_val: float, power_m: float) -> tuple[float, float, float]:
    """Return (log_norm, log_tail_mass, log_gauss_mass) stably for Crystal Ball."""
    log_c = (
        math.log(power_m) - math.log(beta_val) - math.log(power_m - 1.0) - 0.5 * beta_val * beta_val
    )
    log_d = _HALF_LOG_TWO_PI + float(special.log_ndtr(beta_val))
    log_norm = -float(np.logaddexp(log_c, log_d))
    return log_norm, log_c, log_d


def _crystalball_logpdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    beta_val = shapes["beta"]
    power_m = shapes["m"]
    log_norm, _, _ = _crystalball_constants(beta_val, power_m)
    core_mask = values > -beta_val
    output = np.empty(values.shape, dtype=float)
    if np.any(core_mask):
        z_core = values[core_mask]
        output[core_mask] = log_norm - 0.5 * np.square(z_core)
    tail_mask = ~core_mask
    if np.any(tail_mask):
        offset = -beta_val - values[tail_mask]
        output[tail_mask] = (
            log_norm - 0.5 * beta_val * beta_val - power_m * np.log1p(beta_val * offset / power_m)
        )
    return output


def _crystalball_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    beta_val = shapes["beta"]
    power_m = shapes["m"]
    log_norm, log_c, _ = _crystalball_constants(beta_val, power_m)
    tail_mask = values <= -beta_val
    output = np.empty(values.shape, dtype=float)
    if np.any(tail_mask):
        offset = -beta_val - values[tail_mask]
        output[tail_mask] = np.exp(
            log_norm + log_c - (power_m - 1.0) * np.log1p(beta_val * offset / power_m)
        )
    core_mask = ~tail_mask
    if np.any(core_mask):
        upper_tail = np.exp(log_norm + _HALF_LOG_TWO_PI + special.log_ndtr(-values[core_mask]))
        output[core_mask] = 1.0 - upper_tail
    return np.clip(output, 0.0, 1.0)


def _crystalball_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    beta_val = shapes["beta"]
    power_m = shapes["m"]
    log_norm, log_c, _ = _crystalball_constants(beta_val, power_m)
    tail_mask = values <= -beta_val
    output = np.empty(values.shape, dtype=float)
    if np.any(tail_mask):
        offset = -beta_val - values[tail_mask]
        lower_tail = np.exp(
            log_norm + log_c - (power_m - 1.0) * np.log1p(beta_val * offset / power_m)
        )
        output[tail_mask] = 1.0 - lower_tail
    core_mask = ~tail_mask
    if np.any(core_mask):
        output[core_mask] = np.exp(
            log_norm + _HALF_LOG_TWO_PI + special.log_ndtr(-values[core_mask])
        )
    return np.clip(output, 0.0, 1.0)


def _crystalball_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    beta_val = shapes["beta"]
    power_m = shapes["m"]
    log_norm, log_c, _ = _crystalball_constants(beta_val, power_m)
    log_cut = log_norm + log_c
    p_cut = math.exp(log_cut)
    output = np.empty(probabilities.shape, dtype=float)
    tail_mask = probabilities <= p_cut
    if np.any(tail_mask):
        log_ratio = np.log(probabilities[tail_mask]) - log_cut
        offset = (power_m / beta_val) * np.expm1(-log_ratio / (power_m - 1.0))
        output[tail_mask] = -beta_val - offset
    core_mask = ~tail_mask
    if np.any(core_mask):
        scale_factor = math.exp(log_norm + _HALF_LOG_TWO_PI)
        sf_arg = np.clip((1.0 - probabilities[core_mask]) / scale_factor, 1e-300, 1.0 - 1e-16)
        output[core_mask] = -special.ndtri(sf_arg)
    return output


def _crystalball_guess(
    sample: np.ndarray, bounds: dict[str, tuple[float, float]]
) -> dict[str, float]:
    del bounds
    mean_val, std_val, _, _ = _sample_stats(sample)
    return {"beta": 1.5, "m": 3.0, "loc": mean_val, "scale": std_val}


# ---------------------------------------------------------------------------
# Constant support helpers
# ---------------------------------------------------------------------------
def _real_line_support(shapes: dict[str, float]) -> tuple[float, float]:
    del shapes
    return (-math.inf, math.inf)


def _nonnegative_support(shapes: dict[str, float]) -> tuple[float, float]:
    del shapes
    return (0.0, math.inf)


def _nonpositive_support(shapes: dict[str, float]) -> tuple[float, float]:
    del shapes
    return (-math.inf, 0.0)


def _unit_interval_support(shapes: dict[str, float]) -> tuple[float, float]:
    del shapes
    return (0.0, 1.0)


def _pareto_support(shapes: dict[str, float]) -> tuple[float, float]:
    del shapes
    return (1.0, math.inf)


def _cosine_support(shapes: dict[str, float]) -> tuple[float, float]:
    del shapes
    return (-math.pi, math.pi)


def _anglit_support(shapes: dict[str, float]) -> tuple[float, float]:
    del shapes
    return (-0.25 * math.pi, 0.25 * math.pi)


CONTINUOUS_DISTRIBUTIONS: dict[str, DistributionModel] = {
    "norm": DistributionModel(
        identifier="norm",
        display_name="Normal",
        data_type="continuous",
        parameter_specs=(_LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 11; Thomopoulos (2017), Ch. 4",
        standard_support_fn=_real_line_support,
        standard_logpdf_fn=_norm_logpdf,
        standard_cdf_fn=_norm_cdf,
        standard_sf_fn=_norm_sf,
        standard_logcdf_fn=_norm_logcdf,
        standard_logsf_fn=_norm_logsf,
        standard_ppf_fn=_norm_ppf,
        initial_guess_fn=_norm_guess,
    ),
    "lognorm": DistributionModel(
        identifier="lognorm",
        display_name="Log-Normal",
        data_type="continuous",
        parameter_specs=(ParameterSpec("s", (0.0, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 11; Thomopoulos (2017), Ch. 5",
        standard_support_fn=_nonnegative_support,
        standard_logpdf_fn=_lognorm_logpdf,
        standard_cdf_fn=_lognorm_cdf,
        standard_sf_fn=_lognorm_sf,
        standard_logcdf_fn=_lognorm_logcdf,
        standard_logsf_fn=_lognorm_logsf,
        standard_ppf_fn=_lognorm_ppf,
        initial_guess_fn=_lognorm_guess,
        strict_lower_support=True,
    ),
    "expon": DistributionModel(
        identifier="expon",
        display_name="Exponential",
        data_type="continuous",
        parameter_specs=(_LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 12; Thomopoulos (2017), Ch. 10",
        standard_support_fn=_nonnegative_support,
        standard_logpdf_fn=_expon_logpdf,
        standard_cdf_fn=_expon_cdf,
        standard_sf_fn=_expon_sf,
        standard_logsf_fn=_expon_logsf,
        standard_ppf_fn=_expon_ppf,
        initial_guess_fn=_expon_guess,
    ),
    "gamma": DistributionModel(
        identifier="gamma",
        display_name="Gamma",
        data_type="continuous",
        parameter_specs=(ParameterSpec("a", (0.0, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 13; Thomopoulos (2017), Ch. 11",
        standard_support_fn=_nonnegative_support,
        standard_logpdf_fn=_gamma_logpdf,
        standard_cdf_fn=_gamma_cdf,
        standard_sf_fn=_gamma_sf,
        standard_ppf_fn=_gamma_ppf,
        initial_guess_fn=_gamma_guess,
    ),
    "weibull_min": DistributionModel(
        identifier="weibull_min",
        display_name="Weibull Minimum",
        data_type="continuous",
        parameter_specs=(ParameterSpec("c", (0.0, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 18; Thomopoulos (2017), Ch. 13",
        standard_support_fn=_nonnegative_support,
        standard_logpdf_fn=_weibull_min_logpdf,
        standard_cdf_fn=_weibull_min_cdf,
        standard_sf_fn=_weibull_min_sf,
        standard_logsf_fn=_weibull_min_logsf,
        standard_ppf_fn=_weibull_min_ppf,
        initial_guess_fn=_weibull_min_guess,
    ),
    "weibull_max": DistributionModel(
        identifier="weibull_max",
        display_name="Weibull Maximum",
        data_type="continuous",
        parameter_specs=(ParameterSpec("c", (0.0, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 18; Thomopoulos (2017), Ch. 13",
        standard_support_fn=_nonpositive_support,
        standard_logpdf_fn=_weibull_max_logpdf,
        standard_cdf_fn=_weibull_max_cdf,
        standard_sf_fn=_weibull_max_sf,
        standard_logcdf_fn=_weibull_max_logcdf,
        standard_ppf_fn=_weibull_max_ppf,
        initial_guess_fn=_weibull_max_guess,
    ),
    "uniform": DistributionModel(
        identifier="uniform",
        display_name="Uniform",
        data_type="continuous",
        parameter_specs=(_LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 10; Thomopoulos (2017), Ch. 2",
        standard_support_fn=_unit_interval_support,
        standard_logpdf_fn=_uniform_logpdf,
        standard_cdf_fn=_uniform_cdf,
        standard_sf_fn=_uniform_sf,
        standard_ppf_fn=_uniform_ppf,
        initial_guess_fn=_uniform_guess,
    ),
    "beta": DistributionModel(
        identifier="beta",
        display_name="Beta",
        data_type="continuous",
        parameter_specs=(
            ParameterSpec("a", (0.0, math.inf)),
            ParameterSpec("b", (0.0, math.inf)),
            _LOC_SPEC,
            _SCALE_SPEC,
        ),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 14; Thomopoulos (2017), Ch. 14",
        standard_support_fn=_unit_interval_support,
        standard_logpdf_fn=_beta_logpdf,
        standard_cdf_fn=_beta_cdf,
        standard_sf_fn=_beta_sf,
        standard_ppf_fn=_beta_ppf,
        initial_guess_fn=_beta_guess,
    ),
    "fatiguelife": DistributionModel(
        identifier="fatiguelife",
        display_name="Birnbaum-Saunders",
        data_type="continuous",
        parameter_specs=(ParameterSpec("c", (0.0, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation=(
            "Birnbaum & Saunders (1969), J. Appl. Probab. 6(2), 319-327; "
            "Balakrishnan & Nevzorov (2003), Ch. 11"
        ),
        standard_support_fn=_nonnegative_support,
        standard_logpdf_fn=_fatiguelife_logpdf,
        standard_cdf_fn=_fatiguelife_cdf,
        standard_sf_fn=_fatiguelife_sf,
        standard_logcdf_fn=_fatiguelife_logcdf,
        standard_logsf_fn=_fatiguelife_logsf,
        standard_ppf_fn=_fatiguelife_ppf,
        initial_guess_fn=_fatiguelife_guess,
        strict_lower_support=True,
    ),
    "tukeylambda": DistributionModel(
        identifier="tukeylambda",
        display_name="Tukey-Lambda",
        data_type="continuous",
        parameter_specs=(ParameterSpec("lam", (-math.inf, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=False,
        citation=(
            "Tukey (1960); Joiner & Rosenblatt (1971), JASA 66(334), 394-399; "
            "Thomopoulos (2017), Ch. 16"
        ),
        standard_support_fn=_tukeylambda_support,
        standard_logpdf_fn=_tukeylambda_logpdf,
        standard_cdf_fn=_tukeylambda_cdf,
        standard_sf_fn=_tukeylambda_sf,
        standard_ppf_fn=_tukeylambda_ppf,
        initial_guess_fn=_tukeylambda_guess,
    ),
    "cauchy": DistributionModel(
        identifier="cauchy",
        display_name="Cauchy",
        data_type="continuous",
        parameter_specs=(_LOC_SPEC, _SCALE_SPEC),
        available_methods=_NO_MOMENTS_CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 15; Thomopoulos (2017), Ch. 8",
        standard_support_fn=_real_line_support,
        standard_logpdf_fn=_cauchy_logpdf,
        standard_cdf_fn=_cauchy_cdf,
        standard_sf_fn=_cauchy_sf,
        standard_ppf_fn=_cauchy_ppf,
        initial_guess_fn=_cauchy_guess,
    ),
    "laplace": DistributionModel(
        identifier="laplace",
        display_name="Laplace",
        data_type="continuous",
        parameter_specs=(_LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 16; Thomopoulos (2017), Ch. 7",
        standard_support_fn=_real_line_support,
        standard_logpdf_fn=_laplace_logpdf,
        standard_cdf_fn=_laplace_cdf,
        standard_sf_fn=_laplace_sf,
        standard_ppf_fn=_laplace_ppf,
        initial_guess_fn=_laplace_guess,
    ),
    "logistic": DistributionModel(
        identifier="logistic",
        display_name="Logistic",
        data_type="continuous",
        parameter_specs=(_LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 17; Thomopoulos (2017), Ch. 6",
        standard_support_fn=_real_line_support,
        standard_logpdf_fn=_logistic_logpdf,
        standard_cdf_fn=_logistic_cdf,
        standard_sf_fn=_logistic_sf,
        standard_logcdf_fn=_logistic_logcdf,
        standard_logsf_fn=_logistic_logsf,
        standard_ppf_fn=_logistic_ppf,
        initial_guess_fn=_logistic_guess,
    ),
    "fisk": DistributionModel(
        identifier="fisk",
        display_name="Fisk Log-Logistic",
        data_type="continuous",
        parameter_specs=(ParameterSpec("c", (0.0, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 17; Fisk (1961), Econometrica 29(2), 171-185",
        standard_support_fn=_nonnegative_support,
        standard_logpdf_fn=_fisk_logpdf,
        standard_cdf_fn=_fisk_cdf,
        standard_sf_fn=_fisk_sf,
        standard_ppf_fn=_fisk_ppf,
        initial_guess_fn=_fisk_guess,
    ),
    "pareto": DistributionModel(
        identifier="pareto",
        display_name="Pareto Type I",
        data_type="continuous",
        parameter_specs=(ParameterSpec("b", (0.0, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 19; Thomopoulos (2017), Ch. 15",
        standard_support_fn=_pareto_support,
        standard_logpdf_fn=_pareto_logpdf,
        standard_cdf_fn=_pareto_cdf,
        standard_sf_fn=_pareto_sf,
        standard_logsf_fn=_pareto_logsf,
        standard_ppf_fn=_pareto_ppf,
        initial_guess_fn=_pareto_guess,
    ),
    "lomax": DistributionModel(
        identifier="lomax",
        display_name="Lomax",
        data_type="continuous",
        parameter_specs=(ParameterSpec("c", (0.0, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 19; Thomopoulos (2017), Ch. 15",
        standard_support_fn=_nonnegative_support,
        standard_logpdf_fn=_lomax_logpdf,
        standard_cdf_fn=_lomax_cdf,
        standard_sf_fn=_lomax_sf,
        standard_logsf_fn=_lomax_logsf,
        standard_ppf_fn=_lomax_ppf,
        initial_guess_fn=_lomax_guess,
    ),
    "genpareto": DistributionModel(
        identifier="genpareto",
        display_name="Generalized Pareto",
        data_type="continuous",
        parameter_specs=(ParameterSpec("c", (-math.inf, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=False,
        citation=(
            "Balakrishnan & Nevzorov (2003), Ch. 19; Pickands (1975), Ann. Stat. 3(1), 119-131"
        ),
        standard_support_fn=_genpareto_support,
        standard_logpdf_fn=_genpareto_logpdf,
        standard_cdf_fn=_genpareto_cdf,
        standard_sf_fn=_genpareto_sf,
        standard_logsf_fn=_genpareto_logsf,
        standard_ppf_fn=_genpareto_ppf,
        initial_guess_fn=_genpareto_guess,
    ),
    "gumbel_r": DistributionModel(
        identifier="gumbel_r",
        display_name="Gumbel Right (Maxima)",
        data_type="continuous",
        parameter_specs=(_LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 18; Thomopoulos (2017), Ch. 12",
        standard_support_fn=_real_line_support,
        standard_logpdf_fn=_gumbel_r_logpdf,
        standard_cdf_fn=_gumbel_r_cdf,
        standard_sf_fn=_gumbel_r_sf,
        standard_logcdf_fn=_gumbel_r_logcdf,
        standard_ppf_fn=_gumbel_r_ppf,
        initial_guess_fn=_gumbel_r_guess,
    ),
    "gumbel_l": DistributionModel(
        identifier="gumbel_l",
        display_name="Gumbel Left (Minima)",
        data_type="continuous",
        parameter_specs=(_LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 18; Thomopoulos (2017), Ch. 12",
        standard_support_fn=_real_line_support,
        standard_logpdf_fn=_gumbel_l_logpdf,
        standard_cdf_fn=_gumbel_l_cdf,
        standard_sf_fn=_gumbel_l_sf,
        standard_logsf_fn=_gumbel_l_logsf,
        standard_ppf_fn=_gumbel_l_ppf,
        initial_guess_fn=_gumbel_l_guess,
    ),
    "genextreme": DistributionModel(
        identifier="genextreme",
        display_name="Generalized Extreme Value",
        data_type="continuous",
        parameter_specs=(ParameterSpec("c", (-math.inf, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=False,
        citation=(
            "Balakrishnan & Nevzorov (2003), Ch. 18; "
            "Jenkinson (1955), Q. J. R. Meteorol. Soc. 81, 158-171"
        ),
        standard_support_fn=_genextreme_support,
        standard_logpdf_fn=_genextreme_logpdf,
        standard_cdf_fn=_genextreme_cdf,
        standard_sf_fn=_genextreme_sf,
        standard_logcdf_fn=_genextreme_logcdf,
        standard_ppf_fn=_genextreme_ppf,
        initial_guess_fn=_genextreme_guess,
    ),
    "rayleigh": DistributionModel(
        identifier="rayleigh",
        display_name="Rayleigh",
        data_type="continuous",
        parameter_specs=(_LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 18; Thomopoulos (2017), Ch. 13",
        standard_support_fn=_nonnegative_support,
        standard_logpdf_fn=_rayleigh_logpdf,
        standard_cdf_fn=_rayleigh_cdf,
        standard_sf_fn=_rayleigh_sf,
        standard_logsf_fn=_rayleigh_logsf,
        standard_ppf_fn=_rayleigh_ppf,
        initial_guess_fn=_rayleigh_guess,
    ),
    "chi2": DistributionModel(
        identifier="chi2",
        display_name="Chi-Squared",
        data_type="continuous",
        parameter_specs=(ParameterSpec("df", (0.0, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 13; Thomopoulos (2017), Ch. 11",
        standard_support_fn=_nonnegative_support,
        standard_logpdf_fn=_chi2_logpdf,
        standard_cdf_fn=_chi2_cdf,
        standard_sf_fn=_chi2_sf,
        standard_ppf_fn=_chi2_ppf,
        initial_guess_fn=_chi2_guess,
    ),
    "t": DistributionModel(
        identifier="t",
        display_name="Student's t",
        data_type="continuous",
        parameter_specs=(ParameterSpec("df", (0.0, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 22; Thomopoulos (2017), Ch. 9",
        standard_support_fn=_real_line_support,
        standard_logpdf_fn=_t_logpdf,
        standard_cdf_fn=_t_cdf,
        standard_sf_fn=_t_sf,
        standard_ppf_fn=_t_ppf,
        initial_guess_fn=_t_guess,
    ),
    "f": DistributionModel(
        identifier="f",
        display_name="Snedecor's F",
        data_type="continuous",
        parameter_specs=(
            ParameterSpec("dfn", (0.0, math.inf)),
            ParameterSpec("dfd", (0.0, math.inf)),
            _LOC_SPEC,
            _SCALE_SPEC,
        ),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 22; Thomopoulos (2017), Ch. 9",
        standard_support_fn=_nonnegative_support,
        standard_logpdf_fn=_f_logpdf,
        standard_cdf_fn=_f_cdf,
        standard_sf_fn=_f_sf,
        standard_ppf_fn=_f_ppf,
        initial_guess_fn=_f_guess,
    ),
    "invgauss": DistributionModel(
        identifier="invgauss",
        display_name="Inverse Gaussian",
        data_type="continuous",
        parameter_specs=(ParameterSpec("mu", (0.0, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 24; Chhikara & Folks (1989)",
        standard_support_fn=_nonnegative_support,
        standard_logpdf_fn=_invgauss_logpdf,
        standard_cdf_fn=_invgauss_cdf,
        standard_sf_fn=_invgauss_sf,
        initial_guess_fn=_invgauss_guess,
        strict_lower_support=True,
    ),
    "invgamma": DistributionModel(
        identifier="invgamma",
        display_name="Inverse Gamma",
        data_type="continuous",
        parameter_specs=(ParameterSpec("a", (0.0, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 13; Thomopoulos (2017), Ch. 11",
        standard_support_fn=_nonnegative_support,
        standard_logpdf_fn=_invgamma_logpdf,
        standard_cdf_fn=_invgamma_cdf,
        standard_sf_fn=_invgamma_sf,
        standard_ppf_fn=_invgamma_ppf,
        initial_guess_fn=_invgamma_guess,
        strict_lower_support=True,
    ),
    "triang": DistributionModel(
        identifier="triang",
        display_name="Triangular",
        data_type="continuous",
        parameter_specs=(ParameterSpec("c", (0.0, 1.0)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 10; Thomopoulos (2017), Ch. 3",
        standard_support_fn=_unit_interval_support,
        standard_logpdf_fn=_triang_logpdf,
        standard_cdf_fn=_triang_cdf,
        standard_sf_fn=_triang_sf,
        standard_ppf_fn=_triang_ppf,
        initial_guess_fn=_triang_guess,
    ),
    "halfnorm": DistributionModel(
        identifier="halfnorm",
        display_name="Half-Normal",
        data_type="continuous",
        parameter_specs=(_LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 11; Thomopoulos (2017), Ch. 4",
        standard_support_fn=_nonnegative_support,
        standard_logpdf_fn=_halfnorm_logpdf,
        standard_cdf_fn=_halfnorm_cdf,
        standard_sf_fn=_halfnorm_sf,
        standard_ppf_fn=_halfnorm_ppf,
        initial_guess_fn=_halfnorm_guess,
    ),
    "halfcauchy": DistributionModel(
        identifier="halfcauchy",
        display_name="Half-Cauchy",
        data_type="continuous",
        parameter_specs=(_LOC_SPEC, _SCALE_SPEC),
        available_methods=_NO_MOMENTS_CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 15; Thomopoulos (2017), Ch. 8",
        standard_support_fn=_nonnegative_support,
        standard_logpdf_fn=_halfcauchy_logpdf,
        standard_cdf_fn=_halfcauchy_cdf,
        standard_sf_fn=_halfcauchy_sf,
        standard_ppf_fn=_halfcauchy_ppf,
        initial_guess_fn=_halfcauchy_guess,
    ),
    "exponnorm": DistributionModel(
        identifier="exponnorm",
        display_name="Exponentially Modified Normal",
        data_type="continuous",
        parameter_specs=(ParameterSpec("K", (0.0, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Grushka (1972), Anal. Chem. 44(11), 1733-1738; Thomopoulos (2017), Ch. 4",
        standard_support_fn=_real_line_support,
        standard_logpdf_fn=_exponnorm_logpdf,
        standard_cdf_fn=_exponnorm_cdf,
        standard_sf_fn=_exponnorm_sf,
        initial_guess_fn=_exponnorm_guess,
    ),
    "skewnorm": DistributionModel(
        identifier="skewnorm",
        display_name="Skew-Normal",
        data_type="continuous",
        parameter_specs=(ParameterSpec("a", (-math.inf, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Azzalini (1985), Scand. J. Stat. 12(2), 171-178",
        standard_support_fn=_real_line_support,
        standard_logpdf_fn=_skewnorm_logpdf,
        standard_cdf_fn=_skewnorm_cdf,
        standard_sf_fn=_skewnorm_sf,
        initial_guess_fn=_skewnorm_guess,
    ),
    "gennorm": DistributionModel(
        identifier="gennorm",
        display_name="Generalized Normal",
        data_type="continuous",
        parameter_specs=(ParameterSpec("beta", (0.0, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Subbotin (1923); Nadarajah (2005), J. Appl. Stat. 32(7), 685-694",
        standard_support_fn=_real_line_support,
        standard_logpdf_fn=_gennorm_logpdf,
        standard_cdf_fn=_gennorm_cdf,
        standard_sf_fn=_gennorm_sf,
        standard_ppf_fn=_gennorm_ppf,
        initial_guess_fn=_gennorm_guess,
    ),
    "burr12": DistributionModel(
        identifier="burr12",
        display_name="Burr Type XII",
        data_type="continuous",
        parameter_specs=(
            ParameterSpec("c", (0.0, math.inf)),
            ParameterSpec("d", (0.0, math.inf)),
            _LOC_SPEC,
            _SCALE_SPEC,
        ),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation=(
            "Burr (1942), Ann. Math. Stat. 13(2), 215-232; Balakrishnan & Nevzorov (2003), Ch. 19"
        ),
        standard_support_fn=_nonnegative_support,
        standard_logpdf_fn=_burr12_logpdf,
        standard_cdf_fn=_burr12_cdf,
        standard_sf_fn=_burr12_sf,
        standard_logsf_fn=_burr12_logsf,
        standard_ppf_fn=_burr12_ppf,
        initial_guess_fn=_burr12_guess,
    ),
    "gompertz": DistributionModel(
        identifier="gompertz",
        display_name="Gompertz",
        data_type="continuous",
        parameter_specs=(ParameterSpec("c", (0.0, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Gompertz (1825); Balakrishnan & Nevzorov (2003), Ch. 18",
        standard_support_fn=_nonnegative_support,
        standard_logpdf_fn=_gompertz_logpdf,
        standard_cdf_fn=_gompertz_cdf,
        standard_sf_fn=_gompertz_sf,
        standard_logsf_fn=_gompertz_logsf,
        standard_ppf_fn=_gompertz_ppf,
        initial_guess_fn=_gompertz_guess,
    ),
    "maxwell": DistributionModel(
        identifier="maxwell",
        display_name="Maxwell-Boltzmann",
        data_type="continuous",
        parameter_specs=(_LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 13; Thomopoulos (2017), Ch. 11",
        standard_support_fn=_nonnegative_support,
        standard_logpdf_fn=_maxwell_logpdf,
        standard_cdf_fn=_maxwell_cdf,
        standard_sf_fn=_maxwell_sf,
        standard_ppf_fn=_maxwell_ppf,
        initial_guess_fn=_maxwell_guess,
    ),
    "nakagami": DistributionModel(
        identifier="nakagami",
        display_name="Nakagami",
        data_type="continuous",
        parameter_specs=(ParameterSpec("nu", (0.0, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Nakagami (1960); Laurenson (1994)",
        standard_support_fn=_nonnegative_support,
        standard_logpdf_fn=_nakagami_logpdf,
        standard_cdf_fn=_nakagami_cdf,
        standard_sf_fn=_nakagami_sf,
        standard_ppf_fn=_nakagami_ppf,
        initial_guess_fn=_nakagami_guess,
    ),
    "erlang": DistributionModel(
        identifier="erlang",
        display_name="Erlang",
        data_type="continuous",
        parameter_specs=(ParameterSpec("a", (0.0, math.inf)), _LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 13; Thomopoulos (2017), Ch. 11",
        standard_support_fn=_nonnegative_support,
        standard_logpdf_fn=_gamma_logpdf,
        standard_cdf_fn=_gamma_cdf,
        standard_sf_fn=_gamma_sf,
        standard_ppf_fn=_gamma_ppf,
        initial_guess_fn=_gamma_guess,
        notes="Gamma parameterization with positive shape parameter a.",
    ),
    "cosine": DistributionModel(
        identifier="cosine",
        display_name="Raised Cosine",
        data_type="continuous",
        parameter_specs=(_LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 24; Raab & Green (1961), Psychometrika 26",
        standard_support_fn=_cosine_support,
        standard_logpdf_fn=_cosine_logpdf,
        standard_cdf_fn=_cosine_cdf,
        standard_sf_fn=_cosine_sf,
        initial_guess_fn=_cosine_guess,
    ),
    "anglit": DistributionModel(
        identifier="anglit",
        display_name="Anglit",
        data_type="continuous",
        parameter_specs=(_LOC_SPEC, _SCALE_SPEC),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Johnson, Kotz & Balakrishnan (1995), Continuous Univariate Distributions Vol. 2",
        standard_support_fn=_anglit_support,
        standard_logpdf_fn=_anglit_logpdf,
        standard_cdf_fn=_anglit_cdf,
        standard_sf_fn=_anglit_sf,
        standard_ppf_fn=_anglit_ppf,
        initial_guess_fn=_anglit_guess,
    ),
    "crystalball": DistributionModel(
        identifier="crystalball",
        display_name="Crystal Ball",
        data_type="continuous",
        parameter_specs=(
            ParameterSpec("beta", (0.0, math.inf)),
            ParameterSpec("m", (1.0, math.inf)),
            _LOC_SPEC,
            _SCALE_SPEC,
        ),
        available_methods=CONTINUOUS_METHODS,
        has_constant_standard_support=True,
        citation="Oreglia (1980), SLAC-R-236; Skwarnicki (1986), DESY-F31-86-02",
        standard_support_fn=_real_line_support,
        standard_logpdf_fn=_crystalball_logpdf,
        standard_cdf_fn=_crystalball_cdf,
        standard_sf_fn=_crystalball_sf,
        standard_ppf_fn=_crystalball_ppf,
        initial_guess_fn=_crystalball_guess,
    ),
}
