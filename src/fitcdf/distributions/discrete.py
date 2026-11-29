"""Eleven standalone discrete univariate probability distributions.

Analytical probability mass, cumulative distribution, survival, and quantile
functions grounded in Balakrishnan & Nevzorov (2003), Thomopoulos (2017), and
Johnson, Kemp & Kotz (2005), implemented using only math, numpy, and
scipy.special.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import special

from fitcdf.distributions.base import (
    DISCRETE_METHODS,
    DistributionModel,
    ParameterSpec,
)

__all__ = ["DISCRETE_DISTRIBUTIONS"]

_DISCRETE_LOC_SPEC = ParameterSpec("loc", (-math.inf, math.inf), default_fixed=True)


def _log_comb(total: float | np.ndarray, chosen: float | np.ndarray) -> np.ndarray:
    """Compute log(total choose chosen) via gammaln."""
    return (
        special.gammaln(np.asarray(total, dtype=float) + 1.0)
        - special.gammaln(np.asarray(chosen, dtype=float) + 1.0)
        - special.gammaln(np.asarray(total, dtype=float) - np.asarray(chosen, dtype=float) + 1.0)
    )


def _discrete_sample_summary(
    sample: np.ndarray, bounds: dict[str, tuple[float, float]]
) -> tuple[float, np.ndarray, float, float, float]:
    """Extract location guess, shifted counts, mean, variance, and maximum."""
    loc_bounds = bounds.get("loc", (0.0, 0.0))
    loc_guess = float(loc_bounds[0]) if loc_bounds[0] == loc_bounds[1] else 0.0
    shifted = sample - loc_guess if sample.size else np.array([1.0], dtype=float)
    mean_val = float(np.mean(shifted))
    var_val = float(np.var(shifted))
    max_val = float(np.max(shifted))
    return loc_guess, shifted, mean_val, var_val, max_val


# ---------------------------------------------------------------------------
# 1. Bernoulli
# ---------------------------------------------------------------------------
def _bernoulli_support(shapes: dict[str, float]) -> tuple[float, float]:
    del shapes
    return (0.0, 1.0)


def _bernoulli_logpmf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    prob = shapes["p"]
    return np.where(values == 1.0, math.log(prob), math.log1p(-prob))


def _bernoulli_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.where(values < 1.0, 1.0 - shapes["p"], 1.0)


def _bernoulli_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.where(values < 1.0, shapes["p"], 0.0)


def _bernoulli_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.where(probabilities <= 1.0 - shapes["p"], 0.0, 1.0)


def _bernoulli_guess(
    sample: np.ndarray, bounds: dict[str, tuple[float, float]]
) -> dict[str, float]:
    loc_guess, _, mean_val, _, _ = _discrete_sample_summary(sample, bounds)
    return {"p": min(max(mean_val, 0.05), 0.95), "loc": loc_guess}


# ---------------------------------------------------------------------------
# 2. Binomial
# ---------------------------------------------------------------------------
def _binom_support(shapes: dict[str, float]) -> tuple[float, float]:
    return (0.0, float(round(shapes["n"])))


def _binom_logpmf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    trials = float(round(shapes["n"]))
    prob = shapes["p"]
    return (
        _log_comb(trials, values)
        + special.xlogy(values, prob)
        + special.xlog1py(trials - values, -prob)
    )


def _binom_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    trials = float(round(shapes["n"]))
    return special.betainc(trials - values, values + 1.0, 1.0 - shapes["p"])


def _binom_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    trials = float(round(shapes["n"]))
    return special.betainc(values + 1.0, trials - values, shapes["p"])


def _binom_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, _, mean_val, var_val, max_val = _discrete_sample_summary(sample, bounds)
    trials_guess = max(int(math.ceil(max_val)), 1)
    if mean_val > 0.0 and var_val < mean_val:
        prob_est = min(max(1.0 - var_val / mean_val, 0.05), 0.95)
        trials_est = max(int(round(mean_val / prob_est)), trials_guess)
        trials_guess = trials_est
    prob_guess = min(max(mean_val / max(float(trials_guess), 1.0), 0.05), 0.95)
    return {"n": float(trials_guess), "p": prob_guess, "loc": loc_guess}


# ---------------------------------------------------------------------------
# 3. Poisson
# ---------------------------------------------------------------------------
def _poisson_support(shapes: dict[str, float]) -> tuple[float, float]:
    del shapes
    return (0.0, math.inf)


def _poisson_logpmf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    rate = shapes["mu"]
    return special.xlogy(values, rate) - rate - special.gammaln(values + 1.0)


def _poisson_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.gammaincc(values + 1.0, shapes["mu"])


def _poisson_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.gammainc(values + 1.0, shapes["mu"])


def _poisson_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, _, mean_val, _, _ = _discrete_sample_summary(sample, bounds)
    return {"mu": max(mean_val, 0.1), "loc": loc_guess}


# ---------------------------------------------------------------------------
# 4. Geometric (support {1, 2, ...})
# ---------------------------------------------------------------------------
def _geom_support(shapes: dict[str, float]) -> tuple[float, float]:
    del shapes
    return (1.0, math.inf)


def _geom_logpmf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    prob = shapes["p"]
    return math.log(prob) + (values - 1.0) * math.log1p(-prob)


def _geom_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return -np.expm1(values * math.log1p(-shapes["p"]))


def _geom_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.exp(values * math.log1p(-shapes["p"]))


def _geom_logsf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return values * math.log1p(-shapes["p"])


def _geom_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    log_q = math.log1p(-shapes["p"])
    candidates = np.maximum(1.0, np.ceil(np.log1p(-probabilities) / log_q))
    lower_cdf = -np.expm1((candidates - 1.0) * log_q)
    candidates = np.where(
        (candidates > 1.0) & (lower_cdf >= probabilities), candidates - 1.0, candidates
    )
    curr_cdf = -np.expm1(candidates * log_q)
    candidates = np.where(curr_cdf < probabilities, candidates + 1.0, candidates)
    return candidates


def _geom_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, _, mean_val, _, _ = _discrete_sample_summary(sample, bounds)
    prob_guess = min(max(1.0 / max(mean_val, 1.0), 0.05), 0.95)
    return {"p": prob_guess, "loc": loc_guess}


# ---------------------------------------------------------------------------
# 5. Negative Binomial (support {0, 1, ...})
# ---------------------------------------------------------------------------
def _nbinom_support(shapes: dict[str, float]) -> tuple[float, float]:
    del shapes
    return (0.0, math.inf)


def _nbinom_logpmf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    successes = shapes["n"]
    prob = shapes["p"]
    return (
        special.gammaln(values + successes)
        - special.gammaln(successes)
        - special.gammaln(values + 1.0)
        + successes * math.log(prob)
        + special.xlog1py(values, -prob)
    )


def _nbinom_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.betainc(shapes["n"], values + 1.0, shapes["p"])


def _nbinom_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return special.betainc(values + 1.0, shapes["n"], 1.0 - shapes["p"])


def _nbinom_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, _, mean_val, var_val, _ = _discrete_sample_summary(sample, bounds)
    mean_pos = max(mean_val, 0.1)
    if var_val > mean_pos:
        prob_guess = min(max(mean_pos / var_val, 0.05), 0.95)
        n_guess = max(mean_pos * prob_guess / (1.0 - prob_guess), 0.5)
    else:
        prob_guess = 0.5
        n_guess = max(mean_pos, 1.0)
    return {"n": n_guess, "p": prob_guess, "loc": loc_guess}


# ---------------------------------------------------------------------------
# 6. Hypergeometric
# ---------------------------------------------------------------------------
def _hypergeom_validate(shapes: dict[str, float]) -> bool:
    pop_size = int(round(shapes["M"]))
    success_count = int(round(shapes["n"]))
    draw_count = int(round(shapes["N"]))
    return pop_size >= 1 and 0 <= success_count <= pop_size and 0 <= draw_count <= pop_size


def _hypergeom_support(shapes: dict[str, float]) -> tuple[float, float]:
    pop_size = int(round(shapes["M"]))
    success_count = int(round(shapes["n"]))
    draw_count = int(round(shapes["N"]))
    low = max(0, draw_count - (pop_size - success_count))
    high = min(success_count, draw_count)
    return (float(low), float(high))


def _hypergeom_logpmf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    pop_size = float(round(shapes["M"]))
    success_count = float(round(shapes["n"]))
    draw_count = float(round(shapes["N"]))
    return (
        _log_comb(success_count, values)
        + _log_comb(pop_size - success_count, draw_count - values)
        - _log_comb(pop_size, draw_count)
    )


def _hypergeom_pmf_table(shapes: dict[str, float]) -> tuple[int, np.ndarray]:
    low_f, high_f = _hypergeom_support(shapes)
    low = int(low_f)
    high = int(high_f)
    grid = np.arange(low, high + 1, dtype=float)
    pmf = np.exp(_hypergeom_logpmf(grid, shapes))
    total = float(np.sum(pmf))
    if total > 0.0:
        pmf /= total
    return low, pmf


def _hypergeom_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    low, pmf = _hypergeom_pmf_table(shapes)
    cumulative = np.clip(np.cumsum(pmf), 0.0, 1.0)
    indices = np.clip(values.astype(int) - low, 0, cumulative.size - 1)
    return cumulative[indices]


def _hypergeom_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    low, pmf = _hypergeom_pmf_table(shapes)
    rev_cum = np.clip(np.cumsum(pmf[::-1])[::-1], 0.0, 1.0)
    indices = values.astype(int) - low + 1
    output = np.zeros(values.shape, dtype=float)
    in_range = (indices >= 0) & (indices < rev_cum.size)
    output[in_range] = rev_cum[indices[in_range]]
    output[indices < 0] = 1.0
    return output


def _hypergeom_guess(
    sample: np.ndarray, bounds: dict[str, tuple[float, float]]
) -> dict[str, float]:
    loc_guess, _, mean_val, _, max_val = _discrete_sample_summary(sample, bounds)
    draws_guess = max(int(math.ceil(max_val)), 1)
    success_guess = max(draws_guess, 1)
    pop_guess = max(int(round(success_guess * draws_guess / max(mean_val, 0.5))), 2 * draws_guess)
    return {
        "M": float(pop_guess),
        "n": float(success_guess),
        "N": float(draws_guess),
        "loc": loc_guess,
    }


# ---------------------------------------------------------------------------
# 7. Discrete Uniform (randint on {low, ..., high - 1})
# ---------------------------------------------------------------------------
def _randint_validate(shapes: dict[str, float]) -> bool:
    return int(round(shapes["high"])) > int(round(shapes["low"]))


def _randint_support(shapes: dict[str, float]) -> tuple[float, float]:
    return (float(round(shapes["low"])), float(round(shapes["high"]) - 1))


def _randint_logpmf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    span = float(round(shapes["high"]) - round(shapes["low"]))
    return np.full(values.shape, -math.log(span), dtype=float)


def _randint_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    low = float(round(shapes["low"]))
    span = float(round(shapes["high"]) - round(shapes["low"]))
    return np.clip((values - low + 1.0) / span, 0.0, 1.0)


def _randint_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    high_last = float(round(shapes["high"]) - 1)
    span = float(round(shapes["high"]) - round(shapes["low"]))
    return np.clip((high_last - values) / span, 0.0, 1.0)


def _randint_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    low = float(round(shapes["low"]))
    high_last = float(round(shapes["high"]) - 1)
    span = float(round(shapes["high"]) - round(shapes["low"]))
    candidates = np.clip(low + np.ceil(probabilities * span) - 1.0, low, high_last)
    prev_cdf = (candidates - low) / span
    candidates = np.where(
        (candidates > low) & (prev_cdf >= probabilities), candidates - 1.0, candidates
    )
    return candidates


def _randint_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, shifted, _, _, max_val = _discrete_sample_summary(sample, bounds)
    low_guess = math.floor(float(np.min(shifted)))
    high_guess = max(math.ceil(max_val) + 1, low_guess + 1)
    return {"low": float(low_guess), "high": float(high_guess), "loc": loc_guess}


# ---------------------------------------------------------------------------
# 8. Logarithmic Series (logser)
# ---------------------------------------------------------------------------
def _logser_support(shapes: dict[str, float]) -> tuple[float, float]:
    del shapes
    return (1.0, math.inf)


def _logser_logpmf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    prob = shapes["p"]
    log_norm = math.log(-math.log1p(-prob))
    return values * math.log(prob) - np.log(values) - log_norm


def _logser_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    prob = shapes["p"]
    norm = -math.log1p(-prob)
    next_k = values + 1.0
    log_prefactor = next_k * math.log(prob) - np.log(next_k) - math.log(norm)
    hyp = special.hyp2f1(1.0, next_k, next_k + 1.0, prob)
    sf_vals = np.exp(log_prefactor) * hyp
    return np.clip(sf_vals, 0.0, 1.0)


def _logser_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    prob = shapes["p"]
    max_k = int(np.max(values)) if values.size else 1
    if max_k <= 5000:
        grid = np.arange(1, max_k + 1, dtype=float)
        log_norm = math.log(-math.log1p(-prob))
        pmf = np.exp(grid * math.log(prob) - np.log(grid) - log_norm)
        cumulative = np.clip(np.cumsum(pmf), 0.0, 1.0)
        return cumulative[values.astype(int) - 1]
    return np.clip(1.0 - _logser_sf(values, shapes), 0.0, 1.0)


def _logser_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, _, mean_val, _, _ = _discrete_sample_summary(sample, bounds)
    prob_guess = min(max(1.0 - 1.0 / max(mean_val, 1.1), 0.1), 0.95)
    return {"p": prob_guess, "loc": loc_guess}


# ---------------------------------------------------------------------------
# 9. Zipf (Zeta)
# ---------------------------------------------------------------------------
def _zipf_support(shapes: dict[str, float]) -> tuple[float, float]:
    del shapes
    return (1.0, math.inf)


def _zipf_logpmf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    exponent = shapes["a"]
    return -exponent * np.log(values) - math.log(float(special.zeta(exponent, 1.0)))


def _zipf_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    exponent = shapes["a"]
    denom = float(special.zeta(exponent, 1.0))
    return np.clip(special.zeta(exponent, values + 1.0) / denom, 0.0, 1.0)


def _zipf_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    exponent = shapes["a"]
    denom = float(special.zeta(exponent, 1.0))
    output = np.empty(values.shape, dtype=float)
    small_mask = values <= 200.0
    if np.any(small_mask):
        max_small = int(np.max(values[small_mask]))
        grid = np.arange(1, max_small + 1, dtype=float)
        cumulative = np.cumsum(np.power(grid, -exponent)) / denom
        output[small_mask] = np.clip(cumulative[values[small_mask].astype(int) - 1], 0.0, 1.0)
    large_mask = ~small_mask
    if np.any(large_mask):
        output[large_mask] = np.clip(
            1.0 - special.zeta(exponent, values[large_mask] + 1.0) / denom,
            0.0,
            1.0,
        )
    return output


def _zipf_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, shifted, _, _, _ = _discrete_sample_summary(sample, bounds)
    positive = np.maximum(shifted, 1.0)
    mean_log = float(np.mean(np.log(positive)))
    exponent_guess = max(1.0 + 1.0 / max(mean_log, 0.2), 1.2)
    return {"a": min(exponent_guess, 10.0), "loc": loc_guess}


# ---------------------------------------------------------------------------
# 10. Planck (Discrete Exponential)
# ---------------------------------------------------------------------------
def _planck_support(shapes: dict[str, float]) -> tuple[float, float]:
    del shapes
    return (0.0, math.inf)


def _planck_logpmf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    rate = shapes["lambda_"]
    return math.log(-math.expm1(-rate)) - rate * values


def _planck_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return -np.expm1(-shapes["lambda_"] * (values + 1.0))


def _planck_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return np.exp(-shapes["lambda_"] * (values + 1.0))


def _planck_logsf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    return -shapes["lambda_"] * (values + 1.0)


def _planck_ppf(probabilities: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    rate = shapes["lambda_"]
    candidates = np.maximum(0.0, np.ceil(-np.log1p(-probabilities) / rate) - 1.0)
    prev_cdf = -np.expm1(-rate * candidates)
    candidates = np.where(
        (candidates > 0.0) & (prev_cdf >= probabilities), candidates - 1.0, candidates
    )
    curr_cdf = -np.expm1(-rate * (candidates + 1.0))
    candidates = np.where(curr_cdf < probabilities, candidates + 1.0, candidates)
    return candidates


def _planck_guess(sample: np.ndarray, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    loc_guess, _, mean_val, _, _ = _discrete_sample_summary(sample, bounds)
    rate_guess = math.log1p(1.0 / max(mean_val, 0.1))
    return {"lambda_": max(rate_guess, 0.05), "loc": loc_guess}


# ---------------------------------------------------------------------------
# 11. Beta-Binomial
# ---------------------------------------------------------------------------
def _betabinom_support(shapes: dict[str, float]) -> tuple[float, float]:
    return (0.0, float(round(shapes["n"])))


def _betabinom_logpmf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    trials = float(round(shapes["n"]))
    alpha = shapes["a"]
    beta_val = shapes["b"]
    return (
        _log_comb(trials, values)
        + special.betaln(values + alpha, trials - values + beta_val)
        - special.betaln(alpha, beta_val)
    )


def _betabinom_pmf_table(shapes: dict[str, float]) -> np.ndarray:
    trials = int(round(shapes["n"]))
    grid = np.arange(0, trials + 1, dtype=float)
    pmf = np.exp(_betabinom_logpmf(grid, shapes))
    total = float(np.sum(pmf))
    if total > 0.0:
        pmf /= total
    return pmf


def _betabinom_cdf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    pmf = _betabinom_pmf_table(shapes)
    cumulative = np.clip(np.cumsum(pmf), 0.0, 1.0)
    indices = np.clip(values.astype(int), 0, cumulative.size - 1)
    return cumulative[indices]


def _betabinom_sf(values: np.ndarray, shapes: dict[str, float]) -> np.ndarray:
    pmf = _betabinom_pmf_table(shapes)
    rev_cum = np.clip(np.cumsum(pmf[::-1])[::-1], 0.0, 1.0)
    indices = values.astype(int) + 1
    output = np.zeros(values.shape, dtype=float)
    in_range = (indices >= 0) & (indices < rev_cum.size)
    output[in_range] = rev_cum[indices[in_range]]
    output[indices < 0] = 1.0
    return output


def _betabinom_guess(
    sample: np.ndarray, bounds: dict[str, tuple[float, float]]
) -> dict[str, float]:
    loc_guess, _, mean_val, _, max_val = _discrete_sample_summary(sample, bounds)
    trials_guess = max(int(math.ceil(max_val)), 1)
    prop = min(max(mean_val / max(float(trials_guess), 1.0), 0.1), 0.9)
    return {
        "n": float(trials_guess),
        "a": max(2.0 * prop, 0.2),
        "b": max(2.0 * (1.0 - prop), 0.2),
        "loc": loc_guess,
    }


DISCRETE_DISTRIBUTIONS: dict[str, DistributionModel] = {
    "bernoulli": DistributionModel(
        identifier="bernoulli",
        display_name="Bernoulli",
        data_type="discrete",
        parameter_specs=(ParameterSpec("p", (0.0, 1.0)), _DISCRETE_LOC_SPEC),
        available_methods=DISCRETE_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 2; Thomopoulos (2017), Ch. 17",
        standard_support_fn=_bernoulli_support,
        standard_logpmf_fn=_bernoulli_logpmf,
        standard_cdf_fn=_bernoulli_cdf,
        standard_sf_fn=_bernoulli_sf,
        standard_ppf_fn=_bernoulli_ppf,
        initial_guess_fn=_bernoulli_guess,
    ),
    "binom": DistributionModel(
        identifier="binom",
        display_name="Binomial",
        data_type="discrete",
        parameter_specs=(
            ParameterSpec("n", (1.0, math.inf), integrality=True),
            ParameterSpec("p", (0.0, 1.0)),
            _DISCRETE_LOC_SPEC,
        ),
        available_methods=DISCRETE_METHODS,
        has_constant_standard_support=False,
        citation="Balakrishnan & Nevzorov (2003), Ch. 3; Thomopoulos (2017), Ch. 17",
        standard_support_fn=_binom_support,
        standard_logpmf_fn=_binom_logpmf,
        standard_cdf_fn=_binom_cdf,
        standard_sf_fn=_binom_sf,
        initial_guess_fn=_binom_guess,
    ),
    "poisson": DistributionModel(
        identifier="poisson",
        display_name="Poisson",
        data_type="discrete",
        parameter_specs=(ParameterSpec("mu", (0.0, math.inf)), _DISCRETE_LOC_SPEC),
        available_methods=DISCRETE_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 6; Thomopoulos (2017), Ch. 19",
        standard_support_fn=_poisson_support,
        standard_logpmf_fn=_poisson_logpmf,
        standard_cdf_fn=_poisson_cdf,
        standard_sf_fn=_poisson_sf,
        initial_guess_fn=_poisson_guess,
    ),
    "geom": DistributionModel(
        identifier="geom",
        display_name="Geometric",
        data_type="discrete",
        parameter_specs=(ParameterSpec("p", (0.0, 1.0)), _DISCRETE_LOC_SPEC),
        available_methods=DISCRETE_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 5; Thomopoulos (2017), Ch. 18",
        standard_support_fn=_geom_support,
        standard_logpmf_fn=_geom_logpmf,
        standard_cdf_fn=_geom_cdf,
        standard_sf_fn=_geom_sf,
        standard_logsf_fn=_geom_logsf,
        standard_ppf_fn=_geom_ppf,
        initial_guess_fn=_geom_guess,
    ),
    "nbinom": DistributionModel(
        identifier="nbinom",
        display_name="Negative Binomial",
        data_type="discrete",
        parameter_specs=(
            ParameterSpec("n", (0.0, math.inf)),
            ParameterSpec("p", (0.0, 1.0)),
            _DISCRETE_LOC_SPEC,
        ),
        available_methods=DISCRETE_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 5; Thomopoulos (2017), Ch. 18",
        standard_support_fn=_nbinom_support,
        standard_logpmf_fn=_nbinom_logpmf,
        standard_cdf_fn=_nbinom_cdf,
        standard_sf_fn=_nbinom_sf,
        initial_guess_fn=_nbinom_guess,
    ),
    "hypergeom": DistributionModel(
        identifier="hypergeom",
        display_name="Hypergeometric",
        data_type="discrete",
        parameter_specs=(
            ParameterSpec("M", (1.0, math.inf), integrality=True),
            ParameterSpec("n", (0.0, math.inf), integrality=True),
            ParameterSpec("N", (0.0, math.inf), integrality=True),
            _DISCRETE_LOC_SPEC,
        ),
        available_methods=DISCRETE_METHODS,
        has_constant_standard_support=False,
        citation="Balakrishnan & Nevzorov (2003), Ch. 4; Thomopoulos (2017), Ch. 20",
        standard_support_fn=_hypergeom_support,
        standard_logpmf_fn=_hypergeom_logpmf,
        standard_cdf_fn=_hypergeom_cdf,
        standard_sf_fn=_hypergeom_sf,
        validate_shapes_fn=_hypergeom_validate,
        initial_guess_fn=_hypergeom_guess,
    ),
    "randint": DistributionModel(
        identifier="randint",
        display_name="Discrete Uniform",
        data_type="discrete",
        parameter_specs=(
            ParameterSpec("low", (-math.inf, math.inf), integrality=True),
            ParameterSpec("high", (-math.inf, math.inf), integrality=True),
            _DISCRETE_LOC_SPEC,
        ),
        available_methods=DISCRETE_METHODS,
        has_constant_standard_support=False,
        citation="Balakrishnan & Nevzorov (2003), Ch. 2; Thomopoulos (2017), Ch. 17",
        standard_support_fn=_randint_support,
        standard_logpmf_fn=_randint_logpmf,
        standard_cdf_fn=_randint_cdf,
        standard_sf_fn=_randint_sf,
        standard_ppf_fn=_randint_ppf,
        validate_shapes_fn=_randint_validate,
        initial_guess_fn=_randint_guess,
    ),
    "logser": DistributionModel(
        identifier="logser",
        display_name="Logarithmic Series",
        data_type="discrete",
        parameter_specs=(ParameterSpec("p", (0.0, 1.0)), _DISCRETE_LOC_SPEC),
        available_methods=DISCRETE_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 7; Fisher, Corbet & Williams (1943)",
        standard_support_fn=_logser_support,
        standard_logpmf_fn=_logser_logpmf,
        standard_cdf_fn=_logser_cdf,
        standard_sf_fn=_logser_sf,
        initial_guess_fn=_logser_guess,
    ),
    "zipf": DistributionModel(
        identifier="zipf",
        display_name="Zipf (Zeta)",
        data_type="discrete",
        parameter_specs=(ParameterSpec("a", (1.0, math.inf)), _DISCRETE_LOC_SPEC),
        available_methods=DISCRETE_METHODS,
        has_constant_standard_support=True,
        citation="Balakrishnan & Nevzorov (2003), Ch. 7; Johnson, Kemp & Kotz (2005), Ch. 11",
        standard_support_fn=_zipf_support,
        standard_logpmf_fn=_zipf_logpmf,
        standard_cdf_fn=_zipf_cdf,
        standard_sf_fn=_zipf_sf,
        initial_guess_fn=_zipf_guess,
    ),
    "planck": DistributionModel(
        identifier="planck",
        display_name="Planck",
        data_type="discrete",
        parameter_specs=(ParameterSpec("lambda_", (0.0, math.inf)), _DISCRETE_LOC_SPEC),
        available_methods=DISCRETE_METHODS,
        has_constant_standard_support=True,
        citation="Johnson, Kemp & Kotz (2005), Univariate Discrete Distributions, Ch. 11",
        standard_support_fn=_planck_support,
        standard_logpmf_fn=_planck_logpmf,
        standard_cdf_fn=_planck_cdf,
        standard_sf_fn=_planck_sf,
        standard_logsf_fn=_planck_logsf,
        standard_ppf_fn=_planck_ppf,
        initial_guess_fn=_planck_guess,
    ),
    "betabinom": DistributionModel(
        identifier="betabinom",
        display_name="Beta-Binomial",
        data_type="discrete",
        parameter_specs=(
            ParameterSpec("n", (1.0, math.inf), integrality=True),
            ParameterSpec("a", (0.0, math.inf)),
            ParameterSpec("b", (0.0, math.inf)),
            _DISCRETE_LOC_SPEC,
        ),
        available_methods=DISCRETE_METHODS,
        has_constant_standard_support=False,
        citation="Balakrishnan & Nevzorov (2003), Ch. 7; Johnson, Kemp & Kotz (2005), Ch. 6",
        standard_support_fn=_betabinom_support,
        standard_logpmf_fn=_betabinom_logpmf,
        standard_cdf_fn=_betabinom_cdf,
        standard_sf_fn=_betabinom_sf,
        initial_guess_fn=_betabinom_guess,
    ),
}
