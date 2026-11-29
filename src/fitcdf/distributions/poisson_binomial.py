"""Standalone Poisson-binomial distribution and explicit-trial maximum likelihood estimator.

The Poisson-binomial law describes the sum of independent Bernoulli trials with
heterogeneous success probabilities. The trial count is never inferred from the
maximum observed count; callers must explicitly supply either ``trials`` or
``probabilities``.

References:
- Hong, Y. (2013), On computing the distribution function for the Poisson
  binomial distribution, Comput. Stat. Data Anal. 59, 41-51.
- Balakrishnan & Nevzorov (2003), Ch. 3.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from scipy import optimize

from fitcdf.distributions.base import ParameterSpec, numeric_discrete_ppf
from fitcdf.ranking import calculate_criteria

__all__ = [
    "MAX_ESTIMATED_TRIALS",
    "MAX_SUPPLIED_PROBABILITIES",
    "FrozenPoissonBinomialModel",
    "PoissonBinomialModel",
    "POISSON_BINOMIAL_DISTRIBUTION",
    "poisson_binomial_pmf_table",
    "fit_poisson_binomial",
]

MAX_ESTIMATED_TRIALS = 64
MAX_SUPPLIED_PROBABILITIES = 10000
_DP_EXACT_THRESHOLD = 2000


def _validate_probability_vector(probabilities: Any) -> np.ndarray | None:
    """Convert and validate a finite 1D probability vector in [0, 1]."""
    try:
        vector = np.asarray(probabilities, dtype=float)
    except (ValueError, TypeError):
        return None
    if (
        vector.ndim != 1
        or vector.size == 0
        or vector.size > MAX_SUPPLIED_PROBABILITIES
        or not np.all(np.isfinite(vector))
        or np.any((vector < 0.0) | (vector > 1.0))
    ):
        return None
    return vector


def poisson_binomial_pmf_table(probabilities: Any) -> np.ndarray:
    """Compute the full PMF table over {0, ..., n} via exact DP or Hong (2013) FFT."""
    probs = _validate_probability_vector(probabilities)
    if probs is None:
        raise ValueError("Probabilities must be a non-empty finite 1D vector in [0, 1].")
    trial_count = int(probs.size)
    if trial_count <= _DP_EXACT_THRESHOLD:
        pmf = np.zeros(trial_count + 1, dtype=float)
        pmf[0] = 1.0
        for step_index, prob_raw in enumerate(probs):
            prob = float(prob_raw)
            complement = 1.0 - prob
            upper = step_index + 1
            pmf[1 : upper + 1] = pmf[1 : upper + 1] * complement + pmf[:upper] * prob
            pmf[0] *= complement
        total = float(np.sum(pmf))
        if total > 0.0:
            pmf /= total
        return np.clip(pmf, 0.0, 1.0)

    # Hong (2013) DFT/FFT characteristic-function evaluation for large trial counts
    grid_size = trial_count + 1
    half_count = grid_size // 2 + 1
    frequencies = (2.0 * math.pi / grid_size) * np.arange(half_count, dtype=float)
    cos_freq = np.cos(frequencies)
    sin_freq = np.sin(frequencies)
    log_modulus = np.zeros(half_count, dtype=float)
    phase = np.zeros(half_count, dtype=float)
    for prob_raw in probs:
        prob = float(prob_raw)
        real_part = (1.0 - prob) + prob * cos_freq
        imag_part = -prob * sin_freq
        modulus_sq = np.maximum(real_part * real_part + imag_part * imag_part, 1e-300)
        log_modulus += 0.5 * np.log(modulus_sq)
        phase += np.arctan2(imag_part, real_part)
    spectrum = np.exp(log_modulus) * (np.cos(phase) + 1j * np.sin(phase))
    pmf_raw = np.fft.irfft(spectrum, n=grid_size)
    pmf_clean = np.maximum(pmf_raw, 0.0)
    total = float(np.sum(pmf_clean))
    if total > 0.0:
        pmf_clean /= total
    return pmf_clean


class FrozenPoissonBinomialModel:
    """Frozen Poisson-binomial distribution bound to a concrete probability vector."""

    def __init__(
        self,
        model: PoissonBinomialModel,
        probabilities: np.ndarray,
        loc: float = 0.0,
    ) -> None:
        self.model = model
        self.probabilities = np.asarray(probabilities, dtype=float)
        self.loc = float(loc)
        self.parameters: dict[str, Any] = {
            "p": self.probabilities.tolist(),
            "loc": self.loc,
        }

    def pmf(self, values: Any) -> Any:
        return self.model.pmf(values, self.probabilities, loc=self.loc)

    def logpmf(self, values: Any) -> Any:
        return self.model.logpmf(values, self.probabilities, loc=self.loc)

    def cdf(self, values: Any) -> Any:
        return self.model.cdf(values, self.probabilities, loc=self.loc)

    def logcdf(self, values: Any) -> Any:
        return self.model.logcdf(values, self.probabilities, loc=self.loc)

    def sf(self, values: Any) -> Any:
        return self.model.sf(values, self.probabilities, loc=self.loc)

    def logsf(self, values: Any) -> Any:
        return self.model.logsf(values, self.probabilities, loc=self.loc)

    def ppf(self, quantiles: Any) -> Any:
        return self.model.ppf(quantiles, self.probabilities, loc=self.loc)

    def rvs(
        self,
        size: int | tuple[int, ...] = 1,
        random_state: Any = None,
    ) -> Any:
        return self.model.rvs(
            self.probabilities, loc=self.loc, size=size, random_state=random_state
        )

    def support(self) -> tuple[float, float]:
        return self.model.support(self.probabilities, loc=self.loc)


class PoissonBinomialModel:
    """Standalone Poisson-binomial discrete distribution model."""

    identifier: str = "poisson_binomial"
    display_name: str = "Poisson-Binomial"
    data_type: Literal["discrete"] = "discrete"
    available_methods: tuple[str, ...] = ("mle",)
    has_constant_standard_support: bool = False
    additional_configuration: bool = True
    citation: str = (
        "Hong (2013), Comput. Stat. Data Anal. 59, 41-51; Balakrishnan & Nevzorov (2003), Ch. 3"
    )
    notes: str = (
        "Requires explicit trial count or probability vector; trials are never "
        "inferred from the observed maximum."
    )

    def __init__(self) -> None:
        self.parameter_specs: tuple[ParameterSpec, ...] = (
            ParameterSpec("p", (0.0, 1.0)),
            ParameterSpec("loc", (-math.inf, math.inf), default_fixed=True),
        )

    @property
    def name(self) -> str:
        return self.identifier

    def param_info(self) -> list[ParameterSpec]:
        return list(self.parameter_specs)

    def _param_info(self) -> list[ParameterSpec]:
        return list(self.parameter_specs)

    def _extract_args(
        self,
        probabilities: Any = None,
        *,
        loc: float = 0.0,
        parameters: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray | None, float]:
        extra = dict(parameters or {})
        extra_loc = extra.pop("loc", loc)
        prob_source = probabilities if probabilities is not None else extra.pop("p", None)
        if extra:
            unexpected = ", ".join(sorted(extra))
            raise TypeError(f"{self.identifier} received unexpected parameters: {unexpected}.")
        probs = _validate_probability_vector(prob_source)
        loc_val = float(extra_loc)
        if probs is None or not math.isfinite(loc_val):
            return None, loc_val
        return probs, loc_val

    def support(
        self,
        probabilities: Any = None,
        *,
        loc: float = 0.0,
        **parameters: Any,
    ) -> tuple[float, float]:
        probs, loc_val = self._extract_args(probabilities, loc=loc, parameters=parameters)
        if probs is None:
            return (math.nan, math.nan)
        return (loc_val, loc_val + float(probs.size))

    def freeze(
        self,
        probabilities: Any = None,
        *,
        loc: float = 0.0,
        **parameters: Any,
    ) -> FrozenPoissonBinomialModel:
        probs, loc_val = self._extract_args(probabilities, loc=loc, parameters=parameters)
        if probs is None:
            raise ValueError("Invalid probability vector for poisson_binomial.")
        return FrozenPoissonBinomialModel(self, probs, loc=loc_val)

    def __call__(
        self,
        probabilities: Any = None,
        *,
        loc: float = 0.0,
        **parameters: Any,
    ) -> FrozenPoissonBinomialModel:
        return self.freeze(probabilities, loc=loc, **parameters)

    def pmf(
        self,
        values: Any,
        probabilities: Any = None,
        *,
        loc: float = 0.0,
        **parameters: Any,
    ) -> Any:
        raw = np.asarray(values, dtype=float)
        is_scalar = raw.ndim == 0
        flat = np.ravel(raw)
        probs, loc_val = self._extract_args(probabilities, loc=loc, parameters=parameters)
        output = np.zeros(flat.shape, dtype=float)
        if probs is None:
            return float(output[0]) if is_scalar else output.reshape(raw.shape)
        table = poisson_binomial_pmf_table(probs)
        shifted = flat - loc_val
        rounded = np.round(shifted)
        valid = (
            np.isfinite(shifted)
            & np.isclose(shifted, rounded, atol=1e-12, rtol=0.0)
            & (rounded >= 0.0)
            & (rounded <= float(probs.size))
        )
        if np.any(valid):
            output[valid] = table[rounded[valid].astype(int)]
        nan_mask = np.isnan(flat)
        if np.any(nan_mask):
            output[nan_mask] = np.nan
        return float(output[0]) if is_scalar else output.reshape(raw.shape)

    def logpmf(
        self,
        values: Any,
        probabilities: Any = None,
        *,
        loc: float = 0.0,
        **parameters: Any,
    ) -> Any:
        masses = self.pmf(values, probabilities, loc=loc, **parameters)
        with np.errstate(divide="ignore", invalid="ignore"):
            if isinstance(masses, float):
                if math.isnan(masses):
                    return math.nan
                return -math.inf if masses <= 0.0 else math.log(masses)
            return np.where(
                masses > 0.0, np.log(masses), np.where(np.isnan(masses), np.nan, -np.inf)
            )

    def cdf(
        self,
        values: Any,
        probabilities: Any = None,
        *,
        loc: float = 0.0,
        **parameters: Any,
    ) -> Any:
        raw = np.asarray(values, dtype=float)
        is_scalar = raw.ndim == 0
        flat = np.ravel(raw)
        probs, loc_val = self._extract_args(probabilities, loc=loc, parameters=parameters)
        if probs is None:
            nan_out = np.full(flat.shape, np.nan, dtype=float)
            return float(nan_out[0]) if is_scalar else nan_out.reshape(raw.shape)
        table = poisson_binomial_pmf_table(probs)
        cumulative = np.clip(np.cumsum(table), 0.0, 1.0)
        floored = np.floor(flat - loc_val)
        output = np.zeros(flat.shape, dtype=float)
        nan_mask = np.isnan(flat)
        if np.any(nan_mask):
            output[nan_mask] = np.nan
        upper_mask = (~nan_mask) & (floored >= float(probs.size))
        output[upper_mask] = 1.0
        mid_mask = (~nan_mask) & (floored >= 0.0) & (floored < float(probs.size))
        if np.any(mid_mask):
            output[mid_mask] = cumulative[floored[mid_mask].astype(int)]
        return float(output[0]) if is_scalar else output.reshape(raw.shape)

    def sf(
        self,
        values: Any,
        probabilities: Any = None,
        *,
        loc: float = 0.0,
        **parameters: Any,
    ) -> Any:
        raw = np.asarray(values, dtype=float)
        is_scalar = raw.ndim == 0
        flat = np.ravel(raw)
        probs, loc_val = self._extract_args(probabilities, loc=loc, parameters=parameters)
        if probs is None:
            nan_out = np.full(flat.shape, np.nan, dtype=float)
            return float(nan_out[0]) if is_scalar else nan_out.reshape(raw.shape)
        table = poisson_binomial_pmf_table(probs)
        rev_cum = np.clip(np.cumsum(table[::-1])[::-1], 0.0, 1.0)
        floored = np.floor(flat - loc_val)
        output = np.ones(flat.shape, dtype=float)
        nan_mask = np.isnan(flat)
        if np.any(nan_mask):
            output[nan_mask] = np.nan
        upper_mask = (~nan_mask) & (floored >= float(probs.size))
        output[upper_mask] = 0.0
        mid_mask = (~nan_mask) & (floored >= 0.0) & (floored < float(probs.size))
        if np.any(mid_mask):
            output[mid_mask] = rev_cum[floored[mid_mask].astype(int) + 1]
        return float(output[0]) if is_scalar else output.reshape(raw.shape)

    def logcdf(
        self,
        values: Any,
        probabilities: Any = None,
        *,
        loc: float = 0.0,
        **parameters: Any,
    ) -> Any:
        cdf_vals = self.cdf(values, probabilities, loc=loc, **parameters)
        with np.errstate(divide="ignore", invalid="ignore"):
            if isinstance(cdf_vals, float):
                if math.isnan(cdf_vals):
                    return math.nan
                return -math.inf if cdf_vals <= 0.0 else math.log(cdf_vals)
            return np.log(cdf_vals)

    def logsf(
        self,
        values: Any,
        probabilities: Any = None,
        *,
        loc: float = 0.0,
        **parameters: Any,
    ) -> Any:
        sf_vals = self.sf(values, probabilities, loc=loc, **parameters)
        with np.errstate(divide="ignore", invalid="ignore"):
            if isinstance(sf_vals, float):
                if math.isnan(sf_vals):
                    return math.nan
                return -math.inf if sf_vals <= 0.0 else math.log(sf_vals)
            return np.log(sf_vals)

    def ppf(
        self,
        quantiles: Any,
        probabilities: Any = None,
        *,
        loc: float = 0.0,
        **parameters: Any,
    ) -> Any:
        raw = np.asarray(quantiles, dtype=float)
        is_scalar = raw.ndim == 0
        flat = np.ravel(raw)
        probs, loc_val = self._extract_args(probabilities, loc=loc, parameters=parameters)
        if probs is None:
            nan_out = np.full(flat.shape, np.nan, dtype=float)
            return float(nan_out[0]) if is_scalar else nan_out.reshape(raw.shape)
        table = poisson_binomial_pmf_table(probs)
        cumulative = np.clip(np.cumsum(table), 0.0, 1.0)
        trial_count = int(probs.size)

        def cdf_scalar(candidate: int) -> float:
            if candidate < 0:
                return 0.0
            if candidate >= trial_count:
                return 1.0
            return float(cumulative[candidate])

        std_quantiles = numeric_discrete_ppf(cdf_scalar, 0.0, float(trial_count), flat)
        shifted = np.where(np.isfinite(std_quantiles), std_quantiles + loc_val, std_quantiles)
        return float(shifted[0]) if is_scalar else shifted.reshape(raw.shape)

    def rvs(
        self,
        probabilities: Any = None,
        *,
        loc: float = 0.0,
        size: int | tuple[int, ...] = 1,
        random_state: Any = None,
        **parameters: Any,
    ) -> Any:
        probs, loc_val = self._extract_args(probabilities, loc=loc, parameters=parameters)
        if probs is None:
            raise ValueError("Invalid probability vector for poisson_binomial.")
        generator = (
            random_state
            if isinstance(random_state, np.random.Generator)
            else np.random.default_rng(random_state)
        )
        shape_tuple = (size,) if isinstance(size, int) else tuple(size)
        uniforms = generator.uniform(0.0, 1.0, size=(*shape_tuple, probs.size))
        counts = np.sum(uniforms < probs, axis=-1).astype(float) + loc_val
        return counts


POISSON_BINOMIAL_DISTRIBUTION = PoissonBinomialModel()


def _reject_fit(status: str, reason: str, code: str) -> dict[str, Any]:
    return {
        "status": status,
        "reason": reason,
        "eligible": False,
        "warnings": [],
        "decision_criteria": [
            {
                "code": code,
                "rule": reason,
                "evidence": reason,
                "passed": False,
                "blocking": True,
                "severity": "error",
            }
        ],
    }


def fit_poisson_binomial(
    observations: Any,
    *,
    method: str = "mle",
    seed: int = 0,
    budget: int = 200,
    trials: int | None = None,
    probabilities: Any = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Evaluate known probabilities or estimate a vector of known trial dimension via MLE."""
    try:
        sample = np.asarray(observations, dtype=float)
    except (ValueError, TypeError):
        return _reject_fit(
            "incompatible",
            "Poisson-binomial requires numeric integer counts.",
            "poisson_binomial_data",
        )
    if (
        sample.ndim != 1
        or sample.size == 0
        or not np.all(np.isfinite(sample))
        or np.any(sample < 0.0)
        or np.any(sample != np.floor(sample))
    ):
        return _reject_fit(
            "incompatible",
            "Poisson-binomial requires a non-empty sample of finite non-negative integer "
            "counts; values are never rounded.",
            "poisson_binomial_data",
        )
    if method != "mle":
        return _reject_fit(
            "method_unavailable",
            "This Poisson-binomial estimator implements only maximum likelihood (mle); "
            "the requested method is unavailable.",
            "poisson_binomial_method",
        )
    if trials is not None and (
        isinstance(trials, bool) or not isinstance(trials, (int, np.integer)) or int(trials) < 1
    ):
        return _reject_fit(
            "unavailable",
            "Provide a positive integer trial count.",
            "poisson_binomial_trials",
        )

    supplied = probabilities is not None
    prob_vector: np.ndarray | None = None
    trial_count: int
    if supplied:
        prob_vector = _validate_probability_vector(probabilities)
        if prob_vector is None:
            return _reject_fit(
                "unavailable",
                "Provide between 1 and 10,000 finite probabilities in [0, 1]; "
                "10,000 is the computational evaluation limit of this estimator.",
                "poisson_binomial_probabilities",
            )
        if trials is not None and int(trials) != int(prob_vector.size):
            return _reject_fit(
                "unavailable",
                "The supplied trial count does not match the length of the probability vector.",
                "poisson_binomial_trials",
            )
        trial_count = int(prob_vector.size)
    elif trials is None:
        return _reject_fit(
            "unavailable",
            "Provide either an explicit trial count or a known probability vector; "
            "the number of trials cannot be inferred from count totals and is never "
            "set to the observed maximum.",
            "poisson_binomial_trials",
        )
    elif int(trials) > MAX_ESTIMATED_TRIALS:
        return _reject_fit(
            "unavailable",
            "Vector MLE estimation is limited to 64 trials due to computational cost. "
            "Larger known probability vectors can still be evaluated directly.",
            "poisson_binomial_cost",
        )
    else:
        trial_count = int(trials)

    if np.any(sample > trial_count):
        return _reject_fit(
            "incompatible",
            "An observed count exceeds the supplied number of trials; "
            "the Poisson-binomial support is {0, ..., trials}.",
            "poisson_binomial_support",
        )

    def report(stage: str, **payload: Any) -> None:
        if progress is not None:
            progress(
                {
                    "stage": stage,
                    "family": "poisson_binomial",
                    "display_name": "Poisson-Binomial",
                    "method": method,
                    "trials": trial_count,
                    "probabilities_supplied": supplied,
                    **payload,
                }
            )

    bounds: dict[str, Any] = {
        "p": [prob_vector.tolist(), prob_vector.tolist()]
        if supplied and prob_vector is not None
        else [0.0, 1.0],
        "loc": [0.0, 0.0],
    }
    report("prepare_bounds", bounds=bounds, expected_parameters=["p", "loc"])
    unique_values, counts = np.unique(sample, return_counts=True)
    optimizer_result: Any = None
    if not supplied:
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < max(5, trial_count):
            return _reject_fit(
                "unavailable",
                "Vector estimation requires an integer budget of at least 5 evaluations "
                "and no fewer than the number of estimated probabilities.",
                "poisson_binomial_budget",
            )
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            return _reject_fit(
                "unavailable",
                "Seed must be a non-negative integer.",
                "poisson_binomial_seed",
            )
        report("estimation")

        def objective(candidate_probs: np.ndarray) -> float:
            log_masses = POISSON_BINOMIAL_DISTRIBUTION.logpmf(unique_values, candidate_probs)
            if np.all(np.isfinite(log_masses)):
                return -float(np.dot(counts, log_masses))
            return math.inf

        pop_multiplier = max(1, min(8, budget // (2 * trial_count)))
        pop_size = max(5, pop_multiplier * trial_count)
        max_iterations = max(0, budget // pop_size - 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            optimizer_result = optimize.differential_evolution(
                objective,
                bounds=[(0.0, 1.0)] * trial_count,
                rng=np.random.default_rng(seed),
                popsize=pop_multiplier,
                maxiter=max_iterations,
                polish=False,
                tol=1e-7,
            )
        prob_vector = np.sort(optimizer_result.x)

    if prob_vector is None:
        return _reject_fit(
            "failed",
            "Probability vector could not be resolved.",
            "poisson_binomial_probabilities",
        )
    parameters: dict[str, Any] = {"p": prob_vector.tolist(), "loc": 0.0}
    report("parameters_obtained", parameters=parameters)
    log_masses = POISSON_BINOMIAL_DISTRIBUTION.logpmf(unique_values, prob_vector)
    if not np.all(np.isfinite(log_masses)):
        return _reject_fit(
            "failed",
            "The probability vector does not assign positive finite mass to all observed counts.",
            "poisson_binomial_likelihood",
        )
    log_likelihood = float(np.dot(counts, log_masses))
    free_parameter_count = 0 if supplied else trial_count
    converged = supplied or (optimizer_result is not None and bool(optimizer_result.success))
    message = (
        "Known probability vector evaluated without parameter estimation."
        if supplied
        else "Numerical convergence reported by the optimizer."
        if converged
        else "The optimizer did not confirm convergence within the supplied evaluation budget."
    )
    caveat = (
        "Permutations of the probability vector yield the identical total-count distribution; "
        "estimated components do not identify individual trials. Regularity for asymptotic "
        "inference and information criteria is not certified."
    )
    criteria_list: list[dict[str, Any]] = (
        [
            {
                "code": "poisson_binomial_identifiability",
                "rule": (
                    "Interpretation of estimated probabilities must respect trial "
                    "permutation invariance."
                ),
                "evidence": caveat,
                "blocking": False,
                "severity": "warning",
                "passed": False,
            }
        ]
        if not supplied
        else []
    )
    if not converged:
        criteria_list.append(
            {
                "code": "poisson_binomial_convergence",
                "rule": (
                    "Optimizer must report successful termination; a finite objective "
                    "alone does not certify convergence."
                ),
                "evidence": message,
                "blocking": True,
                "severity": "error",
                "passed": False,
            }
        )
    return {
        "status": "fitted" if converged else "failed",
        "reason": message,
        "parameters": parameters,
        "free_parameter_count": free_parameter_count,
        "trials": trial_count,
        "bounds": bounds,
        "log_likelihood": log_likelihood,
        "objective": -log_likelihood,
        "distance": None,
        "eligible": converged,
        "evaluations": int(optimizer_result.nfev) if optimizer_result is not None else 0,
        "warnings": [caveat] if not supplied else [],
        "decision_criteria": criteria_list,
        "regularity": {
            "status": "not_certified",
            "reasons": [caveat] if not supplied else [],
        },
        "optimization": {
            "analytic_solution": False,
            "probabilities_supplied": supplied,
            "optimizer_success": bool(optimizer_result.success)
            if optimizer_result is not None
            else None,
            "requested_budget": budget,
        },
        **calculate_criteria(log_likelihood, free_parameter_count, int(sample.size)),
    }
