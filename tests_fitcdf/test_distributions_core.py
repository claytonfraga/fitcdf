"""Standalone core distribution catalog, mathematical contract, and edge-case tests."""

from __future__ import annotations

import ast
import importlib.abc
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import fitcdf
from fitcdf.distributions import (
    ALL_METHODS,
    DistributionModel,
    FrozenDistribution,
    ParameterSpec,
    catalog_snapshot,
    get_distribution,
    list_available_families,
)
from fitcdf.distributions.base import (
    clip_initial_guess,
    numeric_continuous_ppf,
    numeric_discrete_ppf,
)
from fitcdf.distributions.poisson_binomial import (
    MAX_ESTIMATED_TRIALS,
    MAX_SUPPLIED_PROBABILITIES,
    POISSON_BINOMIAL_DISTRIBUTION,
    fit_poisson_binomial,
    poisson_binomial_pmf_table,
)
from fitcdf.distributions.truncated_weibull import (
    TRUNCATED_WEIBULL_FAMILIES,
    get_truncated_weibull,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FITCDF_SOURCE_DIR = REPO_ROOT / "src" / "fitcdf"
FORBIDDEN_IMPORTS = ("scipy.stats", "sklearn", "scikit", "rich", "distribution_lab")


class BlockedModuleFinder(importlib.abc.MetaPathFinder):
    """Real sys.meta_path finder that prevents forbidden third-party modules from loading."""

    def __init__(self, blocked_prefixes: tuple[str, ...]) -> None:
        self.blocked_prefixes = blocked_prefixes

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: Any = None,
    ) -> Any:
        del path, target
        for prefix in self.blocked_prefixes:
            if fullname == prefix or fullname.startswith(f"{prefix}."):
                raise ImportError(f"Blocked forbidden module import during test: {fullname}")
        return None


class BlockedImportsContext:
    """Context manager installing a real import blocker on sys.meta_path."""

    def __init__(self, blocked_prefixes: tuple[str, ...] = ("scipy.stats", "sklearn")) -> None:
        self.blocked_prefixes = blocked_prefixes
        self.finder = BlockedModuleFinder(blocked_prefixes)

    def __enter__(self) -> BlockedImportsContext:
        sys.meta_path.insert(0, self.finder)
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        del exc_type, exc_value, traceback
        if self.finder in sys.meta_path:
            sys.meta_path.remove(self.finder)


REFERENCE_PARAMETERS: dict[str, dict[str, Any]] = {
    "anglit": {"loc": 1.0, "scale": 2.0},
    "beta": {"a": 2.5, "b": 3.5, "loc": 1.0, "scale": 4.0},
    "burr12": {"c": 2.2, "d": 3.1, "loc": 0.5, "scale": 1.8},
    "cauchy": {"loc": -1.5, "scale": 2.0},
    "chi2": {"df": 5.0, "loc": 0.0, "scale": 1.5},
    "cosine": {"loc": 2.0, "scale": 1.5},
    "crystalball": {"beta": 1.8, "m": 3.5, "loc": 0.5, "scale": 1.2},
    "erlang": {"a": 4.0, "loc": 0.0, "scale": 1.2},
    "expon": {"loc": 0.5, "scale": 2.0},
    "exponnorm": {"K": 1.5, "loc": 1.0, "scale": 0.8},
    "f": {"dfn": 6.0, "dfd": 12.0, "loc": 0.0, "scale": 1.4},
    "fatiguelife": {"c": 0.6, "loc": 0.0, "scale": 2.5},
    "fisk": {"c": 3.2, "loc": 0.0, "scale": 2.0},
    "gamma": {"a": 3.0, "loc": 0.5, "scale": 1.5},
    "genextreme": {"c": -0.2, "loc": 1.0, "scale": 1.5},
    "gennorm": {"beta": 1.8, "loc": 0.5, "scale": 1.4},
    "genpareto": {"c": 0.25, "loc": 0.0, "scale": 2.0},
    "gompertz": {"c": 0.7, "loc": 0.0, "scale": 2.0},
    "gumbel_l": {"loc": 3.0, "scale": 1.2},
    "gumbel_r": {"loc": 2.0, "scale": 1.4},
    "halfcauchy": {"loc": 0.0, "scale": 1.5},
    "halfnorm": {"loc": 0.5, "scale": 2.0},
    "invgamma": {"a": 3.5, "loc": 0.0, "scale": 2.0},
    "invgauss": {"mu": 1.2, "loc": 0.0, "scale": 2.0},
    "laplace": {"loc": 1.5, "scale": 0.9},
    "logistic": {"loc": -0.5, "scale": 1.3},
    "lognorm": {"s": 0.6, "loc": 0.0, "scale": 2.0},
    "lomax": {"c": 2.5, "loc": 0.0, "scale": 1.8},
    "maxwell": {"loc": 0.0, "scale": 1.7},
    "nakagami": {"nu": 2.0, "loc": 0.0, "scale": 1.5},
    "norm": {"loc": 5.0, "scale": 2.0},
    "pareto": {"b": 3.0, "loc": 0.0, "scale": 1.5},
    "rayleigh": {"loc": 0.0, "scale": 2.0},
    "skewnorm": {"a": 3.0, "loc": 1.0, "scale": 1.5},
    "t": {"df": 6.0, "loc": 0.5, "scale": 1.3},
    "triang": {"c": 0.4, "loc": 1.0, "scale": 5.0},
    "tukeylambda": {"lam": 0.14, "loc": 0.0, "scale": 1.5},
    "uniform": {"loc": 2.0, "scale": 6.0},
    "weibull_2p_left_trunc": {"c": 2.0, "trunc_left": 1.0, "loc": 0.0, "scale": 3.0},
    "weibull_2p_right_trunc": {"c": 2.0, "trunc_right": 5.0, "loc": 0.0, "scale": 3.0},
    "weibull_3p_left_trunc": {"c": 2.2, "trunc_left": 2.5, "loc": 1.0, "scale": 3.0},
    "weibull_3p_right_trunc": {"c": 2.2, "trunc_right": 6.0, "loc": 1.0, "scale": 3.0},
    "weibull_max": {"c": 2.5, "loc": 10.0, "scale": 2.0},
    "weibull_min": {"c": 2.3, "loc": 0.0, "scale": 2.5},
    "bernoulli": {"p": 0.35, "loc": 0.0},
    "betabinom": {"n": 10.0, "a": 2.0, "b": 3.0, "loc": 0.0},
    "binom": {"n": 12.0, "p": 0.4, "loc": 0.0},
    "geom": {"p": 0.3, "loc": 0.0},
    "hypergeom": {"M": 25.0, "n": 12.0, "N": 10.0, "loc": 0.0},
    "logser": {"p": 0.65, "loc": 0.0},
    "nbinom": {"n": 4.0, "p": 0.45, "loc": 0.0},
    "planck": {"lambda_": 0.6, "loc": 0.0},
    "poisson": {"mu": 4.5, "loc": 0.0},
    "poisson_binomial": {"probabilities": [0.2, 0.5, 0.7, 0.85], "loc": 0.0},
    "randint": {"low": 2.0, "high": 9.0, "loc": 0.0},
    "zipf": {"a": 2.4, "loc": 0.0},
}


def test_source_tree_has_zero_forbidden_imports() -> None:
    """Every module in src/fitcdf/ must avoid scipy.stats, sklearn, rich, and distribution_lab."""
    python_files = sorted(FITCDF_SOURCE_DIR.rglob("*.py"))
    assert len(python_files) >= 20
    violations: list[str] = []
    for source_path in python_files:
        syntax_tree = ast.parse(source_path.read_text(encoding="utf-8"))
        for node in ast.walk(syntax_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for forbidden in FORBIDDEN_IMPORTS:
                        if alias.name == forbidden or alias.name.startswith(f"{forbidden}."):
                            violations.append(f"{source_path.name}:{node.lineno}:{alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module_name = node.module or ""
                for forbidden in FORBIDDEN_IMPORTS:
                    if module_name == forbidden or module_name.startswith(f"{forbidden}."):
                        violations.append(f"{source_path.name}:{node.lineno}:{module_name}")
                    for alias in node.names:
                        combined = f"{module_name}.{alias.name}" if module_name else alias.name
                        if combined == forbidden or combined.startswith(f"{forbidden}."):
                            violations.append(f"{source_path.name}:{node.lineno}:{combined}")
    assert violations == []


def test_catalog_snapshot_and_registry_resolution() -> None:
    """Catalog must expose exactly 56 native families under provider fitcdf_core."""
    snapshot = catalog_snapshot()
    assert snapshot["provider"] == "fitcdf_core"
    assert snapshot["catalog_version"] == fitcdf.__version__ == "0.6.10"
    assert snapshot["total_families"] == 56
    assert snapshot["continuous_count"] == 44
    assert snapshot["discrete_count"] == 12
    assert tuple(snapshot["methods"]) == ALL_METHODS
    assert len(snapshot["families"]) == 56

    all_families = list_available_families()
    continuous_families = list_available_families("continuous")
    discrete_families = list_available_families("discrete")
    assert len(all_families) == 56
    assert len(continuous_families) == 44
    assert len(discrete_families) == 12
    assert all(entry.provider == "fitcdf_core" for entry in all_families)
    assert set(REFERENCE_PARAMETERS) == {entry.identifier for entry in all_families}

    for entry in all_families:
        resolved = get_distribution(entry.identifier)
        assert resolved.name == entry.identifier
        assert len(resolved._param_info()) == len(entry.parameters)

    with pytest.raises(KeyError, match="Unknown distribution family"):
        get_distribution("nonexistent_distribution_family")
    with pytest.raises(ValueError, match="data_type"):
        list_available_families("invalid_kind")  # type: ignore[arg-type]


@pytest.mark.parametrize("family_id", sorted(REFERENCE_PARAMETERS))
def test_all_56_native_families_mathematical_contracts(family_id: str) -> None:
    """Every registered family must satisfy support, log-density, CDF/SF, PPF, and RVS contracts."""
    with BlockedImportsContext(("scipy.stats", "sklearn")):
        model = get_distribution(family_id)
        params = dict(REFERENCE_PARAMETERS[family_id])
        if family_id == "poisson_binomial":
            frozen = model.freeze(params["probabilities"], loc=params["loc"])
        else:
            frozen = model.freeze(**params)

        lower_bound, upper_bound = frozen.support()
        assert not math.isnan(lower_bound) and not math.isnan(upper_bound)
        assert lower_bound < upper_bound

        sample_draws = np.asarray(frozen.rvs(size=40, random_state=2026), dtype=float)
        repeat_draws = np.asarray(frozen.rvs(size=40, random_state=2026), dtype=float)
        assert sample_draws.shape == (40,)
        assert np.all(np.isfinite(sample_draws))
        assert np.array_equal(sample_draws, repeat_draws)
        assert float(np.min(sample_draws)) >= lower_bound - 1e-9
        assert float(np.max(sample_draws)) <= upper_bound + 1e-9

        prob_grid = np.array([0.1, 0.25, 0.5, 0.75, 0.9], dtype=float)
        quantiles = np.asarray(frozen.ppf(prob_grid), dtype=float)
        assert np.all(np.isfinite(quantiles))
        assert np.all(np.diff(quantiles) >= -1e-12)

        cdf_at_quantiles = np.asarray(frozen.cdf(quantiles), dtype=float)
        sf_at_quantiles = np.asarray(frozen.sf(quantiles), dtype=float)
        assert np.all(np.isfinite(cdf_at_quantiles))
        assert np.all(np.isfinite(sf_at_quantiles))
        assert np.all((cdf_at_quantiles >= 0.0) & (cdf_at_quantiles <= 1.0))
        assert np.all(np.diff(cdf_at_quantiles) >= -1e-12)
        assert np.allclose(cdf_at_quantiles + sf_at_quantiles, 1.0, atol=1e-7)

        logcdf_vals = np.asarray(frozen.logcdf(quantiles), dtype=float)
        logsf_vals = np.asarray(frozen.logsf(quantiles), dtype=float)
        assert np.all(np.isfinite(logcdf_vals))
        assert np.all(logcdf_vals <= 1e-12)
        assert np.all(logsf_vals <= 1e-12)

        if model.data_type == "continuous":
            assert np.allclose(cdf_at_quantiles, prob_grid, atol=1e-4)
            log_densities = np.asarray(frozen.logpdf(quantiles), dtype=float)
            densities = np.asarray(frozen.pdf(quantiles), dtype=float)
            assert np.all(np.isfinite(log_densities))
            assert np.all(densities > 0.0)
            if math.isfinite(lower_bound):
                assert frozen.logpdf(lower_bound - 1.0) == -math.inf
                assert frozen.pdf(lower_bound - 1.0) == 0.0
            if math.isfinite(upper_bound):
                assert frozen.logpdf(upper_bound + 1.0) == -math.inf
                assert frozen.pdf(upper_bound + 1.0) == 0.0
        else:
            assert np.all(cdf_at_quantiles >= prob_grid - 1e-7)
            log_masses = np.asarray(frozen.logpmf(quantiles), dtype=float)
            masses = np.asarray(frozen.pmf(quantiles), dtype=float)
            assert np.all(np.isfinite(log_masses))
            assert np.all(masses > 0.0)
            if math.isfinite(lower_bound):
                assert frozen.logpmf(lower_bound - 1.0) == -math.inf
                assert frozen.pmf(lower_bound - 1.0) == 0.0
            if math.isfinite(upper_bound):
                assert frozen.logpmf(upper_bound + 1.0) == -math.inf
                assert frozen.pmf(upper_bound + 1.0) == 0.0
            assert frozen.logpmf(quantiles[0] + 0.5) == -math.inf

        if isinstance(model, DistributionModel):
            default_bounds = {
                spec.name: (
                    max(spec.domain[0] + 1e-4, -100.0) if math.isfinite(spec.domain[0]) else -100.0,
                    min(spec.domain[1] - 1e-4, 100.0) if math.isfinite(spec.domain[1]) else 100.0,
                )
                for spec in model.param_info()
            }
            if model.data_type == "discrete":
                default_bounds["loc"] = (0.0, 0.0)
            guess = model.initial_guess(sample_draws, default_bounds)
            for spec in model.param_info():
                low_val, high_val = default_bounds[spec.name]
                assert low_val - 1e-9 <= guess[spec.name] <= high_val + 1e-9

    assert "scipy.stats" not in sys.modules
    assert "sklearn" not in sys.modules


def test_special_parameter_regimes_for_continuous_and_discrete_families() -> None:
    """Exercise zero-shape, negative-shape, and large-value branches in native distributions."""
    genextreme = get_distribution("genextreme")
    for shape_val in (-0.3, 0.0, 0.3):
        frozen_gev = genextreme.freeze(c=shape_val, loc=1.0, scale=2.0)
        q_vals = frozen_gev.ppf(np.array([0.2, 0.5, 0.8]))
        assert np.allclose(frozen_gev.cdf(q_vals), [0.2, 0.5, 0.8], atol=1e-6)
        assert np.all(np.isfinite(frozen_gev.logpdf(q_vals)))
        assert np.all(np.isfinite(frozen_gev.logcdf(q_vals)))
        assert np.all(np.isfinite(frozen_gev.logsf(q_vals)))

    genpareto = get_distribution("genpareto")
    for shape_val in (-0.25, 0.0, 0.35):
        frozen_gpd = genpareto.freeze(c=shape_val, loc=0.0, scale=2.0)
        q_vals = frozen_gpd.ppf(np.array([0.2, 0.5, 0.8]))
        assert np.allclose(frozen_gpd.cdf(q_vals), [0.2, 0.5, 0.8], atol=1e-6)
        assert np.all(np.isfinite(frozen_gpd.logpdf(q_vals)))
        assert np.all(np.isfinite(frozen_gpd.logsf(q_vals)))

    tukey = get_distribution("tukeylambda")
    for lam_val in (-0.25, 0.0, 0.14, 1.0, 2.0):
        frozen_tukey = tukey.freeze(lam=lam_val, loc=0.0, scale=1.0)
        q_vals = frozen_tukey.ppf(np.array([0.15, 0.5, 0.85]))
        assert np.allclose(frozen_tukey.cdf(q_vals), [0.15, 0.5, 0.85], atol=1e-5)
        assert np.all(np.isfinite(frozen_tukey.logpdf(q_vals)))
        assert np.all(np.isfinite(frozen_tukey.sf(q_vals)))

    skewnorm = get_distribution("skewnorm")
    for skew_val in (-4.0, 0.0, 4.0):
        frozen_skew = skewnorm.freeze(a=skew_val, loc=0.0, scale=1.0)
        sample_pts = np.array([-1.0, 0.0, 1.0])
        assert np.all(np.isfinite(frozen_skew.logpdf(sample_pts)))
        assert np.allclose(frozen_skew.cdf(sample_pts) + frozen_skew.sf(sample_pts), 1.0, atol=1e-6)

    crystalball = get_distribution("crystalball")
    frozen_cb = crystalball.freeze(beta=1.5, m=3.0, loc=0.0, scale=1.0)
    tail_and_core = np.array([-4.0, -1.5, 0.0, 2.0])
    assert np.all(np.isfinite(frozen_cb.logpdf(tail_and_core)))
    assert np.all(np.diff(frozen_cb.cdf(tail_and_core)) > 0.0)
    assert np.allclose(frozen_cb.cdf(frozen_cb.ppf([0.05, 0.5, 0.9])), [0.05, 0.5, 0.9], atol=1e-5)

    logser = get_distribution("logser")
    assert 0.0 <= float(logser.cdf(5050.0, p=0.9, loc=0.0)) <= 1.0
    assert 0.0 <= float(logser.sf(5050.0, p=0.9, loc=0.0)) <= 1.0

    zipf_dist = get_distribution("zipf")
    large_zipf = np.array([1.0, 10.0, 250.0])
    zipf_cdfs = zipf_dist.cdf(large_zipf, a=2.2, loc=0.0)
    zipf_sfs = zipf_dist.sf(large_zipf, a=2.2, loc=0.0)
    assert np.allclose(zipf_cdfs + zipf_sfs, 1.0, atol=1e-7)
    assert 0.0 <= float(zipf_dist.cdf(250.0, a=2.2, loc=0.0)) <= 1.0

    # Exercise discrete initial_guess overdispersed / underdispersed branches
    binom_dist = get_distribution("binom")
    binom_over = binom_dist.initial_guess(
        np.array([0.0, 0.0, 0.0, 10.0, 10.0, 10.0]),
        {"n": (10.0, 50.0), "p": (0.01, 0.99), "loc": (0.0, 0.0)},
    )
    assert binom_over["n"] >= 10.0
    nbinom_dist = get_distribution("nbinom")
    nbinom_under = nbinom_dist.initial_guess(
        np.array([4.0, 5.0, 5.0, 5.0, 6.0]),
        {"n": (0.1, 50.0), "p": (0.01, 0.99), "loc": (0.0, 0.0)},
    )
    assert nbinom_under["p"] == pytest.approx(0.5, abs=1e-6)

    hypergeom = get_distribution("hypergeom")
    assert math.isnan(hypergeom.support(M=5.0, n=10.0, N=3.0, loc=0.0)[0])
    randint = get_distribution("randint")
    assert math.isnan(randint.support(low=5.0, high=5.0, loc=0.0)[0])

    # Exercise continuous initial_guess edge branches across extreme and constant-like samples
    skew_dist = get_distribution("skewnorm")
    assert (
        skew_dist.initial_guess(
            np.array([1.0, 1.0, 1.0, 1.0]),
            {"a": (-10.0, 10.0), "loc": (-5.0, 5.0), "scale": (0.01, 10.0)},
        )["scale"]
        > 0.0
    )
    for edge_family in (
        "beta",
        "burr12",
        "crystalball",
        "exponnorm",
        "f",
        "fatiguelife",
        "fisk",
        "gamma",
        "genextreme",
        "gennorm",
        "genpareto",
        "gompertz",
        "invgamma",
        "invgauss",
        "lomax",
        "nakagami",
        "pareto",
        "t",
        "triang",
        "tukeylambda",
        "weibull_max",
        "weibull_min",
    ):
        dist_obj = get_distribution(edge_family)
        edge_bounds = {
            spec.name: (
                max(spec.domain[0] + 1e-3, -50.0) if math.isfinite(spec.domain[0]) else -50.0,
                min(spec.domain[1] - 1e-3, 50.0) if math.isfinite(spec.domain[1]) else 50.0,
            )
            for spec in dist_obj.param_info()
        }
        edge_guess = dist_obj.initial_guess(np.array([1.0, 1.0, 1.0]), edge_bounds)
        assert set(edge_guess) == set(edge_bounds)
        neg_guess = dist_obj.initial_guess(np.array([-5.0, -3.0, -1.0, 0.5, 2.0]), edge_bounds)
        assert set(neg_guess) == set(edge_bounds)


def test_distribution_model_base_helpers_and_error_paths() -> None:
    """Exercise DistributionModel parameter validation, NaN handling, and PPF inversion helpers."""
    norm_model = get_distribution("norm")
    assert isinstance(norm_model, DistributionModel)
    assert isinstance(norm_model(loc=0.0, scale=1.0), FrozenDistribution)

    with pytest.raises(TypeError, match="positional"):
        norm_model.pdf(0.0, 1.0)
    with pytest.raises(TypeError, match="unexpected"):
        norm_model.pdf(0.0, loc=0.0, scale=1.0, extra_arg=2.0)
    with pytest.raises(TypeError, match="logpmf"):
        norm_model.logpmf(0.0, loc=0.0, scale=1.0)

    gamma_model = get_distribution("gamma")
    with pytest.raises(TypeError, match="duplicate"):
        gamma_model.pdf(1.0, 2.0, a=2.0)
    with pytest.raises(TypeError, match="missing required"):
        gamma_model.pdf(1.0, loc=0.0, scale=1.0)

    poisson_model = get_distribution("poisson")
    with pytest.raises(TypeError, match="scale"):
        poisson_model.pmf(1.0, mu=2.0, scale=1.0)
    with pytest.raises(TypeError, match="logpdf"):
        poisson_model.logpdf(1.0, mu=2.0)

    assert norm_model.logpdf(0.0, loc=0.0, scale=-1.0) == -math.inf
    assert norm_model.pdf(0.0, loc=0.0, scale=-1.0) == 0.0
    assert math.isnan(norm_model.cdf(0.0, loc=0.0, scale=-1.0))
    assert math.isnan(norm_model.sf(0.0, loc=0.0, scale=-1.0))
    assert math.isnan(norm_model.logcdf(0.0, loc=0.0, scale=-1.0))
    assert math.isnan(norm_model.logsf(0.0, loc=0.0, scale=-1.0))
    assert math.isnan(norm_model.ppf(0.5, loc=0.0, scale=-1.0))
    assert math.isnan(norm_model.standard_support()[0]) is False
    assert math.isnan(gamma_model.standard_support(a=-1.0)[0])
    assert math.isnan(gamma_model.support(a=-1.0, loc=0.0, scale=1.0)[0])
    with pytest.raises(ValueError, match="Invalid parameter values"):
        norm_model.rvs(loc=0.0, scale=-1.0, size=5)

    assert math.isnan(norm_model.pdf(math.nan, loc=0.0, scale=1.0))
    assert math.isnan(norm_model.cdf(math.nan, loc=0.0, scale=1.0))
    assert math.isnan(norm_model.sf(math.nan, loc=0.0, scale=1.0))
    assert math.isnan(norm_model.logcdf(math.nan, loc=0.0, scale=1.0))
    assert math.isnan(norm_model.logsf(math.nan, loc=0.0, scale=1.0))
    assert math.isnan(poisson_model.pmf(math.nan, mu=2.0, loc=0.0))
    assert math.isnan(poisson_model.logpmf(math.nan, mu=2.0, loc=0.0))
    assert math.isnan(poisson_model.cdf(math.nan, mu=2.0, loc=0.0))
    assert math.isnan(poisson_model.sf(math.nan, mu=2.0, loc=0.0))

    assert norm_model.ppf(0.0, loc=0.0, scale=1.0) == -math.inf
    assert norm_model.ppf(1.0, loc=0.0, scale=1.0) == math.inf
    assert math.isnan(norm_model.ppf(-0.1, loc=0.0, scale=1.0))
    assert poisson_model.ppf(0.0, mu=2.0, loc=0.0) == -1.0
    assert poisson_model.ppf(1.0, mu=2.0, loc=0.0) == math.inf

    specs = (
        ParameterSpec("fixed", (0.0, 10.0)),
        ParameterSpec("finite_nan", (0.0, 10.0)),
        ParameterSpec("lower_inf", (0.0, math.inf)),
        ParameterSpec("upper_inf", (-math.inf, 5.0)),
        ParameterSpec("both_inf", (-math.inf, math.inf)),
        ParameterSpec("count", (1.0, 10.0), integrality=True),
    )
    clipped = clip_initial_guess(
        {
            "fixed": 99.0,
            "finite_nan": math.nan,
            "lower_inf": math.nan,
            "upper_inf": math.nan,
            "both_inf": math.nan,
            "count": 25.0,
        },
        {
            "fixed": (3.0, 3.0),
            "finite_nan": (2.0, 8.0),
            "lower_inf": (0.0, math.inf),
            "upper_inf": (-math.inf, 5.0),
            "both_inf": (-math.inf, math.inf),
            "count": (1.0, 10.0),
        },
        specs,
    )
    assert clipped["fixed"] == 3.0
    assert clipped["finite_nan"] == 5.0
    assert clipped["lower_inf"] == 1.0
    assert clipped["upper_inf"] == 4.0
    assert clipped["both_inf"] == 0.0
    assert clipped["count"] == 10.0

    # Exercise all four support configurations of numeric_continuous_ppf
    probs = np.array([-0.1, 0.0, 0.25, 0.5, 0.75, 1.0, math.nan])
    bounded_q = numeric_continuous_ppf(lambda val: min(max(val, 0.0), 1.0), 0.0, 1.0, probs)
    assert np.allclose(bounded_q[2:5], [0.25, 0.5, 0.75], atol=1e-9)
    assert math.isnan(bounded_q[0]) and math.isnan(bounded_q[6])

    lower_q = numeric_continuous_ppf(
        lambda val: 0.0 if val <= 0.0 else 1.0 - math.exp(-val), 0.0, math.inf, probs
    )
    assert np.allclose(lower_q[2:5], -np.log1p(-np.array([0.25, 0.5, 0.75])), atol=1e-9)

    upper_q = numeric_continuous_ppf(
        lambda val: 1.0 if val >= 0.0 else math.exp(val), -math.inf, 0.0, probs
    )
    assert np.allclose(upper_q[2:5], np.log(np.array([0.25, 0.5, 0.75])), atol=1e-9)

    unbounded_q = numeric_continuous_ppf(
        lambda val: 1.0 / (1.0 + math.exp(-val)), -math.inf, math.inf, probs
    )
    assert np.allclose(
        unbounded_q[2:5],
        np.log(np.array([0.25, 0.5, 0.75]) / (1.0 - np.array([0.25, 0.5, 0.75]))),
        atol=1e-9,
    )

    # Exercise both finite-lower and infinite-lower paths of numeric_discrete_ppf
    finite_disc_q = numeric_discrete_ppf(
        lambda step: 0.0 if step < 0 else min(1.0, (step + 1) / 5.0),
        0.0,
        4.0,
        np.array([-0.2, 0.0, 0.1, 0.5, 0.9, 1.0]),
    )
    assert math.isnan(finite_disc_q[0])
    assert finite_disc_q[1] == -1.0
    assert list(finite_disc_q[2:5]) == [0.0, 2.0, 4.0]
    assert finite_disc_q[5] == 4.0

    unbounded_disc_q = numeric_discrete_ppf(
        lambda step: 1.0 / (1.0 + math.exp(-0.5 * step)),
        -math.inf,
        math.inf,
        np.array([0.0, 0.1, 0.5, 0.9, 1.0]),
    )
    assert unbounded_disc_q[0] == -math.inf
    assert unbounded_disc_q[2] == 0.0
    assert unbounded_disc_q[1] < 0.0 < unbounded_disc_q[3]
    assert unbounded_disc_q[4] == math.inf


def test_truncated_weibull_all_four_families_and_edge_cases() -> None:
    """Exercise all 4 truncated Weibull variants: scalar/vector evals, moments, bounds, invalid."""
    assert len(TRUNCATED_WEIBULL_FAMILIES) == 4
    assert get_truncated_weibull("unknown") is None

    for family_id, model in TRUNCATED_WEIBULL_FAMILIES.items():
        assert get_truncated_weibull(family_id) is model
        params = REFERENCE_PARAMETERS[family_id]
        frozen = model(**params)
        frozen_by_shape_kw = model(
            shape=params["c"],
            **{key: val for key, val in params.items() if key != "c"},
        )
        assert frozen_by_shape_kw.shape == params["c"]

        lower_val, upper_val = frozen.support()
        if model.direction == "left":
            assert lower_val == max(params["loc"], params["trunc_left"])
            assert upper_val == math.inf
        else:
            assert lower_val == params["loc"]
            assert upper_val == params["trunc_right"]

        scalar_q = float(frozen.ppf(0.5))
        assert math.isfinite(scalar_q)
        assert math.isclose(float(frozen.cdf(scalar_q)), 0.5, abs_tol=1e-7)
        assert math.isclose(float(frozen.sf(scalar_q)), 0.5, abs_tol=1e-7)
        assert math.isfinite(float(frozen.pdf(scalar_q)))
        assert math.isfinite(float(frozen.logpdf(scalar_q)))
        assert math.isfinite(float(frozen.logcdf(scalar_q)))
        assert math.isfinite(float(frozen.logsf(scalar_q)))

        threshold_val = params[model.threshold_name]
        first_moment = model.moment(
            1, params["c"], threshold_val, loc=params["loc"], scale=params["scale"]
        )
        assert math.isfinite(first_moment)
        assert first_moment > lower_val

        # Invalid scalar parameters return -inf logpdf and nan cdf/ppf
        assert (
            model.logpdf(scalar_q, -1.0, threshold_val, loc=params["loc"], scale=1.0) == -math.inf
        )
        assert math.isnan(model.cdf(scalar_q, -1.0, threshold_val, loc=params["loc"], scale=1.0))
        assert math.isnan(model.ppf(0.5, -1.0, threshold_val, loc=params["loc"], scale=1.0))
        if not model.three_parameters:
            assert model.logpdf(scalar_q, 2.0, -1.0, loc=0.0, scale=2.0) == -math.inf
        if model.direction == "left":
            assert (
                model.logpdf(scalar_q, 2.0, params["loc"] - 1.0, loc=params["loc"], scale=2.0)
                == -math.inf
            )
        else:
            assert (
                model.logpdf(scalar_q, 2.0, params["loc"], loc=params["loc"], scale=2.0)
                == -math.inf
            )
            assert float(frozen.cdf(params["trunc_right"] + 1.0)) == 1.0


def test_poisson_binomial_exact_dp_fft_and_estimator_paths() -> None:
    """Exercise Poisson-binomial DP, Hong FFT (n > 2000), frozen API, and all estimator paths."""
    small_probs = np.array([0.2, 0.5, 0.8], dtype=float)
    dp_table = poisson_binomial_pmf_table(small_probs)
    assert dp_table.shape == (4,)
    assert math.isclose(float(np.sum(dp_table)), 1.0, abs_tol=1e-12)
    assert math.isclose(float(dp_table[0]), 0.8 * 0.5 * 0.2, abs_tol=1e-12)
    assert math.isclose(float(dp_table[3]), 0.2 * 0.5 * 0.8, abs_tol=1e-12)

    with pytest.raises(ValueError, match="Probabilities"):
        poisson_binomial_pmf_table([])
    with pytest.raises(ValueError, match="Probabilities"):
        poisson_binomial_pmf_table([0.5, 1.5])

    # FFT path for n > 2000 trials (compare mean and variance against exact theoretical moments)
    large_probs = np.linspace(0.1, 0.9, 2005, dtype=float)
    fft_table = poisson_binomial_pmf_table(large_probs)
    assert fft_table.shape == (2006,)
    assert math.isclose(float(np.sum(fft_table)), 1.0, abs_tol=1e-9)
    indices = np.arange(2006, dtype=float)
    fft_mean = float(np.dot(indices, fft_table))
    fft_var = float(np.dot(np.square(indices - fft_mean), fft_table))
    expected_mean = float(np.sum(large_probs))
    expected_var = float(np.sum(large_probs * (1.0 - large_probs)))
    assert math.isclose(fft_mean, expected_mean, rel_tol=1e-5)
    assert math.isclose(fft_var, expected_var, rel_tol=1e-4)

    # Model scalar, array, NaN, and invalid probability handling
    frozen = POISSON_BINOMIAL_DISTRIBUTION(small_probs, loc=0.0)
    assert frozen.support() == (0.0, 3.0)
    assert math.isclose(float(frozen.pmf(1.0)), float(dp_table[1]), abs_tol=1e-12)
    assert math.isclose(float(frozen.logpmf(1.0)), math.log(float(dp_table[1])), abs_tol=1e-12)
    assert frozen.logpmf(9.0) == -math.inf
    assert math.isnan(frozen.pmf(math.nan))
    assert math.isnan(frozen.logpmf(math.nan))
    assert math.isnan(frozen.cdf(math.nan))
    assert math.isnan(frozen.sf(math.nan))
    assert math.isnan(frozen.logcdf(math.nan))
    assert math.isnan(frozen.logsf(math.nan))
    assert float(frozen.cdf(3.0)) == 1.0
    assert float(frozen.sf(3.0)) == 0.0
    assert frozen.logcdf(-1.0) == -math.inf
    assert frozen.logsf(3.0) == -math.inf
    assert POISSON_BINOMIAL_DISTRIBUTION.pmf(1.0, [-0.5]) == 0.0
    assert math.isnan(POISSON_BINOMIAL_DISTRIBUTION.cdf(1.0, [-0.5]))
    assert math.isnan(POISSON_BINOMIAL_DISTRIBUTION.sf(1.0, [-0.5]))
    assert math.isnan(POISSON_BINOMIAL_DISTRIBUTION.ppf(0.5, [-0.5]))
    assert math.isnan(POISSON_BINOMIAL_DISTRIBUTION.support([-0.5])[0])
    with pytest.raises(ValueError, match="Invalid probability vector"):
        POISSON_BINOMIAL_DISTRIBUTION.freeze([-0.1])
    with pytest.raises(ValueError, match="Invalid probability vector"):
        POISSON_BINOMIAL_DISTRIBUTION.rvs([-0.1], size=3)
    with pytest.raises(TypeError, match="unexpected parameters"):
        POISSON_BINOMIAL_DISTRIBUTION.pmf(1.0, small_probs, bogus_arg=1.0)

    # Estimator rejection and success paths
    sample_counts = frozen.rvs(size=80, random_state=1234).tolist()
    no_config = fit_poisson_binomial(sample_counts)
    assert no_config["status"] == "unavailable"
    assert no_config["eligible"] is False

    bad_method = fit_poisson_binomial(sample_counts, method="moments", trials=3)
    assert bad_method["status"] == "method_unavailable"

    fractional_reject = fit_poisson_binomial([0.5, 1.5, 2.0], trials=3)
    assert fractional_reject["status"] == "incompatible"

    non_numeric_reject = fit_poisson_binomial(["bad", "data"], trials=3)
    assert non_numeric_reject["status"] == "incompatible"

    bad_trials = fit_poisson_binomial(sample_counts, trials=0)
    assert bad_trials["status"] == "unavailable"

    too_many_trials = fit_poisson_binomial(sample_counts, trials=MAX_ESTIMATED_TRIALS + 1)
    assert too_many_trials["status"] == "unavailable"

    invalid_probs = fit_poisson_binomial(
        sample_counts, probabilities=[0.5] * (MAX_SUPPLIED_PROBABILITIES + 1)
    )
    assert invalid_probs["status"] == "unavailable"

    mismatched_trials = fit_poisson_binomial(sample_counts, trials=5, probabilities=small_probs)
    assert mismatched_trials["status"] == "unavailable"

    out_of_support = fit_poisson_binomial([0, 1, 5], trials=3)
    assert out_of_support["status"] == "incompatible"

    bad_budget = fit_poisson_binomial(sample_counts, trials=3, budget=2)
    assert bad_budget["status"] == "unavailable"

    bad_seed = fit_poisson_binomial(sample_counts, trials=3, seed=-1)
    assert bad_seed["status"] == "unavailable"

    zero_mass = fit_poisson_binomial([0, 1, 2], probabilities=[1.0, 1.0, 1.0])
    assert zero_mass["status"] == "failed"

    # Known probability vector evaluation
    progress_events: list[dict[str, Any]] = []
    known_eval = fit_poisson_binomial(
        sample_counts,
        probabilities=small_probs.tolist(),
        progress=progress_events.append,
    )
    assert known_eval["status"] == "fitted"
    assert known_eval["eligible"] is True
    assert known_eval["free_parameter_count"] == 0
    assert known_eval["evaluations"] == 0
    assert math.isfinite(known_eval["log_likelihood"])
    assert len(progress_events) >= 2

    # Explicit trial estimation via differential evolution
    estimated = fit_poisson_binomial(sample_counts, trials=3, seed=42, budget=600)
    assert estimated["trials"] == 3
    assert estimated["free_parameter_count"] == 3
    assert len(estimated["parameters"]["p"]) == 3
    assert estimated["warnings"]
    assert math.isfinite(estimated["log_likelihood"])
    assert len(POISSON_BINOMIAL_DISTRIBUTION.param_info()) == 2
    assert POISSON_BINOMIAL_DISTRIBUTION.ppf(0.0, small_probs) == -1.0
    assert POISSON_BINOMIAL_DISTRIBUTION.ppf(1.0, small_probs) == 3.0
    with pytest.raises(ValueError, match="Probabilities"):
        poisson_binomial_pmf_table(object())


def test_base_distribution_model_fallback_and_validation_branches() -> None:
    """Cover sf/logcdf/logsf/rvs/initial_guess fallbacks and PPF boundary branches in base.py."""
    custom_cont = DistributionModel(
        identifier="custom_unit_cont",
        display_name="Custom Unit Continuous",
        data_type="continuous",
        parameter_specs=(
            ParameterSpec("loc", (-math.inf, math.inf)),
            ParameterSpec("scale", (0.0, math.inf)),
        ),
        available_methods=("mle",),
        has_constant_standard_support=True,
        citation="Internal test model",
        standard_support_fn=lambda _shapes: (0.0, 1.0),
        standard_logpdf_fn=lambda vals, _shapes: np.zeros_like(vals),
        standard_cdf_fn=lambda vals, _shapes: vals,
        standard_rvs_fn=lambda _shapes, sz, gen: gen.uniform(0.0, 1.0, size=sz),
    )
    assert custom_cont.sf(0.25, loc=0.0, scale=1.0) == pytest.approx(0.75)
    assert math.isnan(custom_cont.sf(math.nan, loc=0.0, scale=1.0))
    assert np.allclose(custom_cont.sf(np.array([0.2, 0.8]), loc=0.0, scale=1.0), [0.8, 0.2])
    assert custom_cont.logcdf(-1.0, loc=0.0, scale=1.0) == -math.inf
    assert math.isnan(custom_cont.logcdf(math.nan, loc=0.0, scale=1.0))
    assert custom_cont.logcdf(0.5, loc=0.0, scale=1.0) == pytest.approx(math.log(0.5))
    assert custom_cont.logsf(2.0, loc=0.0, scale=1.0) == -math.inf
    assert math.isnan(custom_cont.logsf(math.nan, loc=0.0, scale=1.0))
    assert custom_cont.logsf(0.5, loc=0.0, scale=1.0) == pytest.approx(math.log(0.5))
    cont_draws = custom_cont.rvs(loc=2.0, scale=3.0, size=15, random_state=7)
    assert np.all((cont_draws >= 2.0) & (cont_draws <= 5.0))
    cont_guess = custom_cont.initial_guess(
        cont_draws, {"loc": (-10.0, 10.0), "scale": (0.01, 20.0)}
    )
    assert 0.0 < cont_guess["scale"] <= 20.0

    custom_disc = DistributionModel(
        identifier="custom_two_point",
        display_name="Custom Two Point",
        data_type="discrete",
        parameter_specs=(ParameterSpec("loc", (-math.inf, math.inf), default_fixed=True),),
        available_methods=("mle",),
        has_constant_standard_support=True,
        citation="Internal test model",
        standard_support_fn=lambda _shapes: (0.0, 1.0),
        standard_logpmf_fn=lambda vals, _shapes: np.full_like(vals, math.log(0.5)),
        standard_cdf_fn=lambda vals, _shapes: np.where(vals < 1.0, 0.5, 1.0),
        standard_logcdf_fn=lambda vals, _shapes: np.where(vals < 1.0, math.log(0.5), 0.0),
        standard_logsf_fn=lambda vals, _shapes: np.where(vals < 1.0, math.log(0.5), -math.inf),
        standard_rvs_fn=lambda _shapes, sz, gen: gen.integers(0, 2, size=sz).astype(float),
    )
    assert custom_disc.logcdf(0.0, loc=0.0) == pytest.approx(math.log(0.5))
    assert custom_disc.logcdf(1.0, loc=0.0) == 0.0
    assert custom_disc.logsf(0.0, loc=0.0) == pytest.approx(math.log(0.5))
    assert custom_disc.logsf(1.0, loc=0.0) == -math.inf
    disc_draws = custom_disc.rvs(loc=3.0, size=10, random_state=7)
    assert np.all((disc_draws == 3.0) | (disc_draws == 4.0))
    disc_guess = custom_disc.initial_guess(disc_draws, {"loc": (0.0, 0.0)})
    assert disc_guess["loc"] == 0.0

    # Validation edge cases: nan loc/shape, non-integer shape, out-of-domain int, upper bound
    norm_model = get_distribution("norm")
    assert norm_model.logpdf(0.0, loc=math.nan, scale=1.0) == -math.inf
    gamma_model = get_distribution("gamma")
    assert gamma_model.logpdf(1.0, a=math.nan, loc=0.0, scale=1.0) == -math.inf
    binom_model = get_distribution("binom")
    assert binom_model.logpmf(1.0, n=2.5, p=0.5, loc=0.0) == -math.inf
    assert binom_model.logpmf(1.0, n=0.0, p=0.5, loc=0.0) == -math.inf
    triang_model = get_distribution("triang")
    assert triang_model.logpdf(0.5, c=1.5, loc=0.0, scale=1.0) == -math.inf

    # clip_initial_guess inverted integer bounds and ultra-narrow float bounds
    narrow_specs = (
        ParameterSpec("int_narrow", (0.0, 10.0), integrality=True),
        ParameterSpec("float_narrow", (0.0, 10.0)),
    )
    narrow_clipped = clip_initial_guess(
        {"int_narrow": 1.7, "float_narrow": 1.0},
        {"int_narrow": (1.6, 1.8), "float_narrow": (1.0, 1.0 + 1e-16)},
        narrow_specs,
    )
    assert narrow_clipped["int_narrow"] == 2.0
    assert math.isfinite(narrow_clipped["float_narrow"])

    # numeric_continuous_ppf endpoint/degenerate residual branches
    assert numeric_continuous_ppf(lambda _val: 1.0, 0.0, 1.0, np.array([0.5]))[0] == 0.0
    assert numeric_continuous_ppf(lambda _val: 0.0, 0.0, 1.0, np.array([0.5]))[0] == 1.0
    assert numeric_continuous_ppf(lambda _val: 1.0, 0.0, math.inf, np.array([0.5]))[0] == 0.0
    assert numeric_continuous_ppf(lambda _val: 0.0, 0.0, math.inf, np.array([0.5]))[0] > 1e100
    assert numeric_continuous_ppf(lambda _val: 0.0, -math.inf, 0.0, np.array([0.5]))[0] == 0.0
    assert numeric_continuous_ppf(lambda _val: 1.0, -math.inf, 0.0, np.array([0.5]))[0] < -1e100
    assert numeric_continuous_ppf(lambda _val: 0.5, -math.inf, math.inf, np.array([0.5]))[0] == 0.0
    assert numeric_continuous_ppf(lambda _val: 0.0, -math.inf, math.inf, np.array([0.5]))[0] > 1e100
    assert (
        numeric_continuous_ppf(lambda _val: 1.0, -math.inf, math.inf, np.array([0.5]))[0] < -1e100
    )

    # Truncated Weibull degenerate right-truncation denominator and left-below-support vector
    tw_right = TRUNCATED_WEIBULL_FAMILIES["weibull_2p_right_trunc"]
    assert tw_right.logpdf(0.5, 50.0, 1e-12, loc=0.0, scale=100.0) == -math.inf
    assert math.isnan(tw_right.cdf(0.5, 50.0, 1e-12, loc=0.0, scale=100.0))
    tw_left = TRUNCATED_WEIBULL_FAMILIES["weibull_2p_left_trunc"]
    assert np.all(tw_left.cdf(np.array([0.1, 0.5]), 2.0, 2.0, loc=0.0, scale=3.0) == 0.0)
