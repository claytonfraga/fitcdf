"""Tests for native estimators, fit validation, diagnostics, ranking, selection, and comparison."""

from __future__ import annotations

import json
import math
import multiprocessing
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fitcdf.acceleration import (
    AUTO_GPU_THRESHOLD,
    compute_gpu_distances,
    detect_acceleration_without_cuda_init,
    select_backend,
)
from fitcdf.comparison import (
    MAX_TIMEOUT_SECONDS,
    _terminate_process,
    compare_distributions,
    resolve_timeout,
    resolve_workers,
)
from fitcdf.diagnostics import (
    compute_ks_analysis,
    evaluate_diagnostics,
    freeze_distribution,
)
from fitcdf.distributions import get_distribution
from fitcdf.estimators import fit_family, mean_log_spacings, prepare_bounds
from fitcdf.fit_validation import describe_support, evaluate_constraints
from fitcdf.inference import (
    estimate_parameters,
    evaluate_model_adequacy,
    predict_quantiles,
)
from fitcdf.model_selection import (
    evaluate_alternatives,
    normalize_policy,
    parse_tolerances,
)
from fitcdf.observability import ExecutionAudit
from fitcdf.ranking import calculate_criteria, rank_fits
from fitcdf.semantics import (
    describe_model_metrics,
    describe_model_parameters,
    get_parameter_meaning,
)
from fitcdf.uncertainty import resample_parameter_uncertainty


def test_all_five_estimation_methods_and_method_all_on_normal() -> None:
    """All five continuous estimators and method='all' must recover Normal parameters."""
    rng = np.random.default_rng(202601)
    sample = rng.normal(loc=10.0, scale=2.5, size=250)

    for method_name in ("mle", "moments", "quantiles", "distance", "spacings"):
        result = fit_family("norm", sample, method=method_name, seed=77, budget=2500)
        assert result["status"] == "fitted"
        assert result["eligible"] is True
        assert math.isclose(result["parameters"]["loc"], 10.0, abs_tol=0.6)
        assert math.isclose(result["parameters"]["scale"], 2.5, abs_tol=0.6)
        if method_name == "mle":
            assert result["analytical"] is True
            assert result["evaluations"] == 0
            assert result["aic"] is not None
        else:
            assert result["aic"] is None
            assert result["criterion_value"] is not None

    comparison = compare_distributions(
        sample,
        data_type="continuous",
        families=["norm", "laplace"],
        method="all",
        workers=1,
        budget=1800,
    )
    ranking_methods = {group["method"] for group in comparison["rankings"]}
    assert ranking_methods == {"mle", "moments", "quantiles", "distance", "spacings"}
    for group in comparison["rankings"]:
        assert group["fits"]
        assert group["fits"][0]["family"] == "norm"


def test_analytical_and_numerical_mle_across_continuous_and_discrete_families() -> None:
    """Closed-form MLE families set analytical=True; numerical families converge accurately."""
    rng = np.random.default_rng(202602)

    # Analytical continuous families
    expon_sample = rng.exponential(scale=3.0, size=220)
    expon_fit = fit_family("expon", expon_sample, method="mle")
    assert expon_fit["analytical"] is True
    assert math.isclose(expon_fit["parameters"]["scale"], 3.0, abs_tol=0.6)

    # Also exercise fixed-loc / fixed-scale analytical branches
    norm_sample = rng.normal(loc=0.0, scale=2.0, size=180)
    norm_fixed_loc = fit_family("norm", norm_sample, bounds={"loc": (0.0, 0.0)})
    assert norm_fixed_loc["analytical"] is True
    norm_fixed_scale = fit_family("norm", norm_sample, bounds={"scale": (2.0, 2.0)})
    assert norm_fixed_scale["analytical"] is True
    norm_all_fixed = fit_family(
        "norm", norm_sample, bounds={"loc": (0.0, 0.0), "scale": (2.0, 2.0)}
    )
    assert norm_all_fixed["analytical"] is True
    assert norm_all_fixed["free_parameter_count"] == 0

    expon_free_loc = fit_family("expon", expon_sample + 5.0, bounds={"loc": (0.0, 10.0)})
    assert expon_free_loc["analytical"] is True

    uniform_sample = rng.uniform(low=2.0, high=8.0, size=250)
    uniform_fit = fit_family("uniform", uniform_sample, bounds={"loc": (0.0, 10.0)})
    assert uniform_fit["analytical"] is True
    assert math.isclose(uniform_fit["parameters"]["loc"], 2.0, abs_tol=0.15)
    assert math.isclose(uniform_fit["parameters"]["scale"], 6.0, abs_tol=0.2)
    uniform_fixed_loc = fit_family("uniform", rng.uniform(0.0, 5.0, size=120))
    assert uniform_fixed_loc["analytical"] is True

    laplace_sample = rng.laplace(loc=-3.0, scale=1.5, size=250)
    laplace_fit = fit_family("laplace", laplace_sample)
    assert laplace_fit["analytical"] is True
    assert math.isclose(laplace_fit["parameters"]["loc"], -3.0, abs_tol=0.35)
    assert math.isclose(laplace_fit["parameters"]["scale"], 1.5, abs_tol=0.35)

    lognorm_sample = rng.lognormal(mean=0.5, sigma=0.4, size=200)
    lognorm_fit = fit_family("lognorm", lognorm_sample)
    assert lognorm_fit["analytical"] is True

    rayleigh_sample = rng.rayleigh(scale=2.2, size=200)
    rayleigh_fit = fit_family("rayleigh", rayleigh_sample)
    assert rayleigh_fit["analytical"] is True
    assert math.isclose(rayleigh_fit["parameters"]["scale"], 2.2, abs_tol=0.3)

    halfnorm_sample = np.abs(rng.normal(loc=0.0, scale=1.8, size=200))
    halfnorm_fit = fit_family("halfnorm", halfnorm_sample)
    assert halfnorm_fit["analytical"] is True
    assert math.isclose(halfnorm_fit["parameters"]["scale"], 1.8, abs_tol=0.3)

    # Numerical continuous families (gamma, weibull_min, 3p left-truncated weibull)
    gamma_sample = rng.gamma(shape=3.5, scale=2.0, size=250)
    gamma_fit = fit_family("gamma", gamma_sample, budget=3000)
    assert gamma_fit["status"] == "fitted"
    assert gamma_fit["analytical"] is False
    assert math.isclose(gamma_fit["parameters"]["a"], 3.5, abs_tol=0.9)
    assert math.isclose(gamma_fit["parameters"]["scale"], 2.0, abs_tol=0.6)

    weibull_sample = 4.0 * rng.weibull(a=2.5, size=250)
    weibull_fit = fit_family("weibull_min", weibull_sample, budget=3000)
    assert weibull_fit["status"] == "fitted"
    assert math.isclose(weibull_fit["parameters"]["c"], 2.5, abs_tol=0.5)
    assert math.isclose(weibull_fit["parameters"]["scale"], 4.0, abs_tol=0.5)

    trunc3_fit = fit_family("weibull_3p_left_trunc", weibull_sample + 2.0, budget=2500)
    assert trunc3_fit["status"] in {"fitted", "failed"}
    assert "trunc_left" in trunc3_fit["parameter_bounds"]

    # Analytical discrete families
    poisson_sample = rng.poisson(lam=4.5, size=250).astype(float)
    poisson_fit = fit_family("poisson", poisson_sample)
    assert poisson_fit["analytical"] is True
    assert math.isclose(poisson_fit["parameters"]["mu"], 4.5, abs_tol=0.5)

    geom_sample = rng.geometric(p=0.35, size=250).astype(float)
    geom_fit = fit_family("geom", geom_sample)
    assert geom_fit["analytical"] is True
    assert math.isclose(geom_fit["parameters"]["p"], 0.35, abs_tol=0.08)

    planck_model = get_distribution("planck")
    planck_sample = planck_model.rvs(lambda_=0.55, loc=0.0, size=200, random_state=2026)
    planck_fit = fit_family("planck", planck_sample)
    assert planck_fit["analytical"] is True
    assert math.isclose(planck_fit["parameters"]["lambda_"], 0.55, abs_tol=0.15)

    randint_sample = rng.integers(3, 11, size=220).astype(float)
    randint_fit = fit_family("randint", randint_sample)
    assert randint_fit["analytical"] is True
    assert randint_fit["parameters"]["low"] == 3.0
    assert randint_fit["parameters"]["high"] == 11.0

    # Numerical discrete families (binom, nbinom, hypergeom, betabinom)
    binom_sample = rng.binomial(n=12, p=0.45, size=240).astype(float)
    binom_fit = fit_family("binom", binom_sample, budget=1500)
    assert binom_fit["status"] == "fitted"
    assert binom_fit["parameters"]["n"] >= float(np.max(binom_sample))

    nbinom_sample = rng.negative_binomial(n=5, p=0.5, size=240).astype(float)
    nbinom_fit = fit_family("nbinom", nbinom_sample, budget=2500)
    assert nbinom_fit["status"] == "fitted"
    assert nbinom_fit["parameters"]["n"] > 0.0

    hypergeom_sample = rng.hypergeometric(ngood=12, nbad=13, nsample=10, size=240).astype(float)
    hypergeom_fit = fit_family("hypergeom", hypergeom_sample, budget=2000)
    assert hypergeom_fit["status"] == "fitted"

    betabinom_model = get_distribution("betabinom")
    bb_sample = betabinom_model.rvs(n=8.0, a=2.0, b=3.0, loc=0.0, size=180, random_state=2026)
    bb_fit = fit_family("betabinom", bb_sample, budget=1200)
    assert bb_fit["status"] in {"fitted", "failed"}
    assert bb_fit["evaluations"] > 0


def test_spacings_incompatibilities_and_mean_log_spacings_edges() -> None:
    """Spacings rejects discrete models and tied continuous data cleanly."""
    assert mean_log_spacings(np.array([])) == -math.inf
    assert mean_log_spacings(np.array([0.2, math.nan, 0.8])) == -math.inf
    assert mean_log_spacings(np.array([0.2, 0.2, 0.8])) == -math.inf
    assert math.isfinite(mean_log_spacings(np.array([0.25, 0.5, 0.75])))

    discrete_attempt = fit_family("poisson", [0.0, 1.0, 2.0, 3.0, 4.0], method="spacings")
    assert discrete_attempt["status"] == "incompatible"
    assert discrete_attempt["decision_criteria"][0]["code"] == "spacings_continuous_only"

    tied_continuous = fit_family("norm", [1.0, 1.0, 2.0, 3.0, 4.0], method="spacings")
    assert tied_continuous["status"] == "incompatible"
    assert tied_continuous["decision_criteria"][0]["code"] == "spacings_no_ties"

    unavailable_discrete = fit_family("poisson", [0.0, 1.0, 2.0, 3.0], method="moments")
    assert unavailable_discrete["status"] == "method_unavailable"


def test_spec_009_pn03_fractional_sample_marks_discrete_incompatible() -> None:
    """Fractional samples must mark discrete families incompatible with code integer_support."""
    fractional_sample = [1.25, 2.5, 3.75, 4.1, 5.9, 6.2]

    direct_fit = fit_family("poisson", fractional_sample, method="mle")
    assert direct_fit["status"] == "incompatible"
    assert direct_fit["decision_criteria"][0]["code"] == "integer_support"
    assert direct_fit["decision_criteria"][0]["fractional_observations"] == 6

    comp_both = compare_distributions(
        fractional_sample,
        data_type="both",
        families=["norm", "poisson", "bernoulli"],
        workers=1,
    )
    discrete_attempts = [item for item in comp_both["attempts"] if item["data_type"] == "discrete"]
    assert len(discrete_attempts) == 2
    for attempt in discrete_attempts:
        assert attempt["status"] == "incompatible"
        assert attempt["decision_criteria"][0]["code"] == "integer_support"

    comp_discrete = compare_distributions(
        fractional_sample,
        data_type="discrete",
        families=["poisson", "geom"],
        workers=2,
    )
    for attempt in comp_discrete["attempts"]:
        assert attempt["status"] == "incompatible"
        assert attempt["decision_criteria"][0]["code"] == "integer_support"


def test_fit_validation_support_constraints_and_symmetric_loc_bounds() -> None:
    """Verify describe_support, evaluate_constraints alerts, and cosine/anglit free loc."""
    sample = np.linspace(-2.0, 2.0, 50)
    for symmetric_family in ("cosine", "anglit"):
        dist = get_distribution(symmetric_family)
        bounds = prepare_bounds(dist, sample)
        assert bounds["loc"][0] < bounds["loc"][1]

    # describe_support across unbounded, fixed, estimated, indeterminate, truncated, fallback
    norm_dist = get_distribution("norm")
    norm_support = describe_support(
        norm_dist, {"loc": 0.0, "scale": 1.0}, {"loc": (-5.0, 5.0), "scale": (0.1, 5.0)}
    )
    assert norm_support["lower"]["nature"] == "unbounded"
    assert norm_support["upper"]["nature"] == "unbounded"

    expon_dist = get_distribution("expon")
    expon_fixed = describe_support(
        expon_dist, {"loc": 0.0, "scale": 2.0}, {"loc": (0.0, 0.0), "scale": (0.1, 10.0)}
    )
    assert expon_fixed["lower"]["nature"] == "fixed"
    assert expon_fixed["upper"]["nature"] == "unbounded"

    uniform_dist = get_distribution("uniform")
    uniform_estimated = describe_support(
        uniform_dist, {"loc": 1.0, "scale": 4.0}, {"loc": (0.0, 5.0), "scale": (0.5, 10.0)}
    )
    assert uniform_estimated["lower"]["nature"] == "estimated"
    assert uniform_estimated["upper"]["nature"] == "estimated"

    genpareto_dist = get_distribution("genpareto")
    gpd_indeterminate = describe_support(
        genpareto_dist,
        {"c": -0.5, "loc": 0.0, "scale": 1.0},
        {"c": (-2.0, 2.0), "loc": (0.0, 0.0), "scale": (1.0, 1.0)},
    )
    assert gpd_indeterminate["upper"]["nature"] == "indeterminate"

    tw_left = get_distribution("weibull_3p_left_trunc")
    tw_left_support = describe_support(
        tw_left,
        {"c": 2.0, "trunc_left": 1.0, "loc": 0.5, "scale": 2.0},
        {"c": (0.1, 5.0), "trunc_left": (0.5, 1.5), "loc": (0.0, 1.0), "scale": (0.1, 5.0)},
    )
    assert tw_left_support["lower"]["nature"] == "estimated"
    assert tw_left_support["upper"]["nature"] == "unbounded"

    tw_right = get_distribution("weibull_2p_right_trunc")
    tw_right_support = describe_support(
        tw_right,
        {"c": 2.0, "trunc_right": 5.0, "loc": 0.0, "scale": 2.0},
        {"c": (0.1, 5.0), "trunc_right": (4.0, 8.0), "loc": (0.0, 0.0), "scale": (0.1, 5.0)},
    )
    assert tw_right_support["lower"]["nature"] == "fixed"
    assert tw_right_support["upper"]["nature"] == "estimated"

    class StandardSupportOnly:
        standard_support = (0.0, math.inf)

    fallback_support = describe_support(
        StandardSupportOnly(),
        {"loc": 2.0, "scale": 3.0},
        {"loc": (2.0, 2.0), "scale": (3.0, 3.0)},
    )
    assert fallback_support["lower"]["value"] == 2.0
    assert fallback_support["upper"]["nature"] == "unbounded"

    with pytest.raises(AttributeError, match="support"):
        describe_support(object(), {"loc": 0.0}, {"loc": (0.0, 0.0)})

    # Trigger parameter_bounds and domain_support warnings
    uniform_sample = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    uniform_params = {"loc": 1.0, "scale": 4.0}
    uniform_bounds = {"loc": (1.0, 5.0), "scale": (0.5, 4.0)}
    uniform_logp = uniform_dist.logpdf(uniform_sample, **uniform_params)
    criteria_list, _sup = evaluate_constraints(
        uniform_dist, uniform_sample, uniform_params, uniform_bounds, "continuous", uniform_logp
    )
    codes = {item["code"] for item in criteria_list}
    assert "parameter_bounds" in codes
    assert "domain_support" in codes

    # Trigger singular_density blocking error via gamma shape < 1 near boundary
    gamma_dist = get_distribution("gamma")
    singular_sample = np.array([1e-12, 0.2, 0.8, 1.5, 2.4])
    singular_params = {"a": 0.1, "loc": 0.0, "scale": 1.0}
    singular_bounds = {"a": (0.01, 10.0), "loc": (0.0, 0.0), "scale": (0.1, 10.0)}
    singular_logp = gamma_dist.logpdf(singular_sample, **singular_params)
    singular_criteria, _sup2 = evaluate_constraints(
        gamma_dist, singular_sample, singular_params, singular_bounds, "continuous", singular_logp
    )
    assert any(
        item["code"] == "singular_density" and item["blocking"] for item in singular_criteria
    )

    # Trigger crystalball tail_information alert when transition lies outside sample range
    cb_dist = get_distribution("crystalball")
    cb_sample = np.linspace(0.0, 2.0, 30)
    cb_params = {"beta": 5.0, "m": 3.0, "loc": 1.0, "scale": 1.0}
    cb_bounds = {
        "beta": (0.1, 10.0),
        "m": (1.1, 10.0),
        "loc": (-5.0, 5.0),
        "scale": (0.1, 5.0),
    }
    cb_logp = cb_dist.logpdf(cb_sample, **cb_params)
    cb_criteria, _sup3 = evaluate_constraints(
        cb_dist, cb_sample, cb_params, cb_bounds, "continuous", cb_logp
    )
    assert any(item["code"] == "tail_information" for item in cb_criteria)


def test_diagnostics_deduplication_bootstrap_and_acceleration() -> None:
    """Exercise diagnostics deduplication, KS/CvM/AD/chi2, bootstrap calibration, and backend."""
    rng = np.random.default_rng(202603)
    cont_sample = rng.normal(loc=5.0, scale=1.5, size=80)
    stage_events: list[dict[str, Any]] = []

    def norm_refitter(synthetic_sample: np.ndarray, seed: int) -> dict[str, Any]:
        del seed
        return {
            "status": "fitted",
            "eligible": True,
            "parameters": {
                "loc": float(np.mean(synthetic_sample)),
                "scale": float(np.std(synthetic_sample, ddof=0)),
            },
        }

    diag = evaluate_diagnostics(
        "norm",
        {"loc": float(np.mean(cont_sample)), "scale": float(np.std(cont_sample, ddof=0))},
        cont_sample,
        "continuous",
        gof_replicates=10,
        seed=101,
        accelerator="cpu",
        fit_callable=norm_refitter,
        free_parameter_count=2,
        progress_callback=stage_events.append,
    )
    assert diag["ties"] == 0
    assert diag["execution"]["unique_values"] == 80
    assert diag["ks"]["statistic"] < 0.2
    assert diag["cvm"]["statistic"] is not None
    assert diag["ad"]["statistic"] is not None
    assert diag["chi_square"]["bins"] >= 2
    assert diag["bootstrap"]["valid_replicates"] == 10
    assert diag["ks"]["p_value"] is not None
    assert 0.0 < diag["ks"]["p_value"] <= 1.0
    assert "monte_carlo_se" in diag["ks"]
    assert stage_events

    # Continuous ties withhold bootstrap calibrated p-values
    tied_sample = np.concatenate([cont_sample[:40], cont_sample[:40]])
    tied_diag = evaluate_diagnostics(
        "norm",
        {"loc": 5.0, "scale": 1.5},
        tied_sample,
        "continuous",
        gof_replicates=5,
        seed=102,
        fit_callable=lambda synth: {
            "parameters": {"loc": float(np.mean(synth)), "scale": float(np.std(synth))}
        },
    )
    assert tied_diag["ties"] == 40
    assert tied_diag["execution"]["unique_values"] == 40
    assert tied_diag["ks"]["p_value"] is None
    assert "Ties are present" in tied_diag["warning"]

    # Discrete diagnostics with bootstrap
    poisson_sample = rng.poisson(lam=4.0, size=60).astype(float)
    disc_diag = evaluate_diagnostics(
        "poisson",
        {"mu": float(np.mean(poisson_sample)), "loc": 0.0},
        poisson_sample,
        "discrete",
        gof_replicates=6,
        seed=103,
        fit_callable=lambda synth, rep_seed: {
            "status": "fitted",
            "parameters": {"mu": max(float(np.mean(synth)), 0.1), "loc": 0.0},
        },
    )
    assert disc_diag["cvm"]["statistic"] is None
    assert disc_diag["ad"]["statistic"] is None
    assert disc_diag["ks"]["p_value"] is not None

    # Failed bootstrap replicates are never silently discarded
    failing_diag = evaluate_diagnostics(
        "norm",
        {"loc": 5.0, "scale": 1.5},
        cont_sample[:12],
        "continuous",
        gof_replicates=3,
        seed=104,
        fit_callable=lambda synth: {"status": "failed"},
    )
    assert failing_diag["bootstrap"]["failed_replicates"] == 3
    assert failing_diag["ks"]["p_value"] is None

    # compute_ks_analysis sorting, NaN handling, and error validations
    unsorted_ks = compute_ks_analysis(np.array([3.0, 1.0, 2.0]), np.array([0.9, 0.2, 0.5]))
    assert unsorted_ks["statistic"] is not None
    nan_ks = compute_ks_analysis(np.array([1.0, 2.0]), np.array([0.2, math.nan]))
    assert nan_ks["statistic"] is None
    with pytest.raises(ValueError, match="sorted_sample"):
        compute_ks_analysis(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="cdf_values"):
        compute_ks_analysis(np.array([1.0, 2.0]), np.array([0.5]))
    with pytest.raises(ValueError, match="left_cdf_values"):
        compute_ks_analysis(
            np.array([1.0, 2.0]), np.array([0.3, 0.7]), left_cdf_values=np.array([0.1])
        )

    # freeze_distribution for poisson_binomial variants and validation errors
    pb_frozen_p = freeze_distribution("poisson_binomial", {"p": [0.3, 0.7], "loc": 0.0})
    assert pb_frozen_p.support() == (0.0, 2.0)
    pb_frozen_probs = freeze_distribution(
        "poisson_binomial", {"probabilities": [0.3, 0.7], "loc": 0.0}
    )
    assert pb_frozen_probs.support() == (0.0, 2.0)
    with pytest.raises(ValueError, match="probabilities"):
        freeze_distribution("poisson_binomial", {"loc": 0.0})

    with pytest.raises(ValueError, match="data_type"):
        evaluate_diagnostics("norm", {"loc": 0.0, "scale": 1.0}, [1.0, 2.0], "bad")
    with pytest.raises(ValueError, match="accelerator"):
        evaluate_diagnostics(
            "norm", {"loc": 0.0, "scale": 1.0}, [1.0, 2.0], "continuous", accelerator="tpu"
        )
    with pytest.raises(ValueError, match="gof_replicates"):
        evaluate_diagnostics(
            "norm", {"loc": 0.0, "scale": 1.0}, [1.0, 2.0], "continuous", gof_replicates=-1
        )
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_diagnostics("norm", {"loc": 0.0, "scale": 1.0}, [], "continuous")
    with pytest.raises(ValueError, match="finite"):
        evaluate_diagnostics("norm", {"loc": 0.0, "scale": 1.0}, [1.0, math.nan], "continuous")

    # Acceleration probes and backend selection
    probe = detect_acceleration_without_cuda_init()
    assert probe["cuda_initialized"] is False
    assert probe["fitting"] == "cpu"
    assert isinstance(probe["gpu_detected"], bool)

    cpu_sel = select_backend(100, "cpu")
    assert cpu_sel["backend"] == "cpu"
    auto_small = select_backend(AUTO_GPU_THRESHOLD - 1, "auto")
    assert auto_small["backend"] == "cpu"
    gpu_sel = select_backend(100, "gpu")
    assert gpu_sel["backend"] in {"cpu", "gpu"}

    with pytest.raises(ValueError, match="positive integer"):
        select_backend(0, "auto")
    with pytest.raises(ValueError, match="Accelerator"):
        select_backend(10, "invalid")
    with pytest.raises(ValueError, match="non-empty one-dimensional"):
        compute_gpu_distances([], [], [])
    with pytest.raises(ValueError, match="same length"):
        compute_gpu_distances([0.5], [math.log(0.5), math.log(0.5)], [math.log(0.5)])
    with pytest.raises(ValueError, match="within \\[0, 1\\]"):
        compute_gpu_distances([1.5], [-0.1], [-0.1])
    with pytest.raises(ValueError, match="non-positive"):
        compute_gpu_distances([0.5], [0.5], [-0.5])


def test_ranking_model_selection_and_semantics() -> None:
    """Exercise criteria, Akaike weights, alternative selection policy, and semantics helpers."""
    criteria_regular = calculate_criteria(-100.0, 2, 50)
    assert math.isclose(criteria_regular["aic"], 204.0)
    assert (
        criteria_regular["aicc"] is not None and criteria_regular["aicc"] > criteria_regular["aic"]
    )
    assert math.isclose(criteria_regular["bic"], 2 * math.log(50) + 200.0)

    criteria_tiny = calculate_criteria(-5.0, 2, 3)
    assert criteria_tiny["aicc"] is None

    ranked = rank_fits(
        [
            {"family": "gamma", "status": "fitted", "eligible": True, "aic": 102.0},
            {"family": "norm", "status": "fitted", "eligible": True, "aic": 100.0},
            {"family": "failed_fam", "status": "failed", "eligible": False, "aic": 50.0},
        ],
        "aic",
    )
    assert [item["family"] for item in ranked] == ["norm", "gamma"]
    assert ranked[0]["delta"] == 0.0
    assert math.isclose(sum(item["akaike_weight"] for item in ranked), 1.0, abs_tol=1e-12)
    assert rank_fits([], "aic") == []

    # Model selection: winner, operational alternative, and excluded candidate
    group = {
        "method": "mle",
        "data_type": "continuous",
        "criterion": "aic",
        "fits": [
            {
                "family": "gamma",
                "aic": 100.0,
                "duration_seconds": 0.50,
                "evaluations": 120,
                "free_parameter_count": 2,
                "diagnostics": {"ks": {"statistic": 0.040}},
            },
            {
                "family": "norm",
                "aic": 101.0,
                "duration_seconds": 0.05,
                "evaluations": 0,
                "free_parameter_count": 2,
                "diagnostics": {"ks": {"statistic": 0.045}},
            },
            {
                "family": "burr12",
                "aic": 108.0,
                "duration_seconds": 0.80,
                "evaluations": 400,
                "free_parameter_count": 4,
                "diagnostics": {"ks": {"statistic": 0.090}},
            },
        ],
    }
    selection = evaluate_alternatives(group, tolerances={"aic": 2.0}, ks_tolerance=0.01)
    assert selection["winner"] == "gamma"
    assert selection["alternatives"] == ["norm"]
    roles = {item["family"]: item["role"] for item in selection["evaluated_candidates"]}
    assert roles == {"gamma": "winner", "norm": "alternative", "burr12": "excluded"}

    no_tol_group = {**group, "criterion": "bic"}
    no_tol_selection = evaluate_alternatives(no_tol_group)
    assert no_tol_selection["alternatives"] == []

    parsed = parse_tolerances(["aic=3.5", "bic=4.0"])
    assert parsed == {"aic": 3.5, "bic": 4.0}
    with pytest.raises(ValueError, match="CRITERION=VALUE"):
        parse_tolerances(["aic=2.0", "aic=3.0"])
    with pytest.raises(ValueError, match="mapping"):
        normalize_policy(["aic=2.0"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="known criteria"):
        normalize_policy({"unknown": 1.0})
    with pytest.raises(ValueError, match="KS tolerance"):
        normalize_policy(ks_tolerance=1.5)

    # Semantics
    assert "Mean" in get_parameter_meaning("loc", "norm")
    assert "Horizontal location" in get_parameter_meaning("loc", "unknown_family")
    assert "without an explicitly cataloged" in get_parameter_meaning("mystery_param", "norm")
    param_desc = describe_model_parameters(
        {"loc": 0.0, "scale": 2.0},
        {"loc": (0.0, 0.0), "scale": (0.1, 10.0)},
        "expon",
    )
    assert param_desc[0]["fixed"] is True and param_desc[0]["status"] == "fixed"
    assert param_desc[1]["fixed"] is False and param_desc[1]["status"] == "free"
    metric_desc = describe_model_metrics(
        {
            "log_likelihood": -10.0,
            "free_parameter_count": 2,
            "aic": 24.0,
            "diagnostics": {"ks": {"statistic": 0.05}},
        },
        {"delta": 0.0, "akaike_weight": 0.7},
    )
    assert any(item["key"] == "akaike_weight" and item["value"] == 0.7 for item in metric_desc)


def test_comparison_parallel_timeout_poisson_binomial_and_audit(tmp_path: Path) -> None:
    """Exercise multiprocessing workers, timeout ceiling, short timeout, exclude, and audit."""
    assert resolve_timeout(None) == MAX_TIMEOUT_SECONDS
    assert resolve_timeout(1200.0) == MAX_TIMEOUT_SECONDS
    assert resolve_timeout(15.0) == 15.0
    with pytest.raises(ValueError, match="Timeout"):
        resolve_timeout(0.0)
    with pytest.raises(ValueError, match="Timeout"):
        resolve_timeout(True)

    assert 1 <= resolve_workers(None) <= 8
    assert resolve_workers(2) == 2
    with pytest.raises(ValueError, match="Workers"):
        resolve_workers(0)
    with pytest.raises(ValueError, match="Workers"):
        resolve_workers(99)

    rng = np.random.default_rng(202604)
    sample = rng.normal(loc=4.0, scale=1.2, size=120).tolist()
    audit_path = tmp_path / "execution_audit.jsonl"
    progress_calls: list[tuple[int, int, str]] = []
    substages: list[dict[str, Any]] = []

    with ExecutionAudit(audit_path) as audit:
        parallel_comp = compare_distributions(
            sample,
            data_type="continuous",
            families=["norm", "laplace", "gamma", "cauchy"],
            exclude=["cauchy"],
            bounds={"norm": {"loc": (-10.0, 10.0)}},
            workers=2,
            timeout=30.0,
            record_event=audit.record,
            execution_context={"column": "synthetic_signal"},
            progress=lambda done, total, item: progress_calls.append((done, total, item["family"])),
            substage_progress=substages.append,
        )
        audit.record("timeout", family="demo")
        audit.close()

    assert parallel_comp["configuration"]["execution"]["mode"] == "multiprocessing"
    assert parallel_comp["summary"]["selected"] == 3
    assert len(progress_calls) == 3
    assert substages
    audit_lines = [
        json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line
    ]
    event_names = {entry["event"] for entry in audit_lines}
    assert {
        "execution_start",
        "attempt_start",
        "attempt_end",
        "model_selection",
        "timeout",
    } <= event_names

    # Trigger a real per-attempt timeout with a tiny timeout on a heavy numerical family
    timeout_comp = compare_distributions(
        rng.normal(loc=0.0, scale=1.0, size=400).tolist(),
        data_type="continuous",
        families=["skewnorm"],
        workers=1,
        timeout=1e-6,
        budget=6000,
    )
    assert timeout_comp["attempts"][0]["status"] == "timed_out"
    assert timeout_comp["attempts"][0]["eligible"] is False

    # Poisson-binomial integration inside compare_distributions (known probabilities + no config)
    counts = [0.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 1.0, 2.0, 3.0]
    pb_known = compare_distributions(
        counts,
        data_type="discrete",
        families=["poisson_binomial"],
        poisson_binomial_probabilities=[0.2, 0.5, 0.8],
        workers=1,
        gof_replicates=3,
    )
    assert pb_known["attempts"][0]["status"] == "fitted"
    assert pb_known["attempts"][0]["analytical"] is True

    pb_unconfigured = compare_distributions(
        counts,
        data_type="discrete",
        families=["poisson_binomial"],
        workers=1,
    )
    assert pb_unconfigured["attempts"][0]["status"] == "unavailable"

    # Validation error paths in compare_distributions
    with pytest.raises(ValueError, match="families"):
        compare_distributions(sample, families="norm")
    with pytest.raises(ValueError, match="exclude"):
        compare_distributions(sample, exclude="norm")
    with pytest.raises(ValueError, match="finite numbers"):
        compare_distributions(["bad", "values"])
    with pytest.raises(ValueError, match="at least two"):
        compare_distributions([1.0])
    with pytest.raises(ValueError, match="constant"):
        compare_distributions([5.0, 5.0, 5.0])
    with pytest.raises(ValueError, match="data_type"):
        compare_distributions(sample, data_type="other")
    with pytest.raises(ValueError, match="Unknown estimation method"):
        compare_distributions(sample, method="bad_method")
    with pytest.raises(ValueError, match="criterion"):
        compare_distributions(sample, criterion="bad_crit")
    with pytest.raises(ValueError, match="accelerator"):
        compare_distributions(sample, accelerator="bad_acc")
    with pytest.raises(ValueError, match="budget"):
        compare_distributions(sample, budget=10)
    with pytest.raises(ValueError, match="seed"):
        compare_distributions(sample, seed=-5)
    with pytest.raises(ValueError, match="gof_replicates"):
        compare_distributions(sample, gof_replicates=-2)
    with pytest.raises(ValueError, match="Unknown distribution families"):
        compare_distributions(sample, families=["totally_fake"])
    with pytest.raises(ValueError, match="map parameter names"):
        compare_distributions(sample, bounds={"norm": "bad"})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="ascending order"):
        compare_distributions(sample, bounds={"norm": {"loc": (5.0, 1.0)}})
    with pytest.raises(ValueError, match="No distribution families selected"):
        compare_distributions(sample, data_type="discrete", families=["norm"])


def test_inference_and_uncertainty_modules() -> None:
    """Exercise analytic inference, adequacy, quantile prediction, and bootstrap uncertainty."""
    positive_obs = [1.2, 2.3, 3.1, 4.4, 5.0, 6.2, 7.8, 9.1, 10.5, 12.0]

    for family_name, criterion_name in (
        ("normal", "likelihood"),
        ("exponential", "likelihood"),
        ("lognormal", "likelihood"),
        ("lognormal", "moments"),
    ):
        fitted = estimate_parameters(positive_obs, family_name, criterion_name)
        assert fitted.to_dict()["family"] == family_name
        adequacy = evaluate_model_adequacy(positive_obs, fitted)
        assert 0.0 <= adequacy["kolmogorov_distance"] <= 1.0
        assert adequacy["p_value"] is None
        quantiles = predict_quantiles(fitted, [0.25, 0.5, 0.75])
        assert quantiles["0.25"] < quantiles["0.5"] < quantiles["0.75"]

    with pytest.raises(ValueError, match="at least two"):
        estimate_parameters([1.0], "normal")
    with pytest.raises(ValueError, match="strictly positive"):
        estimate_parameters([-1.0, 2.0, 3.0], "exponential")
    with pytest.raises(ValueError, match="likelihood and moments"):
        estimate_parameters(positive_obs, "normal", "bad")
    with pytest.raises(ValueError, match="positive sample variance"):
        estimate_parameters([3.0, 3.0, 3.0], "normal")
    with pytest.raises(ValueError, match="Unsupported distribution family"):
        estimate_parameters(positive_obs, "weibull")
    with pytest.raises(ValueError, match="strictly between zero and one"):
        predict_quantiles(estimate_parameters(positive_obs, "normal"), [0.0, 0.5])

    boot_one = resample_parameter_uncertainty(positive_obs, "normal", "likelihood", 25, seed=99)
    boot_two = resample_parameter_uncertainty(positive_obs, "normal", "likelihood", 25, seed=99)
    assert boot_one == boot_two
    assert boot_one["valid_repetitions"] == 25
    assert boot_one["intervals"]["location"][0] < boot_one["intervals"]["location"][1]
    with pytest.raises(ValueError, match="at least 20"):
        resample_parameter_uncertainty(positive_obs, "normal", "likelihood", 5, seed=99)

    # Sparse outlier sample causes some constant bootstrap resamples -> failed_repetitions > 0
    sparse_sample = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0]
    boot_partial = resample_parameter_uncertainty(sparse_sample, "normal", "likelihood", 30, seed=7)
    assert boot_partial["failed_repetitions"] > 0
    assert boot_partial["valid_repetitions"] + boot_partial["failed_repetitions"] == 30


def test_estimators_validation_fallbacks_non_mle_4p_and_discrete_edge_branches() -> None:
    """Cover fit_family validations, prepare_bounds errors, analytical fallbacks, and 4P non-MLE."""
    sample = np.linspace(1.0, 10.0, 40)

    # fit_family argument validation errors
    with pytest.raises(ValueError, match="Unknown estimation method"):
        fit_family("norm", sample, method="invalid_method")
    with pytest.raises(ValueError, match="accelerator"):
        fit_family("norm", sample, accelerator="tpu")
    with pytest.raises(ValueError, match="budget"):
        fit_family("norm", sample, budget=0)
    with pytest.raises(ValueError, match="seed"):
        fit_family("norm", sample, seed=-1)
    with pytest.raises(ValueError, match="gof_replicates"):
        fit_family("norm", sample, gof_replicates=-1)
    with pytest.raises(ValueError, match="at least two finite"):
        fit_family("norm", [1.0])

    # prepare_bounds validation and domain edge cases
    norm_dist = get_distribution("norm")
    with pytest.raises(ValueError, match="non-empty finite"):
        prepare_bounds(norm_dist, [])
    with pytest.raises(ValueError, match="unknown parameters"):
        prepare_bounds(norm_dist, sample, {"bogus": (0.0, 1.0)})
    with pytest.raises(ValueError, match="pair of finite numbers"):
        prepare_bounds(norm_dist, sample, {"loc": (0.0,)})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="incompatible with its domain"):
        prepare_bounds(norm_dist, sample, {"scale": (-5.0, -1.0)})

    tw_2p = get_distribution("weibull_2p_left_trunc")
    with pytest.raises(ValueError, match="strictly positive"):
        prepare_bounds(tw_2p, np.array([-1.0, 2.0, 3.0]))
    incompat_tw = fit_family("weibull_2p_left_trunc", np.array([-1.0, 2.0, 3.0]))
    assert incompat_tw["status"] == "incompatible"

    # Analytical MLE fallback branches (out-of-support or fixed scale forcing numerical path)
    rng = np.random.default_rng(202607)
    pos_sample = rng.gamma(shape=2.5, scale=1.5, size=60)
    neg_and_pos = np.array([-2.0, -1.0, 0.5, 1.5, 2.5, 3.5])

    assert fit_family("norm", pos_sample, bounds={"loc": (50.0, 60.0)})["analytical"] is False
    assert fit_family("expon", pos_sample, bounds={"scale": (2.0, 2.0)})["status"] in {
        "fitted",
        "failed",
    }
    assert fit_family("expon", neg_and_pos)["status"] in {"fitted", "failed"}
    assert fit_family("uniform", pos_sample, bounds={"scale": (10.0, 10.0)})["status"] in {
        "fitted",
        "failed",
    }
    assert fit_family("laplace", pos_sample, bounds={"scale": (2.0, 2.0)})["status"] in {
        "fitted",
        "failed",
    }
    assert fit_family("lognorm", pos_sample, bounds={"loc": (-1.0, 0.5)})["analytical"] is False
    assert fit_family("rayleigh", neg_and_pos)["status"] in {"fitted", "failed"}
    assert fit_family("halfnorm", neg_and_pos)["status"] in {"fitted", "failed"}
    assert fit_family("bernoulli", [0.0, 1.0, 2.0, 3.0], budget=300)["status"] in {
        "fitted",
        "failed",
    }
    assert fit_family("poisson", [-2.0, -1.0, 0.0, 1.0], budget=300)["status"] in {
        "fitted",
        "failed",
    }
    assert fit_family("geom", [0.0, 1.0, 2.0, 3.0], budget=300)["status"] in {"fitted", "failed"}
    assert fit_family("planck", [-1.0, 0.0, 1.0, 2.0], budget=300)["status"] in {"fitted", "failed"}
    assert fit_family("randint", [0.0, 1.0, 2.0, 3.0], bounds={"high": (1.0, 2.0)}, budget=300)[
        "status"
    ] in {"fitted", "failed"}

    # Non-finite total log-likelihood when all parameters are fixed outside support
    out_of_support_fixed = fit_family(
        "expon",
        [1.0, 2.0, 3.0, 4.0],
        bounds={"loc": (10.0, 10.0), "scale": (1.0, 1.0)},
    )
    assert out_of_support_fixed["status"] == "failed"
    assert out_of_support_fixed["decision_criteria"][0]["code"] == "non_finite_log_likelihood"

    # Fixed parameters with spacings and distance methods
    fixed_spacings = fit_family(
        "norm",
        pos_sample[:25],
        method="spacings",
        bounds={"loc": (3.0, 3.0), "scale": (2.0, 2.0)},
    )
    assert fixed_spacings["status"] == "fitted"
    assert fixed_spacings["objective"] is not None

    fixed_distance = fit_family(
        "norm",
        pos_sample[:25],
        method="distance",
        bounds={"loc": (3.0, 3.0), "scale": (2.0, 2.0)},
    )
    assert fixed_distance["status"] == "fitted"
    assert fixed_distance["distance"] is not None

    # 4-parameter continuous family with non-MLE methods + 3P truncated Weibull non-MLE
    four_param_sample = rng.beta(a=2.5, b=4.0, size=60) * 5.0 + 1.0
    for method_name in ("moments", "quantiles", "distance", "spacings"):
        beta_res = fit_family(
            "beta",
            four_param_sample,
            method=method_name,
            bounds={"loc": (0.0, 1.5), "scale": (3.0, 8.0)},
            budget=800,
        )
        assert beta_res["status"] in {"fitted", "failed"}

    tw3_moments = fit_family(
        "weibull_3p_left_trunc",
        pos_sample[:40] + 2.0,
        method="moments",
        budget=500,
    )
    assert tw3_moments["status"] in {"fitted", "failed"}

    # fit_family with gof_replicates > 0 triggers internal bootstrap_refitter
    boot_fit = fit_family("norm", pos_sample[:30], method="mle", gof_replicates=4, seed=55)
    assert boot_fit["diagnostics"]["bootstrap"]["valid_replicates"] == 4

    # Discrete MLE edge branches: binom fixed p / budget / infeasible, hypergeom / betabinom
    binom_fixed_p = fit_family(
        "binom",
        [1.0, 2.0, 3.0, 4.0, 5.0, 3.0, 2.0],
        bounds={"p": (0.4, 0.4), "n": (5.0, 20.0)},
        budget=120,
    )
    assert binom_fixed_p["status"] == "fitted"
    binom_neg = fit_family("binom", [-2.0, -1.0, 0.0, 1.0], budget=120)
    assert binom_neg["status"] == "failed"
    binom_infeas = fit_family("binom", [1.0, 5.0, 8.0], bounds={"n": (1.0, 4.0)}, budget=120)
    assert binom_infeas["status"] == "failed"

    hypergeom_neg = fit_family("hypergeom", [-1.0, 0.0, 1.0, 2.0], budget=120)
    assert hypergeom_neg["status"] == "failed"
    hypergeom_infeas = fit_family(
        "hypergeom", [1.0, 2.0, 5.0], bounds={"M": (1.0, 3.0), "n": (1.0, 3.0), "N": (1.0, 3.0)}
    )
    assert hypergeom_infeas["status"] == "failed"
    hypergeom_tight = fit_family(
        "hypergeom",
        [0.0, 0.0, 1.0, 2.0, 1.0, 0.0],
        bounds={"M": (4.0, 15.0), "n": (2.0, 8.0), "N": (2.0, 6.0)},
        budget=100,
    )
    assert hypergeom_tight["status"] in {"fitted", "failed"}

    betabinom_fixed_ab = fit_family(
        "betabinom",
        [0.0, 1.0, 2.0, 3.0, 2.0, 1.0],
        bounds={"n": (3.0, 6.0), "a": (2.0, 2.0), "b": (2.0, 2.0)},
        budget=120,
    )
    assert betabinom_fixed_ab["status"] == "fitted"
    betabinom_neg = fit_family("betabinom", [-1.0, 0.0, 1.0, 2.0], budget=120)
    assert betabinom_neg["status"] == "failed"
    betabinom_infeas = fit_family(
        "betabinom", [1.0, 5.0, 8.0], bounds={"n": (1.0, 4.0)}, budget=120
    )
    assert betabinom_infeas["status"] == "failed"

    # Trigger DE fallback on a hard multi-parameter numerical optimization with low budget
    de_attempt = fit_family(
        "crystalball",
        rng.normal(loc=0.0, scale=1.0, size=40),
        method="mle",
        budget=180,
        seed=12,
    )
    assert de_attempt["status"] in {"fitted", "failed"}
    assert de_attempt["evaluations"] > 0


def test_diagnostics_chi_square_bootstrap_edges_and_comparison_special_paths() -> None:
    """Cover chi-square merging/failure, bootstrap refitter variants, and comparison edge paths."""
    # Unsorted compute_ks_analysis with left_cdf_values
    ks_with_left = compute_ks_analysis(
        np.array([3.0, 1.0, 2.0]),
        np.array([1.0, 0.4, 0.8]),
        left_cdf_values=np.array([0.8, 0.0, 0.4]),
    )
    assert ks_with_left["statistic"] is not None

    # Small sample (< 10) cannot form 2 bins with expected count >= 5
    tiny_diag = evaluate_diagnostics(
        "norm", {"loc": 0.0, "scale": 1.0}, [0.1, 0.5, 0.9, 1.2], "continuous"
    )
    assert tiny_diag["chi_square"]["statistic"] is None
    assert tiny_diag["chi_square"]["bins"] == 0

    # Skewed discrete sample triggers bin merging in chi-square
    bernoulli_sample = np.array([0.0] * 18 + [1.0] * 2)
    bern_diag = evaluate_diagnostics(
        "bernoulli", {"p": 0.05, "loc": 0.0}, bernoulli_sample, "discrete"
    )
    assert bern_diag["chi_square"]["statistic"] is None

    # Out-of-support continuous model triggers non-finite AD
    oof_diag = evaluate_diagnostics(
        "expon", {"loc": 10.0, "scale": 1.0}, [1.0, 2.0, 3.0, 4.0], "continuous"
    )
    assert oof_diag["ad"]["statistic"] is None

    # Bootstrap refit callable returning diagnostics directly vs invalid payloads
    base_sample = np.linspace(-2.0, 2.0, 25)
    diag_direct = evaluate_diagnostics(
        "norm",
        {"loc": 0.0, "scale": 1.0},
        base_sample,
        "continuous",
        gof_replicates=3,
        seed=11,
        fit_callable=lambda synth: {
            "status": "fitted",
            "diagnostics": {
                "ks": {"statistic": 0.1},
                "cvm": {"statistic": 0.05},
                "ad": {"statistic": 0.3},
            },
        },
    )
    assert diag_direct["bootstrap"]["valid_replicates"] == 3

    for bad_callable in (
        lambda _synth: "not_a_dict",
        lambda _synth: {"status": "fitted"},
        lambda _synth: {
            "diagnostics": {
                "ks": {"statistic": math.nan},
                "cvm": {"statistic": 0.1},
                "ad": {"statistic": 0.1},
            }
        },
        lambda _synth: {
            "diagnostics": {
                "ks": {"statistic": 0.1},
                "cvm": {"statistic": math.nan},
                "ad": {"statistic": 0.1},
            }
        },
        lambda _synth: {
            "diagnostics": {
                "ks": {"statistic": 0.1},
                "cvm": {"statistic": 0.1},
                "ad": {"statistic": math.nan},
            }
        },
    ):
        bad_boot = evaluate_diagnostics(
            "norm",
            {"loc": 0.0, "scale": 1.0},
            base_sample,
            "continuous",
            gof_replicates=2,
            seed=12,
            fit_callable=bad_callable,
        )
        assert bad_boot["bootstrap"]["failed_replicates"] == 2

    # Unstarted Process termination check
    unstarted = multiprocessing.Process(target=int)
    term_info = _terminate_process(unstarted)
    assert term_info == {"termination": "not_started", "termination_confirmed": True}

    # Comparison: method_unavailable in seq & mp, tiny sample aicc=None, env restore
    prior_openblas = os.environ.get("OPENBLAS_NUM_THREADS")
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    try:
        seq_unavail = compare_distributions(
            [0.0, 1.0, 2.0, 3.0, 4.0, 2.0],
            data_type="discrete",
            families=["poisson"],
            method="moments",
            workers=1,
        )
        assert seq_unavail["attempts"][0]["status"] == "method_unavailable"

        mp_unavail = compare_distributions(
            [0.0, 1.0, 2.0, 3.0, 4.0, 2.0],
            data_type="discrete",
            families=["poisson", "poisson_binomial"],
            method="moments",
            workers=2,
        )
        assert all(item["status"] == "method_unavailable" for item in mp_unavail["attempts"])
    finally:
        if prior_openblas is None:
            os.environ.pop("OPENBLAS_NUM_THREADS", None)
        else:
            os.environ["OPENBLAS_NUM_THREADS"] = prior_openblas

    # Tiny sample n=3 with norm (k=2) -> AICc is None -> finite_criterion marks ineligible
    aicc_tiny = compare_distributions(
        [1.0, 2.0, 3.0],
        data_type="continuous",
        families=["norm"],
        criterion="aicc",
        workers=1,
    )
    assert aicc_tiny["attempts"][0]["eligible"] is False
    assert any(
        item["code"] == "finite_criterion" for item in aicc_tiny["attempts"][0]["decision_criteria"]
    )

    # Sequential substage_progress + poisson_binomial trials estimation in multiprocessing
    seq_stages: list[dict[str, Any]] = []
    pb_est_comp = compare_distributions(
        [0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 1.0, 2.0],
        data_type="discrete",
        families=["poisson_binomial"],
        poisson_binomial_trials=3,
        budget=200,
        workers=1,
        substage_progress=seq_stages.append,
    )
    assert pb_est_comp["attempts"][0]["family"] == "poisson_binomial"
    assert seq_stages
