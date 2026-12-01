"""Atomic GWT regression, invariant, metamorphic, and differential-oracle quality gates."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fitcdf import (
    analyze_dataset,
    compare_distributions,
    estimate_parameters,
    evaluate_model_adequacy,
    get_distribution,
    plot_distributions,
    predict_quantiles,
    resample_parameter_uncertainty,
)
from fitcdf.estimators import fit_family

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------------------
# Gate 1: API contracts, artifacts, and edge-case regressions
# ---------------------------------------------------------------------------


def test_uniform_free_loc_by_default_recovers_shifted_interval() -> None:
    """Uniform(loc=2, scale=8) must estimate loc freely by default without fixing loc=0."""
    # Given a sample drawn from Uniform(loc=2.0, scale=8.0)
    rng = np.random.default_rng(20261130)
    observations = rng.uniform(2.0, 10.0, size=500)

    # When fitting uniform with default bounds
    result = fit_family("uniform", observations, method="mle")

    # Then loc and scale are recovered analytically with low KS discrepancy
    assert result["status"] == "fitted"
    assert result["analytical"] is True
    assert math.isclose(result["parameters"]["loc"], 2.0, abs_tol=0.15)
    assert math.isclose(result["parameters"]["scale"], 8.0, abs_tol=0.25)
    assert result["diagnostics"]["ks"]["statistic"] < 0.06

    # And explicit fixed loc=0 bounds remain supported
    fixed_result = fit_family("uniform", observations, method="mle", bounds={"loc": (0.0, 0.0)})
    assert fixed_result["status"] == "fitted"
    assert fixed_result["analytical"] is True
    assert fixed_result["parameters"]["loc"] == 0.0


def test_small_scale_invariance_1e_9_recovers_normal_scale() -> None:
    """Small-scale data (1e-9) must not be truncated by a fixed 1e-6 scale floor."""
    # Given observations from Normal(loc=1e-8, scale=2e-9)
    rng = np.random.default_rng(20261131)
    observations = rng.normal(loc=1e-8, scale=2e-9, size=200)

    # When fitting norm via compare_distributions
    comparison = compare_distributions(
        observations,
        families=["norm", "laplace"],
        data_type="continuous",
        method="mle",
        workers=1,
    )
    norm_fit = next(item for item in comparison["attempts"] if item["family"] == "norm")

    # Then scale is recovered accurately at 1e-9 magnitude without inflation
    assert norm_fit["status"] == "fitted"
    assert norm_fit["analytical"] is True
    assert math.isclose(norm_fit["parameters"]["loc"], 1e-8, rel_tol=0.2)
    assert math.isclose(norm_fit["parameters"]["scale"], 2e-9, rel_tol=0.25)
    assert norm_fit["diagnostics"]["ks"]["statistic"] < 0.12


@pytest.mark.parametrize("family_id", ["cauchy", "halfcauchy"])
def test_cauchy_and_halfcauchy_moments_method_unavailable(family_id: str) -> None:
    """Families without finite moments must return method_unavailable under method='moments'."""
    # Given a sample drawn from the heavy-tailed family
    rng = np.random.default_rng(20261132)
    raw_sample = rng.standard_cauchy(size=300)
    observations = np.abs(raw_sample) if family_id == "halfcauchy" else raw_sample

    # When requesting method='moments' directly and via compare_distributions
    direct_attempt = fit_family(family_id, observations, method="moments")
    comparison = compare_distributions(
        observations,
        families=[family_id],
        data_type="continuous",
        method="moments",
        workers=1,
    )

    # Then both paths report method_unavailable explicitly
    assert direct_attempt["status"] == "method_unavailable"
    assert comparison["attempts"][0]["status"] == "method_unavailable"
    assert comparison["rankings"][0]["fits"] == []


@pytest.mark.parametrize("family_id", ["bernoulli", "geom", "logser", "zipf"])
def test_discrete_out_of_support_rejected_before_optimizer(family_id: str) -> None:
    """Out-of-support discrete samples must return incompatible with zero optimizer evaluations."""
    # Given a Poisson(mu=4.5) sample containing zeros and values > 1
    rng = np.random.default_rng(20261133)
    observations = rng.poisson(lam=4.5, size=180).astype(float)
    assert float(np.min(observations)) == 0.0
    assert float(np.max(observations)) > 1.0

    # When fitting a discrete family whose support excludes 0 or > 1
    attempt = fit_family(family_id, observations, method="mle", budget=500)

    # Then it is rejected immediately as incompatible without burning budget
    assert attempt["status"] == "incompatible"
    assert attempt["evaluations"] == 0


@pytest.mark.parametrize(
    ("catalog_name", "legacy_name"),
    [("norm", "normal"), ("expon", "exponential"), ("lognorm", "lognormal")],
)
def test_estimate_parameters_and_bootstrap_accept_catalog_names(
    catalog_name: str,
    legacy_name: str,
) -> None:
    """Direct inference and bootstrap must accept both canonical catalog names and legacy names."""
    # Given positive continuous observations
    rng = np.random.default_rng(20261134)
    observations = [float(val) for val in rng.lognormal(mean=0.8, sigma=0.4, size=80)]

    # When calling estimate_parameters, adequacy, quantiles, and bootstrap with both names
    catalog_model = estimate_parameters(observations, catalog_name, criterion="likelihood")
    legacy_model = estimate_parameters(observations, legacy_name, criterion="likelihood")
    catalog_adequacy = evaluate_model_adequacy(observations, catalog_model)
    catalog_quantiles = predict_quantiles(catalog_model, [0.1, 0.5, 0.9])
    catalog_boot = resample_parameter_uncertainty(
        observations, catalog_name, "likelihood", repetitions=25, seed=2026
    )

    # Then both names yield identical estimates and valid intervals
    assert catalog_model.family == legacy_model.family
    assert catalog_model.parameters == legacy_model.parameters
    assert math.isclose(catalog_model.log_likelihood, legacy_model.log_likelihood)
    assert 0.0 <= catalog_adequacy["kolmogorov_distance"] <= 1.0
    assert catalog_quantiles["0.1"] < catalog_quantiles["0.5"] < catalog_quantiles["0.9"]
    for param_name, est_value in catalog_model.parameters.items():
        low_ci, high_ci = catalog_boot["intervals"][param_name]
        assert low_ci <= est_value <= high_ci


def test_prepare_bounds_handles_zero_span_and_discrete_families() -> None:
    """prepare_bounds must remain finite on zero-span inputs and discrete supports."""
    from fitcdf.estimators import prepare_bounds

    norm_dist = get_distribution("norm")
    const_nonzero = prepare_bounds(norm_dist, [5.0, 5.0, 5.0])
    const_zero = prepare_bounds(norm_dist, [0.0, 0.0, 0.0])
    assert const_nonzero["scale"][0] > 0.0
    assert const_zero["scale"][0] > 0.0

    # Verify discrete support validation allows valid binary and positive discrete samples
    assert fit_family("bernoulli", [0.0, 1.0, 1.0, 0.0, 1.0], method="mle")["status"] == "fitted"
    assert fit_family("geom", [1.0, 2.0, 3.0, 1.0, 2.0], method="mle")["status"] == "fitted"
    assert fit_family("randint", [1.0, 2.0, 3.0, 2.0, 1.0], method="mle")["status"] == "fitted"


def test_truncated_weibull_boundary_tails_and_ppf_domain() -> None:
    """Truncated Weibull must return -inf at boundary tails and NaN outside [0, 1] in ppf."""
    tw_left = get_distribution("weibull_2p_left_trunc")
    tw_right = get_distribution("weibull_2p_right_trunc")

    # Boundary logcdf / logsf must return -inf (never clipped to finite log(1e-300))
    assert tw_left.logcdf(1.0, 2.0, 1.0, loc=0.0, scale=2.0) == -math.inf
    assert tw_left.sf(0.5, 2.0, 1.0, loc=0.0, scale=2.0) == 1.0
    assert tw_left.logsf(0.5, 2.0, 1.0, loc=0.0, scale=2.0) == 0.0
    assert math.isfinite(tw_left.logsf(5.0, 2.0, 1.0, loc=0.0, scale=2.0))
    assert tw_right.logsf(5.0, 2.0, 5.0, loc=0.0, scale=2.0) == -math.inf
    assert math.isnan(tw_left.logsf(2.0, -1.0, 1.0, loc=0.0, scale=2.0))
    assert math.isnan(tw_left.sf(2.0, -1.0, 1.0, loc=0.0, scale=2.0))

    # ppf domain: NaN outside [0, 1], exact endpoints at 0 and 1
    assert math.isnan(tw_left.ppf(-0.1, 2.0, 1.0, loc=0.0, scale=2.0))
    assert math.isnan(tw_left.ppf(1.1, 2.0, 1.0, loc=0.0, scale=2.0))
    assert tw_left.ppf(0.0, 2.0, 1.0, loc=0.0, scale=2.0) == 1.0
    assert tw_left.ppf(1.0, 2.0, 1.0, loc=0.0, scale=2.0) == math.inf
    assert tw_right.ppf(0.0, 2.0, 5.0, loc=0.0, scale=2.0) == 0.0
    assert tw_right.ppf(1.0, 2.0, 5.0, loc=0.0, scale=2.0) == 5.0


def test_chi_square_requires_positive_degrees_of_freedom_and_moments_existence_guard() -> None:
    """Chi-square must return statistic=None when df < 1, and moments guard checks tail orders."""
    from fitcdf.diagnostics import evaluate_diagnostics
    from fitcdf.estimators import _has_finite_moments

    # n=12 -> 2 bins; with free_parameter_count=2, df = 2 - 1 - 2 = -1 < 1
    small_obs = np.linspace(1.0, 12.0, 12)
    diag = evaluate_diagnostics(
        "norm", {"loc": 6.5, "scale": 3.5}, small_obs, "continuous", free_parameter_count=2
    )
    assert diag["chi_square"]["statistic"] is None
    assert diag["chi_square"]["degrees_of_freedom"] < 1

    # Heavy-tailed moment existence boundary checks
    assert not _has_finite_moments("t", {"df": 2.0}, 2)
    assert _has_finite_moments("t", {"df": 5.0}, 2)
    assert not _has_finite_moments("pareto", {"b": 2.0}, 2)
    assert not _has_finite_moments("lomax", {"c": 1.5}, 2)
    assert not _has_finite_moments("burr12", {"c": 1.5, "d": 1.0}, 2)
    assert not _has_finite_moments("invgamma", {"a": 1.5}, 2)
    assert not _has_finite_moments("f", {"dfn": 5.0, "dfd": 4.0}, 2)
    assert not _has_finite_moments("genpareto", {"c": 0.6}, 2)
    assert not _has_finite_moments("genextreme", {"c": -0.6}, 2)
    assert not _has_finite_moments("tukeylambda", {"lam": -0.6}, 2)
    assert not _has_finite_moments("crystalball", {"m": 2.5}, 2)
    assert _has_finite_moments("norm", {"loc": 0.0, "scale": 1.0}, 2)

    # Verify method='moments' rejects candidate regions where moments do not exist
    t_sample = np.random.default_rng(20261143).standard_t(df=4.0, size=80)
    t_mom = fit_family("t", t_sample, method="moments", bounds={"df": (1.2, 1.8)}, budget=60)
    assert t_mom["status"] == "failed"


def test_analyze_dataset_artifact_integrity_png_headers_csv_and_svg(tmp_path: Path) -> None:
    """Persisted CSV, JSON, PNG (signature + >1KB), and SVG artifacts must pass checks."""
    # Given a single-column CSV dataset
    rng = np.random.default_rng(20261135)
    observations = rng.normal(loc=12.0, scale=2.5, size=100)
    csv_path = tmp_path / "integrity.csv"
    csv_path.write_text(
        "reading\n" + "\n".join(f"{val:.6f}" for val in observations) + "\n",
        encoding="utf-8",
    )

    # When running analyze_dataset and SVG plot_distributions
    report = analyze_dataset(
        csv_path,
        columns=["reading"],
        results_dir=tmp_path / "out",
        families=["norm", "laplace"],
        data_type="continuous",
        workers=1,
    )
    feature_dir = Path(report["artifacts"]["features"]["reading"])

    # Then manifest.json, result.json, results.csv, and all 9 PNGs satisfy strict invariants
    manifest = json.loads(Path(report["artifacts"]["manifest"]).read_text(encoding="utf-8"))
    assert "reading" in manifest["artifacts"]["features"]
    result_payload = json.loads((feature_dir / "result.json").read_text(encoding="utf-8"))
    assert result_payload["comparison"]["rankings"][0]["fits"][0]["family"] == "norm"

    with (feature_dir / "results.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter=";"))
    assert len(rows) == 2
    assert float(rows[0]["aic"]) <= float(rows[1]["aic"])
    assert 0.0 <= float(rows[0]["ks"]) <= 1.0
    assert rows[0]["status"] == "fitted"

    png_files = sorted(feature_dir.glob("*.png"))
    assert len(png_files) == 7
    assert not (feature_dir / "criteria.png").exists()
    assert not (feature_dir / "series.png").exists()
    for png_file in png_files:
        raw_bytes = png_file.read_bytes()
        assert raw_bytes.startswith(PNG_SIGNATURE)
        assert len(raw_bytes) > 1024

    svg_plot = plot_distributions(
        observations,
        "reading",
        "continuous",
        ["norm"],
        results_dir=tmp_path / "svg_out",
        image_format="svg",
    )
    assert svg_plot["success"] is True
    assert "<svg" in Path(svg_plot["files"]["pdf"]).read_text(encoding="utf-8")


def test_plot_distributions_partial_failure_on_mixed_support(tmp_path: Path) -> None:
    """plot_distributions must record incompatible families in failed without aborting."""
    # Given observations containing negative values (valid for norm, invalid for gamma loc=0)
    rng = np.random.default_rng(20261136)
    observations = rng.normal(loc=-5.0, scale=2.0, size=80)

    # When calling plot_distributions with mixed families
    plot_result = plot_distributions(
        observations,
        "signed_signal",
        "continuous",
        ["norm", "gamma"],
        results_dir=tmp_path / "mixed_plot",
        image_format="png",
    )

    # Then valid plots succeed and gamma is recorded under failed
    assert plot_result["success"] is True
    for file_key in ("pdf", "cdf", "pdf_cdf", "parameters", "plot"):
        assert Path(plot_result["files"][file_key]).is_file()
    assert any(item["family"] == "gamma" for item in plot_result["failed"])


def test_gof_replicates_bootstrap_and_worker_determinism() -> None:
    """Parametric bootstrap populates valid_replicates and workers=1 vs workers=2 match exactly."""
    # Given a reproducible normal sample
    rng = np.random.default_rng(20261137)
    observations = rng.normal(loc=3.0, scale=1.5, size=120)

    # When comparing with workers=1 and workers=2 (same seed) and gof_replicates=20
    seq_comp = compare_distributions(
        observations,
        families=["norm", "laplace"],
        data_type="continuous",
        gof_replicates=20,
        workers=1,
        seed=20261028,
    )
    par_comp = compare_distributions(
        observations,
        families=["norm", "laplace"],
        data_type="continuous",
        gof_replicates=20,
        workers=2,
        seed=20261028,
    )

    # Then bootstrap p-values are calibrated in [0, 1] and parallel matches sequential
    boot_info = par_comp["rankings"][0]["fits"][0]["diagnostics"]["bootstrap"]
    assert boot_info["valid_replicates"] == 20
    assert 0.0 <= boot_info["ks_p_value"] <= 1.0
    assert [f["family"] for f in seq_comp["rankings"][0]["fits"]] == [
        f["family"] for f in par_comp["rankings"][0]["fits"]
    ]
    assert math.isclose(
        seq_comp["rankings"][0]["fits"][0]["parameters"]["scale"],
        par_comp["rankings"][0]["fits"][0]["parameters"]["scale"],
        rel_tol=1e-12,
    )


def test_brazilian_csv_and_heterogeneous_column_statuses(tmp_path: Path) -> None:
    """Brazilian CSV (';' and ',') and heterogeneous statuses (analyzed/constant/invalid_data)."""
    # Given a semicolon-delimited CSV with comma decimals and mixed column validity
    rng = np.random.default_rng(20261138)
    valid_vals = rng.normal(loc=5.0, scale=1.2, size=30)
    lines = ["medida;constante;invalida"]
    for idx, val in enumerate(valid_vals):
        val_br = f"{val:.4f}".replace(".", ",")
        invalid_cell = "" if idx == 5 else val_br
        lines.append(f"{val_br};7,5000;{invalid_cell}")
    csv_path = tmp_path / "dados_br.csv"
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # When analyzing all three columns
    report = analyze_dataset(
        csv_path,
        columns=["medida", "constante", "invalida"],
        separator=";",
        decimal=",",
        families=["norm", "laplace"],
        data_type="continuous",
        save_artifacts=False,
        workers=1,
    )

    # Then each column reports its exact independent status
    assert report["columns"]["medida"]["status"] == "analyzed"
    assert report["columns"]["constante"]["status"] == "constant"
    assert report["columns"]["invalida"]["status"] == "invalid_data"
    assert "comparison" not in report["columns"]["constante"]
    assert "comparison" not in report["columns"]["invalida"]


# ---------------------------------------------------------------------------
# Gate 2: Balanced panels and shifted positive families (loc != 0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("family_id", "true_params", "loc_bounds"),
    [
        ("expon", {"loc": 5.0, "scale": 2.0}, (0.0, 5.5)),
        ("gamma", {"a": 3.0, "loc": 5.0, "scale": 2.0}, (0.0, 5.5)),
        ("weibull_min", {"c": 2.2, "loc": 5.0, "scale": 3.0}, (0.0, 5.5)),
        ("lognorm", {"s": 0.6, "loc": 5.0, "scale": 2.5}, (0.0, 5.5)),
    ],
)
def test_shifted_positive_families_with_explicit_loc_bounds(
    family_id: str,
    true_params: dict[str, float],
    loc_bounds: tuple[float, float],
) -> None:
    """Shifted positive families (loc=5.0) recover loc accurately when loc bounds are provided."""
    # Given a sample from a shifted positive distribution (loc=5.0)
    dist = get_distribution(family_id)
    observations = [float(v) for v in dist.rvs(size=500, random_state=20261139, **true_params)]

    # When fitting with explicit free loc bounds
    result = fit_family(family_id, observations, method="mle", bounds={"loc": loc_bounds})

    # Then loc is recovered near 5.0 with tight KS discrepancy and no fixed-loc warning
    assert result["status"] == "fitted"
    assert math.isclose(result["parameters"]["loc"], 5.0, abs_tol=0.6)
    assert result["diagnostics"]["ks"]["statistic"] < 0.06
    assert not any("Fixed location parameter" in msg for msg in result["warnings"])


@pytest.mark.parametrize(
    ("family_id", "true_params"),
    [
        ("expon", {"loc": 5.0, "scale": 1.0}),
        ("gamma", {"a": 2.0, "loc": 5.0, "scale": 1.0}),
        ("weibull_min", {"c": 2.0, "loc": 5.0, "scale": 1.0}),
        ("lognorm", {"s": 0.5, "loc": 5.0, "scale": 1.0}),
    ],
)
def test_shifted_positive_families_emit_fixed_loc_warning_without_bounds(
    family_id: str,
    true_params: dict[str, float],
) -> None:
    """Default fixed loc=0 on shifted positive samples emits an actionable bounds warning."""
    # Given a shifted positive sample (loc=5.0)
    dist = get_distribution(family_id)
    observations = [float(v) for v in dist.rvs(size=400, random_state=20261201, **true_params)]

    # When fitting with default bounds (fixed loc=0)
    default_comp = compare_distributions(
        observations,
        families=[family_id],
        data_type="continuous",
        method="mle",
        workers=1,
    )
    attempt = default_comp["attempts"][0]

    # Then status remains fitted and an actionable fixed-loc warning is recorded
    assert attempt["status"] == "fitted"
    assert attempt["parameters"]["loc"] == 0.0
    assert any(
        "Fixed location parameter loc=0" in msg and f"'{family_id}': {{'loc':" in msg
        for msg in attempt["warnings"]
    )

    # When freeing loc explicitly via bounds={family: {"loc": (0.0, 10.0)}}
    bounded_comp = compare_distributions(
        observations,
        families=[family_id],
        data_type="continuous",
        method="mle",
        bounds={family_id: {"loc": (0.0, 10.0)}},
        workers=1,
    )
    bounded_attempt = bounded_comp["attempts"][0]

    # Then the warning disappears and KS improves sharply
    assert bounded_attempt["status"] == "fitted"
    assert not any("Fixed location parameter" in msg for msg in bounded_attempt["warnings"])
    assert bounded_attempt["diagnostics"]["ks"]["statistic"] < 0.06


@pytest.mark.parametrize(
    ("family_id", "true_params"),
    [
        ("expon", {"loc": 0.0, "scale": 2.0}),
        ("gamma", {"a": 2.0, "loc": 0.0, "scale": 1.5}),
        ("weibull_min", {"c": 2.0, "loc": 0.0, "scale": 1.0}),
        ("lognorm", {"s": 0.6, "loc": 0.0, "scale": 1.5}),
    ],
)
def test_unshifted_positive_families_do_not_emit_false_positive_loc_warning(
    family_id: str,
    true_params: dict[str, float],
) -> None:
    """Samples genuinely anchored at loc=0 must not trigger the fixed-loc shift warning."""
    dist = get_distribution(family_id)
    observations = [float(v) for v in dist.rvs(size=400, random_state=20261202, **true_params)]
    result = fit_family(family_id, observations, method="mle")
    assert result["status"] == "fitted"
    assert not any("Fixed location parameter" in msg for msg in result["warnings"])


def test_fixed_loc_shift_warning_helper_edge_cases() -> None:
    """Helper guards return None cleanly for free loc, empty, unshifted, or constant samples."""
    from fitcdf.estimators import _check_fixed_loc_shift_warning

    assert _check_fixed_loc_shift_warning("norm", np.array([1.0, 2.0]), {}, None) is None
    assert _check_fixed_loc_shift_warning("expon", np.array([]), {"loc": 0.0}, None) is None
    assert _check_fixed_loc_shift_warning("expon", np.array([0.0, 1.0]), {"loc": 0.0}, None) is None
    assert _check_fixed_loc_shift_warning("expon", np.array([5.0, 5.0]), {"loc": 0.0}, None) is None
    msg = _check_fixed_loc_shift_warning("expon", np.array([10.0, 11.0, 12.0]), {"loc": 0.0}, None)
    assert msg is not None and "Fixed location parameter loc=0" in msg


# ---------------------------------------------------------------------------
# Gate 3: Property-based invariants and metamorphic relations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed_value", [101, 202, 303, 404])
def test_property_criterion_identities_and_akaike_weights(seed_value: int) -> None:
    """AIC, BIC, Akaike weights, and KS bounds must hold identically across random samples."""
    # Given a random gamma sample
    rng = np.random.default_rng(seed_value)
    observations = rng.gamma(shape=3.0, scale=2.0, size=150)

    # When comparing continuous families under MLE and moments
    mle_comp = compare_distributions(
        observations,
        families=["gamma", "weibull_min", "norm"],
        data_type="continuous",
        method="mle",
        workers=1,
    )
    mom_comp = compare_distributions(
        observations,
        families=["gamma", "weibull_min", "norm"],
        data_type="continuous",
        method="moments",
        workers=1,
    )

    # Then information criteria identities and probability bounds hold exactly
    mle_fits = mle_comp["rankings"][0]["fits"]
    assert len(mle_fits) >= 2
    assert math.isclose(sum(f["akaike_weight"] for f in mle_fits), 1.0, rel_tol=1e-9)
    for fit in mle_fits:
        param_k = fit["free_parameter_count"]
        log_lik = fit["log_likelihood"]
        assert math.isclose(fit["aic"], 2 * param_k - 2 * log_lik, rel_tol=1e-12)
        assert math.isclose(
            fit["bic"], math.log(len(observations)) * param_k - 2 * log_lik, rel_tol=1e-12
        )
        assert 0.0 <= fit["diagnostics"]["ks"]["statistic"] <= 1.0
    for fit in mom_comp["rankings"][0]["fits"]:
        assert 0.0 <= fit["diagnostics"]["ks"]["statistic"] <= 1.0


@pytest.mark.parametrize("scale_factor", [1e-8, 1e-5, 1e-3, 1.0, 1e3, 1e6])
def test_property_scale_invariance_across_orders_of_magnitude(scale_factor: float) -> None:
    """Scaling observations by k must preserve KS and scale loc and scale by k."""
    # Given a base normal sample and its scaled copy k * X
    rng = np.random.default_rng(20261140)
    base_sample = rng.normal(loc=2.5, scale=1.2, size=180)
    scaled_sample = base_sample * scale_factor

    # When fitting norm on both samples
    base_fit = fit_family("norm", base_sample, method="mle")
    scaled_fit = fit_family("norm", scaled_sample, method="mle")

    # Then KS is invariant and (loc, scale) scale linearly with scale_factor
    assert math.isclose(
        base_fit["diagnostics"]["ks"]["statistic"],
        scaled_fit["diagnostics"]["ks"]["statistic"],
        abs_tol=1e-6,
    )
    assert math.isclose(
        scaled_fit["parameters"]["loc"],
        base_fit["parameters"]["loc"] * scale_factor,
        rel_tol=1e-6,
    )
    assert math.isclose(
        scaled_fit["parameters"]["scale"],
        base_fit["parameters"]["scale"] * scale_factor,
        rel_tol=1e-6,
    )


def test_metamorphic_permutation_reflection_and_translation_invariants() -> None:
    """Permutation, sign reflection (Gumbel/Weibull), and translation must preserve invariants."""
    rng = np.random.default_rng(20261141)

    # 1. Permutation invariance
    base_obs = rng.normal(loc=4.0, scale=1.8, size=150)
    permuted_obs = rng.permutation(base_obs)
    fit_orig = fit_family("norm", base_obs, method="mle")
    fit_perm = fit_family("norm", permuted_obs, method="mle")
    assert math.isclose(fit_orig["aic"], fit_perm["aic"], abs_tol=1e-7)
    assert math.isclose(
        fit_orig["diagnostics"]["ks"]["statistic"],
        fit_perm["diagnostics"]["ks"]["statistic"],
        abs_tol=1e-7,
    )

    # 2. Reflection symmetry: gumbel_r(X) <-> gumbel_l(-X)
    gumbel_obs = get_distribution("gumbel_r").rvs(loc=3.0, scale=1.5, size=250, random_state=42)
    fit_gr = fit_family("gumbel_r", gumbel_obs, method="mle")
    fit_gl = fit_family("gumbel_l", -gumbel_obs, method="mle")
    assert math.isclose(fit_gr["aic"], fit_gl["aic"], abs_tol=1e-3)
    assert math.isclose(fit_gr["parameters"]["loc"], -fit_gl["parameters"]["loc"], abs_tol=1e-3)
    assert math.isclose(fit_gr["parameters"]["scale"], fit_gl["parameters"]["scale"], abs_tol=1e-3)

    # 3. Reflection symmetry: weibull_min(X) <-> weibull_max(-X) with symmetric free loc
    weib_obs = get_distribution("weibull_min").rvs(
        c=2.2, loc=5.0, scale=3.0, size=250, random_state=43
    )
    fit_wmin = fit_family("weibull_min", weib_obs, method="mle", bounds={"loc": (0.0, 5.2)})
    fit_wmax = fit_family("weibull_max", -weib_obs, method="mle", bounds={"loc": (-5.2, 0.0)})
    assert math.isclose(fit_wmin["aic"], fit_wmax["aic"], abs_tol=0.1)
    assert math.isclose(fit_wmin["parameters"]["loc"], -fit_wmax["parameters"]["loc"], abs_tol=0.1)

    # 4. Translation invariance: X + 1000 on free-loc families
    shifted_obs = base_obs + 1000.0
    for family_id in ("norm", "laplace", "logistic"):
        f_base = fit_family(family_id, base_obs, method="mle")
        f_shift = fit_family(family_id, shifted_obs, method="mle")
        assert math.isclose(
            f_base["diagnostics"]["ks"]["statistic"],
            f_shift["diagnostics"]["ks"]["statistic"],
            abs_tol=1e-5,
        )
        assert math.isclose(
            f_shift["parameters"]["loc"], f_base["parameters"]["loc"] + 1000.0, abs_tol=1e-3
        )
        assert math.isclose(
            f_shift["parameters"]["scale"], f_base["parameters"]["scale"], rel_tol=1e-3
        )


# ---------------------------------------------------------------------------
# Gate 4: Bilateral differential oracle vs scipy.stats (isolated subprocess)
# ---------------------------------------------------------------------------


def test_differential_oracle_bilateral_against_scipy_stats() -> None:
    """Log-likelihood must agree bilaterally (|diff| <= 0.5) with scipy.stats in a subprocess."""
    oracle_script = """
import math
import numpy as np
import scipy.stats as st
from fitcdf.estimators import fit_family

rng = np.random.default_rng(20261142)
cases = [
    ("norm", st.norm, rng.normal(loc=3.0, scale=2.0, size=250), None, {}),
    ("laplace", st.laplace, rng.laplace(loc=-1.0, scale=1.5, size=250), None, {}),
    ("logistic", st.logistic, rng.logistic(loc=2.0, scale=1.2, size=250), None, {}),
    ("gumbel_r", st.gumbel_r, rng.gumbel(loc=1.5, scale=2.0, size=250), None, {}),
    ("uniform", st.uniform, rng.uniform(2.0, 10.0, size=250), None, {}),
    ("expon", st.expon, rng.exponential(scale=2.5, size=250), None, {"floc": 0.0}),
    ("gamma", st.gamma, rng.gamma(shape=3.0, scale=2.0, size=250), None, {"floc": 0.0}),
    ("weibull_min", st.weibull_min, 3.0 * rng.weibull(a=2.2, size=250), None, {"floc": 0.0}),
    ("lognorm", st.lognorm, rng.lognormal(mean=0.5, sigma=0.6, size=250), None, {"floc": 0.0}),
]
for family_id, scipy_dist, sample, fitcdf_bounds, scipy_kwargs in cases:
    fit_res = fit_family(family_id, sample, method="mle", bounds=fitcdf_bounds, budget=4000)
    assert fit_res["status"] == "fitted", f"{family_id} failed: {fit_res}"
    scipy_params = scipy_dist.fit(sample, **scipy_kwargs)
    scipy_ll = float(np.sum(scipy_dist.logpdf(sample, *scipy_params)))
    diff = abs(fit_res["log_likelihood"] - scipy_ll)
    assert diff <= 0.5, f"{family_id}: fitcdf={fit_res['log_likelihood']} vs scipy={scipy_ll}"

poisson_sample = rng.poisson(lam=4.5, size=250).astype(float)
poisson_fit = fit_family("poisson", poisson_sample, method="mle")
mu_hat = float(np.mean(poisson_sample))
scipy_poisson_ll = float(np.sum(st.poisson.logpmf(poisson_sample, mu=mu_hat)))
assert abs(poisson_fit["log_likelihood"] - scipy_poisson_ll) <= 1e-9
print("ORACLE_OK")
"""
    completed = subprocess.run(
        [sys.executable, "-c", oracle_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    assert "ORACLE_OK" in completed.stdout
    assert "scipy.stats" not in sys.modules
