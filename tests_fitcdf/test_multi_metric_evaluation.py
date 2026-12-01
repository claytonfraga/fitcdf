"""Real, mock-free tests for Feature 020: multi-metric selection and rank consensus."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import pytest

import fitcdf
from fitcdf import (
    SELECTABLE_METRICS,
    analyze_dataset,
    compare_distributions,
    get_distribution,
)
from fitcdf.model_selection import evaluate_alternatives
from fitcdf.ranking import (
    CONSENSUS_CRITERION,
    build_rank_consensus,
    extract_metric_value,
    normalize_metrics,
    rank_fits,
)
from fitcdf.reports import CSV_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_use_library_module() -> Any:
    module_path = REPO_ROOT / "examples" / "use_library.py"
    spec = importlib.util.spec_from_file_location("fitcdf_use_library_example", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_normalize_metrics_and_validation_rules() -> None:
    """MM01/MM02: validate metric normalization, deduplication, and conflict rejection."""
    assert SELECTABLE_METRICS == ("aic", "aicc", "bic", "ks", "cvm", "ad", "chi_square")
    assert normalize_metrics(None) == ("aic",)
    assert normalize_metrics(None, criterion="bic") == ("bic",)
    assert normalize_metrics("ks") == ("ks",)
    assert normalize_metrics("all") == SELECTABLE_METRICS
    assert normalize_metrics(["ks", "aic", "ks", "ad"]) == ("ks", "aic", "ad")
    assert normalize_metrics(("chi_square", "all")) == (
        "chi_square",
        "aic",
        "aicc",
        "bic",
        "ks",
        "cvm",
        "ad",
    )

    for invalid_metrics in ("", "  ", [], ["  "], "unknown_metric", ["aic", "bogus"], 123, [123]):
        with pytest.raises(ValueError):
            normalize_metrics(invalid_metrics)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="not both"):
        normalize_metrics("ks", criterion="bic")
    with pytest.raises(ValueError, match="criterion"):
        normalize_metrics(None, criterion="ks")

    with pytest.raises(ValueError, match="Unknown metric"):
        compare_distributions([1.0, 2.0, 3.0, 4.0], families=["norm"], metrics="bogus")
    with pytest.raises(ValueError, match="not both"):
        compare_distributions(
            [1.0, 2.0, 3.0, 4.0], families=["norm"], criterion="bic", metrics="ks"
        )


def test_extract_metric_value_and_rank_fits_uniformity() -> None:
    """MM03: extract root and diagnostic metrics uniformly; akaike_weight only for AIC."""
    sample_attempt = {
        "family": "norm",
        "status": "fitted",
        "eligible": True,
        "aic": 100.0,
        "aicc": 101.0,
        "bic": 105.0,
        "objective": 50.0,
        "distance": 0.12,
        "diagnostics": {
            "ks": {"statistic": 0.05},
            "cvm": {"statistic": 0.02},
            "ad": {"statistic": 0.35},
            "chi2": {"statistic": 4.2},
        },
    }
    assert extract_metric_value(sample_attempt, "aic") == 100.0
    assert extract_metric_value(sample_attempt, "ks") == 0.05
    assert extract_metric_value(sample_attempt, "cvm") == 0.02
    assert extract_metric_value(sample_attempt, "ad") == 0.35
    assert extract_metric_value(sample_attempt, "chi_square") == 4.2
    assert extract_metric_value({"aic": True}, "aic") is None
    assert extract_metric_value({"aic": float("nan")}, "aic") is None
    assert extract_metric_value({"diagnostics": {"ks": 0.09}}, "ks") == 0.09

    second_attempt = {
        "family": "laplace",
        "status": "fitted",
        "eligible": True,
        "aic": 102.0,
        "akaike_weight": 0.99,
        "diagnostics": {
            "ks": {"statistic": 0.03},
            "cvm": {"statistic": None},
            "ad": {"statistic": float("inf")},
            "chi_square": {"statistic": 2.1},
        },
    }
    failed_attempt = {"family": "cauchy", "status": "failed", "eligible": False, "aic": 10.0}

    aic_ranked = rank_fits([sample_attempt, second_attempt, failed_attempt], "aic")
    assert [item["family"] for item in aic_ranked] == ["norm", "laplace"]
    assert "akaike_weight" in aic_ranked[0]
    assert math.isclose(sum(item["akaike_weight"] for item in aic_ranked), 1.0)

    ks_ranked = rank_fits([sample_attempt, second_attempt, failed_attempt], "ks")
    assert [item["family"] for item in ks_ranked] == ["laplace", "norm"]
    assert ks_ranked[0]["score"] == 0.03
    assert ks_ranked[0]["delta"] == 0.0
    assert "akaike_weight" not in ks_ranked[0]
    assert "akaike_weight" not in ks_ranked[1]

    cvm_ranked = rank_fits([sample_attempt, second_attempt], "cvm")
    assert [item["family"] for item in cvm_ranked] == ["norm"]
    assert rank_fits([sample_attempt, second_attempt], "missing_metric") == []


def test_build_rank_consensus_coverage_and_tie_breaking() -> None:
    """MM06: complete coverage always beats partial coverage; deterministic tie-breaking."""
    assert build_rank_consensus({}, ["aic", "ks"]) == []
    assert build_rank_consensus({"aic": []}, []) == []
    assert build_rank_consensus({"aic": []}, ["aic"]) == []

    metric_rankings = {
        "aic": [
            {"family": "alpha", "rank": 1, "score": 10.0, "akaike_weight": 0.7},
            {"family": "beta", "rank": 2, "score": 11.0, "akaike_weight": 0.2},
            {"family": "gamma", "rank": 3, "score": 12.0, "akaike_weight": 0.1},
        ],
        "ks": [
            {"family": "beta", "rank": 1, "score": 0.02},
            {"family": "gamma", "rank": 2, "score": 0.03},
            {"family": "alpha", "rank": 3, "score": 0.04},
        ],
        "ad": [
            {"family": "alpha", "rank": 1, "score": 0.15},
            {"family": "beta", "rank": 2, "score": 0.20},
            # gamma has ad=None -> absent from ad ranking
        ],
    }
    consensus = build_rank_consensus(metric_rankings, ["aic", "ks", "ad"])
    assert [entry["family"] for entry in consensus] == ["alpha", "beta", "gamma"]
    alpha_row, beta_row, gamma_row = consensus

    # alpha & beta tie on complete_coverage and mean_rank=5/3; first_place_count (2 vs 1) breaks tie
    assert alpha_row["complete_coverage"] is True
    assert alpha_row["first_place_count"] == 2
    assert beta_row["first_place_count"] == 1
    assert math.isclose(alpha_row["mean_rank"], 5.0 / 3.0)
    assert "akaike_weight" not in alpha_row

    # gamma is partial coverage (missing ad) so it ranks after complete-coverage models
    assert gamma_row["complete_coverage"] is False
    assert gamma_row["missing_metrics"] == ["ad"]
    assert gamma_row["evaluated_metric_count"] == 2
    assert gamma_row["expected_metric_count"] == 3


def test_compare_distributions_backward_compatible_and_non_mle_and_small_sample() -> None:
    """MM02/MM04/MM05/MM08: default compatibility, non-MLE unavailable metrics, and small sample."""
    observations = [1.2, 1.8, 2.3, 2.9, 3.1, 3.6, 4.0, 4.5, 5.1, 5.9, 6.4, 7.2]
    legacy_comp = compare_distributions(
        observations,
        families=["norm", "laplace"],
        data_type="continuous",
        method="mle",
        workers=1,
    )
    explicit_aic = compare_distributions(
        observations,
        families=["norm", "laplace"],
        data_type="continuous",
        method="mle",
        metrics="aic",
        workers=1,
    )
    assert legacy_comp["rankings"][0]["criterion"] == "aic"
    assert explicit_aic["rankings"][0]["criterion"] == "aic"
    assert [f["family"] for f in legacy_comp["rankings"][0]["fits"]] == [
        f["family"] for f in explicit_aic["rankings"][0]["fits"]
    ]
    assert math.isclose(
        legacy_comp["rankings"][0]["fits"][0]["score"],
        explicit_aic["rankings"][0]["fits"][0]["score"],
    )

    # Non-MLE method with metrics="all": likelihood criteria are recorded in unavailable_metrics
    moments_all = compare_distributions(
        observations,
        families=["norm", "gamma"],
        data_type="continuous",
        method="moments",
        metrics="all",
        workers=1,
    )
    moments_group = moments_all["rankings"][0]
    assert moments_group["criterion"] == CONSENSUS_CRITERION
    unavailable_map = {
        entry["metric"]: entry["reason"] for entry in moments_group["unavailable_metrics"]
    }
    for lik_metric in ("aic", "aicc", "bic"):
        assert lik_metric in unavailable_map
        assert "maximum likelihood" in unavailable_map[lik_metric].lower()
    assert "ks" in moments_group["evaluated_metrics"]
    assert "cvm" in moments_group["evaluated_metrics"]

    # Non-MLE on small sample (n=8 < 10): likelihood metrics AND chi_square are unavailable
    small_moments_all = compare_distributions(
        observations[:8],
        families=["norm", "gamma"],
        data_type="continuous",
        method="moments",
        metrics="all",
        workers=1,
    )
    small_unavailable = {
        entry["metric"]: entry["reason"]
        for entry in small_moments_all["rankings"][0]["unavailable_metrics"]
    }
    assert "chi_square" in small_unavailable

    # Non-MLE method with single likelihood metric -> empty fits + unavailable_metrics
    moments_aic = compare_distributions(
        observations,
        families=["norm", "gamma"],
        data_type="continuous",
        method="moments",
        metrics="aic",
        workers=1,
    )
    assert moments_aic["rankings"][0]["fits"] == []
    assert moments_aic["rankings"][0]["unavailable_metrics"][0]["metric"] == "aic"

    # Tiny sample (n=3): aicc undefined for 2-param norm/laplace, chi_square undefined
    tiny_chi2 = compare_distributions(
        [1.0, 2.5, 4.0],
        families=["norm", "laplace"],
        data_type="continuous",
        method="mle",
        metrics="chi_square",
        workers=1,
    )
    assert tiny_chi2["rankings"][0]["fits"] == []
    assert tiny_chi2["rankings"][0]["unavailable_metrics"][0]["metric"] == "chi_square"

    # MM08: evaluate_alternatives works cleanly with ks and consensus
    ks_comp = compare_distributions(
        observations,
        families=["norm", "gamma", "laplace"],
        data_type="continuous",
        method="mle",
        metrics="ks",
        alternative_tolerances={"ks": 0.25},
        workers=1,
    )
    ks_selection = ks_comp["rankings"][0]["selection"]
    assert ks_selection["criterion"] == "ks"
    assert ks_selection["criterion_tolerance"] == 0.25

    consensus_comp = compare_distributions(
        observations,
        families=["norm", "gamma", "laplace"],
        data_type="continuous",
        method="mle",
        metrics=["aic", "ks", "ad"],
        alternative_tolerances={"consensus": 2.0},
        workers=1,
    )
    consensus_group = consensus_comp["rankings"][0]
    assert consensus_group["criterion"] == "consensus"
    consensus_selection = evaluate_alternatives(consensus_group, {"consensus": 2.0})
    assert consensus_selection["criterion"] == "consensus"


def test_analyze_dataset_single_and_consensus_reports_csv_and_plots(tmp_path: Path) -> None:
    """MM07: single-metric and multi-metric artifacts align report.md, results.csv, and plots."""
    csv_path = tmp_path / "measurements.csv"
    values = [
        "1.12",
        "1.48",
        "1.83",
        "2.05",
        "2.37",
        "2.61",
        "2.94",
        "3.15",
        "3.48",
        "3.82",
        "4.17",
        "4.59",
        "5.01",
        "5.44",
        "5.92",
    ]
    csv_path.write_text("duration_ms\n" + "\n".join(values) + "\n", encoding="utf-8")

    # 1. Single metric ("ks")
    ks_out_dir = tmp_path / "out_ks"
    ks_report = analyze_dataset(
        csv_path,
        columns=["duration_ms"],
        results_dir=ks_out_dir,
        families=["norm", "gamma", "lognorm"],
        data_type="continuous",
        method="mle",
        metrics="ks",
        workers=1,
    )
    ks_feature_dir = Path(ks_report["artifacts"]["features"]["duration_ms"])
    ks_md = (ks_feature_dir / "report.md").read_text(encoding="utf-8")
    assert "— KS" in ks_md
    assert (ks_feature_dir / "density.png").is_file()
    assert not (ks_feature_dir / "criteria.png").exists()
    assert not (ks_feature_dir / "series.png").exists()
    with (ks_feature_dir / "results.csv").open(encoding="utf-8", newline="") as handle:
        ks_rows = list(csv.reader(handle, delimiter=";"))
    assert tuple(ks_rows[0]) == CSV_COLUMNS
    assert ks_rows[1][7] == "ks"
    assert ks_rows[1][10] == ""  # no fabricated akaike_weight
    assert ks_rows[1][-4:] == ["", "", "", ""]

    # 2. Multi-metric ("all") on n=15 -> complete coverage across all 7 metrics
    all_out_dir = tmp_path / "out_all"
    all_report = analyze_dataset(
        csv_path,
        columns=["duration_ms"],
        results_dir=all_out_dir,
        families=["norm", "gamma", "lognorm"],
        data_type="continuous",
        method="mle",
        metrics="all",
        workers=1,
    )
    all_feature_dir = Path(all_report["artifacts"]["features"]["duration_ms"])
    all_md = (all_feature_dir / "report.md").read_text(encoding="utf-8")
    assert "Rank-Based Consensus Ranking" in all_md
    assert "#### Per-Metric Rankings" in all_md

    result_payload = json.loads((all_feature_dir / "result.json").read_text(encoding="utf-8"))
    group_payload = result_payload["comparison"]["rankings"][0]
    assert group_payload["criterion"] == "consensus"
    assert set(group_payload["metric_rankings"].keys()) == set(group_payload["evaluated_metrics"])

    with (all_feature_dir / "results.csv").open(encoding="utf-8", newline="") as handle:
        all_rows = list(csv.reader(handle, delimiter=";"))
    assert tuple(all_rows[0]) == CSV_COLUMNS
    assert all_rows[1][7] == "consensus"
    assert "/" in all_rows[1][24]  # evaluated_metrics e.g. 7/7
    assert all_rows[1][26] != ""  # mean_rank
    assert all_rows[1][27] != ""  # first_place_count

    # 3. Small sample (n=8): chi_square unavailable -> Unavailable Metrics section rendered
    small_csv = tmp_path / "small.csv"
    small_csv.write_text("duration_ms\n" + "\n".join(values[:8]) + "\n", encoding="utf-8")
    small_out_dir = tmp_path / "out_small_all"
    small_report = analyze_dataset(
        small_csv,
        columns=["duration_ms"],
        results_dir=small_out_dir,
        families=["norm", "gamma"],
        data_type="continuous",
        method="mle",
        metrics="all",
        workers=1,
    )
    small_feature_dir = Path(small_report["artifacts"]["features"]["duration_ms"])
    small_md = (small_feature_dir / "report.md").read_text(encoding="utf-8")
    assert "#### Unavailable Metrics" in small_md
    assert "`chi_square`" in small_md


def test_examples_use_library_metrics_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """MM09: examples/use_library.py --metrics ks and --metrics all execute cleanly."""
    use_library = _load_use_library_module()
    assert use_library.resolve_selected_metrics(None) == ["aic"]
    assert use_library.resolve_selected_metrics("ks") == "ks"
    assert use_library.resolve_selected_metrics(["aic", "all"]) == "all"
    assert use_library.resolve_selected_metrics(["aic", "ks"]) == ["aic", "ks"]

    previous_cwd = Path.cwd()
    os.chdir(tmp_path)
    try:
        results_ks = tmp_path / "results_ks"
        use_library.main(
            ["--metrics", "ks", "--families", "norm", "gamma", "--results", str(results_ks)]
        )
        ks_stdout = capsys.readouterr().out
        assert "Criterion   : KS" in ks_stdout
        assert list(results_ks.rglob("pdf.png"))

        results_all = tmp_path / "results_all"
        use_library.main(
            ["--metrics", "all", "--families", "norm", "gamma", "--results", str(results_all)]
        )
        all_stdout = capsys.readouterr().out
        assert "Criterion   : Consensus Mean Rank" in all_stdout
        assert "Coverage  :" in all_stdout
        assert "Per-metric Rank-1:" in all_stdout
        assert "KS=" in all_stdout
        assert list(results_all.rglob("density.png"))
    finally:
        os.chdir(previous_cwd)


@pytest.mark.parametrize(
    ("expected_family", "params", "seed_value", "expects_ad_boundary_none"),
    [
        ("norm", {"loc": 0.0, "scale": 1.0}, 2026113001, False),
        ("lognorm", {"s": 0.8, "loc": 0.0, "scale": 15.0}, 2026113002, False),
        ("weibull_min", {"c": 2.0, "loc": 0.0, "scale": 3.0}, 2026113003, False),
        ("uniform", {"loc": 0.0, "scale": 1.0}, 2026113004, True),
    ],
)
def test_multi_metric_consensus_on_known_synthetic_laws(
    expected_family: str,
    params: dict[str, float],
    seed_value: int,
    expects_ad_boundary_none: bool,
) -> None:
    """MM10: standalone multi-metric consensus & KS ranking across known laws (no scipy.stats)."""
    distribution = get_distribution(expected_family)
    observations = [
        float(val) for val in distribution.rvs(size=400, random_state=seed_value, **params)
    ]
    candidate_families = ["norm", "lognorm", "weibull_min", "uniform"]

    for module_name in ("scipy.stats", "sklearn"):
        assert module_name not in sys.modules

    comparison = compare_distributions(
        observations,
        data_type="continuous",
        families=candidate_families,
        metrics="all",
        workers=1,
    )
    group = comparison["rankings"][0]
    assert group["criterion"] == "consensus"
    assert group["evaluated_metrics"]
    expected_entry = next(item for item in group["fits"] if item["family"] == expected_family)
    if expects_ad_boundary_none:
        assert expected_entry["complete_coverage"] is False
        assert expected_entry["missing_metrics"] == ["ad"]
        assert math.isclose(expected_entry["mean_rank"], 1.0)
        ks_only = compare_distributions(
            observations,
            data_type="continuous",
            families=candidate_families,
            metrics="ks",
            workers=1,
        )
        assert ks_only["rankings"][0]["fits"][0]["family"] == expected_family
    else:
        assert group["fits"][0]["family"] == expected_family
        assert group["fits"][0]["complete_coverage"] is True
    assert "scipy.stats" not in sys.modules
    assert "sklearn" not in sys.modules
    assert fitcdf.__version__ == "0.6.10"
