"""Tests for public API facade, CSV I/O, dataset analysis, reports, and plotting."""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

import fitcdf
from fitcdf import (
    analyze_dataset,
    compare_distributions,
    normalize_dataset_name,
    plot_distributions,
    read_dataset,
    resolve_dataset_input,
    resolve_results_directory,
    summarize_observations,
)
from fitcdf.exclusive_plots import (
    _comparison_cell,
    _format_check_outcome,
    _format_duration,
    _format_precise_number,
    generate_exclusive_plots,
    model_role_label,
    selection_markdown,
)
from fitcdf.model_selection import evaluate_alternatives
from fitcdf.plotting import load_attempts_from_result
from fitcdf.reports import (
    CSV_COLUMNS,
    extract_ks_fields,
    format_cell,
    format_decision_criterion,
    generate_results_csv,
    save_reports,
)

PORTUGUESE_FORBIDDEN_TERMS = (
    "relatorio",
    "resultados",
    "densidade",
    "acumulada",
    "verossimilhanca",
    "ajustada",
    "incompativel",
)

EXPECTED_SEVEN_PLOTS = {
    "density.png",
    "cumulative.png",
    "quantiles.png",
    "probabilities.png",
    "survival.png",
    "pdf.png",
    "cdf.png",
}


def test_public_api_facade_and_isolated_imports() -> None:
    """Public fitcdf facade exposes exact v0.6.10 symbols with zero forbidden modules loaded."""
    assert fitcdf.__version__ == "0.6.10"
    expected_symbols = {
        "__version__",
        "SELECTABLE_METRICS",
        "analyze_dataset",
        "compare_distributions",
        "plot_distributions",
        "read_dataset",
        "summarize_observations",
        "normalize_dataset_name",
        "resolve_dataset_input",
        "resolve_results_directory",
        "catalog_snapshot",
        "list_available_families",
        "get_distribution",
        "estimate_parameters",
        "evaluate_model_adequacy",
        "predict_quantiles",
        "resample_parameter_uncertainty",
    }
    assert set(fitcdf.__all__) == expected_symbols
    assert set(dir(fitcdf)) == expected_symbols
    for symbol_name in expected_symbols:
        assert hasattr(fitcdf, symbol_name)
    with pytest.raises(AttributeError, match="no attribute"):
        _missing_attr = fitcdf.nonexistent_public_symbol
        assert _missing_attr is None

    loaded_forbidden = [
        module_name
        for module_name in sys.modules
        if module_name in {"scipy.stats", "rich", "distribution_lab"}
        or module_name.startswith(("scipy.stats.", "rich.", "distribution_lab."))
    ]
    assert loaded_forbidden == []


def test_data_io_resolution_and_csv_parsing(tmp_path: Path) -> None:
    """Exercise path resolution, results dir derivation, CSV delimiter/decimal, and errors."""
    assert normalize_dataset_name("Série_Dados #1 (Final).csv") == "Serie_Dados_1_Final"
    assert normalize_dataset_name("@@@.csv") == "dataset"

    # Single CSV directory
    single_dir = tmp_path / "single_ds"
    single_dir.mkdir()
    single_csv = single_dir / "measurements.csv"
    single_csv.write_text("signal\n1.0\n2.0\n3.0\n", encoding="utf-8")
    assert resolve_dataset_input(single_dir) == single_csv
    assert resolve_dataset_input(single_csv) == single_csv
    assert resolve_dataset_input(single_csv, file_name="measurements.csv") == single_csv
    with pytest.raises(ValueError, match="dataset directory"):
        resolve_dataset_input(single_csv, file_name="other.csv")
    with pytest.raises(FileNotFoundError, match="not found"):
        resolve_dataset_input(tmp_path / "does_not_exist.csv")

    # Empty directory
    empty_dir = tmp_path / "empty_ds"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No CSV file found"):
        resolve_dataset_input(empty_dir)

    # Multi-CSV directory with valid file_name, missing file, absolute path, and traversal
    multi_dir = tmp_path / "multi_ds"
    multi_dir.mkdir()
    first_csv = multi_dir / "alpha.csv"
    second_csv = multi_dir / "beta.csv"
    first_csv.write_text("col\n1\n2\n", encoding="utf-8")
    second_csv.write_text("col\n3\n4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="multiple CSV files"):
        resolve_dataset_input(multi_dir)
    assert resolve_dataset_input(multi_dir, file_name="beta.csv") == second_csv
    with pytest.raises(ValueError, match="relative path"):
        resolve_dataset_input(multi_dir, file_name=str(first_csv.resolve()))
    with pytest.raises(ValueError, match="escape"):
        resolve_dataset_input(multi_dir, file_name="../single_ds/measurements.csv")
    with pytest.raises(FileNotFoundError, match="not found in directory"):
        resolve_dataset_input(multi_dir, file_name="missing.csv")

    # resolve_results_directory
    explicit_dir = tmp_path / "custom_out"
    assert resolve_results_directory(single_csv, explicit_dir) == explicit_dir
    assert (
        resolve_results_directory(single_dir, None, execution_dir=tmp_path)
        == tmp_path / "fit_results_measurements"
    )
    with pytest.raises(ValueError, match="valid path"):
        resolve_results_directory(single_csv, "   ")

    # Delimiter detection (, ; \t |), comma decimal, empty lines, quality counters
    for delimiter, suffix in ((",", "comma"), (";", "semi"), ("\t", "tab"), ("|", "pipe")):
        delim_csv = tmp_path / f"sample_{suffix}.csv"
        delim_csv.write_text(
            f"col_a{delimiter}col_b\n1.5{delimiter}2.5\n\n3.5{delimiter}4.5\n",
            encoding="utf-8",
        )
        profile, cols = read_dataset(delim_csv)
        assert profile["separator"] == delimiter
        assert profile["rows"] == 2
        assert profile["empty_lines"] == 1
        assert cols["col_a"]["values"] == [1.5, 3.5]

    euro_csv = tmp_path / "euro_decimal.csv"
    euro_csv.write_text(
        "measure;notes\n1,25;10,5\n;text\ninf;nan\n2,75;20,0\n",
        encoding="utf-8",
    )
    euro_profile, euro_cols = read_dataset(euro_csv, decimal=",")
    assert euro_profile["separator"] == ";"
    assert euro_profile["decimal"] == ","
    assert euro_cols["measure"]["values"] == [1.25, 2.75]
    assert euro_cols["measure"]["missing"] == 1
    assert euro_cols["measure"]["non_finite"] == 1
    assert euro_cols["notes"]["non_numeric"] == 1
    assert euro_cols["notes"]["non_finite"] == 1

    # CSV parsing validation errors
    with pytest.raises(ValueError, match="Decimal separator"):
        read_dataset(single_csv, decimal=";")
    with pytest.raises(ValueError, match="distinct"):
        read_dataset(single_csv, separator=",", decimal=",")

    bad_header_csv = tmp_path / "bad_header.csv"
    bad_header_csv.write_text("col_a,\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty column names"):
        read_dataset(bad_header_csv)

    dup_header_csv = tmp_path / "dup_header.csv"
    dup_header_csv.write_text("col_a,col_a\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate columns"):
        read_dataset(dup_header_csv)

    malformed_csv = tmp_path / "malformed.csv"
    malformed_csv.write_text("col_a,col_b\n1,2\n3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Field count"):
        read_dataset(malformed_csv)

    header_only_csv = tmp_path / "header_only.csv"
    header_only_csv.write_text("col_a,col_b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no observations"):
        read_dataset(header_only_csv)

    # summarize_observations
    summary_valid = summarize_observations([0.0, -1.5, 2.0, math.nan], {"missing": 1})
    assert summary_valid["valid"] == 3
    assert summary_valid["missing"] == 1
    assert summary_valid["non_finite"] == 1
    assert summary_valid["fractional"] == 1
    assert summary_valid["zeros"] == 1
    assert summary_valid["negatives"] == 1
    assert summary_valid["total"] == 5

    summary_empty = summarize_observations([])
    assert summary_empty["valid"] == 0
    assert summary_empty["mean"] is None


def test_analyze_dataset_default_folder_artifacts_and_english_contract(tmp_path: Path) -> None:
    """Folder input without results_dir creates fit_results_<name> with full English artifacts."""
    rng = np.random.default_rng(202605)
    dataset_dir = tmp_path / "sensor_bundle"
    dataset_dir.mkdir()
    csv_path = dataset_dir / "sensor_log.csv"
    continuous_vals = rng.normal(loc=15.0, scale=3.0, size=90)
    discrete_vals = rng.poisson(lam=4.0, size=90)
    rows = ["voltage,pulse_count,unused_col"] + [
        f"{cont_val:.6f},{int(disc_val)},0"
        for cont_val, disc_val in zip(continuous_vals, discrete_vals, strict=True)
    ]
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    stage_events: list[tuple[str, str]] = []
    summary_events: list[str] = []
    column_events: list[str] = []

    previous_cwd = Path.cwd()
    os.chdir(tmp_path)
    try:
        report = analyze_dataset(
            dataset_dir,
            columns=["voltage", "pulse_count"],
            ignore=["unused_col"],
            data_type="both",
            families=["norm", "laplace", "poisson", "geom"],
            workers=1,
            budget=1500,
            stage_progress=lambda stage, target: stage_events.append((stage, target)),
            summary_progress=lambda col, _summary: summary_events.append(col),
            progress=column_events.append,
            audit_metadata={"audit_id": "test-run-001"},
        )
    finally:
        os.chdir(previous_cwd)

    expected_base = tmp_path / "fit_results_sensor_log"
    assert expected_base.is_dir()
    assert report["statuses"]["analyzed"] == 2
    assert report["statuses"]["ignored"] == 1
    assert report["audit"]["audit_id"] == "test-run-001"
    assert len(stage_events) >= 2
    assert set(summary_events) == {"voltage", "pulse_count"}
    assert set(column_events) == {"voltage", "pulse_count"}

    artifacts = report["artifacts"]
    run_dir = Path(artifacts["directory"])
    assert run_dir.resolve().is_relative_to(expected_base.resolve())
    manifest_path = Path(artifacts["manifest"])
    assert manifest_path.is_file()
    manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_payload["schema_version"] == "2.0"

    for feature_name in ("voltage", "pulse_count"):
        feature_dir = Path(artifacts["features"][feature_name])
        assert feature_dir.is_dir()
        report_md = feature_dir / "report.md"
        result_json = feature_dir / "result.json"
        results_csv = feature_dir / "results.csv"
        assert report_md.is_file()
        assert result_json.is_file()
        assert results_csv.is_file()

        png_names = {png_file.name for png_file in feature_dir.glob("*.png")}
        assert png_names == EXPECTED_SEVEN_PLOTS

        # Verify results.csv has 28 exact English columns (24 base + 4 consensus) and ';'
        with results_csv.open(encoding="utf-8", newline="") as csv_handle:
            reader = csv.reader(csv_handle, delimiter=";")
            header = next(reader)
            data_rows = list(reader)
        assert tuple(header) == CSV_COLUMNS
        assert len(header) == 28
        assert len(data_rows) >= 2

        # Verify exclusive model directory artifacts
        exclusive_list = artifacts["feature_files"][feature_name]["exclusive_models"]
        assert exclusive_list
        for exclusive_entry in exclusive_list:
            model_pdf = feature_dir / exclusive_entry["pdf"]
            model_cdf = feature_dir / exclusive_entry["cdf"]
            model_report = feature_dir / exclusive_entry["report"]
            assert model_pdf.is_file()
            assert model_cdf.is_file()
            assert model_report.is_file()
            assert "models/" in exclusive_entry["directory"]

        # Verify ZERO forbidden Portuguese terms in filenames and generated text artifacts
        all_paths_text = " ".join(
            item.relative_to(feature_dir).as_posix().lower() for item in feature_dir.rglob("*")
        )
        report_text = report_md.read_text(encoding="utf-8").lower()
        csv_text = results_csv.read_text(encoding="utf-8").lower()
        json_text = result_json.read_text(encoding="utf-8").lower()
        for forbidden_word in PORTUGUESE_FORBIDDEN_TERMS:
            assert forbidden_word not in all_paths_text
            assert forbidden_word not in report_text
            assert forbidden_word not in csv_text
            assert forbidden_word not in json_text


def test_analyze_dataset_edge_column_statuses_and_validation_errors(tmp_path: Path) -> None:
    """Cover non_numeric, invalid_data, constant, insufficient, no_eligible_fit, and errors."""
    edge_csv = tmp_path / "edge_cases.csv"
    edge_csv.write_text(
        "text_only,with_missing,constant_col,fractional_col\n"
        "alpha,1.0,7.0,1.25\n"
        "beta,,7.0,2.75\n"
        "gamma,3.0,7.0,3.50\n",
        encoding="utf-8",
    )
    explicit_out = tmp_path / "explicit_artifacts"
    report = analyze_dataset(
        edge_csv,
        columns=["text_only", "with_missing", "constant_col", "fractional_col"],
        data_type="discrete",
        families=["poisson"],
        results_dir=explicit_out,
        workers=1,
    )
    assert report["columns"]["text_only"]["status"] == "non_numeric"
    assert report["columns"]["with_missing"]["status"] == "invalid_data"
    assert report["columns"]["constant_col"]["status"] == "constant"
    assert report["columns"]["fractional_col"]["status"] == "no_eligible_fit"
    assert explicit_out.is_dir()

    # Single-observation CSV -> insufficient status
    tiny_csv = tmp_path / "tiny.csv"
    tiny_csv.write_text("only_one\n42.0\n", encoding="utf-8")
    tiny_report = analyze_dataset(tiny_csv, columns=["only_one"], save_artifacts=False)
    assert tiny_report["columns"]["only_one"]["status"] == "insufficient"

    # Incompatible column (e.g., negative value with 2P truncated Weibull or bad family combo)
    neg_csv = tmp_path / "negative.csv"
    neg_csv.write_text("signal\n-5.0\n-2.0\n1.0\n3.0\n", encoding="utf-8")
    incompat_report = analyze_dataset(
        neg_csv,
        columns=["signal"],
        data_type="discrete",
        families=["norm"],
        save_artifacts=False,
    )
    assert incompat_report["columns"]["signal"]["status"] == "incompatible"

    # API argument validations
    with pytest.raises(ValueError, match="not a string"):
        analyze_dataset(edge_csv, columns="constant_col", save_artifacts=False)
    with pytest.raises(ValueError, match="at least one column"):
        analyze_dataset(edge_csv, columns=[], save_artifacts=False)
    with pytest.raises(ValueError, match="ignore"):
        analyze_dataset(
            edge_csv, columns=["constant_col"], ignore="text_only", save_artifacts=False
        )
    with pytest.raises(ValueError, match="not found"):
        analyze_dataset(edge_csv, columns=["ghost_column"], save_artifacts=False)
    with pytest.raises(ValueError, match="No columns remain"):
        analyze_dataset(
            edge_csv, columns=["constant_col"], ignore=["constant_col"], save_artifacts=False
        )


def test_plotting_api_formats_saved_results_and_error_validations(tmp_path: Path) -> None:
    """Exercise plot_distributions with in-memory, CSV/dir, pre-fitted attempts, and formats."""
    rng = np.random.default_rng(202606)
    cont_sample = rng.normal(loc=8.0, scale=1.5, size=80)
    disc_sample = rng.poisson(lam=3.5, size=80).astype(float)

    # 1. In-memory continuous plotting with tuple families and default fit_results_<name>
    previous_cwd = Path.cwd()
    os.chdir(tmp_path)
    try:
        default_plot = plot_distributions(
            cont_sample,
            "beam_load",
            "continuous",
            ("norm", "laplace"),
            image_format="png",
        )
    finally:
        os.chdir(previous_cwd)
    assert default_plot["success"] is True
    assert (
        Path(default_plot["directory"])
        .resolve()
        .is_relative_to((tmp_path / "fit_results_beam_load").resolve())
    )
    for asset_key in ("pdf", "cdf", "pdf_cdf", "parameters", "plot"):
        assert Path(default_plot["files"][asset_key]).is_file()
    assert default_plot["ks_analysis"] is not None

    # 2. Dataset directory input, SVG format, mark_ks=False
    ds_dir = tmp_path / "plot_ds"
    ds_dir.mkdir()
    ds_csv = ds_dir / "counts_data.csv"
    ds_csv.write_text(
        "events,bad_col\n" + "\n".join(f"{int(val)},text" for val in disc_sample) + "\n",
        encoding="utf-8",
    )
    svg_out = tmp_path / "svg_plots"
    disc_plot = plot_distributions(
        ds_dir,
        "events",
        "discrete",
        ["poisson", "geom"],
        results_dir=svg_out,
        image_format="svg",
        mark_ks=False,
    )
    assert disc_plot["success"] is True
    assert disc_plot["files"]["pdf"].endswith(".svg")
    assert disc_plot["ks_analysis"] is None

    # 3. Pre-fitted attempts loaded from saved result.json via load_attempts_from_result + PDF
    analysis_out = tmp_path / "analysis_for_plot"
    analysis_report = analyze_dataset(
        ds_csv,
        columns=["events"],
        data_type="discrete",
        families=["poisson", "geom"],
        results_dir=analysis_out,
        workers=1,
    )
    result_json_path = Path(analysis_report["artifacts"]["feature_files"]["events"]["json"])
    loaded_comp, loaded_attempts, missing_fams = load_attempts_from_result(
        result_json_path, ["poisson", "geom", "zipf"]
    )
    assert len(loaded_attempts) == 2
    assert missing_fams == ["zipf"]

    pdf_out = tmp_path / "pdf_plots"
    prefitted_plot = plot_distributions(
        disc_sample,
        "events",
        loaded_comp,
        loaded_attempts,
        destination=pdf_out,
        image_format="pdf",
        missing=missing_fams,
        dataset_path=ds_csv,
    )
    assert prefitted_plot["success"] is True
    assert prefitted_plot["files"]["cdf"].endswith(".pdf")
    params_md = Path(prefitted_plot["files"]["parameters"]).read_text(encoding="utf-8")
    assert "`zipf`" in params_md

    # Error validations for load_attempts_from_result and plot_distributions
    no_comp_json = tmp_path / "no_comp.json"
    no_comp_json.write_text(json.dumps({"feature": "empty"}), encoding="utf-8")
    with pytest.raises(ValueError, match="comparison payload"):
        load_attempts_from_result(no_comp_json, ["norm"])

    with pytest.raises(ValueError, match="Invalid image format"):
        plot_distributions(cont_sample, "feat", "continuous", ["norm"], image_format="jpg")
    with pytest.raises(ValueError, match="sequence"):
        plot_distributions(cont_sample, "feat", "continuous", "norm")
    with pytest.raises(ValueError, match="at least one"):
        plot_distributions(cont_sample, "feat", "continuous", [], results_dir=tmp_path)
    with pytest.raises(ValueError, match="'all' is not accepted"):
        plot_distributions(cont_sample, "feat", "continuous", ["all"], results_dir=tmp_path)
    with pytest.raises(ValueError, match="at most 10"):
        plot_distributions(
            cont_sample,
            "feat",
            "continuous",
            ["norm"] * 11,
            results_dir=tmp_path,
        )
    with pytest.raises(ValueError, match="non-empty"):
        plot_distributions([], "feat", "continuous", ["norm"], results_dir=tmp_path)
    with pytest.raises(ValueError, match="finite"):
        plot_distributions([1.0, math.nan], "feat", "continuous", ["norm"], results_dir=tmp_path)
    with pytest.raises(ValueError, match="valid path"):
        plot_distributions(cont_sample, "feat", "continuous", ["norm"], results_dir="  ")
    with pytest.raises(ValueError, match="continuous"):
        plot_distributions(cont_sample, "feat", "both", ["norm"], results_dir=tmp_path)
    with pytest.raises(ValueError, match="comparison dictionary"):
        plot_distributions(cont_sample, "feat", 123, ["norm"], results_dir=tmp_path)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="was not found"):
        plot_distributions(ds_csv, "nonexistent_col", "discrete", ["poisson"], results_dir=tmp_path)
    with pytest.raises(ValueError, match="missing, non-numeric, or non-finite"):
        plot_distributions(ds_csv, "bad_col", "discrete", ["poisson"], results_dir=tmp_path)


def test_exclusive_plots_helpers_and_csv_generation(tmp_path: Path) -> None:
    """Exercise exclusive_plots formatting, alternative report generation, and report helpers."""
    assert "Winner" in model_role_label("winner")
    assert "Alternative" in model_role_label("alternative")
    assert "Not selected" in model_role_label("excluded")
    assert model_role_label("custom_role") == "custom_role"

    assert _format_precise_number(None) == "not reported"
    assert _format_precise_number("raw_label") == "raw_label"
    assert _format_precise_number(math.inf) == "non-finite"
    assert _format_precise_number(1e-8) == "0.00000001"
    assert _format_precise_number(0.0) == "0"
    assert _format_duration(None) == "not reported"
    assert _format_check_outcome(None) == "not demonstrated"
    assert _format_check_outcome(True) == "satisfied"
    assert _format_check_outcome(False) == "not satisfied"
    assert _comparison_cell("superior", None) == "not reported"
    assert _comparison_cell("ks_close", True) == "Yes"
    assert _comparison_cell("ks_close", False) == "No"
    assert _comparison_cell("criterion_delta", -0.25) == "0.25"
    assert _comparison_cell("candidate_duration", 0.0125) == "0.0125"
    assert _comparison_cell("superior", "a|b") == "a\\|b"

    empty_selection_md = selection_markdown(
        {"method": "mle", "data_type": "continuous", "criterion": "aic"},
        {"criterion_tolerance": None, "ks_tolerance": 0.01, "evaluated_candidates": []},
    )
    assert "No eligible candidate leads this ranking group." in empty_selection_md
    assert "No operational alternative was selected in this group." in empty_selection_md

    # Generate exclusive plots including BOTH winner AND selected operational alternative
    sample = np.linspace(1.0, 10.0, 40)
    winner_fit = {
        "family": "gamma",
        "name": "Gamma",
        "data_type": "continuous",
        "method": "mle",
        "status": "fitted",
        "eligible": True,
        "aic": 120.0,
        "score": 120.0,
        "parameters": {"a": 3.0, "loc": 0.0, "scale": 1.8},
        "duration_seconds": 0.50,
        "evaluations": 150,
        "free_parameter_count": 2,
        "ks": 0.05,
        "diagnostics": {
            "ks": {"statistic": 0.05},
            "ks_analysis": {
                "statistic": 0.05,
                "x_max": 5.0,
                "empirical_cdf_at_max": 0.5,
                "theoretical_cdf_at_max": 0.45,
            },
        },
    }
    alternative_fit = {
        "family": "norm",
        "name": "Normal",
        "data_type": "continuous",
        "method": "mle",
        "status": "fitted",
        "eligible": True,
        "aic": 120.8,
        "score": 120.8,
        "parameters": {"loc": 5.5, "scale": 2.6},
        "parameter_bounds": {"loc": (0.0, 10.0), "scale": (0.1, 10.0)},
        "duration_seconds": 0.02,
        "evaluations": 0,
        "free_parameter_count": 2,
        "diagnostics": {
            "ks": {"statistic": 0.055},
            "ks_analysis": {
                "statistic": 0.055,
                "x_max": 5.0,
                "empirical_cdf_at_max": 0.5,
                "theoretical_cdf_at_max": 0.445,
            },
        },
    }
    group = {
        "method": "mle",
        "data_type": "continuous",
        "criterion": "aic",
        "fits": [winner_fit, alternative_fit],
    }
    selection = evaluate_alternatives(group, tolerances={"aic": 2.0}, ks_tolerance=0.02)
    assert selection["alternatives"] == ["norm"]
    exclusive_dir = tmp_path / "exclusive_alt_test"
    exclusive_dir.mkdir()
    exclusive_artifacts = generate_exclusive_plots(
        exclusive_dir, "load_signal", sample, group, selection
    )
    assert len(exclusive_artifacts) == 2
    alt_report_text = (exclusive_dir / exclusive_artifacts[1]["report"]).read_text(encoding="utf-8")
    assert "Operational alternative" in alt_report_text
    assert "| Higher-Ranked Model |" in alt_report_text
    sel_md_with_alt = selection_markdown(group, selection, exclusive_artifacts)
    assert "Alternative (lower observed estimation effort)" in sel_md_with_alt

    # Missing family in fits_by_family is safely skipped
    selection_with_ghost = {
        **selection,
        "evaluated_candidates": [
            {"family": "ghost_family", "rank": 3, "role": "alternative", "selected": True}
        ],
    }
    assert (
        generate_exclusive_plots(exclusive_dir, "load_signal", sample, group, selection_with_ghost)
        == []
    )

    # Reports helpers: format_cell, extract_ks_fields, format_decision_criterion all codes
    assert format_cell(math.nan) == "N/A"
    assert format_cell(None) == "N/A"
    assert format_cell(True) == "Yes"
    assert format_cell(False) == "No"
    assert extract_ks_fields(None) is None
    assert extract_ks_fields({"statistic": 0.1}) is None
    assert (
        extract_ks_fields(
            {
                "statistic": math.nan,
                "x_max": 1.0,
                "empirical_cdf_at_max": 0.5,
                "theoretical_cdf_at_max": 0.4,
            }
        )
        is None
    )

    criterion_samples = [
        {
            "code": "parameter_bounds",
            "evidence": {
                "parameter": "scale",
                "value": 10.0,
                "bounds": [0.1, 10.0],
                "distance": 0.0,
                "tolerance": 0.001,
            },
            "rule": "Check bounds.",
            "blocking": False,
        },
        {
            "code": "parameter_bounds",
            "evidence": {"parameter": "scale", "value": math.inf, "bounds": "bad"},
            "rule": "Check bounds.",
        },
        {
            "code": "domain_support",
            "evidence": {
                "endpoint": "lower",
                "nature": "estimated",
                "observed": 1.0,
                "boundary": 1.0,
                "distance": 0.0,
                "tolerance": 0.001,
            },
            "rule": "Inspect support.",
            "blocking": False,
        },
        {
            "code": "finite_log_likelihood",
            "evidence": {"criterion": "aicc", "sample_size": 3, "free_parameter_count": 2},
            "rule": "Criterion must be finite.",
            "blocking": True,
        },
        {
            "code": "singular_density",
            "evidence": {
                "max_log_difference": 12.0,
                "log_threshold": 4.6,
                "affected_observations": 1,
                "offset": 1e-7,
            },
            "rule": "Suspend on spike.",
            "blocking": True,
        },
        {
            "code": "tail_information",
            "evidence": {"transition": -3.0, "minimum": 0.0, "maximum": 5.0},
            "rule": "Inspect tail.",
            "blocking": False,
        },
        {
            "code": "optimizer_convergence",
            "evidence": {
                "evaluations": 500,
                "requested_budget": 500,
                "optimizer_message": "Budget exhausted.",
            },
            "rule": "Confirm convergence.",
            "blocking": True,
        },
        {
            "code": "custom_msg",
            "message": "Explicit custom detail.",
            "rule": "Custom rule.",
        },
        {
            "code": "custom_dict",
            "evidence": {"alpha": 1.5, "beta": None, "tag": "ok"},
            "rule": "Dict evidence rule.",
        },
        {
            "code": "custom_empty",
            "rule": "Empty evidence rule.",
        },
    ]
    for crit_entry in criterion_samples:
        rendered = format_decision_criterion(crit_entry)
        assert f"[{crit_entry['code']}]" in rendered

    # save_reports with selection=None, legacy flat comparison config, warnings, and missing bounds
    comp = compare_distributions(
        [1.1, 2.3, 3.0, 4.2, 5.1, 6.4, 7.2, 8.8],
        data_type="continuous",
        families=["norm", "laplace"],
        workers=1,
    )
    csv_text = generate_results_csv(comp)
    rows = list(csv.reader(csv_text.splitlines(), delimiter=";"))
    assert tuple(rows[0]) == CSV_COLUMNS
    assert len(rows) == 3

    flat_comp = {
        "data_type": "continuous",
        "method": "mle",
        "criterion": "aic",
        "sample_size": 8,
        "rankings": [
            {
                "data_type": "continuous",
                "method": "mle",
                "criterion": "aic",
                "fits": comp["rankings"][0]["fits"],
            }
        ],
        "attempts": [
            {
                **comp["attempts"][0],
                "warnings": ["Advisory warning for coverage."],
                "parameter_bounds": {},
                "bounds": {},
            },
            {
                **comp["attempts"][1],
                "parameters": None,
            },
        ],
    }
    manual_report = {
        "profile": {"file": "in_memory.csv", "rows": 8, "columns": 1},
        "columns": {
            "feat_x": {
                "status": "analyzed",
                "numeric_observations": 8,
                "quality": {"missing": 0, "non_numeric": 0, "non_finite": 0},
                "summary": summarize_observations([1.1, 2.3, 3.0, 4.2, 5.1, 6.4, 7.2, 8.8]),
                "comparison": flat_comp,
            }
        },
    }
    saved_manual = save_reports(
        manual_report,
        {"feat_x": [1.1, 2.3, 3.0, 4.2, 5.1, 6.4, 7.2, 8.8]},
        tmp_path / "manual_reports",
    )
    assert Path(saved_manual["feature_files"]["feat_x"]["report"]).is_file()

    # Additional plotting.py edge branches: dataset_path default results_dir, >10 dict attempts,
    # invalid data_type fallback, unranked/failed attempts, and config method fallback.
    sample_csv = tmp_path / "plot_source.csv"
    sample_csv.write_text("val\n1.0\n2.0\n3.0\n4.0\n5.0\n", encoding="utf-8")
    previous_cwd = Path.cwd()
    os.chdir(tmp_path)
    try:
        ds_path_plot = plot_distributions(
            [1.0, 2.0, 3.0, 4.0, 5.0],
            "val",
            {
                "data_type": "both",
                "rankings": [],
            },
            [
                {
                    "family": "norm",
                    "name": "Normal",
                    "status": "fitted",
                    "parameters": {"loc": 3.0, "scale": 1.4},
                },
                {
                    "family": "gamma",
                    "name": "Gamma",
                    "status": "failed",
                    "reason": "Did not converge.",
                },
            ],
            dataset_path=sample_csv,
        )
    finally:
        os.chdir(previous_cwd)
    assert ds_path_plot["success"] is True
    assert (
        Path(ds_path_plot["directory"])
        .resolve()
        .is_relative_to((tmp_path / "fit_results_plot_source").resolve())
    )

    with pytest.raises(ValueError, match="at most 10"):
        plot_distributions(
            [1.0, 2.0, 3.0, 4.0],
            "val",
            {"data_type": "continuous", "rankings": []},
            [{"family": "norm", "status": "failed"}] * 11,
            results_dir=tmp_path / "too_many_dict",
        )

    nested_method_json = tmp_path / "nested_method.json"
    nested_method_json.write_text(
        json.dumps(
            {
                "comparison": {
                    "configuration": {"method": "mle"},
                    "attempts": [
                        {"family": "norm", "method": "moments", "status": "fitted"},
                        {"family": "norm", "method": "mle", "status": "fitted"},
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    _loaded_c, loaded_a, loaded_m = load_attempts_from_result(nested_method_json, ["norm"])
    assert len(loaded_a) == 1
    assert loaded_a[0]["method"] == "mle"
    assert loaded_m == []


def test_plot_top_k_default_and_configuration(tmp_path: Path) -> None:
    """plot_top_k defaults to 3, supports custom values, and rejects invalid inputs."""
    import inspect

    from fitcdf.reports import DEFAULT_PLOT_TOP_K, generate_plots, save_reports

    assert DEFAULT_PLOT_TOP_K == 3
    assert inspect.signature(fitcdf.analyze_dataset).parameters["plot_top_k"].default == 3
    assert inspect.signature(save_reports).parameters["plot_top_k"].default == 3
    assert inspect.signature(generate_plots).parameters["plot_top_k"].default == 3

    rng = np.random.default_rng(20261028)
    values = rng.normal(loc=10.0, scale=2.5, size=80)
    csv_path = tmp_path / "top_k_sample.csv"
    csv_path.write_text(
        "value\n" + "\n".join(f"{val:.6f}" for val in values) + "\n",
        encoding="utf-8",
    )

    for invalid_k in (0, -2, True, False, 2.5):
        with pytest.raises(ValueError, match="plot_top_k"):
            fitcdf.analyze_dataset(
                csv_path,
                columns=["value"],
                results_dir=tmp_path / "invalid",
                families=["norm", "logistic"],
                data_type="continuous",
                method="mle",
                plot_top_k=invalid_k,  # type: ignore[arg-type]
                workers=1,
            )

    default_run = fitcdf.analyze_dataset(
        csv_path,
        columns=["value"],
        results_dir=tmp_path / "default_k",
        families=["norm", "logistic", "laplace", "gumbel_r", "uniform"],
        data_type="continuous",
        method="mle",
        workers=1,
    )
    custom_run = fitcdf.analyze_dataset(
        csv_path,
        columns=["value"],
        results_dir=tmp_path / "custom_k4",
        families=["norm", "logistic", "laplace", "gumbel_r", "uniform"],
        data_type="continuous",
        method="mle",
        plot_top_k=4,
        workers=1,
    )
    default_dir = Path(default_run["artifacts"]["features"]["value"])
    custom_dir = Path(custom_run["artifacts"]["features"]["value"])
    assert (default_dir / "density.png").is_file()
    assert (custom_dir / "density.png").is_file()
    assert (default_dir / "density.png").read_bytes() != (custom_dir / "density.png").read_bytes()
