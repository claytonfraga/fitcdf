"""Goodness-of-fit diagnostics and parametric bootstrap calibration for fitcdf.

Evaluates Kolmogorov-Smirnov, Cramer-von Mises, Anderson-Darling, and
chi-square discrepancy statistics without fabricating naive p-values for
estimated parameters. Optional parametric bootstrap calibration draws synthetic
samples from the fitted law and refits in every replicate.
"""

from __future__ import annotations

import inspect
import math
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np

from fitcdf.acceleration import compute_gpu_distances, select_backend
from fitcdf.distributions import get_distribution
from fitcdf.distributions.poisson_binomial import PoissonBinomialModel

__all__ = [
    "freeze_distribution",
    "evaluate_diagnostics",
    "compute_ks_analysis",
]


def _freeze_from_model(model: Any, parameters: dict[str, Any]) -> Any:
    """Bind concrete parameters to a resolved distribution model."""
    if isinstance(model, PoissonBinomialModel) or (
        getattr(model, "identifier", None) == "poisson_binomial"
    ):
        loc_value = float(parameters.get("loc", 0.0))
        if "probabilities" in parameters:
            return model.freeze(parameters["probabilities"], loc=loc_value)
        if "p" in parameters:
            return model.freeze(parameters["p"], loc=loc_value)
        raise ValueError("Poisson-binomial requires 'probabilities' or 'p' in parameters.")
    return model.freeze(**parameters)


def freeze_distribution(family: str | Any, parameters: dict[str, Any]) -> Any:
    """Resolve a distribution family by identifier and return a frozen model."""
    model = get_distribution(family) if isinstance(family, str) else family
    return _freeze_from_model(model, parameters)


def _finite_metric(value: float, reason_when_finite: str | None = None) -> dict[str, Any]:
    """Package a descriptive statistic without fabricating values when non-finite."""
    numeric = float(value)
    if math.isfinite(numeric):
        return {
            "statistic": numeric,
            "p_value": None,
            "reason": reason_when_finite
            or "Uncalibrated descriptive statistic: parameters were estimated from the sample.",
        }
    return {
        "statistic": None,
        "p_value": None,
        "reason": "Statistic is not finite; inspect distribution support and tails.",
    }


def compute_ks_analysis(
    sorted_sample: np.ndarray,
    cdf_values: np.ndarray,
    *,
    left_cdf_values: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact one-sample Kolmogorov-Smirnov statistic and critical point details."""
    sample_array = np.asarray(sorted_sample, dtype=float)
    cdf_array = np.asarray(cdf_values, dtype=float)
    if sample_array.ndim != 1 or sample_array.size == 0:
        raise ValueError("sorted_sample must be a non-empty one-dimensional array.")
    if cdf_array.shape != sample_array.shape:
        raise ValueError("cdf_values must have the same shape as sorted_sample.")
    left_array = np.asarray(left_cdf_values, dtype=float) if left_cdf_values is not None else None
    if left_array is not None and left_array.shape != sample_array.shape:
        raise ValueError("left_cdf_values must have the same shape as sorted_sample.")

    if sample_array.size > 1 and not np.all(sample_array[:-1] <= sample_array[1:]):
        order = np.argsort(sample_array, kind="mergesort")
        sample_array = sample_array[order]
        cdf_array = cdf_array[order]
        if left_array is not None:
            left_array = left_array[order]

    sample_size = int(sample_array.size)
    unique_values, first_indices, counts = np.unique(
        sample_array, return_index=True, return_counts=True
    )
    theoretical_right = cdf_array[first_indices]
    theoretical_left = left_array[first_indices] if left_array is not None else theoretical_right

    if not (np.all(np.isfinite(theoretical_right)) and np.all(np.isfinite(theoretical_left))):
        return {
            "statistic": None,
            "x_max": None,
            "empirical_cdf_at_max": None,
            "theoretical_cdf_at_max": None,
            "signed_difference": None,
            "side": None,
            "direction": None,
        }

    clipped_right = np.clip(theoretical_right, 0.0, 1.0)
    clipped_left = np.clip(theoretical_left, 0.0, 1.0)
    empirical_right = np.cumsum(counts, dtype=float) / float(sample_size)
    empirical_left = empirical_right - counts.astype(float) / float(sample_size)

    upper_diff = empirical_right - clipped_right
    lower_diff = empirical_left - clipped_left
    discrepancies = np.column_stack((np.abs(upper_diff), np.abs(lower_diff)))
    best_value_index, best_side_index = divmod(int(np.argmax(discrepancies)), 2)

    empirical_at_max = float(
        empirical_right[best_value_index]
        if best_side_index == 0
        else empirical_left[best_value_index]
    )
    theoretical_at_max = float(
        clipped_right[best_value_index] if best_side_index == 0 else clipped_left[best_value_index]
    )
    signed_difference = float(empirical_at_max - theoretical_at_max)
    return {
        "statistic": float(discrepancies[best_value_index, best_side_index]),
        "x_max": float(unique_values[best_value_index]),
        "empirical_cdf_at_max": empirical_at_max,
        "theoretical_cdf_at_max": theoretical_at_max,
        "signed_difference": signed_difference,
        "side": "upper" if best_side_index == 0 else "lower",
        "direction": "empirical_above" if signed_difference >= 0.0 else "theoretical_above",
    }


def _compute_chi_square(
    sorted_sample: np.ndarray,
    frozen_model: Any,
    data_type: str,
    free_parameter_count: int,
) -> dict[str, Any]:
    """Evaluate chi-square discrepancy with equiprobable quantile bins merged to E >= 5."""
    sample_size = int(sorted_sample.size)
    initial_bins = min(10, sample_size // 5)
    if initial_bins < 2:
        return {
            "statistic": None,
            "p_value": None,
            "degrees_of_freedom": None,
            "bins": 0,
            "reason": (
                "Sample size is insufficient to form at least two bins with expected count >= 5."
            ),
        }

    quantile_levels = np.arange(1, initial_bins, dtype=float) / float(initial_bins)
    try:
        raw_cuts = np.asarray(frozen_model.ppf(quantile_levels), dtype=float)
    except Exception:
        return {
            "statistic": None,
            "p_value": None,
            "degrees_of_freedom": None,
            "bins": 0,
            "reason": "Quantile function could not be evaluated to construct chi-square bins.",
        }

    finite_cuts = np.unique(raw_cuts[np.isfinite(raw_cuts)])
    if finite_cuts.size == 0:
        return {
            "statistic": None,
            "p_value": None,
            "degrees_of_freedom": None,
            "bins": 0,
            "reason": "Distribution quantile cutpoints did not produce valid bin boundaries.",
        }

    if data_type == "discrete":
        finite_cuts = finite_cuts + 0.5

    edges = np.concatenate(([-np.inf], finite_cuts, [np.inf]))
    observed_counts = np.histogram(sorted_sample, bins=edges)[0].astype(float)
    edge_cdfs = np.empty(edges.size, dtype=float)
    edge_cdfs[0] = 0.0
    edge_cdfs[-1] = 1.0
    edge_cdfs[1:-1] = np.clip(np.asarray(frozen_model.cdf(finite_cuts), dtype=float), 0.0, 1.0)
    if not np.all(np.isfinite(edge_cdfs)):
        return {
            "statistic": None,
            "p_value": None,
            "degrees_of_freedom": None,
            "bins": 0,
            "reason": "CDF values at bin boundaries are not finite.",
        }

    expected_counts = float(sample_size) * np.diff(edge_cdfs)
    observed_list = observed_counts.tolist()
    expected_list = expected_counts.tolist()

    # Merge adjacent bins until all expected counts are at least 5.0 (or only 1 bin remains).
    while len(expected_list) > 1:
        min_index = min(range(len(expected_list)), key=lambda idx: expected_list[idx])
        if expected_list[min_index] >= 5.0:
            break
        if min_index == 0:
            merge_target = 1
        elif min_index == len(expected_list) - 1:
            merge_target = min_index - 1
        elif expected_list[min_index - 1] <= expected_list[min_index + 1]:
            merge_target = min_index - 1
        else:
            merge_target = min_index + 1
        lower_idx, upper_idx = (
            (min_index, merge_target) if min_index < merge_target else (merge_target, min_index)
        )
        observed_list[lower_idx] += observed_list.pop(upper_idx)
        expected_list[lower_idx] += expected_list.pop(upper_idx)

    if len(expected_list) < 2 or min(expected_list) < 5.0:
        return {
            "statistic": None,
            "p_value": None,
            "degrees_of_freedom": None,
            "bins": 0,
            "reason": (
                "Insufficient probability mass to maintain at least two bins with "
                "expected count >= 5."
            ),
        }

    merged_observed = np.asarray(observed_list, dtype=float)
    merged_expected = np.asarray(expected_list, dtype=float)
    bin_count = int(merged_expected.size)
    degrees_of_freedom = bin_count - 1 - int(free_parameter_count)
    if degrees_of_freedom < 1:
        return {
            "statistic": None,
            "p_value": None,
            "degrees_of_freedom": degrees_of_freedom,
            "bins": bin_count,
            "reason": (
                "Insufficient bins after merging to obtain positive degrees of freedom "
                "(bins - 1 - free_parameter_count < 1)."
            ),
        }
    statistic = float(np.sum(np.square(merged_observed - merged_expected) / merged_expected))
    return {
        **_finite_metric(
            statistic,
            "Bins merged to enforce expected count >= 5; descriptive statistic without "
            "automatic asymptotic p-value.",
        ),
        "degrees_of_freedom": degrees_of_freedom,
        "bins": bin_count,
        "observed": [int(round(count)) for count in observed_list],
        "expected": [float(count) for count in expected_list],
        "min_expected": float(np.min(merged_expected)),
    }


def _invoke_fit_callable(
    fit_callable: Callable[..., Any],
    synthetic_sample: np.ndarray,
    replicate_seed: int,
    accepts_seed_positional: bool,
    accepts_seed_keyword: bool,
) -> Any:
    """Invoke a caller-supplied refitting callable cleanly with or without seed."""
    if accepts_seed_keyword:
        return fit_callable(synthetic_sample, seed=replicate_seed)
    if accepts_seed_positional:
        return fit_callable(synthetic_sample, replicate_seed)
    return fit_callable(synthetic_sample)


def _run_parametric_bootstrap(
    distribution: Any,
    frozen_model: Any,
    sample_size: int,
    data_type: str,
    observed_ks: float | None,
    observed_cvm: float | None,
    observed_ad: float | None,
    ties: int,
    gof_replicates: int,
    seed: int,
    accelerator: str,
    fit_callable: Callable[..., Any],
) -> dict[str, Any]:
    """Run composite parametric bootstrap by simulating and refitting in every replicate."""
    signature = inspect.signature(fit_callable)
    params = list(signature.parameters.values())
    positional_params = [
        param
        for param in params
        if param.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_var_positional = any(param.kind == inspect.Parameter.VAR_POSITIONAL for param in params)
    has_var_keyword = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params)
    accepts_seed_keyword = (
        any(
            param.name == "seed"
            and param.kind
            in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            for param in params
        )
        or has_var_keyword
    )
    accepts_seed_positional = len(positional_params) >= 2 or has_var_positional

    generator = np.random.default_rng(seed)
    replicate_ks: list[float] = []
    replicate_cvm: list[float] = []
    replicate_ad: list[float] = []
    valid_replicates = 0
    failed_replicates = 0
    failure_examples: list[dict[str, Any]] = []

    for replicate_index in range(gof_replicates):
        replicate_seed = seed + replicate_index + 1
        try:
            synthetic_sample = np.asarray(
                frozen_model.rvs(size=sample_size, random_state=generator),
                dtype=float,
            )
            if synthetic_sample.ndim != 1:
                synthetic_sample = np.ravel(synthetic_sample)
            if not np.all(np.isfinite(synthetic_sample)):
                raise ValueError("Synthetic bootstrap draw produced non-finite observations.")
            refit = _invoke_fit_callable(
                fit_callable,
                synthetic_sample,
                replicate_seed,
                accepts_seed_positional,
                accepts_seed_keyword,
            )
            if not isinstance(refit, dict):
                raise ValueError("Refit callable must return a dictionary.")
            if "status" in refit and (
                refit["status"] != "fitted" or not refit.get("eligible", True)
            ):
                raise ValueError("Replicate refit did not converge or failed eligibility.")

            refit_diagnostics = refit.get("diagnostics")
            if isinstance(refit_diagnostics, dict) and "ks" in refit_diagnostics:
                ks_value = (refit_diagnostics.get("ks") or {}).get("statistic")
                cvm_value = (refit_diagnostics.get("cvm") or {}).get("statistic")
                ad_value = (refit_diagnostics.get("ad") or {}).get("statistic")
            elif isinstance(refit.get("parameters"), dict):
                rep_diag = evaluate_diagnostics(
                    distribution,
                    refit["parameters"],
                    synthetic_sample,
                    data_type,
                    gof_replicates=0,
                    accelerator=accelerator,
                )
                ks_value = rep_diag["ks"]["statistic"]
                cvm_value = rep_diag["cvm"]["statistic"]
                ad_value = rep_diag["ad"]["statistic"]
            else:
                raise ValueError("Replicate refit returned neither diagnostics nor parameters.")

            if observed_ks is not None and (ks_value is None or not math.isfinite(ks_value)):
                raise ValueError("KS statistic undefined in bootstrap replicate.")
            if (
                data_type == "continuous"
                and observed_cvm is not None
                and (cvm_value is None or not math.isfinite(cvm_value))
            ):
                raise ValueError("CvM statistic undefined in bootstrap replicate.")
            if (
                data_type == "continuous"
                and observed_ad is not None
                and (ad_value is None or not math.isfinite(ad_value))
            ):
                raise ValueError("AD statistic undefined in bootstrap replicate.")
        except Exception as exc:
            failed_replicates += 1
            if len(failure_examples) < 10:
                failure_examples.append(
                    {"replicate": replicate_index + 1, "reason": str(exc)[:300]}
                )
            continue

        valid_replicates += 1
        if observed_ks is not None and ks_value is not None:
            replicate_ks.append(float(ks_value))
        if data_type == "continuous" and observed_cvm is not None and cvm_value is not None:
            replicate_cvm.append(float(cvm_value))
        if data_type == "continuous" and observed_ad is not None and ad_value is not None:
            replicate_ad.append(float(ad_value))

    can_publish = (
        gof_replicates > 0
        and valid_replicates == gof_replicates
        and not (data_type == "continuous" and ties > 0)
    )

    def calibrated_p_value(observed: float | None, simulated: list[float]) -> float | None:
        if not can_publish or observed is None or len(simulated) != gof_replicates:
            return None
        extreme_count = sum(1 for value in simulated if value >= observed)
        return float((1 + extreme_count) / (gof_replicates + 1))

    ks_p_value = calibrated_p_value(observed_ks, replicate_ks)
    cvm_p_value = calibrated_p_value(observed_cvm, replicate_cvm)
    ad_p_value = calibrated_p_value(observed_ad, replicate_ad)

    return {
        "method": "parametric_bootstrap",
        "requested_replicates": int(gof_replicates),
        "valid_replicates": valid_replicates,
        "failed_replicates": failed_replicates,
        "seed": int(seed),
        "ks_p_value": ks_p_value,
        "cvm_p_value": cvm_p_value,
        "ad_p_value": ad_p_value,
        "failure_examples": failure_examples,
        "assumption": (
            "Independent and identically distributed draws from the fitted model with full "
            "parameter refitting in every replicate; rounding and complex sampling designs "
            "are not modeled."
        ),
    }


def evaluate_diagnostics(
    distribution: str | Any,
    parameters: dict[str, Any],
    observations: Any,
    data_type: str,
    *,
    gof_replicates: int = 0,
    seed: int = 20261028,
    accelerator: str = "auto",
    fit_callable: Callable[..., Any] | None = None,
    free_parameter_count: int = 0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Evaluate goodness-of-fit diagnostics and optional parametric bootstrap calibration."""
    if data_type not in {"continuous", "discrete"}:
        raise ValueError("data_type must be 'continuous' or 'discrete'.")
    if accelerator not in {"auto", "cpu", "gpu"}:
        raise ValueError("accelerator must be 'auto', 'cpu', or 'gpu'.")
    if (
        isinstance(gof_replicates, bool)
        or not isinstance(gof_replicates, int)
        or gof_replicates < 0
    ):
        raise ValueError("gof_replicates must be a non-negative integer.")

    sorted_sample = np.sort(np.asarray(observations, dtype=float))
    if sorted_sample.ndim != 1 or sorted_sample.size == 0:
        raise ValueError("observations must be a non-empty one-dimensional sequence.")
    if not np.all(np.isfinite(sorted_sample)):
        raise ValueError("observations must contain only finite numeric values.")

    sample_size = int(sorted_sample.size)

    def notify(stage: str) -> None:
        if progress_callback is not None:
            progress_callback({"stage": stage, "observations": sample_size})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frozen_model = freeze_distribution(distribution, parameters)
        unique_values, inverse_indices, _unique_counts = np.unique(
            sorted_sample, return_inverse=True, return_counts=True
        )
        ties = int(sample_size - unique_values.size)

        notify("diagnostics_cdf")
        unique_cdfs = np.asarray(frozen_model.cdf(unique_values), dtype=float)
        full_cdfs = unique_cdfs[inverse_indices]

        full_left_cdfs: np.ndarray | None = None
        if data_type == "discrete":
            unique_left_cdfs = np.asarray(frozen_model.cdf(unique_values - 1.0), dtype=float)
            full_left_cdfs = unique_left_cdfs[inverse_indices]

        ks_analysis = compute_ks_analysis(sorted_sample, full_cdfs, left_cdf_values=full_left_cdfs)
        ks_statistic = ks_analysis["statistic"]
        ks_entry = _finite_metric(
            ks_statistic if ks_statistic is not None else math.nan,
            "Uncalibrated descriptive statistic: parameters were estimated from the sample.",
        )
        ks_entry["ks_analysis"] = ks_analysis

        execution: dict[str, Any] = {
            "backend": "cpu",
            "requested": accelerator,
            "observations": sample_size,
            "unique_values": int(unique_values.size),
            "subsampling": False,
            "distribution_evaluation": "cpu",
            "reason": "Continuous CvM and AD formulas do not apply to discrete observations.",
        }

        warning_text = (
            "Descriptive goodness-of-fit statistics only; p-values require calibrated "
            "refitting on synthetic draws. Observations are assumed independent."
        )

        if data_type == "continuous":
            notify("diagnostics_tails")
            unique_logcdfs = np.asarray(frozen_model.logcdf(unique_values), dtype=float)
            unique_logsfs = np.asarray(frozen_model.logsf(unique_values), dtype=float)
            full_logcdfs = unique_logcdfs[inverse_indices]
            full_logsfs = unique_logsfs[inverse_indices]

            execution.update(select_backend(sample_size, accelerator))
            gpu_distances: dict[str, Any] | None = None
            if execution["backend"] == "gpu":
                try:
                    gpu_distances = compute_gpu_distances(
                        np.clip(full_cdfs, 0.0, 1.0), full_logcdfs, full_logsfs
                    )
                except Exception as exc:
                    execution.update(
                        backend="cpu",
                        fallback=True,
                        reason="GPU reduction failed; statistics evaluated on CPU.",
                        technical_details=f"{type(exc).__name__}: {exc}",
                    )

            if gpu_distances is not None:
                cvm_value = float(gpu_distances["cvm"])
                ad_value = float(gpu_distances["ad"])
            else:
                positions = np.arange(1, sample_size + 1, dtype=float)
                if np.all(np.isfinite(full_cdfs)):
                    clipped_cdfs = np.clip(full_cdfs, 0.0, 1.0)
                    cvm_value = 1.0 / (12.0 * float(sample_size)) + float(
                        np.sum(np.square(clipped_cdfs - (positions - 0.5) / float(sample_size)))
                    )
                else:
                    cvm_value = math.nan

                # Never fabricate finite Anderson-Darling values when endpoint tails vanish.
                if np.all(np.isfinite(full_logcdfs)) and np.all(np.isfinite(full_logsfs)):
                    ad_value = float(
                        -float(sample_size)
                        - float(
                            np.sum((2.0 * positions - 1.0) * (full_logcdfs + full_logsfs[::-1]))
                        )
                        / float(sample_size)
                    )
                else:
                    ad_value = math.nan

            cvm_entry = _finite_metric(cvm_value)
            ad_entry = _finite_metric(ad_value)
            if ties > 0:
                warning_text += " Ties are present: rounding or discretization is not modeled."
        else:
            inapplicable_reason = (
                "Continuous formula is inapplicable to discrete observations; "
                "no unvalidated discrete adaptation is reported."
            )
            cvm_entry = {
                "statistic": None,
                "p_value": None,
                "reason": inapplicable_reason,
            }
            ad_entry = {
                "statistic": None,
                "p_value": None,
                "reason": inapplicable_reason,
            }

        notify("diagnostics_quantiles")
        chi_square_entry = _compute_chi_square(
            sorted_sample, frozen_model, data_type, free_parameter_count
        )

    result: dict[str, Any] = {
        "ks": ks_entry,
        "ks_analysis": ks_analysis,
        "cvm": cvm_entry,
        "ad": ad_entry,
        "chi_square": chi_square_entry,
        "ties": ties,
        "execution": execution,
        "warning": warning_text,
    }

    if gof_replicates > 0 and fit_callable is not None:
        notify("diagnostics_bootstrap")
        bootstrap_report = _run_parametric_bootstrap(
            distribution=distribution,
            frozen_model=frozen_model,
            sample_size=sample_size,
            data_type=data_type,
            observed_ks=ks_entry["statistic"],
            observed_cvm=cvm_entry["statistic"],
            observed_ad=ad_entry["statistic"],
            ties=ties,
            gof_replicates=gof_replicates,
            seed=seed,
            accelerator=accelerator,
            fit_callable=fit_callable,
        )
        result["bootstrap"] = bootstrap_report
        calibrated_reason = (
            "Parametric bootstrap calibration with full refitting in every replicate."
        )
        unpublished_reason = (
            "Calibration withheld: incomplete replicates or continuous ties without "
            "an explicit rounding model. Failed replicates are never silently discarded."
        )
        for metric_key, p_key in (
            ("ks", "ks_p_value"),
            ("cvm", "cvm_p_value"),
            ("ad", "ad_p_value"),
        ):
            metric_dict = result[metric_key]
            if metric_dict["statistic"] is None:
                continue
            calibrated_p = bootstrap_report[p_key]
            if calibrated_p is not None:
                metric_dict["p_value"] = calibrated_p
                metric_dict["reason"] = calibrated_reason
                metric_dict["monte_carlo_se"] = math.sqrt(
                    calibrated_p * (1.0 - calibrated_p) / float(gof_replicates + 1)
                )
                metric_dict["minimum_resolution"] = 1.0 / float(gof_replicates + 1)
            else:
                metric_dict["reason"] = unpublished_reason

    return result
