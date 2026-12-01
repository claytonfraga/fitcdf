"""Public package facade for the standalone fitcdf statistical library."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fitcdf.data import (
    normalize_dataset_name,
    read_dataset,
    resolve_dataset_input,
    resolve_results_directory,
    summarize_observations,
)
from fitcdf.distributions import (
    catalog_snapshot,
    get_distribution,
    list_available_families,
)
from fitcdf.inference import (
    estimate_parameters,
    evaluate_model_adequacy,
    predict_quantiles,
)
from fitcdf.plotting import plot_distributions
from fitcdf.ranking import SELECTABLE_METRICS
from fitcdf.uncertainty import resample_parameter_uncertainty

if TYPE_CHECKING:
    from fitcdf.analysis import analyze_dataset
    from fitcdf.comparison import compare_distributions

__version__ = "0.6.10"

__all__ = [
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
]


def __getattr__(attribute_name: str) -> Any:
    """Resolve orchestration entry points lazily to avoid circular or eager imports."""
    if attribute_name == "analyze_dataset":
        from fitcdf.analysis import analyze_dataset

        globals()["analyze_dataset"] = analyze_dataset
        return analyze_dataset
    if attribute_name == "compare_distributions":
        from fitcdf.comparison import compare_distributions

        globals()["compare_distributions"] = compare_distributions
        return compare_distributions
    raise AttributeError(f"module 'fitcdf' has no attribute {attribute_name!r}")


def __dir__() -> list[str]:
    """Expose the complete public API for introspection and interactive completion."""
    return sorted(__all__)
