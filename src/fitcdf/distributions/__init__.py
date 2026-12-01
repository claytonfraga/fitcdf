"""Standalone univariate statistical distributions registry for fitcdf.

Provides 56 native probability distribution families (44 continuous including
4 unidirectional truncated Weibull models, and 12 discrete including the
explicit-trial Poisson-binomial model), implemented without scipy.stats or
scikit-learn dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Literal

from fitcdf.distributions.base import (
    ALL_METHODS,
    DistributionModel,
    FrozenDistribution,
    ParameterSpec,
)
from fitcdf.distributions.continuous import CONTINUOUS_DISTRIBUTIONS
from fitcdf.distributions.discrete import DISCRETE_DISTRIBUTIONS
from fitcdf.distributions.poisson_binomial import (
    POISSON_BINOMIAL_DISTRIBUTION,
    PoissonBinomialModel,
)
from fitcdf.distributions.truncated_weibull import (
    TRUNCATED_WEIBULL_FAMILIES,
    TruncatedWeibullDistribution,
)

__all__ = [
    "ALL_METHODS",
    "DistributionFamily",
    "DistributionModel",
    "FrozenDistribution",
    "ParameterSpec",
    "list_available_families",
    "get_distribution",
    "catalog_snapshot",
]

PROVIDER_NAME = "fitcdf_core"
CATALOG_SCHEMA_VERSION = "2.0"
CATALOG_VERSION = "0.6.10"

DistributionEntry = DistributionModel | TruncatedWeibullDistribution | PoissonBinomialModel

_REGISTRY: dict[str, DistributionEntry] = {
    **CONTINUOUS_DISTRIBUTIONS,
    **TRUNCATED_WEIBULL_FAMILIES,
    **DISCRETE_DISTRIBUTIONS,
    POISSON_BINOMIAL_DISTRIBUTION.identifier: POISSON_BINOMIAL_DISTRIBUTION,
}


@dataclass(frozen=True)
class DistributionFamily:
    """Catalog metadata record for a registered distribution family."""

    identifier: str
    display_name: str
    data_type: Literal["continuous", "discrete"]
    parameters: tuple[str, ...]
    integer_parameters: tuple[str, ...]
    methods: tuple[str, ...]
    provider: str
    citation: str
    additional_configuration: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_distribution(identifier: str) -> DistributionEntry:
    """Return a registered distribution model by its canonical identifier."""
    model = _REGISTRY.get(identifier)
    if model is None:
        raise KeyError(f"Unknown distribution family '{identifier}'.")
    return model


@lru_cache(maxsize=4)
def list_available_families(
    data_type: Literal["continuous", "discrete"] | None = None,
) -> tuple[DistributionFamily, ...]:
    """Return registered distribution families sorted by canonical identifier."""
    if data_type is not None and data_type not in {"continuous", "discrete"}:
        raise ValueError("data_type must be 'continuous', 'discrete', or None.")
    families: list[DistributionFamily] = []
    for identifier in sorted(_REGISTRY):
        model = _REGISTRY[identifier]
        model_type: Literal["continuous", "discrete"] = (
            "continuous" if model.data_type == "continuous" else "discrete"
        )
        if data_type is not None and model_type != data_type:
            continue
        param_infos = model._param_info()
        families.append(
            DistributionFamily(
                identifier=identifier,
                display_name=model.display_name,
                data_type=model_type,
                parameters=tuple(info.name for info in param_infos),
                integer_parameters=tuple(info.name for info in param_infos if info.integrality),
                methods=tuple(model.available_methods),
                provider=PROVIDER_NAME,
                citation=model.citation,
                additional_configuration=bool(model.additional_configuration),
                notes=model.notes,
            )
        )
    return tuple(families)


def catalog_snapshot() -> dict[str, Any]:
    """Return a versioned, JSON-serializable snapshot of the native distribution catalog."""
    families = list_available_families()
    continuous_count = sum(1 for family in families if family.data_type == "continuous")
    discrete_count = sum(1 for family in families if family.data_type == "discrete")
    return {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "catalog_version": CATALOG_VERSION,
        "provider": PROVIDER_NAME,
        "total_families": len(families),
        "continuous_count": continuous_count,
        "discrete_count": discrete_count,
        "methods": list(ALL_METHODS),
        "families": [family.to_dict() for family in families],
    }
