"""Auditable selection of operational alternatives by goodness-of-fit and observed effort."""

import math
from collections.abc import Iterable
from typing import Any

from fitcdf.ranking import extract_metric_value

__all__ = [
    "SELECTION_WARNING",
    "CRITERIA",
    "normalize_policy",
    "evaluate_alternatives",
    "parse_tolerances",
]

SELECTION_WARNING = (
    "Criterion and KS proximity is operational: it does not demonstrate equivalence of "
    "distributions or absolute goodness-of-fit. Shorter duration and fewer evaluations refer "
    "to this run; they do not measure mathematical difficulty or universal performance."
)
CRITERIA = {
    "aic",
    "aicc",
    "bic",
    "ks",
    "cvm",
    "ad",
    "chi_square",
    "objective",
    "distance",
    "consensus",
}


def _finite_number(value: Any, *, integer: bool = False) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    if integer and (value < 0 or not float(value).is_integer()):
        return None
    return value


def normalize_policy(
    tolerances: dict[str, float] | None = None,
    ks_tolerance: float = 0.01,
) -> dict[str, Any]:
    """Validate and normalize criterion and KS proximity tolerances."""
    if tolerances is not None and not isinstance(tolerances, dict):
        raise ValueError("Alternative tolerances must be a mapping keyed by criterion.")
    effective: dict[str, float] = {"aic": 2.0, "aicc": 2.0}
    for criterion, value in (tolerances or {}).items():
        if criterion not in CRITERIA or _finite_number(value) is None or value < 0:
            raise ValueError("Use known criteria and finite non-negative tolerances.")
        effective[criterion] = float(value)
    if _finite_number(ks_tolerance) is None or not 0 <= ks_tolerance <= 1:
        raise ValueError("Alternative KS tolerance must be between 0 and 1.")
    return {"criterion_tolerances": effective, "ks_tolerance": float(ks_tolerance)}


def _absolute_difference(first: float | None, second: float | None) -> float | None:
    if first is None or second is None:
        return None
    difference = abs(first - second)
    return difference if math.isfinite(difference) else None


def _is_close(value: float | None, tolerance: float | None) -> bool:
    return (
        value is not None
        and tolerance is not None
        and (value <= tolerance or math.isclose(value, tolerance, rel_tol=1e-12, abs_tol=1e-15))
    )


def _ks_statistic(fit: dict[str, Any]) -> float | None:
    diagnostics = fit.get("diagnostics") or {}
    value = _finite_number((diagnostics.get("ks") or {}).get("statistic"))
    return float(value) if value is not None and 0 <= value <= 1 else None


def _criterion_value(fit: dict[str, Any], criterion: str) -> float | None:
    extracted = extract_metric_value(fit, criterion)
    if extracted is not None:
        return extracted
    fallback = _finite_number(fit.get("score"))
    return float(fallback) if fallback is not None else None


def _compare_pair(
    candidate: dict[str, Any],
    superior: dict[str, Any],
    criterion: str,
    limit: float | None,
    ks_tolerance: float,
    superior_rank: int,
) -> dict[str, Any]:
    candidate_duration = _finite_number(candidate.get("duration_seconds"))
    superior_duration = _finite_number(superior.get("duration_seconds"))
    candidate_evaluations = _finite_number(candidate.get("evaluations"), integer=True)
    superior_evaluations = _finite_number(superior.get("evaluations"), integer=True)
    candidate_parameters = _finite_number(candidate.get("free_parameter_count"), integer=True)
    superior_parameters = _finite_number(superior.get("free_parameter_count"), integer=True)
    criterion_delta = _absolute_difference(
        _criterion_value(candidate, criterion),
        _criterion_value(superior, criterion),
    )
    ks_difference = _absolute_difference(_ks_statistic(candidate), _ks_statistic(superior))
    return {
        "superior": superior["family"],
        "superior_rank": superior_rank,
        "criterion_delta": criterion_delta,
        "ks_difference": ks_difference,
        "candidate_duration": candidate_duration,
        "superior_duration": superior_duration,
        "candidate_evaluations": candidate_evaluations,
        "superior_evaluations": superior_evaluations,
        "candidate_parameters": candidate_parameters,
        "superior_parameters": superior_parameters,
        "criterion_close": _is_close(criterion_delta, limit),
        "ks_close": _is_close(ks_difference, ks_tolerance),
        "duration_lower": (
            candidate_duration is not None
            and superior_duration is not None
            and 0 < candidate_duration < superior_duration
        ),
        "evaluations_lower": (
            candidate_evaluations is not None
            and superior_evaluations is not None
            and candidate_evaluations < superior_evaluations
        ),
        "parameters_not_higher": (
            candidate_parameters is not None
            and superior_parameters is not None
            and candidate_parameters <= superior_parameters
        ),
    }


def evaluate_alternatives(
    group: dict[str, Any],
    tolerances: dict[str, float] | None = None,
    ks_tolerance: float = 0.01,
) -> dict[str, Any]:
    """Evaluate positions 2 through 4 as operational alternatives without altering the ranking."""
    policy = normalize_policy(tolerances, ks_tolerance)
    criterion = group["criterion"]
    limit = policy["criterion_tolerances"].get(criterion)
    evaluated_candidates: list[dict[str, Any]] = []
    messages = {
        "criterion_close": "Criterion is not close to all higher-ranked models or is unavailable.",
        "ks_close": "KS statistic is not close to all higher-ranked models or is unavailable.",
        "duration_lower": (
            "Duration is not strictly lower than all higher-ranked models or is unavailable."
        ),
        "evaluations_lower": (
            "Objective evaluations are not strictly lower than all higher-ranked models "
            "or are unavailable."
        ),
        "parameters_not_higher": (
            "Free parameter count exceeds a higher-ranked model or is unavailable."
        ),
    }
    top_fits = group["fits"][:4]
    for index, candidate in enumerate(top_fits):
        comparisons = [
            _compare_pair(
                candidate,
                superior,
                criterion,
                limit,
                policy["ks_tolerance"],
                position + 1,
            )
            for position, superior in enumerate(top_fits[:index])
        ]
        reasons = [
            message
            for key, message in messages.items()
            if any(not comparison[key] for comparison in comparisons)
        ]
        if index and limit is None:
            reasons.insert(0, "No tolerance is configured for this criterion.")
        selected = not reasons
        if index == 0:
            role = "winner"
        elif selected:
            role = "alternative"
        else:
            role = "excluded"
        evaluated_candidates.append(
            {
                "family": candidate["family"],
                "rank": index + 1,
                "role": role,
                "selected": selected,
                "reasons": reasons
                or (
                    ["Top-ranked eligible model for this group's criterion."]
                    if index == 0
                    else ["All operational selection conditions were satisfied."]
                ),
                "comparisons": comparisons,
            }
        )
    winner_entry = next(
        (candidate for candidate in evaluated_candidates if candidate["role"] == "winner"),
        None,
    )
    alternatives = [
        candidate["family"]
        for candidate in evaluated_candidates
        if candidate["role"] == "alternative"
    ]
    return {
        "criterion": criterion,
        "criterion_tolerance": limit,
        "ks_tolerance": policy["ks_tolerance"],
        "policy": policy,
        "winner": winner_entry["family"] if winner_entry is not None else None,
        "alternatives": alternatives,
        "evaluated_candidates": evaluated_candidates,
        "warning": SELECTION_WARNING,
        "note": (
            "Only positions 2 through 4 are evaluated as operational alternatives; "
            "the primary ranking remains unchanged."
        ),
    }


def parse_tolerances(values: Iterable[str]) -> dict[str, float]:
    """Parse CLI CRITERION=VALUE tolerance specifications and validate them."""
    tolerances: dict[str, float] = {}
    for entry in values:
        try:
            criterion, numeric_text = entry.split("=", 1)
            if criterion in tolerances:
                raise ValueError("Duplicate criterion.")
            tolerances[criterion] = float(numeric_text)
        except ValueError as exc:
            raise ValueError(
                "Specify each tolerance as CRITERION=VALUE without repeating criteria."
            ) from exc
    normalize_policy(tolerances)
    return tolerances
