"""Parallel distribution comparison, timeout enforcement, and model ranking.

Executes candidate family/method fits in isolated worker processes (or
sequentially when workers == 1 without an explicit timeout), enforces the
600-second per-attempt ceiling, limits BLAS/LAPACK threads per worker, and
produces separated rankings per (method, data_type) with operational
alternative selection.
"""

from __future__ import annotations

import hashlib
import math
import multiprocessing
import os
import signal
import struct
import time
import uuid
import zlib
from collections import Counter, deque
from collections.abc import Callable, Iterable, Sequence
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from fitcdf.diagnostics import evaluate_diagnostics
from fitcdf.distributions import (
    DistributionFamily,
    catalog_snapshot,
    list_available_families,
)
from fitcdf.distributions.poisson_binomial import (
    POISSON_BINOMIAL_DISTRIBUTION,
    fit_poisson_binomial,
)
from fitcdf.estimators import fit_family
from fitcdf.model_selection import evaluate_alternatives, normalize_policy
from fitcdf.ranking import (
    CONSENSUS_CRITERION,
    LIKELIHOOD_METRICS,
    build_rank_consensus,
    extract_metric_value,
    normalize_metrics,
    rank_fits,
)

__all__ = [
    "METHODS",
    "MAX_TIMEOUT_SECONDS",
    "compare_distributions",
    "resolve_timeout",
    "resolve_workers",
]

METHODS: tuple[str, ...] = ("mle", "moments", "quantiles", "distance", "spacings")
MAX_TIMEOUT_SECONDS: float = 600.0
_THREAD_ENV_KEYS: tuple[str, ...] = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
)


def resolve_timeout(requested: float | None) -> float:
    """Resolve effective per-attempt timeout in seconds, capped at 600.0 seconds."""
    if requested is None:
        return MAX_TIMEOUT_SECONDS
    if (
        isinstance(requested, bool)
        or not isinstance(requested, (int, float))
        or not math.isfinite(requested)
        or requested <= 0.0
    ):
        raise ValueError(
            "Timeout must be a finite positive number; "
            f"maximum ceiling is {MAX_TIMEOUT_SECONDS:g} seconds."
        )
    return min(float(requested), MAX_TIMEOUT_SECONDS)


def resolve_workers(workers: int | None) -> int:
    """Resolve worker process count in [1, 32], defaulting to min(8, available CPUs)."""
    if workers is None:
        if hasattr(os, "sched_getaffinity"):
            available = len(os.sched_getaffinity(0))
        else:
            available = os.cpu_count() or 1
        return min(8, max(1, available))
    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 32:
        raise ValueError("Workers must be an integer between 1 and 32.")
    return workers


def _terminate_process(process: BaseProcess) -> dict[str, Any]:
    """Terminate a worker process with bounded waits even if SIGTERM is ignored."""
    if process.pid is None:
        return {"termination": "not_started", "termination_confirmed": True}
    process.join(timeout=0.05)
    action = "completed"
    if process.is_alive():
        action = "terminate"
        process.terminate()
        process.join(timeout=0.3)
    if process.is_alive():
        action = "kill"
        process.kill()
        process.join(timeout=1.0)
    return {"termination": action, "termination_confirmed": not process.is_alive()}


def _run_poisson_binomial_attempt(
    observations: list[float],
    method: str,
    seed: int,
    budget: int,
    gof_replicates: int,
    accelerator: str,
    trials: int | None,
    probabilities: Any,
    substage_callback: Callable[[dict[str, Any]], None] | None,
) -> dict[str, Any]:
    """Run Poisson-binomial fitting and normalize output into the canonical attempt schema."""
    started = time.monotonic()
    raw = fit_poisson_binomial(
        observations,
        method=method,
        seed=seed,
        budget=budget,
        trials=trials,
        probabilities=probabilities,
        progress=substage_callback,
    )
    status = str(raw.get("status", "failed"))
    eligible = bool(raw.get("eligible", False))
    parameters = dict(raw.get("parameters", {}))
    free_count = int(raw.get("free_parameter_count", 0))
    bounds_map = dict(raw.get("bounds", {}))
    fixed_params = {"loc": 0.0} if "loc" in bounds_map else {}
    if probabilities is not None and "p" in parameters:
        fixed_params["p"] = parameters["p"]

    diagnostics_report: dict[str, Any] | None = None
    support_info: dict[str, Any] | None = None
    if status == "fitted" and "p" in parameters:
        trial_count = int(raw.get("trials", len(parameters["p"])))
        support_info = {
            "lower": {"value": 0.0, "nature": "fixed", "related_parameters": []},
            "upper": {
                "value": float(trial_count),
                "nature": "fixed",
                "related_parameters": [],
            },
        }
        reestimate = probabilities is None

        def pb_refitter(synthetic_sample: np.ndarray, replicate_seed: int) -> dict[str, Any]:
            return _run_poisson_binomial_attempt(
                synthetic_sample.tolist(),
                method=method,
                seed=replicate_seed,
                budget=budget,
                gof_replicates=0,
                accelerator=accelerator,
                trials=trial_count if reestimate else None,
                probabilities=None if reestimate else probabilities,
                substage_callback=None,
            )

        diagnostics_report = evaluate_diagnostics(
            POISSON_BINOMIAL_DISTRIBUTION,
            parameters,
            observations,
            "discrete",
            gof_replicates=gof_replicates if eligible else 0,
            seed=seed,
            accelerator=accelerator,
            fit_callable=pb_refitter if (gof_replicates > 0 and eligible) else None,
            free_parameter_count=free_count,
            progress_callback=substage_callback,
        )

    aic_value = raw.get("aic")
    return {
        "family": "poisson_binomial",
        "name": "Poisson-Binomial",
        "data_type": "discrete",
        "method": method,
        "status": status,
        "eligible": eligible,
        "reason": str(raw.get("reason", "")),
        "parameters": parameters,
        "parameter_bounds": bounds_map,
        "parameter_count": 2,
        "free_parameter_count": free_count,
        "fixed_parameters": fixed_params,
        "log_likelihood": raw.get("log_likelihood"),
        "aic": aic_value,
        "aicc": raw.get("aicc"),
        "bic": raw.get("bic"),
        "objective": raw.get("objective"),
        "distance": None,
        "criterion_value": aic_value if method == "mle" else raw.get("objective"),
        "converged": status == "fitted",
        "analytical": bool(probabilities is not None and status == "fitted"),
        "evaluations": int(raw.get("evaluations", 0)),
        "duration_seconds": time.monotonic() - started,
        "diagnostics": diagnostics_report,
        "support": support_info,
        "warnings": list(raw.get("warnings", [])),
        "decision_criteria": list(raw.get("decision_criteria", [])),
        "regularity": raw.get(
            "regularity",
            {"status": "not_certified", "reasons": []},
        ),
        "optimization": raw.get("optimization", {}),
    }


def _execute_attempt_core(
    family: DistributionFamily,
    observations: list[float],
    method: str,
    seed: int,
    budget: int,
    family_bounds: dict[str, tuple[float, float]],
    gof_replicates: int,
    accelerator: str,
    poisson_binomial_trials: int | None,
    poisson_binomial_probabilities: Any,
    substage_callback: Callable[[dict[str, Any]], None] | None,
) -> dict[str, Any]:
    """Execute one family/method fit with BLAS thread pool capped at 1."""
    started = time.monotonic()
    milestones: list[dict[str, Any]] = []

    def track_substage(event: dict[str, Any]) -> None:
        elapsed = time.monotonic() - started
        stage_name = str(event.get("stage", "unknown"))
        if not milestones or milestones[-1]["stage"] != stage_name:
            milestones.append({"stage": stage_name, "start": elapsed})
        if substage_callback is not None:
            substage_callback({**event, "elapsed_seconds": elapsed})

    try:
        with threadpool_limits(limits=1):
            if family.identifier == "poisson_binomial":
                result = _run_poisson_binomial_attempt(
                    observations=observations,
                    method=method,
                    seed=seed,
                    budget=budget,
                    gof_replicates=gof_replicates,
                    accelerator=accelerator,
                    trials=poisson_binomial_trials,
                    probabilities=poisson_binomial_probabilities,
                    substage_callback=track_substage,
                )
            else:
                result = fit_family(
                    family.identifier,
                    observations,
                    method=method,
                    bounds=family_bounds or None,
                    seed=seed,
                    budget=budget,
                    gof_replicates=gof_replicates,
                    accelerator=accelerator,
                    substage_callback=track_substage,
                )
    except Exception as exc:
        detail = str(exc)[:1000]
        result = {
            "family": family.identifier,
            "name": family.display_name,
            "data_type": family.data_type,
            "method": method,
            "status": "failed",
            "eligible": False,
            "reason": detail
            if isinstance(exc, ValueError)
            else "The core could not fit this distribution family; inspect technical_details.",
            "technical_details": detail,
            "parameters": {},
            "parameter_bounds": {},
            "parameter_count": len(family.parameters),
            "free_parameter_count": 0,
            "fixed_parameters": {},
            "log_likelihood": None,
            "aic": None,
            "aicc": None,
            "bic": None,
            "objective": None,
            "distance": None,
            "criterion_value": None,
            "converged": False,
            "analytical": False,
            "evaluations": 0,
            "duration_seconds": time.monotonic() - started,
            "diagnostics": None,
            "support": None,
            "warnings": [],
            "decision_criteria": [
                {
                    "code": "estimation_exception",
                    "blocking": True,
                    "severity": "error",
                    "passed": False,
                    "rule": "Estimation must complete without unhandled numerical exceptions.",
                    "evidence": detail,
                }
            ],
        }

    total_elapsed = time.monotonic() - started
    result["stage_timings"] = [
        {
            "stage": milestone["stage"],
            "duration_seconds": (
                milestones[idx + 1]["start"] if idx + 1 < len(milestones) else total_elapsed
            )
            - milestone["start"],
        }
        for idx, milestone in enumerate(milestones)
    ]
    return result


def _worker_entry(
    connection: Connection,
    family: DistributionFamily,
    observations: list[float],
    method: str,
    seed: int,
    budget: int,
    family_bounds: dict[str, tuple[float, float]],
    gof_replicates: int,
    accelerator: str,
    poisson_binomial_trials: int | None,
    poisson_binomial_probabilities: Any,
) -> None:
    """Isolated worker process target communicating substages and final attempt over Pipe."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal, "pthread_sigmask"):
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})

    def send_substage(event: dict[str, Any]) -> None:
        connection.send({"event_type": "substage", **event})

    result = _execute_attempt_core(
        family=family,
        observations=observations,
        method=method,
        seed=seed,
        budget=budget,
        family_bounds=family_bounds,
        gof_replicates=gof_replicates,
        accelerator=accelerator,
        poisson_binomial_trials=poisson_binomial_trials,
        poisson_binomial_probabilities=poisson_binomial_probabilities,
        substage_callback=send_substage,
    )
    try:
        connection.send(result)
    finally:
        connection.close()


def _incompatible_integer_attempt(
    family: DistributionFamily,
    method: str,
    fractional_count: int,
    sample_size: int,
) -> dict[str, Any]:
    """Create a Spec 009 PN03 incompatible attempt for discrete families on fractional data."""
    return {
        "family": family.identifier,
        "name": family.display_name,
        "data_type": family.data_type,
        "method": method,
        "status": "incompatible",
        "eligible": False,
        "reason": (
            "This family has integer support and the sample contains fractional values; "
            "observations are never rounded."
        ),
        "parameters": {},
        "parameter_bounds": {},
        "parameter_count": len(family.parameters),
        "free_parameter_count": 0,
        "fixed_parameters": {},
        "log_likelihood": None,
        "aic": None,
        "aicc": None,
        "bic": None,
        "objective": None,
        "distance": None,
        "criterion_value": None,
        "converged": False,
        "analytical": False,
        "evaluations": 0,
        "duration_seconds": 0.0,
        "diagnostics": None,
        "support": None,
        "warnings": [],
        "decision_criteria": [
            {
                "code": "integer_support",
                "blocking": True,
                "severity": "error",
                "rule": (
                    "This family requires integer observations; "
                    "the count of fractional values must be zero."
                ),
                "evidence": (
                    "The sample contains fractional observations; "
                    "data were preserved without rounding."
                ),
                "passed": False,
                "fractional_observations": fractional_count,
                "sample_size": sample_size,
                "threshold": 0,
            }
        ],
    }


def _unavailable_method_attempt(family: DistributionFamily, method: str) -> dict[str, Any]:
    """Create a method_unavailable attempt record when a method is not supported by a family."""
    reason = (
        family.notes
        if not family.methods
        else f"Method '{method}' is not available for family '{family.identifier}'."
    )
    return {
        "family": family.identifier,
        "name": family.display_name,
        "data_type": family.data_type,
        "method": method,
        "status": "method_unavailable",
        "eligible": False,
        "reason": reason,
        "parameters": {},
        "parameter_bounds": {},
        "parameter_count": len(family.parameters),
        "free_parameter_count": 0,
        "fixed_parameters": {},
        "log_likelihood": None,
        "aic": None,
        "aicc": None,
        "bic": None,
        "objective": None,
        "distance": None,
        "criterion_value": None,
        "converged": False,
        "analytical": False,
        "evaluations": 0,
        "duration_seconds": 0.0,
        "diagnostics": None,
        "support": None,
        "warnings": [],
        "decision_criteria": [
            {
                "code": "method_unavailable",
                "blocking": True,
                "severity": "error",
                "passed": False,
                "rule": "Selected estimation method must be supported for the family.",
                "evidence": reason,
            }
        ],
    }


def _mark_non_finite_criterion(
    group_attempts: list[dict[str, Any]],
    criterion_name: str,
    sample_size: int,
) -> None:
    """Flag fitted attempts whose single ranking criterion is undefined or non-finite."""
    for attempt in group_attempts:
        score_value = extract_metric_value(attempt, criterion_name)
        if attempt["status"] == "fitted" and score_value is None:
            attempt["eligible"] = False
            attempt.setdefault("warnings", []).append(
                "Ranking criterion is undefined for this fit; inspect sample size "
                "and free parameter count."
            )
            attempt.setdefault("decision_criteria", []).append(
                {
                    "code": "finite_criterion",
                    "blocking": True,
                    "severity": "error",
                    "passed": False,
                    "rule": "The ranking criterion must be a finite real number.",
                    "evidence": "The requested ranking criterion is undefined or non-finite.",
                    "criterion": criterion_name,
                    "sample_size": sample_size,
                    "free_parameter_count": attempt.get("free_parameter_count"),
                }
            )


def compare_distributions(
    observations: Any,
    *,
    families: Iterable[str] | None = None,
    data_type: str = "both",
    method: str = "mle",
    criterion: str = "aic",
    metrics: str | Sequence[str] | None = None,
    workers: int | None = None,
    timeout: float | None = None,
    seed: int = 20261028,
    budget: int = 6000,
    bounds: dict[str, dict[str, tuple[float, float]]] | None = None,
    exclude: Iterable[str] | None = None,
    progress: Callable[[int, int, dict[str, Any]], None] | None = None,
    gof_replicates: int = 0,
    substage_progress: Callable[[dict[str, Any]], None] | None = None,
    accelerator: str = "auto",
    poisson_binomial_trials: int | None = None,
    poisson_binomial_probabilities: Any = None,
    record_event: Callable[..., None] | None = None,
    execution_context: dict[str, Any] | None = None,
    alternative_tolerances: dict[str, float] | None = None,
    alternative_ks_tolerance: float = 0.01,
) -> dict[str, Any]:
    """Compare candidate distributions on a univariate sample and rank eligible fits."""
    if isinstance(families, str):
        raise ValueError("Pass 'families' as a collection of family identifiers, not a string.")
    if isinstance(exclude, str):
        raise ValueError("Pass 'exclude' as a collection of family identifiers, not a string.")

    try:
        obs_list = [float(value) for value in observations]
    except (TypeError, ValueError) as exc:
        raise ValueError("observations must be an iterable of finite numbers.") from exc

    if len(obs_list) < 2 or not all(math.isfinite(value) for value in obs_list):
        raise ValueError("Provide at least two finite observations without missing values.")
    if min(obs_list) == max(obs_list):
        raise ValueError(
            "Sample is constant; automated distribution comparison requires variability."
        )
    if data_type not in {"continuous", "discrete", "both"}:
        raise ValueError("data_type must be 'continuous', 'discrete', or 'both'.")
    if method not in (*METHODS, "all"):
        raise ValueError(f"Unknown estimation method '{method}'.")
    requested_metrics = normalize_metrics(metrics, criterion=criterion)
    if accelerator not in {"auto", "cpu", "gpu"}:
        raise ValueError("accelerator must be 'auto', 'cpu', or 'gpu'.")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 100:
        raise ValueError("budget must be an integer of at least 100 evaluations.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    if (
        isinstance(gof_replicates, bool)
        or not isinstance(gof_replicates, int)
        or gof_replicates < 0
    ):
        raise ValueError("gof_replicates must be a non-negative integer.")

    alternative_policy = normalize_policy(alternative_tolerances, alternative_ks_tolerance)
    worker_count = resolve_workers(workers)
    requested_timeout = timeout
    effective_timeout = resolve_timeout(timeout)

    catalog = list_available_families()
    known_identifiers = {family.identifier for family in catalog}
    selected_ids = set(families) if families is not None else set(known_identifiers)
    excluded_ids = set(exclude or ())
    bounds_dict = dict(bounds or {})

    unknown_ids = (selected_ids | excluded_ids | set(bounds_dict)) - known_identifiers
    if unknown_ids:
        raise ValueError("Unknown distribution families: " + ", ".join(sorted(unknown_ids)))

    normalized_bounds: dict[str, dict[str, tuple[float, float]]] = {}
    for family_key, family_cfg in bounds_dict.items():
        if not isinstance(family_cfg, dict):
            raise ValueError(
                "Each family in 'bounds' must map parameter names to [low, high] pairs."
            )
        family_intervals: dict[str, tuple[float, float]] = {}
        for param_name, interval in family_cfg.items():
            if (
                not isinstance(interval, (list, tuple))
                or len(interval) != 2
                or not all(
                    isinstance(val, (int, float))
                    and not isinstance(val, bool)
                    and math.isfinite(val)
                    for val in interval
                )
                or float(interval[0]) > float(interval[1])
            ):
                raise ValueError(
                    "Each parameter bound must contain two finite numbers in ascending order."
                )
            family_intervals[param_name] = (float(interval[0]), float(interval[1]))
        normalized_bounds[family_key] = family_intervals

    selected_families = [
        family
        for family in catalog
        if family.identifier in (selected_ids - excluded_ids)
        and (data_type == "both" or family.data_type == data_type)
    ]
    if not selected_families:
        raise ValueError(
            "No distribution families selected; verify data_type, families, and exclude."
        )

    integer_observations = all(float(value).is_integer() for value in obs_list)
    fractional_count = (
        0 if integer_observations else sum(1 for value in obs_list if not float(value).is_integer())
    )
    active_methods = METHODS if method == "all" else (method,)
    queue: deque[tuple[DistributionFamily, str]] = deque(
        (family, active_method) for family in selected_families for active_method in active_methods
    )
    total_attempts = len(queue)
    attempts: list[dict[str, Any]] = []
    interrupted = False
    active_records: dict[tuple[str, str], dict[str, Any]] = {}
    sample_sha256 = hashlib.sha256(
        b"".join(struct.pack("!d", value) for value in obs_list)
    ).hexdigest()

    def emit_audit(event_name: str, **payload: Any) -> None:
        if record_event is not None:
            record_event(event_name, **{**(execution_context or {}), **payload})

    def record_attempt(
        family: DistributionFamily,
        active_method: str,
        result: dict[str, Any],
    ) -> None:
        attempt_meta = active_records.get((family.identifier, active_method), {})
        result.setdefault("attempt_id", attempt_meta.get("attempt_id", uuid.uuid4().hex))
        result.setdefault("pid", attempt_meta.get("pid"))
        result.update(
            {
                "family": family.identifier,
                "name": family.display_name,
                "data_type": family.data_type,
                "method": active_method,
            }
        )
        emit_audit(
            "attempt_end",
            family=family.identifier,
            method=active_method,
            **{
                key: result[key]
                for key in (
                    "status",
                    "reason",
                    "duration_seconds",
                    "last_stage",
                    "attempt_id",
                    "pid",
                )
                if key in result
            },
        )
        attempts.append(result)
        if progress is not None:
            progress(len(attempts), total_attempts, result)

    run_sequential = worker_count == 1 and requested_timeout is None
    execution_mode = "sequential" if run_sequential else "multiprocessing"
    process_context_name = "in_process"

    saved_env: dict[str, str | None] = {key: os.environ.get(key) for key in _THREAD_ENV_KEYS}
    active_workers: list[tuple[BaseProcess, Connection, DistributionFamily, str, float]] = []

    try:
        for env_key in _THREAD_ENV_KEYS:
            os.environ[env_key] = "1"

        if run_sequential:
            while queue:
                family, active_method = queue.popleft()
                if family.data_type == "discrete" and not integer_observations:
                    record_attempt(
                        family,
                        active_method,
                        _incompatible_integer_attempt(
                            family, active_method, fractional_count, len(obs_list)
                        ),
                    )
                    continue
                if active_method not in family.methods:
                    record_attempt(
                        family,
                        active_method,
                        _unavailable_method_attempt(family, active_method),
                    )
                    continue

                family_seed = seed + zlib.crc32((family.identifier + active_method).encode("utf-8"))
                pair_key = (family.identifier, active_method)
                active_records[pair_key] = {
                    "attempt_id": uuid.uuid4().hex,
                    "pid": os.getpid(),
                    "seed": family_seed,
                    "sample_size": len(obs_list),
                    "sample_sha256": sample_sha256,
                    "budget": budget,
                    "bounds": normalized_bounds.get(family.identifier, {}),
                    "gof_replicates": gof_replicates,
                    "accelerator": accelerator,
                    "workers": worker_count,
                    "requested_timeout_seconds": requested_timeout,
                    "timeout_seconds": effective_timeout,
                    "last_stage": "initialization",
                }
                emit_audit(
                    "attempt_start",
                    family=family.identifier,
                    method=active_method,
                    **active_records[pair_key],
                )

                def handle_substage(
                    event: dict[str, Any],
                    record_ref: dict[str, Any] = active_records[pair_key],
                    fam_id: str = family.identifier,
                    meth: str = active_method,
                ) -> None:
                    record_ref["last_stage"] = str(event.get("stage", "unknown"))
                    if "evaluations" in event:
                        record_ref["evaluations"] = event["evaluations"]
                    emit_audit("substage", family=fam_id, method=meth, **record_ref)
                    if substage_progress is not None:
                        substage_progress(event)

                started = time.monotonic()
                result = _execute_attempt_core(
                    family=family,
                    observations=obs_list,
                    method=active_method,
                    seed=family_seed,
                    budget=budget,
                    family_bounds=normalized_bounds.get(family.identifier, {}),
                    gof_replicates=gof_replicates,
                    accelerator=accelerator,
                    poisson_binomial_trials=poisson_binomial_trials,
                    poisson_binomial_probabilities=poisson_binomial_probabilities,
                    substage_callback=handle_substage,
                )
                result["duration_seconds"] = time.monotonic() - started
                result["last_stage"] = active_records[pair_key]["last_stage"]
                record_attempt(family, active_method, result)
        else:
            available_methods = multiprocessing.get_all_start_methods()
            process_context_name = "forkserver" if "forkserver" in available_methods else "spawn"
            mp_context: Any = (
                multiprocessing.get_context("forkserver")
                if process_context_name == "forkserver"
                else multiprocessing.get_context("spawn")
            )
            if process_context_name == "forkserver":
                # Preload numpy only; never preload scipy.stats (GQ13).
                mp_context.set_forkserver_preload(["numpy"])

            while queue or active_workers:
                while queue and len(active_workers) < worker_count:
                    family, active_method = queue.popleft()
                    if family.data_type == "discrete" and not integer_observations:
                        record_attempt(
                            family,
                            active_method,
                            _incompatible_integer_attempt(
                                family, active_method, fractional_count, len(obs_list)
                            ),
                        )
                        continue
                    if active_method not in family.methods:
                        record_attempt(
                            family,
                            active_method,
                            _unavailable_method_attempt(family, active_method),
                        )
                        continue

                    reader, writer = mp_context.Pipe(duplex=False)
                    family_seed = seed + zlib.crc32(
                        (family.identifier + active_method).encode("utf-8")
                    )
                    worker: BaseProcess = mp_context.Process(
                        target=_worker_entry,
                        args=(
                            writer,
                            family,
                            obs_list,
                            active_method,
                            family_seed,
                            budget,
                            normalized_bounds.get(family.identifier, {}),
                            gof_replicates,
                            accelerator,
                            poisson_binomial_trials,
                            poisson_binomial_probabilities,
                        ),
                    )
                    started = time.monotonic()
                    active_workers.append((worker, reader, family, active_method, started))
                    previous_mask = (
                        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
                        if hasattr(signal, "pthread_sigmask")
                        else None
                    )
                    try:
                        worker.start()
                    except PermissionError:
                        if process_context_name != "forkserver":
                            raise
                        active_workers.pop()
                        reader.close()
                        queue.appendleft((family, active_method))
                        mp_context = multiprocessing.get_context("spawn")
                        process_context_name = "spawn"
                        continue
                    finally:
                        writer.close()
                        if previous_mask is not None:
                            signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)

                    pair_key = (family.identifier, active_method)
                    active_records[pair_key] = {
                        "attempt_id": uuid.uuid4().hex,
                        "pid": worker.pid,
                        "seed": family_seed,
                        "sample_size": len(obs_list),
                        "sample_sha256": sample_sha256,
                        "budget": budget,
                        "bounds": normalized_bounds.get(family.identifier, {}),
                        "gof_replicates": gof_replicates,
                        "accelerator": accelerator,
                        "workers": worker_count,
                        "requested_timeout_seconds": requested_timeout,
                        "timeout_seconds": effective_timeout,
                        "last_stage": "initialization",
                    }
                    emit_audit(
                        "attempt_start",
                        family=family.identifier,
                        method=active_method,
                        **active_records[pair_key],
                    )

                for entry in list(active_workers):
                    worker, reader, family, active_method, started = entry
                    elapsed = time.monotonic() - started
                    pair_key = (family.identifier, active_method)
                    record_ref = active_records[pair_key]
                    attempt_result: dict[str, Any] | None = None

                    if elapsed >= effective_timeout:
                        termination = _terminate_process(worker)
                        emit_audit(
                            "timeout",
                            family=family.identifier,
                            method=active_method,
                            duration_seconds=elapsed,
                            reason="per_attempt_timeout",
                            **record_ref,
                            **termination,
                        )
                        attempt_result = {
                            "family": family.identifier,
                            "name": family.display_name,
                            "data_type": family.data_type,
                            "method": active_method,
                            "status": "timed_out",
                            "eligible": False,
                            "reason": (
                                f"Timeout of {effective_timeout:g} seconds exceeded at stage "
                                f"{record_ref['last_stage']}; "
                                "worker terminated and queue preserved."
                            ),
                            "parameters": {},
                            "parameter_bounds": {},
                            "parameter_count": len(family.parameters),
                            "free_parameter_count": 0,
                            "fixed_parameters": {},
                            "log_likelihood": None,
                            "aic": None,
                            "aicc": None,
                            "bic": None,
                            "objective": None,
                            "distance": None,
                            "criterion_value": None,
                            "converged": False,
                            "analytical": False,
                            "evaluations": int(record_ref.get("evaluations", 0)),
                            "diagnostics": None,
                            "support": None,
                            "warnings": [],
                            "decision_criteria": [
                                {
                                    "code": "timeout_exceeded",
                                    "blocking": True,
                                    "severity": "error",
                                    "passed": False,
                                    "rule": (
                                        "Attempt must complete within configured timeout ceiling."
                                    ),
                                    "evidence": f"Exceeded {effective_timeout:g} seconds.",
                                }
                            ],
                            **termination,
                        }
                    elif reader.poll():
                        try:
                            message = reader.recv()
                            if message.get("event_type") == "substage":
                                record_ref["last_stage"] = str(message.get("stage", "unknown"))
                                if "evaluations" in message:
                                    record_ref["evaluations"] = message["evaluations"]
                                emit_audit(
                                    "substage",
                                    family=family.identifier,
                                    method=active_method,
                                    **record_ref,
                                )
                                if substage_progress is not None:
                                    substage_progress(message)
                                continue
                            attempt_result = message
                        except EOFError:
                            attempt_result = {
                                "status": "failed",
                                "eligible": False,
                                "reason": "Worker process exited without returning a result.",
                                "parameters": {},
                                "parameter_bounds": {},
                                "parameter_count": len(family.parameters),
                                "free_parameter_count": 0,
                                "fixed_parameters": {},
                                "log_likelihood": None,
                                "aic": None,
                                "aicc": None,
                                "bic": None,
                                "objective": None,
                                "distance": None,
                                "criterion_value": None,
                                "converged": False,
                                "analytical": False,
                                "evaluations": 0,
                                "diagnostics": None,
                                "support": None,
                                "warnings": [],
                                "decision_criteria": [],
                            }
                    elif not worker.is_alive():
                        attempt_result = {
                            "status": "failed",
                            "eligible": False,
                            "reason": (
                                "Worker process terminated unexpectedly without returning a result."
                            ),
                            "parameters": {},
                            "parameter_bounds": {},
                            "parameter_count": len(family.parameters),
                            "free_parameter_count": 0,
                            "fixed_parameters": {},
                            "log_likelihood": None,
                            "aic": None,
                            "aicc": None,
                            "bic": None,
                            "objective": None,
                            "distance": None,
                            "criterion_value": None,
                            "converged": False,
                            "analytical": False,
                            "evaluations": 0,
                            "diagnostics": None,
                            "support": None,
                            "warnings": [],
                            "decision_criteria": [],
                        }

                    if attempt_result is not None:
                        final_termination = _terminate_process(worker)
                        if not final_termination["termination_confirmed"]:
                            raise RuntimeError("Could not confirm termination of worker process.")
                        attempt_result["attempt_id"] = record_ref["attempt_id"]
                        attempt_result["pid"] = record_ref["pid"]
                        attempt_result["duration_seconds"] = elapsed
                        attempt_result["last_stage"] = record_ref["last_stage"]
                        reader.close()
                        record_attempt(family, active_method, attempt_result)
                        active_workers.remove(entry)

                if active_workers:
                    time.sleep(0.005)

    except KeyboardInterrupt:
        interrupted = True
        completed_pairs = {(item["family"], item["method"]) for item in attempts}
        for family in selected_families:
            for active_method in active_methods:
                if (family.identifier, active_method) not in completed_pairs:
                    record_attempt(
                        family,
                        active_method,
                        {
                            "status": "cancelled",
                            "eligible": False,
                            "reason": "Comparison interrupted by user.",
                            "parameters": {},
                            "parameter_bounds": {},
                            "parameter_count": len(family.parameters),
                            "free_parameter_count": 0,
                            "fixed_parameters": {},
                            "log_likelihood": None,
                            "aic": None,
                            "aicc": None,
                            "bic": None,
                            "objective": None,
                            "distance": None,
                            "criterion_value": None,
                            "converged": False,
                            "analytical": False,
                            "evaluations": 0,
                            "duration_seconds": 0.0,
                            "diagnostics": None,
                            "support": None,
                            "warnings": [],
                            "decision_criteria": [],
                        },
                    )
    finally:
        for worker, reader, _family, _active_method, _started in active_workers:
            cleanup = _terminate_process(worker)
            emit_audit("worker_cleanup", pid=worker.pid, **cleanup)
            reader.close()
        for env_key, original_value in saved_env.items():
            if original_value is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = original_value

    attempts.sort(key=lambda item: (item["method"], item["family"]))

    rankings: list[dict[str, Any]] = []
    for active_method in active_methods:
        for nature in ("continuous", "discrete"):
            group_attempts = [
                item
                for item in attempts
                if item["data_type"] == nature and item["method"] == active_method
            ]
            if not group_attempts:
                continue
            if metrics is None:
                ranking_criterion = (
                    criterion
                    if active_method == "mle"
                    else ("objective" if active_method == "spacings" else "distance")
                )
                _mark_non_finite_criterion(group_attempts, ranking_criterion, len(obs_list))
                group_fits = rank_fits(group_attempts, ranking_criterion)
                group_criterion = ranking_criterion
                selected_metrics = [ranking_criterion]
                evaluated_metrics = [ranking_criterion] if group_fits else []
                unavailable_metrics: list[dict[str, str]] = (
                    []
                    if group_fits
                    else [
                        {
                            "metric": ranking_criterion,
                            "reason": (
                                "No fitted eligible candidate produced a finite value "
                                "for this metric."
                            ),
                        }
                    ]
                )
                metric_rankings: dict[str, list[dict[str, Any]]] = (
                    {ranking_criterion: group_fits} if group_fits else {}
                )
            else:
                selected_metrics = list(requested_metrics)
                evaluated_metrics = []
                unavailable_metrics = []
                metric_rankings = {}
                if len(requested_metrics) == 1:
                    single_metric = requested_metrics[0]
                    group_criterion = single_metric
                    if active_method != "mle" and single_metric in LIKELIHOOD_METRICS:
                        unavailable_metrics.append(
                            {
                                "metric": single_metric,
                                "reason": (
                                    "Likelihood information criteria (AIC, AICc, BIC) apply "
                                    "only to maximum likelihood estimation."
                                ),
                            }
                        )
                        group_fits = []
                    else:
                        _mark_non_finite_criterion(group_attempts, single_metric, len(obs_list))
                        ranked = rank_fits(group_attempts, single_metric)
                        if ranked:
                            evaluated_metrics.append(single_metric)
                            metric_rankings[single_metric] = ranked
                        else:
                            unavailable_metrics.append(
                                {
                                    "metric": single_metric,
                                    "reason": (
                                        "No fitted eligible candidate produced a finite value "
                                        "for this metric."
                                    ),
                                }
                            )
                        group_fits = metric_rankings.get(single_metric, [])
                else:
                    for metric_name in requested_metrics:
                        if active_method != "mle" and metric_name in LIKELIHOOD_METRICS:
                            unavailable_metrics.append(
                                {
                                    "metric": metric_name,
                                    "reason": (
                                        "Likelihood information criteria (AIC, AICc, BIC) apply "
                                        "only to maximum likelihood estimation."
                                    ),
                                }
                            )
                            continue
                        ranked = rank_fits(group_attempts, metric_name)
                        if ranked:
                            evaluated_metrics.append(metric_name)
                            metric_rankings[metric_name] = ranked
                        else:
                            unavailable_metrics.append(
                                {
                                    "metric": metric_name,
                                    "reason": (
                                        "No fitted eligible candidate produced a finite value "
                                        "for this metric."
                                    ),
                                }
                            )
                    group_criterion = CONSENSUS_CRITERION
                    group_fits = build_rank_consensus(metric_rankings, evaluated_metrics)

            ranking_group: dict[str, Any] = {
                "data_type": nature,
                "method": active_method,
                "criterion": group_criterion,
                "selected_metrics": selected_metrics,
                "evaluated_metrics": evaluated_metrics,
                "unavailable_metrics": unavailable_metrics,
                "metric_rankings": metric_rankings,
                "fits": group_fits,
            }
            ranking_group["selection"] = evaluate_alternatives(
                ranking_group, alternative_tolerances, alternative_ks_tolerance
            )
            emit_audit(
                "model_selection",
                method=ranking_group["method"],
                data_type=ranking_group["data_type"],
                selection=ranking_group["selection"],
            )
            rankings.append(ranking_group)

    return {
        "interrupted": interrupted,
        "catalog": catalog_snapshot(),
        "configuration": {
            "data_type": data_type,
            "data_type_evaluation": {
                "policy": "evaluate_both" if data_type == "both" else "explicit_filter",
                "integer_observations": integer_observations,
                "inferred_nature": False,
                "cross_type_aic_comparison": False,
            },
            "method": method,
            "criterion": criterion,
            "metrics": list(requested_metrics),
            "seed": seed,
            "alternative_policy": alternative_policy,
            "requested_alternative_tolerances": alternative_tolerances,
            "timeout_seconds": effective_timeout,
            "requested_timeout_seconds": requested_timeout,
            "budget": budget,
            "workers": worker_count,
            "sample_size": len(obs_list),
            "gof_replicates": gof_replicates,
            "accelerator": accelerator,
            "execution": {
                "mode": execution_mode,
                "context": process_context_name,
                "processes": worker_count,
                "numeric_threads_per_process": 1,
                "fitting_backend": "cpu",
            },
        },
        "summary": {
            "cataloged": len(catalog),
            "selected": len(selected_families),
            "unselected": len(catalog) - len(selected_families),
            "eligible_fits": sum(len(group["fits"]) for group in rankings),
            "attempts": total_attempts,
            "statuses": dict(Counter(item["status"] for item in attempts)),
        },
        "rankings": rankings,
        "attempts": attempts,
        "warning": (
            "Rankings are conditional on the selected candidate families and search bounds; "
            "they are not probabilities that a model is true. Continuous and discrete families "
            "are ranked separately because densities and probability masses cannot be compared "
            "directly via AIC. Finite metrics do not establish data-generating nature or "
            "absolute adequacy."
        ),
    }
