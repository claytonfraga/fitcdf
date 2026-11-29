"""Optional GPU reductions; SciPy estimation and CDF evaluation remain on CPU.

Importing this module does not import CuPy or create a CUDA context, allowing
hardware inspection in the coordinator process before spawning workers.
"""

import csv
import importlib
import importlib.util
import os
import shutil
import statistics

# Local query with fixed arguments, no shell, and no user input.
import subprocess  # nosec B404
import time
from typing import Any

import numpy as np

__all__ = [
    "AUTO_GPU_THRESHOLD",
    "detect_acceleration_without_cuda_init",
    "compute_gpu_distances",
    "select_backend",
]

# Conservative operational threshold, not a universal benchmark. Above this size,
# auto mode still requires a local process/device measurement including transfers.
AUTO_GPU_THRESHOLD = 1_000_000
_RUNTIME_BY_PROCESS: dict[int, dict[str, Any]] = {}
_BENCHMARK_BY_PROCESS: dict[tuple[int, int], dict[str, float]] = {}


def detect_acceleration_without_cuda_init() -> dict[str, Any]:
    """Query NVML via nvidia-smi without conflating visible GPU with usable CUDA."""
    result: dict[str, Any] = {
        "gpu_detected": False,
        "cupy_installed": importlib.util.find_spec("cupy") is not None,
        "cuda_initialized": False,
        "devices": [],
        "fitting": "cpu",
        "gpu_scope": "CvM/AD reductions only after CPU-computed CDF and log-CDF.",
    }
    executable = shutil.which("nvidia-smi")
    if executable is None:
        result["reason"] = "nvidia-smi not found; falling back to CPU."
        return result
    try:
        # Resolved executable; constant arguments and no shell invocation.
        probe = subprocess.run(  # nosec B603
            [
                executable,
                "--query-gpu=index,name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        result["reason"] = "Could not query GPU; falling back to CPU."
        result["technical_details"] = str(exc)
        return result
    if probe.returncode:
        result["reason"] = "GPU query failed; falling back to CPU."
        result["technical_details"] = (probe.stderr or probe.stdout).strip()
        return result
    for fields in csv.reader(probe.stdout.splitlines()):
        if len(fields) != 5:
            continue
        index, name, total_memory, free_memory, driver = (field.strip() for field in fields)
        result["devices"].append(
            {
                "index": index,
                "name": name,
                "total_memory_mib": total_memory,
                "free_memory_mib": free_memory,
                "driver": driver,
            }
        )
    result["gpu_detected"] = bool(result["devices"])
    result["reason"] = (
        "GPU visible on the system; CUDA has not yet been initialized or validated."
        if result["gpu_detected"]
        else "No GPU reported by the system; falling back to CPU."
    )
    return result


def _get_gpu_runtime() -> tuple[Any, str]:
    process_id = os.getpid()
    state = _RUNTIME_BY_PROCESS.get(process_id)
    if state is not None:
        if state.get("error"):
            raise RuntimeError(state["error"])
        return state["cupy"], state["device"]
    if _RUNTIME_BY_PROCESS:
        raise RuntimeError(
            "Attempted to initialize CUDA after fork inheritance; use CPU or a fresh process."
        )
    try:
        cupy = importlib.import_module("cupy")
        if cupy.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("CUDA runtime reported no usable device.")
        device = cupy.cuda.runtime.getDeviceProperties(0)["name"]
        if isinstance(device, bytes):
            device = device.decode("utf-8", errors="replace")
        # A real device operation distinguishes driver metadata from usable execution.
        cupy.zeros(1, dtype=cupy.float64).sum().item()
        cupy.cuda.get_current_stream().synchronize()
    except Exception as exc:
        message = f"CUDA unavailable in this process: {type(exc).__name__}: {exc}"
        _RUNTIME_BY_PROCESS[process_id] = {"error": message}
        raise RuntimeError(message) from exc
    _RUNTIME_BY_PROCESS[process_id] = {
        "cupy": cupy,
        "device": str(device),
    }
    return cupy, str(device)


def compute_gpu_distances(
    cdfs: Any,
    log_cdfs: Any,
    log_sfs: Any,
) -> dict[str, Any]:
    """Compute CvM and AD in float64 from vectors aligned to the ascending sorted sample.

    Survival inversion for the AD formula occurs here. No CDF evaluation,
    parameter estimation, or p-value calibration is offloaded to GPU.
    """
    cdf_array = np.asarray(cdfs, dtype=np.float64)
    log_cdf_array = np.asarray(log_cdfs, dtype=np.float64)
    log_sf_array = np.asarray(log_sfs, dtype=np.float64)
    vectors = (cdf_array, log_cdf_array, log_sf_array)
    if any(vector.ndim != 1 for vector in vectors) or len(cdf_array) == 0:
        raise ValueError("Probabilities must be non-empty one-dimensional vectors.")
    if any(len(vector) != len(cdf_array) for vector in vectors):
        raise ValueError("All three probability vectors must have the same length.")
    if not np.all(np.isfinite(cdf_array)) or np.any((cdf_array < 0) | (cdf_array > 1)):
        raise ValueError("Cumulative probabilities must be finite and within [0, 1].")
    if any(np.any(np.isnan(vector)) or np.any(vector > 0) for vector in vectors[1:]):
        raise ValueError("Log-probabilities must be non-positive and contain no NaN values.")
    cupy, device = _get_gpu_runtime()
    sample_length = len(cdf_array)
    cdfs_gpu = cupy.asarray(cdf_array, dtype=cupy.float64)
    log_cdfs_gpu = cupy.asarray(log_cdf_array, dtype=cupy.float64)
    log_sfs_gpu = cupy.asarray(log_sf_array, dtype=cupy.float64)
    positions_gpu = cupy.arange(1, sample_length + 1, dtype=cupy.float64)
    cvm_distance = 1 / (12 * sample_length) + cupy.sum(
        (cdfs_gpu - (positions_gpu - 0.5) / sample_length) ** 2
    )
    ad_distance = (
        -sample_length
        - cupy.sum((2 * positions_gpu - 1) * (log_cdfs_gpu + log_sfs_gpu[::-1])) / sample_length
    )
    values = cupy.asnumpy(cupy.stack((cvm_distance, ad_distance)))
    return {
        "cvm": float(values[0]),
        "ad": float(values[1]),
        "backend": "gpu",
        "device": device,
    }


def _measure_gpu_benefit(sample_size: int) -> dict[str, float]:
    """Compare warmed-up end-to-end work, including all three host-to-device transfers."""
    cache_key = (os.getpid(), sample_size)
    if cache_key in _BENCHMARK_BY_PROCESS:
        return _BENCHMARK_BY_PROCESS[cache_key]
    cdfs = np.linspace(0.000001, 0.999999, sample_size)
    log_cdfs = np.log(cdfs)
    log_sfs = np.log1p(-cdfs)
    positions = np.arange(1, sample_size + 1)
    reference_cvm = 1 / (12 * sample_size) + np.sum((cdfs - (positions - 0.5) / sample_size) ** 2)
    reference_ad = (
        -sample_size - np.sum((2 * positions - 1) * (log_cdfs + log_sfs[::-1])) / sample_size
    )
    warmup = compute_gpu_distances(cdfs, log_cdfs, log_sfs)
    if not np.allclose(
        [warmup["cvm"], warmup["ad"]],
        [reference_cvm, reference_ad],
        rtol=1e-10,
        atol=1e-7,
    ):
        raise RuntimeError("GPU reductions diverged from CPU reference in local check.")
    cpu_times = []
    gpu_times = []
    for _repetition in range(3):
        started = time.perf_counter()
        1 / (12 * sample_size) + np.sum((cdfs - (positions - 0.5) / sample_size) ** 2)
        -sample_size - np.sum((2 * positions - 1) * (log_cdfs + log_sfs[::-1])) / sample_size
        cpu_times.append(time.perf_counter() - started)
        started = time.perf_counter()
        compute_gpu_distances(cdfs, log_cdfs, log_sfs)
        gpu_times.append(time.perf_counter() - started)
    result = {
        "cpu_seconds": statistics.median(cpu_times),
        "gpu_seconds": statistics.median(gpu_times),
    }
    _BENCHMARK_BY_PROCESS[cache_key] = result
    return result


def select_backend(sample_size: int, preference: str = "auto") -> dict[str, Any]:
    """Select GPU in auto mode only if a local measurement shows at least a 20% speedup."""
    if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size < 1:
        raise ValueError("Sample size must be a positive integer.")
    if preference not in {"auto", "cpu", "gpu"}:
        raise ValueError("Accelerator must be 'auto', 'cpu', or 'gpu'.")
    result: dict[str, Any] = {
        "backend": "cpu",
        "requested": preference,
        "device": None,
        "auto_threshold": AUTO_GPU_THRESHOLD,
        "benchmark": None,
        "scope": "CvM/AD reductions; estimation and CDFs remain on CPU.",
    }
    if preference == "cpu":
        result["reason"] = "CPU explicitly requested."
        return result
    if preference == "auto" and sample_size < AUTO_GPU_THRESHOLD:
        result["reason"] = (
            "CPU selected by conservative policy for vectors smaller than 1,000,000 observations; "
            "transfers and CUDA initialization can outweigh reduction cost. "
            "No GPU benchmark was run for this selection."
        )
        return result
    try:
        _cupy, device = _get_gpu_runtime()
        if preference == "auto":
            benchmark = _measure_gpu_benefit(sample_size)
            result["benchmark"] = benchmark
            if benchmark["gpu_seconds"] >= 0.8 * benchmark["cpu_seconds"]:
                result["reason"] = "Local measurement did not show at least a 20% GPU speedup."
                return result
    except Exception as exc:
        result["reason"] = "GPU unavailable; falling back to CPU."
        result["technical_details"] = str(exc)
        return result
    result.update(
        backend="gpu",
        device=device,
        reason="GPU explicitly requested and runtime validated."
        if preference == "gpu"
        else "Local measurement showed greater than 20% GPU speedup on reductions.",
    )
    return result
