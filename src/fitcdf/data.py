"""Tabular reading and structural profiling without domain assumptions."""

import csv
import math
import re
import statistics
import unicodedata
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "normalize_dataset_name",
    "resolve_dataset_input",
    "resolve_results_directory",
    "read_dataset",
    "summarize_observations",
]


def normalize_dataset_name(file_path: str | Path) -> str:
    """Derive a safe identifier from the dataset file stem."""
    raw_name = Path(file_path).stem
    ascii_name = unicodedata.normalize("NFKD", raw_name).encode("ascii", "ignore").decode("ascii")
    sanitized_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", ascii_name)
    collapsed_name = re.sub(r"_+", "_", sanitized_name).strip("_-")
    return collapsed_name or "dataset"


def resolve_dataset_input(path: str | Path, *, file_name: str | None = None) -> Path:
    """Resolve an input path accepting either a CSV file or a dataset directory."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Dataset path not found: '{source}'.")
    if source.is_file():
        if file_name is not None:
            requested_file = Path(file_name)
            if requested_file != Path(source.name) and requested_file.resolve() != source.resolve():
                raise ValueError(
                    "The 'file_name' option must only be used when the input path "
                    "is a dataset directory."
                )
        return source
    if source.is_dir():
        if file_name is not None:
            requested_file = Path(file_name)
            if requested_file.is_absolute():
                raise ValueError(
                    "The 'file_name' option must be a relative path inside the dataset directory."
                )
            candidate = source / requested_file
            if not candidate.resolve().is_relative_to(source.resolve()):
                raise ValueError("The 'file_name' option cannot escape the dataset directory.")
            if not candidate.exists() or not candidate.is_file():
                raise FileNotFoundError(
                    f"Dataset file not found in directory '{source}': '{file_name}'."
                )
            return candidate
        csv_files = sorted(
            (item for item in source.iterdir() if item.is_file() and item.suffix.lower() == ".csv"),
            key=lambda item: item.name,
        )
        if len(csv_files) == 1:
            return csv_files[0]
        if len(csv_files) == 0:
            raise ValueError(
                f"No CSV file found in directory '{source}'. "
                "Provide a CSV file or a directory containing the dataset."
            )
        found_names = ", ".join(item.name for item in csv_files)
        raise ValueError(
            f"Directory '{source}' contains multiple CSV files ({found_names}). "
            "Provide the full file path or use --file."
        )
    raise ValueError(f"Invalid input path: '{source}'.")


def resolve_results_directory(
    dataset_path: str | Path,
    results_dir: str | Path | None = None,
    *,
    execution_dir: str | Path | None = None,
    file_name: str | None = None,
) -> Path:
    """Resolve the results directory; defaults to <execution_dir>/fit_results_<dataset_name>."""
    if results_dir is not None:
        if isinstance(results_dir, str) and not results_dir.strip():
            raise ValueError("Provide a valid path for the results directory.")
        return Path(results_dir)
    source = Path(dataset_path)
    csv_path = resolve_dataset_input(source, file_name=file_name) if source.is_dir() else source
    dataset_name = normalize_dataset_name(csv_path)
    base_dir = Path(execution_dir) if execution_dir is not None else Path.cwd()
    return base_dir / f"fit_results_{dataset_name}"


def summarize_observations(
    values: Iterable[float],
    quality: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Compute descriptive statistics for finite numbers while keeping quality counts explicit."""
    quality_counts = quality or {}
    all_values = list(values)
    non_finite_inline = sum(not math.isfinite(value) for value in all_values)
    finite_values = [value for value in all_values if math.isfinite(value)]
    valid_count = len(finite_values)
    summary: dict[str, Any] = {
        "valid": valid_count,
        "missing": quality_counts.get("missing", 0),
        "non_numeric": quality_counts.get("non_numeric", 0),
        "non_finite": quality_counts.get("non_finite", 0) + non_finite_inline,
        "fractional": sum(not float(value).is_integer() for value in finite_values),
        "unique": len(set(finite_values)),
        "zeros": sum(value == 0 for value in finite_values),
        "negatives": sum(value < 0 for value in finite_values),
        "mean": statistics.fmean(finite_values) if valid_count else None,
        "median": statistics.median(finite_values) if valid_count else None,
        "std_dev": statistics.stdev(finite_values) if valid_count >= 2 else None,
        "minimum": min(finite_values) if valid_count else None,
        "maximum": max(finite_values) if valid_count else None,
        "first_quartile": float(np.quantile(finite_values, 0.25)) if valid_count else None,
        "third_quartile": float(np.quantile(finite_values, 0.75)) if valid_count else None,
    }
    summary["total"] = valid_count + sum(
        summary[key] for key in ("missing", "non_numeric", "non_finite")
    )
    return summary


def read_dataset(
    path: str | Path,
    *,
    separator: str | None = None,
    decimal: str = ".",
    file_name: str | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Read a tabular CSV file and collect numeric values and quality counters per column."""
    if decimal not in {".", ","}:
        raise ValueError("Decimal separator must be '.' or ','.")
    resolved_path = resolve_dataset_input(path, file_name=file_name)
    with resolved_path.open(encoding="utf-8-sig", newline="") as csv_file:
        sample = csv_file.read(65536)
        csv_file.seek(0)
        if separator is None:
            try:
                separator = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            except csv.Error:
                separator = ","
        if len(separator) != 1 or separator == decimal:
            raise ValueError("Use a field separator distinct from the decimal separator.")
        reader = csv.reader(csv_file, delimiter=separator)
        header = next(reader, [])
        if not header or any(not column_name.strip() for column_name in header):
            raise ValueError("Dataset must have a header with non-empty column names.")
        duplicates = [column_name for column_name, count in Counter(header).items() if count > 1]
        if duplicates:
            raise ValueError("Duplicate columns in header: " + ", ".join(duplicates))
        columns: dict[str, dict[str, Any]] = {
            column_name: {"values": [], "missing": 0, "non_numeric": 0, "non_finite": 0}
            for column_name in header
        }
        row_count = 0
        empty_lines = 0
        for line_index, fields in enumerate(reader, start=2):
            if not fields:
                empty_lines += 1
                continue
            if len(fields) != len(header):
                raise ValueError(f"Field count does not match header on line {line_index}.")
            row_count += 1
            for column_name, field_value in zip(header, fields, strict=True):
                column_profile = columns[column_name]
                text = field_value.strip()
                if not text:
                    column_profile["missing"] += 1
                    continue
                try:
                    numeric_value = float(text.replace(decimal, "."))
                except ValueError:
                    column_profile["non_numeric"] += 1
                    continue
                if not math.isfinite(numeric_value):
                    column_profile["non_finite"] += 1
                else:
                    column_profile["values"].append(numeric_value)
    if row_count == 0:
        raise ValueError("Dataset contains no observations.")
    profile = {
        "file": str(resolved_path),
        "dataset_name": normalize_dataset_name(resolved_path),
        "rows": row_count,
        "columns": len(header),
        "empty_lines": empty_lines,
        "separator": separator,
        "decimal": decimal,
    }
    return profile, columns
