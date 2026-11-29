"""Command-line boundary: CSV parsing, validation, and JSON rendering."""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

from distribution_lab import __version__
from distribution_lab.inference import (
    estimate_parameters,
    evaluate_model_adequacy,
    predict_quantiles,
)
from distribution_lab.uncertainty import resample_parameter_uncertainty

__all__ = ["main"]


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(
        prog="distribution-lab", description="Univariate distribution inference"
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command_name in ("describe", "estimate", "compare", "bootstrap"):
        command_parser = commands.add_parser(command_name)
        command_parser.add_argument("input", type=Path, help="CSV file with header")
        command_parser.add_argument("--column", required=True)
        command_parser.add_argument("--output", type=Path)
        if command_name != "describe":
            command_parser.add_argument(
                "--family", choices=["normal", "exponential", "lognormal"], default="normal"
            )
            command_parser.add_argument(
                "--criterion", choices=["likelihood", "moments"], default="likelihood"
            )
        if command_name == "estimate":
            command_parser.add_argument(
                "--probabilities", type=float, nargs="+", default=[0.5, 0.95]
            )
        if command_name == "bootstrap":
            command_parser.add_argument("--repetitions", type=int, default=1000)
            command_parser.add_argument("--seed", type=int, default=20261028)
    options = parser.parse_args(arguments)
    try:
        with options.input.open(encoding="utf-8", newline="") as input_stream:
            reader = csv.DictReader(input_stream)
            if options.column not in (reader.fieldnames or []):
                raise ValueError("Requested column does not exist in the CSV header.")
            observations = [float(record[options.column]) for record in reader]
        from distribution_lab.inference import validate_observations

        validate_observations(observations)
        if options.command == "describe":
            result: dict[str, Any] = {
                "sample_size": len(observations),
                "mean": statistics.fmean(observations),
                "standard_deviation": statistics.stdev(observations),
                "minimum": min(observations),
                "maximum": max(observations),
            }
        elif options.command == "bootstrap":
            result = resample_parameter_uncertainty(
                observations, options.family, options.criterion, options.repetitions, options.seed
            )
        elif options.command == "compare":
            candidates, failures = [], []
            for family_name in ("normal", "exponential", "lognormal"):
                try:
                    candidates.append(
                        estimate_parameters(observations, family_name, options.criterion).to_dict()
                    )
                except ValueError as condition:
                    failures.append({"family": family_name, "reason": str(condition)})
            if not candidates:
                raise ValueError("No candidate distribution could be estimated.")
            result = {
                "ranking": sorted(candidates, key=lambda candidate: candidate["information_aic"]),
                "failures": failures,
                "note": "AIC ranking is conditional on these candidates and data.",
            }
        else:
            model = estimate_parameters(observations, options.family, options.criterion)
            result = model.to_dict()
            result["diagnostics"] = evaluate_model_adequacy(observations, model)
            result["quantiles"] = predict_quantiles(model, options.probabilities)
        rendered = (
            json.dumps({"schema_version": "1.0", "result": result}, indent=2, allow_nan=False)
            + "\n"
        )
        if options.output:
            options.output.write_text(rendered, encoding="utf-8")
        else:
            sys.stdout.write(rendered)
        return 0
    except (OSError, ValueError, OverflowError, TypeError, csv.Error) as condition:
        print(json.dumps({"error": str(condition)}), file=sys.stderr)
        return 2
