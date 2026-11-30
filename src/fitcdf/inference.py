"""Analytic estimation and model evaluation, independent of input/output."""

import math
import statistics
from dataclasses import asdict, dataclass

__all__ = ["estimate_parameters", "evaluate_model_adequacy", "predict_quantiles"]

_FAMILY_ALIASES: dict[str, str] = {
    "expon": "exponential",
    "exponential": "exponential",
    "norm": "normal",
    "normal": "normal",
    "lognorm": "lognormal",
    "lognormal": "lognormal",
}


def _canonical_family_name(family: str) -> str:
    resolved = _FAMILY_ALIASES.get(family)
    if resolved is None:
        raise ValueError("Unsupported distribution family.")
    return resolved


@dataclass(frozen=True)
class InferenceResult:
    family: str
    criterion: str
    parameters: dict[str, float]
    sample_size: int
    log_likelihood: float
    information_aic: float
    information_bic: float
    convergence_status: str = "analytic_solution"

    def to_dict(self) -> dict:
        return asdict(self)


def validate_observations(observations: list[float]) -> None:
    if len(observations) < 2 or not all(math.isfinite(value) for value in observations):
        raise ValueError("Provide at least two finite observations; missing values are rejected.")


def estimate_parameters(
    observations: list[float], family: str, criterion: str = "likelihood"
) -> InferenceResult:
    validate_observations(observations)
    canonical_family = _canonical_family_name(family)
    sample_mean = statistics.fmean(observations)
    if canonical_family in {"exponential", "lognormal"} and min(observations) <= 0:
        raise ValueError("This family requires strictly positive observations.")
    if criterion not in {"likelihood", "moments"}:
        raise ValueError("Only likelihood and moments are implemented in this release.")
    if canonical_family == "exponential":
        parameters = {"rate": 1 / sample_mean}
        log_likelihood = len(observations) * math.log(parameters["rate"]) - math.fsum(
            value * parameters["rate"] for value in observations
        )
    else:
        transformed = (
            [math.log(value) for value in observations]
            if canonical_family == "lognormal"
            else observations
        )
        if canonical_family == "lognormal" and criterion == "moments":
            log_variance = math.log1p(statistics.pvariance(observations) / sample_mean**2)
            location = math.log(sample_mean) - log_variance / 2
            scale = math.sqrt(log_variance)
        else:
            location = statistics.fmean(transformed)
            scale = statistics.pstdev(transformed)
        if scale <= 0:
            raise ValueError("A positive sample variance is required.")
        parameters = {"location": location, "scale": scale}
        log_likelihood = math.fsum(
            -math.log(scale) - math.log(2 * math.pi) / 2 - ((value - location) / scale) ** 2 / 2
            for value in transformed
        )
        if canonical_family == "lognormal":
            log_likelihood -= math.fsum(transformed)
    if not math.isfinite(log_likelihood):
        raise ValueError("Numerical range exceeded; rescale observations explicitly.")
    parameter_count = len(parameters)
    return InferenceResult(
        canonical_family,
        criterion,
        parameters,
        len(observations),
        log_likelihood,
        2 * parameter_count - 2 * log_likelihood,
        math.log(len(observations)) * parameter_count - 2 * log_likelihood,
    )


def evaluate_model_adequacy(observations: list[float], model: InferenceResult) -> dict:
    ordered_observations = sorted(observations)
    sample_size = len(observations)
    canonical_family = _canonical_family_name(model.family)
    if canonical_family == "exponential":
        probabilities = [
            -math.expm1(-model.parameters["rate"] * value) for value in ordered_observations
        ]
    else:
        gaussian = statistics.NormalDist(model.parameters["location"], model.parameters["scale"])
        probabilities = [
            gaussian.cdf(math.log(value) if canonical_family == "lognormal" else value)
            for value in ordered_observations
        ]
    distance = max(
        max((position + 1) / sample_size - probability, probability - position / sample_size)
        for position, probability in enumerate(probabilities)
    )
    return {
        "kolmogorov_distance": distance,
        "p_value": None,
        "note": "Estimated parameters require calibrated testing; no naive p-value is reported.",
    }


def predict_quantiles(model: InferenceResult, probabilities: list[float]) -> dict[str, float]:
    if not all(0 < probability < 1 for probability in probabilities):
        raise ValueError("Quantile probabilities must lie strictly between zero and one.")
    canonical_family = _canonical_family_name(model.family)
    predictions = {}
    for probability in probabilities:
        if canonical_family == "exponential":
            prediction = -math.log1p(-probability) / model.parameters["rate"]
        else:
            prediction = statistics.NormalDist(
                **{"mu": model.parameters["location"], "sigma": model.parameters["scale"]}
            ).inv_cdf(probability)
            if canonical_family == "lognormal":
                prediction = math.exp(prediction)
        predictions[str(probability)] = prediction
    return predictions
