"""Family-aware parameter semantics and metric descriptions shared across reports and JSON."""

from typing import Any

__all__ = [
    "PARAMETER_MEANINGS",
    "FAMILY_PARAMETER_MEANINGS",
    "METRIC_MEANINGS",
    "get_parameter_meaning",
    "describe_model_parameters",
    "describe_model_metrics",
]

# Only interpretations that hold across families belong in this fallback mapping.
PARAMETER_MEANINGS: dict[str, str] = {
    "loc": (
        "Horizontal location shift of the distribution; does not necessarily represent the mean."
    ),
    "scale": (
        "Positive horizontal scale factor; does not necessarily represent the standard deviation."
    ),
    "trunc_left": (
        "Left truncation threshold; the observed distribution is conditioned on values at or "
        "above this lower bound."
    ),
    "trunc_right": (
        "Right truncation threshold; the observed distribution is conditioned on values at or "
        "below this upper bound."
    ),
}

FAMILY_PARAMETER_MEANINGS: dict[str, dict[str, str]] = {
    "norm": {
        "loc": "Mean and center of symmetry of the Normal distribution.",
        "scale": "Standard deviation of the Normal distribution.",
    },
    "lognorm": {
        "s": "Standard deviation of log(X - loc) in the Lognormal distribution.",
        "loc": "Lower support endpoint (threshold) of the shifted Lognormal distribution.",
        "scale": "Exponential of the log-scale mean; equals the median of (X - loc).",
    },
    "expon": {
        "loc": "Lower support endpoint (origin) of the Exponential distribution.",
        "scale": "Inverse rate parameter; equals the mean excess above loc.",
    },
    "gamma": {
        "a": "Positive shape parameter of the Gamma distribution controlling skewness.",
        "loc": "Lower support endpoint of the Gamma distribution.",
        "scale": "Positive scale parameter (inverse rate) of the Gamma distribution.",
    },
    "weibull_min": {
        "c": (
            "Weibull shape exponent: hazard rate decreases for c < 1, is constant for c = 1, "
            "and increases for c > 1."
        ),
        "loc": "Lower support endpoint (origin) of the untruncated Weibull distribution.",
        "scale": (
            "Characteristic life; distance from loc to the ~63.2% quantile of the untruncated "
            "Weibull distribution."
        ),
    },
    "weibull_max": {
        "c": "Shape exponent of the reflected (reversed) Weibull distribution.",
        "loc": "Upper support endpoint of the reflected Weibull distribution.",
        "scale": "Positive scale parameter of the reflected Weibull distribution.",
    },
    "dweibull": {
        "c": "Shape exponent of the symmetric bilateral (double) Weibull distribution.",
        "loc": "Center of symmetry of the double Weibull distribution.",
        "scale": "Positive scale parameter of the double Weibull distribution.",
    },
    "invweibull": {
        "c": "Tail shape exponent of the Inverse Weibull (Frechet) distribution.",
        "loc": "Lower support endpoint of the Inverse Weibull distribution.",
        "scale": "Positive scale parameter of the Inverse Weibull distribution.",
    },
    "exponweib": {
        "a": "Exponent applied to the base Weibull cumulative distribution function.",
        "c": "Shape exponent of the underlying base Weibull distribution.",
        "loc": "Lower support endpoint of the Exponentiated Weibull distribution.",
        "scale": "Positive scale parameter of the Exponentiated Weibull distribution.",
    },
    "uniform": {
        "loc": "Lower support endpoint of the continuous Uniform distribution.",
        "scale": "Width of the support interval [loc, loc + scale].",
    },
    "beta": {
        "a": "First positive shape exponent governing density behavior near the lower endpoint.",
        "b": "Second positive shape exponent governing density behavior near the upper endpoint.",
        "loc": "Lower support endpoint of the scaled Beta distribution.",
        "scale": "Width of the support interval [loc, loc + scale].",
    },
    "betaprime": {
        "a": "First positive shape parameter of the Beta Prime distribution.",
        "b": "Second positive shape parameter governing upper-tail decay of the Beta Prime.",
        "loc": "Lower support endpoint of the Beta Prime distribution.",
        "scale": "Positive scale parameter of the Beta Prime distribution.",
    },
    "cauchy": {
        "loc": "Median and mode of the Cauchy distribution (mean is undefined).",
        "scale": "Half-width at half-maximum controlling dispersion of the Cauchy distribution.",
    },
    "laplace": {
        "loc": "Mean, median, and mode of the Laplace (double exponential) distribution.",
        "scale": "Exponential decay scale equal to the mean absolute deviation from loc.",
    },
    "logistic": {
        "loc": "Mean, median, and mode of the Logistic distribution.",
        "scale": "Positive scale parameter proportional to the Logistic standard deviation.",
    },
    "fisk": {
        "c": "Positive shape exponent of the Log-Logistic (Fisk) distribution.",
        "loc": "Lower support endpoint of the Log-Logistic distribution.",
        "scale": "Median of (X - loc) in the Log-Logistic distribution.",
    },
    "pareto": {
        "b": "Positive tail index controlling power-law decay of the Pareto Type I distribution.",
        "loc": "Shift parameter; support begins at loc + scale.",
        "scale": "Positive minimum excess above loc defining the lower threshold loc + scale.",
    },
    "lomax": {
        "c": "Positive shape parameter controlling tail decay of the Lomax (Pareto Type II).",
        "loc": "Lower support endpoint of the Lomax distribution.",
        "scale": "Positive scale parameter of the Lomax distribution.",
    },
    "genpareto": {
        "c": (
            "Tail shape parameter: c > 0 yields a heavy Pareto tail, c = 0 yields an exponential "
            "tail, and c < 0 yields a bounded upper support."
        ),
        "loc": "Threshold (lower support endpoint) of the Generalized Pareto distribution.",
        "scale": "Positive scale parameter of the Generalized Pareto distribution.",
    },
    "gumbel_r": {
        "loc": "Mode of the right-skewed Gumbel distribution for maxima.",
        "scale": "Positive scale parameter of the right-skewed Gumbel distribution.",
    },
    "gumbel_l": {
        "loc": "Mode of the left-skewed Gumbel distribution for minima.",
        "scale": "Positive scale parameter of the left-skewed Gumbel distribution.",
    },
    "genextreme": {
        "c": (
            "Extreme-value shape parameter controlling tail behavior and support bounds "
            "(c < 0 heavy right tail, c = 0 Gumbel, c > 0 bounded upper tail)."
        ),
        "loc": "Location parameter of the Generalized Extreme Value distribution.",
        "scale": "Positive scale parameter of the Generalized Extreme Value distribution.",
    },
    "rayleigh": {
        "loc": "Lower support endpoint of the Rayleigh distribution.",
        "scale": "Mode displacement above loc; positive dispersion parameter.",
    },
    "chi": {
        "df": "Positive degrees of freedom of the Chi distribution.",
        "loc": "Lower support endpoint of the Chi distribution.",
        "scale": "Positive scale factor of the Chi distribution.",
    },
    "chi2": {
        "df": "Positive degrees of freedom of the Chi-squared distribution.",
        "loc": "Lower support endpoint of the Chi-squared distribution.",
        "scale": "Positive scale factor of the Chi-squared distribution.",
    },
    "t": {
        "df": "Positive degrees of freedom controlling tail heaviness of Student's t distribution.",
        "loc": "Center of symmetry (median and mode) of Student's t distribution.",
        "scale": "Positive scale parameter of Student's t distribution.",
    },
    "f": {
        "dfn": "Positive numerator degrees of freedom of the F distribution.",
        "dfd": "Positive denominator degrees of freedom of the F distribution.",
        "loc": "Lower support endpoint of the F distribution.",
        "scale": "Positive scale factor of the F distribution.",
    },
    "invgauss": {
        "mu": "Standardized mean-to-shape ratio of the Inverse Gaussian (Wald) distribution.",
        "loc": "Lower support endpoint of the Inverse Gaussian distribution.",
        "scale": "Positive scale factor of the Inverse Gaussian distribution.",
    },
    "invgamma": {
        "a": "Positive shape parameter governing upper-tail decay of the Inverse Gamma.",
        "loc": "Lower support endpoint of the Inverse Gamma distribution.",
        "scale": "Positive scale parameter of the Inverse Gamma distribution.",
    },
    "triang": {
        "c": "Relative mode position in [0, 1] inside the interval [loc, loc + scale].",
        "loc": "Lower support endpoint of the Triangular distribution.",
        "scale": "Width of the support interval [loc, loc + scale].",
    },
    "halfnorm": {
        "loc": "Lower support endpoint of the Half-Normal distribution.",
        "scale": "Scale parameter equal to the standard deviation of the unfolded Normal.",
    },
    "halfcauchy": {
        "loc": "Lower support endpoint of the Half-Cauchy distribution.",
        "scale": "Median excess above loc; positive dispersion parameter.",
    },
    "exponnorm": {
        "K": "Ratio of the exponential scale to the Gaussian component standard deviation.",
        "loc": "Mean of the Gaussian component; not the mean of the exponentially modified sum.",
        "scale": (
            "Standard deviation of the Gaussian component; not the standard deviation of the sum."
        ),
    },
    "skewnorm": {
        "a": (
            "Skewness shape parameter: a = 0 reduces to Normal, a > 0 is right-skewed, "
            "and a < 0 is left-skewed."
        ),
        "loc": "Location parameter of the Skew-Normal distribution (differs from mean for a != 0).",
        "scale": "Positive scale factor (differs from standard deviation for a != 0).",
    },
    "gennorm": {
        "beta": (
            "Positive shape exponent controlling tail weight: beta = 1 is Laplace, "
            "beta = 2 is Normal, and larger beta approaches Uniform."
        ),
        "loc": "Mean, median, and mode of the Generalized Normal distribution.",
        "scale": "Positive scale parameter of the Generalized Normal distribution.",
    },
    "burr": {
        "c": "First positive shape exponent of the Burr Type III distribution.",
        "d": "Second positive shape power of the Burr Type III distribution.",
        "loc": "Lower support endpoint of the Burr Type III distribution.",
        "scale": "Positive scale parameter of the Burr Type III distribution.",
    },
    "burr12": {
        "c": "First positive shape exponent of the Burr Type XII distribution.",
        "d": "Second positive shape exponent governing the survival power of Burr Type XII.",
        "loc": "Lower support endpoint of the Burr Type XII distribution.",
        "scale": "Positive scale parameter of the Burr Type XII distribution.",
    },
    "gompertz": {
        "c": "Positive shape parameter governing exponential hazard growth in the Gompertz law.",
        "loc": "Lower support endpoint of the Gompertz distribution.",
        "scale": "Positive scale parameter of the Gompertz distribution.",
    },
    "maxwell": {
        "loc": "Lower support endpoint of the Maxwell-Boltzmann distribution.",
        "scale": "Positive scale parameter proportional to the mode and mean of Maxwell-Boltzmann.",
    },
    "nakagami": {
        "nu": "Positive shape parameter (nu >= 0.5) controlling fading severity in Nakagami-m.",
        "loc": "Lower support endpoint of the Nakagami distribution.",
        "scale": "Positive spread parameter of the Nakagami distribution.",
    },
    "erlang": {
        "a": "Positive integer shape equal to the number of exponential stages in Erlang.",
        "loc": "Lower support endpoint of the Erlang distribution.",
        "scale": "Positive scale parameter (mean duration) per exponential stage.",
    },
    "cosine": {
        "loc": "Center of symmetry of the raised Cosine distribution.",
        "scale": "Positive scale factor defining bounded support [loc - pi*scale, loc + pi*scale].",
    },
    "anglit": {
        "loc": "Center of symmetry of the Anglit distribution.",
        "scale": (
            "Positive scale factor defining bounded support "
            "[loc - (pi/4)*scale, loc + (pi/4)*scale]."
        ),
    },
    "crystalball": {
        "beta": (
            "Standardized distance from loc to the transition between the Gaussian core "
            "and the power-law tail."
        ),
        "m": "Power-law tail exponent; must be strictly greater than 1.",
        "loc": "Mean of the Gaussian core of the Crystal Ball distribution.",
        "scale": "Standard deviation of the Gaussian core of the Crystal Ball distribution.",
    },
    "fatiguelife": {
        "c": "Positive shape parameter of the Birnbaum-Saunders fatigue-life distribution.",
        "loc": "Lower support endpoint (threshold) of the Birnbaum-Saunders distribution.",
        "scale": "Median of (X - loc) in the Birnbaum-Saunders distribution.",
    },
    "tukeylambda": {
        "lam": (
            "Shape parameter governing tail weight and support: bounded for lam > 0, "
            "logistic-like at lam = 0, and heavy-tailed for lam < 0."
        ),
        "loc": "Center of symmetry (median) of the Tukey-Lambda distribution.",
        "scale": "Positive scale factor of the Tukey-Lambda distribution.",
    },
    "bradford": {
        "c": "Positive shape parameter controlling density decay over the bounded support.",
        "loc": "Lower support endpoint of the Bradford distribution.",
        "scale": "Width of the bounded support interval [loc, loc + scale].",
    },
    "genhalflogistic": {
        "c": "Positive shape parameter governing both shape and upper support bound.",
        "loc": "Lower support endpoint of the Generalized Half-Logistic distribution.",
        "scale": "Positive scale parameter of the Generalized Half-Logistic distribution.",
    },
    "gengamma": {
        "a": "First positive shape parameter of the Generalized Gamma distribution.",
        "c": "Nonzero power transformation exponent of the Generalized Gamma distribution.",
        "loc": "Lower support endpoint of the Generalized Gamma distribution.",
        "scale": "Positive scale parameter of the Generalized Gamma distribution.",
    },
    "genhyperbolic": {
        "p": "Tail parameter of the Generalized Hyperbolic distribution (may be negative).",
        "a": "Shape parameter interacting jointly with the skewness parameter b.",
        "b": "Skewness parameter constrained jointly with a (|b| < a).",
        "loc": "Location shift of the Generalized Hyperbolic distribution.",
        "scale": "Positive scale parameter of the Generalized Hyperbolic distribution.",
    },
    "alpha": {
        "a": "Positive shape parameter of the Alpha distribution (distinct from alpha-stable).",
        "loc": "Lower support endpoint of the Alpha distribution.",
        "scale": "Positive scale parameter of the Alpha distribution.",
    },
    "argus": {
        "chi": "Positive curvature parameter controlling ARGUS density shape on bounded support.",
        "loc": "Lower support endpoint of the ARGUS distribution.",
        "scale": "Width of the bounded support interval [loc, loc + scale].",
    },
    "bernoulli": {
        "p": "Probability of success on a single Bernoulli trial (0 <= p <= 1).",
        "loc": "Integer support shift of the Bernoulli distribution.",
    },
    "binom": {
        "n": "Total number of independent Bernoulli trials.",
        "p": "Probability of success on each independent trial (0 <= p <= 1).",
        "loc": "Integer support shift of the Binomial distribution.",
    },
    "poisson": {
        "mu": "Mean number of occurrences (positive rate parameter) of the Poisson distribution.",
        "loc": "Integer support shift of the Poisson distribution.",
    },
    "geom": {
        "p": "Probability of success on each independent Bernoulli trial (0 < p <= 1).",
        "loc": "Integer support shift of the Geometric distribution.",
    },
    "nbinom": {
        "n": "Positive target number of successes (dispersion parameter in generalized form).",
        "p": "Probability of success on each independent trial (0 < p <= 1).",
        "loc": "Integer support shift of the Negative Binomial distribution.",
    },
    "hypergeom": {
        "M": "Total finite population size.",
        "n": "Number of success items contained in the population.",
        "N": "Number of draws taken without replacement from the population.",
        "loc": "Integer support shift of the Hypergeometric distribution.",
    },
    "poisson_binomial": {
        "p": "Vector of independent Bernoulli trial success probabilities in [0, 1].",
        "probabilities": "Vector of independent Bernoulli trial success probabilities in [0, 1].",
        "loc": "Integer support shift of the Poisson-Binomial distribution.",
    },
    "randint": {
        "low": "Inclusive lower integer endpoint of the discrete Uniform support.",
        "high": "Exclusive upper integer endpoint of the discrete Uniform support.",
        "loc": "Integer support shift of the discrete Uniform distribution.",
    },
    "logser": {
        "p": "Shape parameter in (0, 1) governing geometric tail decay of the Logarithmic Series.",
        "loc": "Integer support shift of the Logarithmic Series distribution.",
    },
    "zipf": {
        "a": "Power-law tail exponent (a > 1) of the Zipf (Zeta) distribution.",
        "loc": "Integer support shift of the Zipf distribution.",
    },
    "planck": {
        "lambda_": "Positive exponential decay rate parameter of the discrete Planck distribution.",
        "lam": "Positive exponential decay rate parameter of the discrete Planck distribution.",
        "loc": "Integer support shift of the discrete Planck distribution.",
    },
    "betabinom": {
        "n": "Total number of trials in the Beta-Binomial distribution.",
        "a": "First positive shape parameter of the Beta prior on success probability.",
        "b": "Second positive shape parameter of the Beta prior on success probability.",
        "loc": "Integer support shift of the Beta-Binomial distribution.",
    },
}

FAMILY_PARAMETER_MEANINGS["poisson_binom"] = dict(FAMILY_PARAMETER_MEANINGS["poisson_binomial"])

for truncated_weibull_family in (
    "weibull_2p_left_trunc",
    "weibull_2p_right_trunc",
    "weibull_3p_left_trunc",
    "weibull_3p_right_trunc",
):
    FAMILY_PARAMETER_MEANINGS[truncated_weibull_family] = {
        "c": "Base Weibull shape exponent prior to truncation conditioning.",
        "loc": (
            "Base Weibull origin prior to truncation; may differ from the observed support bound."
        ),
        "scale": (
            "Base Weibull scale parameter prior to truncation; not necessarily a quantile of "
            "the conditioned distribution."
        ),
        "trunc_left": (
            "Left truncation threshold; the Weibull distribution is conditioned on X >= trunc_left."
        ),
        "trunc_right": (
            "Right truncation threshold; the Weibull distribution is conditioned on "
            "X <= trunc_right."
        ),
    }


def get_parameter_meaning(name: str, family: str | None = None) -> str:
    """Resolve parameter meaning by family first; single letters carry no universal meaning."""
    family_specific = FAMILY_PARAMETER_MEANINGS.get(family or "", {})
    if name in family_specific:
        return family_specific[name]
    if name in PARAMETER_MEANINGS:
        return PARAMETER_MEANINGS[name]
    return f"Family-specific parameter '{name}' without an explicitly cataloged interpretation."


METRIC_MEANINGS: dict[str, dict[str, str]] = {
    "log_likelihood": {
        "label": "Log-likelihood (log L)",
        "meaning": (
            "Sum of log f(x_i | theta_hat) across the sample; higher (less negative) indicates "
            "a closer raw fit without penalizing model complexity."
        ),
        "direction": "higher",
    },
    "free_parameter_count": {
        "label": "Free parameters (k)",
        "meaning": (
            "Number of parameters estimated from the sample; fixed parameters are excluded."
        ),
        "direction": "neutral",
    },
    "aic": {
        "label": "AIC = 2k - 2*log L",
        "meaning": (
            "Relative Kullback-Leibler information loss penalized by k; lower is better [R10]."
        ),
        "direction": "lower",
    },
    "aicc": {
        "label": "AICc = AIC + 2k(k+1)/(n-k-1)",
        "meaning": (
            "Small-sample corrected AIC; undefined when n <= k + 1; lower is better [R10]."
        ),
        "direction": "lower",
    },
    "bic": {
        "label": "BIC = k*ln(n) - 2*log L",
        "meaning": (
            "Schwarz Bayesian information criterion; penalizes complexity more strongly than AIC; "
            "lower is better [R10]."
        ),
        "direction": "lower",
    },
    "delta": {
        "label": "Delta = criterion - minimum",
        "meaning": (
            "Distance from the top-ranked candidate: Delta < 2 indicates substantial support, "
            "4-7 considerably less, and > 10 essentially none [R10]."
        ),
        "direction": "lower",
    },
    "akaike_weight": {
        "label": "Akaike weight (w_i)",
        "meaning": (
            "exp(-Delta_i / 2) / sum(exp(-Delta_j / 2)): relative support among evaluated "
            "candidates; not the probability that a model is true [R10]."
        ),
        "direction": "higher",
    },
    "ks": {
        "label": "Kolmogorov-Smirnov (D)",
        "meaning": (
            "Maximum vertical distance sup |F_n(x) - F_hat(x)| between ECDF and fitted CDF "
            "(range 0 to 1); lower is better; no naive p-value with estimated parameters [R5]."
        ),
        "direction": "lower",
    },
    "cvm": {
        "label": "Cramer-von Mises (W^2)",
        "meaning": (
            "Integrated squared distance between ECDF and fitted CDF over the entire sample; "
            "lower is better [R2]."
        ),
        "direction": "lower",
    },
    "ad": {
        "label": "Anderson-Darling (A^2)",
        "meaning": (
            "Tail-weighted quadratic distance between ECDF and fitted CDF; sensitive to extreme "
            "deviations; lower is better [R2]."
        ),
        "direction": "lower",
    },
    "chi_square": {
        "label": "Chi-square (chi^2)",
        "meaning": (
            "Sum of (O_j - E_j)^2 / E_j over equiprobable model bins; lower indicates closer "
            "bin counts; descriptive statistic without automatic p-value."
        ),
        "direction": "lower",
    },
    "consensus": {
        "label": "Consensus Mean Rank",
        "meaning": (
            "Average rank position across all evaluated goodness-of-fit metrics "
            "(lower is better; dimensionless rank aggregation without summing raw scales)."
        ),
        "direction": "lower",
    },
    "evaluations": {
        "label": "Objective evaluations",
        "meaning": (
            "Number of objective function evaluations performed before optimizer termination."
        ),
        "direction": "neutral",
    },
    "duration_seconds": {
        "label": "Duration (s)",
        "meaning": "Wall-clock seconds spent by the isolated worker fitting this family.",
        "direction": "neutral",
    },
}


def describe_model_parameters(
    parameters: dict[str, Any] | None,
    bounds: dict[str, tuple[float, float] | list[float]] | None = None,
    family: str | None = None,
) -> list[dict[str, Any]]:
    """Describe each model parameter with value, family-aware meaning, bounds, and fixed status."""
    bounds_map = bounds or {}
    descriptions: list[dict[str, Any]] = []
    for parameter_name, parameter_value in (parameters or {}).items():
        interval = bounds_map.get(parameter_name)
        lower_bound: float | None = None
        upper_bound: float | None = None
        if (
            isinstance(interval, (tuple, list))
            and len(interval) == 2
            and isinstance(interval[0], (int, float))
            and isinstance(interval[1], (int, float))
        ):
            lower_bound = float(interval[0])
            upper_bound = float(interval[1])
        is_fixed = (
            lower_bound is not None and upper_bound is not None and lower_bound == upper_bound
        )
        descriptions.append(
            {
                "name": parameter_name,
                "value": parameter_value,
                "meaning": get_parameter_meaning(parameter_name, family),
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
                "fixed": is_fixed,
                "status": "fixed" if is_fixed else "free",
            }
        )
    return descriptions


def describe_model_metrics(
    attempt: dict[str, Any],
    ranked_fit: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Describe each computed metric with label, value, technical meaning, and direction."""
    ranked = ranked_fit or {}
    diagnostics = attempt.get("diagnostics") or {}
    metric_values: dict[str, Any] = {
        "log_likelihood": attempt.get("log_likelihood"),
        "free_parameter_count": (
            attempt.get("free_parameter_count")
            if "free_parameter_count" in attempt
            else attempt.get("free_parameters")
        ),
        "aic": attempt.get("aic"),
        "aicc": attempt.get("aicc"),
        "bic": attempt.get("bic"),
        "delta": ranked.get("delta", attempt.get("delta")),
        "akaike_weight": ranked.get("akaike_weight", attempt.get("akaike_weight")),
        "consensus": ranked.get("consensus", ranked.get("mean_rank", attempt.get("consensus"))),
        "evaluations": attempt.get("evaluations"),
        "duration_seconds": attempt.get("duration_seconds"),
    }
    for diagnostic_key in ("ks", "cvm", "ad", "chi_square"):
        metric_values[diagnostic_key] = (diagnostics.get(diagnostic_key) or {}).get("statistic")
    return [
        {
            "key": metric_key,
            "label": metadata["label"],
            "value": metric_values.get(metric_key),
            "meaning": metadata["meaning"],
            "direction": metadata["direction"],
        }
        for metric_key, metadata in METRIC_MEANINGS.items()
    ]
