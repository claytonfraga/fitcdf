# fitcdf

[![Version](https://img.shields.io/badge/version-0.5.0-0072B2.svg)](pyproject.toml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-0072B2.svg)](pyproject.toml)
[![Statistical Core](https://img.shields.io/badge/core-56%20native%20distributions-009E73.svg)](#native-statistical-core--scientific-references)
[![Autonomy](https://img.shields.io/badge/scipy.stats-0%20imports%20%28GQ13%29-009E73.svg)](#native-statistical-core--scientific-references)
[![Typing](https://img.shields.io/badge/typing-PEP%20561%20typed-56B4E9.svg)](src/fitcdf/py.typed)

**Standalone Python library for domain-agnostic tabular analysis and univariate probability distribution fitting.**

`fitcdf` estimates parameters, evaluates goodness-of-fit diagnostics, ranks candidate distributions separately by data nature (`continuous` vs. `discrete`) and estimation method, and persists auditable Markdown, JSON, CSV, and PNG artifacts. Every distribution, estimator, diagnostic, and ranking rule is implemented in a self-contained statistical core with **zero `scipy.stats` or `scikit-learn` runtime dependencies** and no CLI wrapper.

---

## Navigation

- [Installation](#installation)
- [Mandatory Input & Output Contract](#mandatory-input--output-contract)
- [Quickstart & Python API Guide](#quickstart--python-api-guide)
- [Complete Output Anatomy](#complete-output-anatomy)
- [Case Study 1: Continuous Data — NIST Simulated Weibull (`n = 500`)](#case-study-1-continuous-data--nist-simulated-weibull-n--500)
- [Case Study 2: Discrete Count Data — CAIXA Lotofácil (`n = 500`)](#case-study-2-discrete-count-data--caixa-lotofácil-n--500)
- [Native Statistical Core & Scientific References](#native-statistical-core--scientific-references)
- [Release & PyPI Trusted Publishing (OIDC)](#release--pypi-trusted-publishing-oidc)

---

## Installation

### From PyPI

```bash
pip install fitcdf
```

### Local Build or Editable Development Install

Requires **Python 3.11+**. Runtime dependencies are strictly minimal: `numpy`, `scipy` (special functions and `scipy.optimize` only — zero `scipy.stats`), `matplotlib`, and `threadpoolctl`.

```bash
python3 -m venv .venv

# Standard local install from a cloned repository
.venv/bin/python -m pip install .

# Editable install for development
.venv/bin/python -m pip install -e .

# Install directly from a built wheel in dist/
.venv/bin/python -m pip install dist/fitcdf-0.5.0-py3-none-any.whl
```

Verify the installed package in Python:

```bash
.venv/bin/python -c "import fitcdf; print(fitcdf.__version__, fitcdf.catalog_snapshot()['total_families'])"
```

---

## Mandatory Input & Output Contract

> [!IMPORTANT]
> **`fitcdf` is a pure Python library with explicit user-driven inputs and deterministic output paths:**
>
> 1. **Supply your own dataset:** pass either a direct CSV path or a dataset directory (with optional `file_name="your_file.csv"` when a directory contains multiple CSV files), or pass an in-memory numeric sequence.
> 2. **Declare target columns explicitly:** `analyze_dataset(...)` requires `columns=[...]` as a non-empty collection of column names. Column names never infer domain roles, targets, or probability laws, and rows with missing or non-finite values are never silently dropped.
> 3. **Automatic default output directory:** when `save_artifacts=True` (default) and `results_dir` is omitted, `fitcdf` **always writes artifacts to `<cwd>/fit_results_<dataset_name>/`**, where `<dataset_name>` is the sanitized CSV file stem. Every run creates a timestamped subdirectory (`YYYYMMDDTHHMMSS-<id>/`) so previous runs are never overwritten. Pass `results_dir="path/to/output"` to override the destination.
> 4. **Clean package boundary:** the validation datasets in `dataset/`, repository maintenance and verification scripts in `scripts/`, and README case-study images in `docs/case_studies/` exist strictly for repository development and documentation. **None of them are included in the distributed wheel, source distribution (sdist), or PyPI metadata.**

---

## Quickstart & Python API Guide

Protect script entry points with `if __name__ == "__main__":` when using `workers > 1`, as candidate fitting executes in isolated worker processes.

```python
from pathlib import Path
from fitcdf import (
    analyze_dataset,
    catalog_snapshot,
    compare_distributions,
    plot_distributions,
)


def main() -> None:
    # 0. Inspect the native 56-family catalog
    snapshot = catalog_snapshot()
    print(
        f"Catalog {snapshot['catalog_version']}: "
        f"{snapshot['total_families']} families "
        f"({snapshot['continuous_count']} continuous, {snapshot['discrete_count']} discrete)"
    )

    # 1. Analyze a CSV or dataset folder WITHOUT results_dir
    #    Automatically persists reports, tables, and plots to ./fit_results_<dataset_name>/
    default_report = analyze_dataset(
        "examples/observations.csv",  # or a directory path + file_name="data.csv"
        columns=["value"],
        families=["lognorm", "gamma", "norm"],
        data_type="continuous",
        method="mle",
        criterion="aic",
        seed=20261028,
        workers=1,
    )
    winner = default_report["columns"]["value"]["comparison"]["rankings"][0]["fits"][0]
    print(f"Winner: {winner['family']} | AIC={winner['aic']:.4f}")
    print(f"Saved under: {default_report['artifacts']['directory']}")

    # 2. Analyze with an explicit results_dir
    custom_report = analyze_dataset(
        "examples/observations.csv",
        columns=["value"],
        results_dir=Path("custom_outputs"),
        families=["lognorm", "gamma", "norm"],
        data_type="continuous",
        method="mle",
        criterion="aic",
        workers=1,
    )
    print(f"Custom output: {custom_report['artifacts']['directory']}")

    # 3. Compare in-memory observations and generate selective comparison plots
    observations = [0.4, 0.8, 1.1, 1.7, 2.1, 2.9, 3.8, 5.2, 6.4, 8.1]
    comparison = compare_distributions(
        observations,
        families=["lognorm", "gamma", "norm"],
        data_type="continuous",
        method="mle",
        criterion="aic",
        workers=1,
    )
    plot_output = plot_distributions(
        observations,
        "in_memory_sample",
        comparison,
        comparison["attempts"],
        results_dir=Path("custom_outputs"),
        image_format="png",
    )
    print(f"Selective plots written to: {plot_output['directory']}")


if __name__ == "__main__":
    main()
```

See [examples/use_library.py](examples/use_library.py) for a complete runnable script supporting `--input`, `--column`, `--file`, `--results`, and `--families`.

### Public API Surface

| Entry Point | Purpose | Primary Inputs | Primary Output |
| :--- | :--- | :--- | :--- |
| `analyze_dataset` | End-to-end tabular CSV analysis, ranking, and artifact persistence | `path`, `columns`, `file_name`, `results_dir`, `families`, `data_type`, `method`, `criterion` | Structured report dict + persisted directory tree |
| `compare_distributions` | In-memory univariate fitting, diagnostics, and ranking | `observations`, `families`, `data_type`, `method`, `criterion`, `workers`, `gof_replicates` | Comparison dict (`attempts`, `rankings`, `configuration`) |
| `plot_distributions` | Selective multi-family PDF/PMF, CDF, and combined panel generation | `observations`, `feature_name`, `comparison_or_type`, `attempts_or_families`, `results_dir` | Dict with paths to `pdf`, `cdf`, `pdf_cdf`, `parameters.md`, `plot.json` |
| `catalog_snapshot` / `list_available_families` / `get_distribution` | Inspect native distribution metadata and frozen evaluators | Optional `data_type` or `identifier` | Versioned JSON-serializable catalog or model instance |
| `estimate_parameters` / `evaluate_model_adequacy` / `predict_quantiles` / `resample_parameter_uncertainty` | Lightweight closed-form inference and nonparametric percentile bootstrap | `observations`, `family`, `criterion`, `probabilities`, `repetitions`, `seed` | `InferenceResult`, Kolmogorov distance, quantile dict, 95% intervals |

---

## Complete Output Anatomy

Every call to `analyze_dataset(..., save_artifacts=True)` creates a non-overwriting run directory with identical structure across continuous and discrete analyses:

```text
fit_results_<dataset_name>/                     # Default <cwd> destination (or custom results_dir)
└── 20261129T182439-a1b2c3d4e5f6/               # Unique UTC timestamp + run identifier
    ├── manifest.json                           # Run-level index, input profile, and feature map
    └── <column_name>/                          # One isolated folder per analyzed column
        ├── report.md                           # Full technical Markdown report with embedded plots
        ├── result.json                         # Machine-readable schema v2.0 payload + parameter semantics
        ├── results.csv                         # Semicolon-delimited ranking table across all attempts
        ├── density.png                         # Histogram / empirical PMF vs. top fitted curves + rug
        ├── cumulative.png                      # Empirical CDF vs. top fitted CDFs + max KS marker
        ├── quantiles.png                       # Multi-model Q-Q diagnostic panel with 45-degree reference
        ├── probabilities.png                   # Multi-model P-P diagnostic panel with discrepancy guide
        ├── survival.png                        # Empirical vs. theoretical survival curve S(x) = 1 - F(x)
        ├── criteria.png                        # Criterion score (AIC/AICc/BIC) + KS / CvM bar comparison
        ├── series.png                          # Input-order trajectory, moving average, and marginal boxplot
        ├── pdf.png                             # Standalone comparative PDF / PMF plot
        ├── cdf.png                             # Standalone comparative CDF plot
        └── models/                             # Dedicated folders for winner and qualifying alternatives
            └── <method>/                       # e.g., mle, moments, quantiles, distance, spacings
                └── <data_type>/                # continuous or discrete
                    └── 01_<winner_family>/     # Rank-prefixed model directory
                        ├── pdf.png             # Individual PDF / PMF plot for this single model
                        ├── cdf.png             # Individual CDF + KS discrepancy plot for this single model
                        └── report.md           # Parameter bounds, meanings, and auditable selection record
```

---

## Case Study 1: Continuous Data — NIST Simulated Weibull (`n = 500`)

This walkthrough fits 10 continuous families via Maximum Likelihood Estimation (`mle`) on the public NIST simulated Weibull benchmark (`valor`, `n = 500`, zero missing or non-finite values).

### Reproducible Code

```python
from fitcdf import analyze_dataset

report = analyze_dataset(
    "dataset/nist_weibull_simulada/dados.csv",  # Replace with your own CSV path
    columns=["valor"],
    data_type="continuous",
    families=[
        "weibull_min",
        "weibull_2p_left_trunc",
        "gamma",
        "lognorm",
        "norm",
        "expon",
        "fatiguelife",
        "burr12",
        "fisk",
        "rayleigh",
    ],
    method="mle",
    criterion="aic",
    seed=20261028,
    workers=1,
)
```

### Sample Summary & Observed Ranking

| Metric | `n` | Mean | Median | Std. Dev. | Min | Q1 | Q3 | Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`valor`** | `500` | `0.8991` | `0.8423` | `0.4487` | `0.005674` | `0.5749` | `1.1996` | `2.3209` |

| Rank | Family | AIC | $\Delta\text{AIC}$ | Akaike Weight | BIC | KS ($D$) | CvM ($W^2$) | Free Params | Estimated Parameters |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | **`rayleigh`** | **584.76** | **0.00** | **40.5%** | **588.97** | 0.0311 | 0.0874 | 1 | `loc=0.0`, `scale=0.7104` |
| 2 | `weibull_min` | 585.03 | 0.27 | 35.4% | 593.45 | **0.0234** | **0.0301** | 2 | `c=2.0962`, `loc=0.0`, `scale=1.0138` |
| 3 | `weibull_2p_left_trunc` | 587.01 | 2.25 | 13.2% | 599.65 | 0.0234 | 0.0301 | 3 | `c=2.0959`, `trunc_left=0.005674`, `scale=1.0138` |
| 4 | `burr12` | 587.38 | 2.62 | 10.9% | 600.02 | 0.0242 | 0.0321 | 3 | `c=2.1075`, `d=100.0`, `scale=8.9848` |
| 5 | `gamma` | 613.51 | 28.76 | <0.1% | 621.94 | 0.0514 | 0.3076 | 2 | `a=3.2757`, `loc=0.0`, `scale=0.2745` |
| 6 | `norm` | 620.45 | 35.69 | <0.1% | 628.87 | 0.0586 | 0.3543 | 2 | `loc=0.8991`, `scale=0.4482` |
| 7 | `fisk` | 662.01 | 77.26 | <0.1% | 670.44 | 0.0597 | 0.3809 | 2 | `c=2.9506`, `loc=0.0`, `scale=0.8146` |
| 8 | `lognorm` | 717.57 | 132.81 | <0.1% | 726.00 | 0.0810 | 1.2233 | 2 | `s=0.6449`, `loc=0.0`, `scale=0.7659` |
| 9 | `expon` | 895.60 | 310.84 | <0.1% | 899.81 | 0.2303 | 10.0066 | 1 | `loc=0.0`, `scale=0.8991` |
| 10 | `fatiguelife` | 907.96 | 323.21 | <0.1% | 916.39 | 0.1844 | 5.9224 | 2 | `c=0.8203`, `loc=0.0`, `scale=0.6598` |

> [!NOTE]
> **Parsimony vs. raw discrepancy:** The NIST benchmark sample originates from a Weibull law with shape near $c = 2$ and scale near $1$. Because the Rayleigh distribution is the exact $c = 2$ special case of Weibull with 1 free parameter instead of 2 ($\sigma = \lambda / \sqrt{2} \approx 0.7071$), `rayleigh` attains the lowest AIC (`584.76`, closed-form MLE in `0.0021 s` and `0` optimizer evaluations), while `weibull_min` (`c = 2.0962`, `scale = 1.0138`) follows within $\Delta\text{AIC} = 0.27$ and records the lowest descriptive KS (`0.0234`) and Cramér-von Mises (`0.0301`) distances. Together, both models carry `75.9%` of the candidate-set Akaike weight.

#### Rank-1 Parameter Semantics (`models/mle/continuous/01_rayleigh/report.md`)

| Parameter | Estimate | Status | Search Bounds | Statistical Meaning |
| :--- | :---: | :---: | :---: | :--- |
| `loc` | `0` | fixed | `[0; 0]` | Lower support endpoint of the Rayleigh distribution. |
| `scale` | `0.7103543` | free | `[2.3151936e-06; 232.0868]` | Mode displacement above `loc`; positive dispersion parameter. |

#### Real `results.csv` Excerpt (Top 4 Rows)

```csv
rank;distribution_name;family;data_type;method;status;eligible;criterion;score;delta;akaike_weight;log_likelihood;parameter_count;aic;aicc;bic;ks;cvm;ad;chi2;evaluations;duration_seconds;parameters;reason
1;Rayleigh;rayleigh;continuous;mle;fitted;True;aic;584.7570277186096;0.0;0.4049762751371152;-291.3785138593048;1;584.7570277186096;584.7650598471237;588.9716358170318;0.031109701822733538;0.08743169138912257;0.5313783421218545;6.559999999999915;0;0.002052972005913034;loc=0.0, scale=0.7103542983076149;Exact closed-form maximum likelihood solution.
2;Weibull Minimum;weibull_min;continuous;mle;fitted;True;aic;585.0251501227347;0.2681224041250516;0.35416655024832133;-290.51257506136733;2;585.0251501227347;585.04929499195;593.4543663195791;0.02340824250555862;0.030112355367573698;0.19779221722586726;7.920000000000018;405;0.03551086800871417;c=2.0961920780987904, loc=0.0, scale=1.0138095496123853;Numerical convergence confirmed by the optimizer.
3;2-Parameter Left-Truncated Weibull;weibull_2p_left_trunc;continuous;mle;fitted;True;aic;587.0061115081867;2.249083789577071;0.1315367908341654;-290.50305575409334;3;587.0061115081867;587.0544986049608;599.6499358034532;0.02343063532686529;0.030122325421878135;1.5577151409848398;7.920000000000035;669;0.04877076399861835;c=2.095911618449196, trunc_left=0.005674428, loc=0.0, scale=1.013773666148315;Numerical convergence confirmed by the optimizer.
4;Burr Type XII;burr12;continuous;mle;fitted;True;aic;587.3761232986986;2.619095580089038;0.10932014587429213;-290.6880616493493;3;587.3761232986986;587.4245103954728;600.0199475939652;0.02415898959163154;0.03213892841615452;0.21297891374877054;7.919999999999765;1458;0.11162301000149455;c=2.107455896579404, d=100.0, loc=0.0, scale=8.984801503325652;Numerical convergence confirmed by the optimizer.
```

### Visual Diagnostics Gallery (Continuous)

#### 1. Comparative Density & Empirical CDF

| Density (`density.png`) | Cumulative (`cumulative.png`) |
| :---: | :---: |
| ![NIST Weibull Density](docs/case_studies/nist_weibull/density.png) | ![NIST Weibull Cumulative](docs/case_studies/nist_weibull/cumulative.png) |

*Top-ranked curves (`rayleigh`, `weibull_min`, `weibull_2p_left_trunc`, `burr12`) track the asymmetric empirical histogram and step CDF tightly across the entire domain, while `expon` and `norm` diverge visibly in the lower and upper tails.*

#### 2. Quantile-Quantile & Probability-Probability Diagnostics

| Quantiles Q-Q (`quantiles.png`) | Probabilities P-P (`probabilities.png`) |
| :---: | :---: |
| ![NIST Weibull Q-Q](docs/case_studies/nist_weibull/quantiles.png) | ![NIST Weibull P-P](docs/case_studies/nist_weibull/probabilities.png) |

*Q-Q points diagnose tail agreement in original data units; P-P points expose deviations in central probability mass. Both plots confirm alignment along the $45^\circ$ identity line for the Weibull/Rayleigh family cluster.*

#### 3. Tail Survival & Selection Criteria Comparison

| Survival Function (`survival.png`) | Information Criteria & Discrepancies (`criteria.png`) |
| :---: | :---: |
| ![NIST Weibull Survival](docs/case_studies/nist_weibull/survival.png) | ![NIST Weibull Criteria](docs/case_studies/nist_weibull/criteria.png) |

*The survival panel isolates upper-tail decay ($S(x) = 1 - F(x)$). The criteria panel displays the sharp separation between the top four models ($\text{AIC} \in [584.8, 587.4]$) and the remaining candidates ($\text{AIC} \ge 613.5$).*

#### 4. Standalone Comparative PDF/CDF & Exclusive Rank-1 Model Inspection

| Comparative PDF (`pdf.png`) | Comparative CDF (`cdf.png`) |
| :---: | :---: |
| ![NIST Weibull PDF](docs/case_studies/nist_weibull/pdf.png) | ![NIST Weibull CDF](docs/case_studies/nist_weibull/cdf.png) |

| Exclusive Winner PDF (`models/.../01_rayleigh/pdf.png`) | Exclusive Winner CDF (`models/.../01_rayleigh/cdf.png`) |
| :---: | :---: |
| ![NIST Winner PDF](docs/case_studies/nist_weibull/model_winner_pdf.png) | ![NIST Winner CDF](docs/case_studies/nist_weibull/model_winner_cdf.png) |

*Dedicated model artifacts under `models/mle/continuous/01_rayleigh/` isolate the rank-1 fit without visual clutter and mark the exact maximum Kolmogorov-Smirnov discrepancy coordinate.*

#### 5. Observation-Order Trajectory & Marginal Dispersion (`series.png`)

![NIST Weibull Series](docs/case_studies/nist_weibull/series.png)

*Verifies absence of strong drift, structural breaks, or non-stationarity across row order before trusting an i.i.d. univariate model.*

---

## Case Study 2: Discrete Count Data — CAIXA Lotofácil (`n = 500`)

This walkthrough fits 6 discrete probability laws via Maximum Likelihood Estimation (`mle`) to the count of even numbers drawn per contest in the public CAIXA Lotofácil dataset (`quantidade_pares`, `n = 500`, integer counts in `[3, 11]`).

### Reproducible Code

```python
from fitcdf import analyze_dataset

report = analyze_dataset(
    "dataset/brasil_lotofacil/dados.csv",  # Replace with your own CSV path
    columns=["quantidade_pares"],
    data_type="discrete",
    families=["hypergeom", "binom", "poisson", "nbinom", "betabinom", "geom"],
    method="mle",
    criterion="aic",
    seed=20261028,
    workers=1,
)
```

### Sample Summary & Observed Ranking

| Metric | `n` | Unique Integers | Mean | Median | Std. Dev. | Min | Q1 | Q3 | Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`quantidade_pares`** | `500` | `9` | `7.054` | `7.0` | `1.2272` | `3` | `6` | `8` | `11` |

| Rank | Family | AIC | $\Delta\text{AIC}$ | Akaike Weight | BIC | KS ($D$) | Chi-Square ($\chi^2$) | Free Params | Estimated Parameters |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | **`hypergeom`** | **1629.99** | **0.00** | **100.0%** | **1642.63** | **0.0090** | **0.5430** | 3 | `M=24`, `n=13`, `N=13`, `loc=0` |
| 2 | `binom` | 1691.07 | 61.08 | <0.1% | 1699.50 | 0.0737 | 49.1709 | 2 | `n=11`, `p=0.6413`, `loc=0` |
| 3 | `betabinom` | 1707.54 | 77.55 | <0.1% | 1720.18 | 0.0811 | 60.0730 | 3 | `n=11`, `a=100.0`, `b=56.1593`, `loc=0` |
| 4 | `poisson` | 2010.07 | 380.08 | <0.1% | 2014.29 | 0.1959 | 324.2543 | 1 | `mu=7.054`, `loc=0` |
| 5 | `nbinom` | 2039.16 | 409.17 | <0.1% | 2047.59 | 0.2047 | 349.7219 | 2 | `n=100`, `p=0.9341`, `loc=0` |
| 6 | `geom` | 2881.10 | 1251.11 | <0.1% | 2885.32 | 0.4475 | 1522.9788 | 1 | `p=0.1418`, `loc=0` |

> [!NOTE]
> **Finite-population sampling without replacement:** Lotofácil draws 15 distinct integers from $\{1, \dots, 25\}$ (12 even, 13 odd), generating strong underdispersion relative to Poisson ($\sigma^2 = 1.506 \ll \mu = 7.054$) and sub-binomial variance. Without receiving domain rules or population constants, `fitcdf`'s discrete integer coordinate-ascent MLE identifies `hypergeom` cleanly as rank 1 ($\Delta\text{AIC} = 61.08$ ahead of `binom`, $\text{KS} = 0.0090$, $\chi^2 = 0.5430$).

#### Rank-1 Parameter Semantics (`models/mle/discrete/01_hypergeom/report.md`)

| Parameter | Estimate | Status | Search Bounds | Statistical Meaning |
| :--- | :---: | :---: | :---: | :--- |
| `M` | `24` | free | `[11; 211]` | Total finite population size. |
| `n` | `13` | free | `[11; 211]` | Number of success items contained in the population. |
| `N` | `13` | free | `[11; 211]` | Number of draws taken without replacement from the population. |
| `loc` | `0` | fixed | `[0; 0]` | Integer support shift of the Hypergeometric distribution. |

#### Real `results.csv` Excerpt (All 6 Candidates)

```csv
rank;distribution_name;family;data_type;method;status;eligible;criterion;score;delta;akaike_weight;log_likelihood;parameter_count;aic;aicc;bic;ks;cvm;ad;chi2;evaluations;duration_seconds;parameters;reason
1;Hypergeometric;hypergeom;discrete;mle;fitted;True;aic;1629.9906373434392;0.0;0.9999999999999456;-811.9953186717196;3;1629.9906373434392;1630.0390244402133;1642.6344616387057;0.00898102032575021;;;0.5430411347522714;3901;0.2792597380030202;M=24.0, n=13.0, N=13.0, loc=0.0;Discrete coordinate ascent confirmed local integer optimum.
2;Binomial;binom;discrete;mle;fitted;True;aic;1691.072311056169;61.08167371272975;5.4485768468228833e-14;-843.5361555280845;2;1691.072311056169;1691.0964559253841;1699.5015272530134;0.07374937295177553;;;49.170926813442826;86;0.01074589800555259;n=11.0, p=0.6412727272727273, loc=0.0;Integer profile likelihood optimum confirmed.
3;Beta-Binomial;betabinom;discrete;mle;fitted;True;aic;1707.538782368862;77.54814502542285;1.4475523102981843e-17;-850.769391184431;3;1707.538782368862;1707.5871694656362;1720.1826066641286;0.0810891010880459;;;60.07298811135537;1953;0.26946926199889276;n=11.0, a=100.0, b=56.15930574131827, loc=0.0;Numerical convergence confirmed for Beta-Binomial MLE.
4;Poisson;poisson;discrete;mle;fitted;True;aic;2010.0722146885432;380.08157734510405;2.9264030648181227e-83;-1004.0361073442716;1;2010.0722146885432;2010.0802468170573;2014.2868227869653;0.1958648434123472;;;324.2542946330647;0;0.002458502000081353;mu=7.054, loc=0.0;Exact closed-form maximum likelihood solution.
5;Negative Binomial;nbinom;discrete;mle;fitted;True;aic;2039.1565570731866;409.16591972974743;1.4149771910928852e-89;-1017.5782785365933;2;2039.1565570731866;2039.1807019424018;2047.585773270031;0.2046550976513478;;;349.72186501439853;885;0.08835859200917184;n=100.0, p=0.9341080180869115, loc=0.0;Numerical convergence confirmed by the optimizer.
6;Geometric;geom;discrete;mle;fitted;True;aic;2881.1038426454343;1251.113205301995;2.1096934306115665e-272;-1439.5519213227171;1;2881.1038426454343;2881.1118747739483;2885.3184507438564;0.4474648943889153;;;1522.9787651224324;0;0.0032135789952008054;p=0.14176353841791892, loc=0.0;Exact closed-form maximum likelihood solution.
```

### Visual Diagnostics Gallery (Discrete)

#### 1. Comparative Probability Mass & Step CDF

| Empirical vs. Fitted PMF (`density.png`) | Step CDF Comparison (`cumulative.png`) |
| :---: | :---: |
| ![Lotofacil PMF](docs/case_studies/lotofacil_discrete/density.png) | ![Lotofacil Cumulative](docs/case_studies/lotofacil_discrete/cumulative.png) |

*`hypergeom` reproduces both the peak probability at $x = 7$ and the narrow dispersion across $x \in [3, 11]$, whereas `binom`, `poisson`, and `nbinom` visibly flatten the center and over-allocate probability mass to the tails.*

#### 2. Discrete Q-Q & P-P Diagnostics

| Discrete Q-Q (`quantiles.png`) | Discrete P-P (`probabilities.png`) |
| :---: | :---: |
| ![Lotofacil Q-Q](docs/case_studies/lotofacil_discrete/quantiles.png) | ![Lotofacil P-P](docs/case_studies/lotofacil_discrete/probabilities.png) |

*In the P-P panel, `hypergeom` lies directly on the diagonal across every integer support point, while overdispersed count laws exhibit pronounced S-shaped departures.*

#### 3. Discrete Survival & Criteria Separation

| Survival Function (`survival.png`) | AIC & Descriptive Discrepancies (`criteria.png`) |
| :---: | :---: |
| ![Lotofacil Survival](docs/case_studies/lotofacil_discrete/survival.png) | ![Lotofacil Criteria](docs/case_studies/lotofacil_discrete/criteria.png) |

*The criteria panel quantifies the decisive $\Delta\text{AIC} = 61.08$ gap separating `hypergeom` from the runner-up `binom`.*

#### 4. Standalone Comparative PMF/CDF & Exclusive Rank-1 Model Inspection

| Comparative PMF (`pdf.png`) | Comparative CDF (`cdf.png`) |
| :---: | :---: |
| ![Lotofacil Standalone PMF](docs/case_studies/lotofacil_discrete/pdf.png) | ![Lotofacil Standalone CDF](docs/case_studies/lotofacil_discrete/cdf.png) |

| Exclusive Winner PMF (`models/.../01_hypergeom/pdf.png`) | Exclusive Winner CDF (`models/.../01_hypergeom/cdf.png`) |
| :---: | :---: |
| ![Lotofacil Winner PMF](docs/case_studies/lotofacil_discrete/model_winner_pdf.png) | ![Lotofacil Winner CDF](docs/case_studies/lotofacil_discrete/model_winner_cdf.png) |

*Dedicated winner plots under `models/mle/discrete/01_hypergeom/` confirm sub-percent empirical-to-theoretical CDF discrepancy ($\text{KS} = 0.0090$).*

#### 5. Contest-Order Trajectory & Marginal Dispersion (`series.png`)

![Lotofacil Series](docs/case_studies/lotofacil_discrete/series.png)

*Confirms stable integer draw counts across all 500 contests with no drift in the moving average.*

---

## Native Statistical Core & Scientific References

`fitcdf` implements its own statistical core (`fitcdf_core`, catalog schema `2.0`, `56` families) with **zero imports from `scipy.stats` or `scikit-learn`** anywhere in `src/fitcdf/`. Core autonomy is continuously verified under quality gate **`GQ13`** via both AST source inspection and a clean-virtualenv wheel smoke test that installs a `sitecustomize.py` import blocker rejecting `scipy.stats` and `sklearn` across both the main process and all worker subprocesses.

### Native Catalog Breakdown (56 Families)

| Category | Count | Families |
| :--- | :---: | :--- |
| **Standard Continuous** | 40 | `anglit`, `beta`, `burr12`, `cauchy`, `chi2`, `cosine`, `crystalball`, `erlang`, `expon`, `exponnorm`, `f`, `fatiguelife`, `fisk`, `gamma`, `genextreme`, `gennorm`, `genpareto`, `gompertz`, `gumbel_l`, `gumbel_r`, `halfcauchy`, `halfnorm`, `invgamma`, `invgauss`, `laplace`, `logistic`, `lognorm`, `lomax`, `maxwell`, `nakagami`, `norm`, `pareto`, `rayleigh`, `skewnorm`, `t`, `triang`, `tukeylambda`, `uniform`, `weibull_max`, `weibull_min` |
| **Unidirectional Truncated Weibull** | 4 | `weibull_2p_left_trunc`, `weibull_2p_right_trunc`, `weibull_3p_left_trunc`, `weibull_3p_right_trunc` |
| **Standard Discrete** | 11 | `bernoulli`, `betabinom`, `binom`, `geom`, `hypergeom`, `logser`, `nbinom`, `planck`, `poisson`, `randint`, `zipf` |
| **Explicit-Trial Discrete** | 1 | `poisson_binomial` |

### Five Native Estimation Methods

| Method | Identifier | Description |
| :--- | :--- | :--- |
| **Maximum Likelihood** | `mle` | Closed-form analytic MLE where available; bounded multi-start numerical log-likelihood maximization and discrete integer profile/coordinate ascent otherwise. |
| **Method of Moments** | `moments` | Matches theoretical mean, variance, skewness, or kurtosis to empirical sample moments. |
| **Quantile Matching** | `quantiles` | Minimizes squared discrepancies between empirical and theoretical quantiles across symmetric probability grids. |
| **Minimum Distance** | `distance` | Minimizes empirical-to-theoretical CDF distance (Cramér-von Mises / Kolmogorov criteria). |
| **Maximum Product of Spacings** | `spacings` | Maximizes the geometric mean of CDF spacings between ordered continuous observations (Cheng & Amin). |

### Scientific References

The mathematical definitions, support domains, parameterizations, and estimation foundations of the native core follow:

- **Balakrishnan, N., & Nevzorov, V. B. (2003).** *A Primer on Statistical Distributions.* Wiley-Interscience.
- **Thomopoulos, N. T. (2017).** *Statistical Distributions: Applications and Parameter Estimates.* Springer International Publishing.
- Additional bibliographic notes on information criteria (AIC/AICc/BIC), goodness-of-fit diagnostics, and operational alternative selection are documented in [docs/references.md](docs/references.md).

---

## Release & PyPI Trusted Publishing (OIDC)

Package publishing is automated through [`.github/workflows/publish-pypi.yml`](.github/workflows/publish-pypi.yml) using PyPI Trusted Publishing (OpenID Connect) without long-lived API tokens:

1. **Build & Metadata Verification:** builds wheel and sdist with pinned `build==1.6.1` and validates metadata with `twine==7.0.0`.
2. **Clean Packaging & GQ13 Audit:** asserts `fitcdf/py.typed` is present, confirms zero leakage of `dataset/`, `scripts/`, `tests/`, `tests_fitcdf/`, `docs/`, `distribution_lab/`, CLI entry points, or non-runtime dependencies, installs the built wheel, blocks `scipy.stats` and `sklearn` via `sys.meta_path`, and verifies `fitcdf.__version__` matches `pyproject.toml` (and the GitHub release tag on `release` events).
3. **OIDC Publish Job:** runs in GitHub environment `pypi` with `permissions: id-token: write` via `pypa/gh-action-pypi-publish@release/v1`.
