# Probability Distribution Simulator

An interactive Streamlit application for generating, simulating, visualizing, and identifying probability distributions. The app has two main parts: **Probability Distribution Simulator** and **Probability Distribution Identifier**.

## Supported Distributions

| Distribution | Parameters | Type |
| --- | --- | --- |
| Uniform | Lower bound `a`, upper bound `b` (`b > a`) | Continuous |
| Normal | Mean `mu`, positive standard deviation `sigma` | Continuous |
| Exponential | Positive rate `rate` | Continuous |
| Poisson | Positive rate `rate` | Discrete |
| Weibull | Positive shape `k`, positive scale `scale` | Continuous |

Sampling, distribution functions, and probability calculations use `scipy.stats`.

## Probability Distribution Simulator

Choose a distribution and its parameters, set a sample size and random seed, and inspect generated data alongside the theoretical distribution. The simulator displays PDF or PMF plots, a CDF, theoretical and empirical summary statistics, and an optional comparison between two parameter configurations.

## Probability Distribution Identifier

The identifier generates a reproducible sample from one of the five supported families, then splits it into Training and Validation subsets (80% / 20% by default). All candidate models are fitted using Training only; Validation is used to compare their predicted grouped probabilities with observed Validation frequencies.

Parameter fitting uses **grouped maximum likelihood estimation (grouped MLE)**. Fifty shared, equal-width bins are derived from Training, with lower- and upper-tail categories added to cover the full support. For bin counts `n_i` and model probabilities `p_i(theta)`, the fit maximizes:

$$
\sum_{i=1}^{K} n_i \log p_i(\theta).
$$

The identifier then computes **Validation RMSE** over the 52 categories, comparing empirical Validation frequencies with each fitted model's category probabilities. The model with the lowest RMSE is ranked first. Continuous bin probabilities are calculated from CDF differences; Poisson bin probabilities use the corresponding discrete probability mass. The generator label is not used to fit or rank models.

### Interpretation Limits

Exponential and Weibull distributions overlap: a Weibull distribution with shape `k = 1` is Exponential (with scale equal to `1 / rate`). With finite samples, especially small Validation subsets, distinguishing these families can be ambiguous. The interface flags close Exponential and Weibull RMSE values but does not force a tie-break or guarantee identification. RMSE also depends on the chosen binning. Since Validation is used to select the lowest-scoring model, the winning score is not a fully independent final performance estimate; a separate test set or nested cross-validation would be needed for that.

## Benchmark

The benchmark evaluates the Training/Validation identification method with its unchanged defaults: seeds `11`, `23`, and `47`, sample sizes `500` and `2,000`, and all five source families, for 30 experiments total. The results below are from a fresh run of `benchmark_identification()` in the tested environment (Python 3.14.2 and the pinned dependencies listed below).

| Source distribution | Correct | Accuracy |
| --- | ---: | ---: |
| Uniform | 6 / 6 | 100.0% |
| Normal | 6 / 6 | 100.0% |
| Exponential | 3 / 6 | 50.0% |
| Poisson | 6 / 6 | 100.0% |
| Weibull | 6 / 6 | 100.0% |
| **Overall** | **27 / 30** | **90.0%** |

The 90.0% result describes this run over the configured seeds and sample sizes only; it is not a guaranteed or general accuracy for the method. In particular, the lower Exponential accuracy illustrates the ambiguity between related distribution families.

To rerun it in the app, open the identification section and use its internal evaluation button. The defaults are defined in `identification.py` as `BENCHMARK_SEEDS` and `BENCHMARK_SAMPLE_SIZES`.

## Installation and Running

Python 3.14.2 is the environment used to verify this release. From the project directory, create and activate a virtual environment, install the pinned dependencies, and start Streamlit.

### Windows PowerShell

```powershell
py -3.14 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

### Linux or macOS

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints the local URL when the app starts. Run the test suite from the project directory with:

```bash
python -m unittest -v
```

## Verified Runtime Dependencies

The direct dependencies are pinned to the versions installed when the tests and benchmark were run:

| Package | Tested version |
| --- | ---: |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| Matplotlib | 3.11.2 |
| Streamlit | 1.67.0 |

## Project Files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface for simulation, identification, and benchmark display |
| `distributions.py` | Distribution definitions, parameter validation, sampling, and summary statistics |
| `plotting.py` | Simulator and parameter-comparison figures |
| `analysis.py` | Explanatory text for simulated results |
| `identification.py` | Data splitting, grouped MLE, Validation RMSE, and benchmark configuration |
| `test_identification.py` | Regression and benchmark-configuration tests |
| `requirements.txt` | Pinned direct runtime dependencies |

## AI Tooling

AI tools were used as development aids for code and documentation work. The benchmark figures above are from an actual run of the project's current implementation; they are not generated or estimated by an AI tool.

### Limitations in Distribution Identification

In this project, distribution identification is based on the lowest Validation RMSE. One limitation of this approach arises when distinguishing between the Exponential and Weibull distributions, since the Exponential distribution is a special case of the Weibull distribution (with shape parameter \(k=1\)).

As a result, the Weibull distribution, which has an additional shape parameter, may achieve a similar or slightly lower RMSE and consequently be selected as the best-fitting model, even when the data were generated from an Exponential distribution. This does not necessarily indicate poor fitting performance, but rather a limitation of using RMSE alone to distinguish between distribution families.

Criteria such as AIC and BIC can account for model complexity and may help improve the distinction between models. However, the current version uses RMSE to keep the identification process relatively simple and focused.