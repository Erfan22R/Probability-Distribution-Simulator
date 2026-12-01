"""Automatic distribution identification using grouped MLE and probability RMSE."""
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy import optimize, stats
from scipy.special import logsumexp

from distributions import DISTRIBUTION_NAMES, generate_samples, get_distribution

DISTRIBUTION_ORDER = tuple(DISTRIBUTION_NAMES)
BENCHMARK_SEEDS = (11, 23, 47)
BENCHMARK_SAMPLE_SIZES = (500, 2000)
OPTIMIZER_STATIONARITY_TOLERANCE = 2e-5


def _bin_edges(samples: np.ndarray, bin_count: int = 50) -> np.ndarray:
    """Build shared finite-width bins plus underflow/overflow tail categories."""
    lower, upper = np.quantile(samples, [0.001, 0.999])
    spread = float(np.ptp(samples))
    padding = max((upper - lower) * 0.05, spread * 1e-6, 1e-9)
    lower = min(float(lower) - padding, float(np.min(samples)) - padding)
    upper = max(float(upper) + padding, float(np.max(samples)) + padding)
    if upper <= lower:
        lower, upper = float(samples[0]) - 0.5, float(samples[0]) + 0.5
    return np.linspace(lower, upper, bin_count + 1)


def _observed_probabilities(samples: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(samples, bins=edges)
    counts = np.concatenate(([0], counts, [0])).astype(float)
    counts[0] = np.count_nonzero(samples < edges[0])
    counts[-1] = np.count_nonzero(samples >= edges[-1])
    return counts / samples.size


def _logdiffexp(log_large: np.ndarray, log_small: np.ndarray) -> np.ndarray:
    """Compute log(exp(log_large) - exp(log_small)) stably."""
    larger, smaller = np.broadcast_arrays(log_large, log_small)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        difference = smaller - larger
        result = larger + np.log(-np.expm1(np.minimum(difference, 0.0)))
    result = np.where(np.isneginf(larger) | (smaller >= larger), -np.inf, result)
    return result


def _log_interval_probabilities(distribution: Any, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Calculate log probability for intervals, choosing the stable tail."""
    log_cdf_lower = distribution.logcdf(lower)
    log_cdf_upper = distribution.logcdf(upper)
    log_sf_lower = distribution.logsf(lower)
    log_sf_upper = distribution.logsf(upper)
    lower_tail = _logdiffexp(log_cdf_upper, log_cdf_lower)
    upper_tail = _logdiffexp(log_sf_lower, log_sf_upper)
    return np.where(log_cdf_lower > np.log(0.5), upper_tail, lower_tail)


def _model_bin_log_probabilities(
    name: str,
    parameters: Mapping[str, float],
    edges: np.ndarray,
) -> np.ndarray:
    """Return normalized log probabilities, preserving exact zero mass as -inf."""
    distribution = get_distribution(name, parameters)
    if name == "poisson":
        # A discrete integer k enters [left, right) iff ceil(left) <= k < ceil(right).
        integer_edges = np.ceil(edges).astype(int)
        below = integer_edges - 1
        interior = _log_interval_probabilities(distribution, below[:-1], below[1:])
        log_probabilities = np.concatenate(
            ([distribution.logcdf(below[0])], interior, [distribution.logsf(below[-1])])
        )
    else:
        interior = _log_interval_probabilities(distribution, edges[:-1], edges[1:])
        log_probabilities = np.concatenate(
            ([distribution.logcdf(edges[0])], interior, [distribution.logsf(edges[-1])])
        )

    if np.isnan(log_probabilities).any() or np.isposinf(log_probabilities).any():
        raise FloatingPointError("احتمال دسته‌های مدل معتبر نیست.")
    log_total = float(logsumexp(log_probabilities))
    if not np.isfinite(log_total) or not np.isclose(log_total, 0.0, atol=1e-10):
        raise FloatingPointError("مجموع احتمال دسته‌های مدل برابر یک نیست.")
    return log_probabilities - log_total


def _model_bin_probabilities(name: str, parameters: Mapping[str, float], edges: np.ndarray) -> np.ndarray:
    """Return normalized category probabilities for model scoring and display."""
    log_probabilities = _model_bin_log_probabilities(name, parameters, edges)
    with np.errstate(under="ignore"):
        probabilities = np.exp(log_probabilities)
    total = float(probabilities.sum())
    if not np.isfinite(total) or not np.isclose(total, 1.0, atol=1e-10):
        raise FloatingPointError("مجموع احتمال دسته‌های مدل برابر یک نیست.")
    return probabilities / total


def _grouped_negative_log_likelihood(counts: np.ndarray, log_probabilities: np.ndarray) -> float:
    """Compute grouped negative log-likelihood without accepting occupied zero-mass bins."""
    observed_counts = np.asarray(counts, dtype=float)
    log_masses = np.asarray(log_probabilities, dtype=float)
    if observed_counts.shape != log_masses.shape or not np.isfinite(observed_counts).all():
        return float("inf")
    if np.any(observed_counts < 0) or np.isnan(log_masses).any() or np.isposinf(log_masses).any():
        return float("inf")

    occupied = observed_counts > 0
    if np.isneginf(log_masses[occupied]).any() or np.any(log_masses[occupied] > 1e-12):
        return float("inf")
    with np.errstate(over="ignore", invalid="ignore"):
        objective_value = -float(np.dot(observed_counts[occupied], log_masses[occupied]))
    return objective_value if np.isfinite(objective_value) else float("inf")


def _split_samples(
    samples: np.ndarray,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return reproducible, disjoint training and validation observations."""
    values = np.asarray(samples, dtype=float)
    if values.ndim != 1 or values.size < 4 or not np.isfinite(values).all():
        raise ValueError("برای جداسازی، دست‌کم چهار نمونهٔ متناهی لازم است.")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("نسبت Validation باید بین صفر و یک باشد.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Seed جداسازی باید یک عدد صحیح نامنفی باشد.")

    validation_count = int(round(values.size * validation_fraction))
    validation_count = min(max(validation_count, 2), values.size - 2)
    permutation = np.random.default_rng(int(seed)).permutation(values.size)
    validation_indices = permutation[:validation_count]
    training_indices = permutation[validation_count:]
    return values[training_indices], values[validation_indices]


def _parameters_from_raw(name: str, raw: np.ndarray) -> dict[str, float]:
    if name == "uniform":
        return {"a": float(raw[0]), "b": float(raw[1])}
    if name == "normal":
        return {"mu": float(raw[0]), "sigma": float(raw[1])}
    if name in {"exponential", "poisson"}:
        return {"rate": float(raw[0])}
    return {"k": float(raw[0]), "scale": float(raw[1])}


class _GroupedMLEFitError(RuntimeError):
    def __init__(self, message: str, diagnostics: dict[str, Any]) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


def _projected_gradient_inf_norm(
    raw: np.ndarray,
    gradient: np.ndarray,
    bounds: list[tuple[float, float]],
) -> float:
    """Measure the constrained first-order optimality residual."""
    if raw.shape != gradient.shape or not np.isfinite(gradient).all():
        return float("inf")
    projected = gradient.copy()
    for index, (lower, upper) in enumerate(bounds):
        tolerance = 1e-8 * max(1.0, abs(float(raw[index])))
        if raw[index] <= lower + tolerance and projected[index] > 0:
            projected[index] = 0.0
        elif raw[index] >= upper - tolerance and projected[index] < 0:
            projected[index] = 0.0
    return float(np.max(np.abs(projected)))


def _fit_grouped_mle_with_diagnostics(
    name: str,
    samples: np.ndarray,
    edges: np.ndarray,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Estimate parameters by maximizing the multinomial likelihood of shared bins.

    This is grouped-data MLE, needed because the same experiment includes both
    continuous laws and the discrete Poisson law. Exponential and Weibull fix
    location to zero, matching this project's definitions.
    """
    values = np.asarray(samples, dtype=float)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        raise ValueError("برازش به دست‌کم دو نمونهٔ متناهی نیاز دارد.")
    counts = _observed_probabilities(values, edges) * values.size
    positive_scale = max(float(np.std(values)), float(np.mean(np.abs(values))) * 0.1, 1e-3)
    mean = float(np.mean(values))
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    starts: dict[str, list[np.ndarray]] = {
        "uniform": [np.array([minimum - 0.1 * positive_scale, maximum + 0.1 * positive_scale])],
        "normal": [np.array([mean, positive_scale])],
        "exponential": [np.array([1.0 / max(float(np.mean(values)), 1e-3)])],
        "poisson": [np.array([max(mean, 1e-3)])],
        "weibull": [np.array([1.0, max(float(np.mean(np.maximum(values, 1e-6))), 1e-3)])],
    }
    bounds: dict[str, list[tuple[float, float]]] = {
        "uniform": [(minimum - 100 * positive_scale, minimum), (maximum, maximum + 100 * positive_scale)],
        "normal": [(minimum - 100 * positive_scale, maximum + 100 * positive_scale), (1e-8, max(1000 * positive_scale, 1.0))],
        "exponential": [(1e-8, 1e8)],
        "poisson": [(1e-8, 1e8)],
        "weibull": [(1e-3, 8.0), (1e-8, max(100 * positive_scale, 1.0))],
    }
    if name == "exponential" and minimum < 0:
        starts[name] = [np.array([1.0 / max(float(np.mean(values - minimum)), 1e-3)])]
    if name == "weibull" and minimum < 0:
        starts[name] = [np.array([1.0, max(float(np.mean(values - minimum)), 1e-3)])]

    def objective(raw: np.ndarray) -> float:
        parameters = _parameters_from_raw(name, raw)
        try:
            log_probabilities = _model_bin_log_probabilities(name, parameters, edges)
        except (ValueError, FloatingPointError):
            return np.inf
        return _grouped_negative_log_likelihood(counts, log_probabilities)

    initial_objective = objective(starts[name][0])
    if not np.isfinite(initial_objective):
        diagnostics = {
            "optimizer_success": False,
            "optimizer_status": None,
            "optimizer_message": "اجرا نشد: likelihood دادهٔ گروه‌بندی‌شده در نقطهٔ شروع نامعتبر است.",
            "objective": initial_objective,
            "projected_gradient_inf_norm": None,
            "fit_valid": False,
            "acceptance": "rejected",
            "rejection_reason": "دستهٔ دارای مشاهده احتمال صفر دارد؛ پشتیبان مدل با داده سازگار نیست.",
        }
        raise _GroupedMLEFitError(
            f"برازش مدل {name} نامعتبر است: دستهٔ دارای مشاهده احتمال صفر دارد.",
            diagnostics,
        )

    result = optimize.minimize(
        objective,
        starts[name][0],
        method="L-BFGS-B",
        bounds=bounds[name],
    )
    raw = np.asarray(getattr(result, "x", []), dtype=float)
    result_objective = getattr(result, "fun", np.inf)
    try:
        result_objective = float(result_objective)
    except (TypeError, ValueError):
        result_objective = float("inf")
    diagnostics: dict[str, Any] = {
        "optimizer_success": bool(getattr(result, "success", False)),
        "optimizer_status": getattr(result, "status", None),
        "optimizer_message": str(getattr(result, "message", "وضعیت optimizer در دسترس نیست.")),
        "objective": result_objective,
        "projected_gradient_inf_norm": None,
        "stationarity_tolerance": OPTIMIZER_STATIONARITY_TOLERANCE,
        "fit_valid": False,
        "acceptance": "rejected",
    }

    def reject(reason: str) -> None:
        diagnostics["rejection_reason"] = reason
        raise _GroupedMLEFitError(f"برازش مدل {name} نامعتبر است: {reason}", diagnostics)

    if raw.shape != starts[name][0].shape or not np.isfinite(raw).all():
        reject("پارامترهای خروجی optimizer شکل نامعتبر یا مقدار غیرمتناهی دارند.")
    for value, (lower, upper) in zip(raw, bounds[name]):
        tolerance = 1e-8 * max(1.0, abs(float(value)))
        if value < lower - tolerance or value > upper + tolerance:
            reject("پارامتر خروجی خارج از bounds بهینه‌سازی است.")

    parameters = _parameters_from_raw(name, raw)
    try:
        get_distribution(name, parameters)
        final_objective = objective(raw)
    except (ValueError, FloatingPointError, OverflowError) as error:
        reject(f"پارامتر یا likelihood نهایی معتبر نیست: {error}")
    if not np.isfinite(result_objective) or not np.isfinite(final_objective):
        reject("تابع هدف نهایی متناهی نیست؛ احتمال یک دستهٔ مشاهده‌شده ممکن است صفر باشد.")
    if not np.isclose(result_objective, final_objective, rtol=1e-7, atol=1e-7):
        reject("تابع هدف گزارش‌شده با ارزیابی مجدد پارامتر نهایی سازگار نیست.")

    gradient = np.asarray(getattr(result, "jac", []), dtype=float)
    gradient_norm = _projected_gradient_inf_norm(raw, gradient, bounds[name])
    diagnostics["projected_gradient_inf_norm"] = gradient_norm
    if diagnostics["optimizer_success"]:
        diagnostics["fit_valid"] = True
        diagnostics["acceptance"] = "optimizer_converged"
    elif gradient_norm <= OPTIMIZER_STATIONARITY_TOLERANCE:
        diagnostics["fit_valid"] = True
        diagnostics["acceptance"] = "feasible_stationary_candidate"
    else:
        local_step = np.sqrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(raw))
        local_objective_improvement = 0.0
        local_points_reliable = True
        for index, step in enumerate(local_step):
            for sign in (-1.0, 1.0):
                candidate = raw.copy()
                candidate[index] = np.clip(candidate[index] + sign * float(step), bounds[name][index][0], bounds[name][index][1])
                candidate_objective = objective(candidate)
                if not np.isfinite(candidate_objective):
                    local_points_reliable = False
                    break
                local_objective_improvement = min(
                    local_objective_improvement,
                    candidate_objective - final_objective,
                )
        local_certificate = (
            gradient_norm <= 10.0 * OPTIMIZER_STATIONARITY_TOLERANCE
            and local_points_reliable
            and local_objective_improvement >= -1e-7
        )
        if local_certificate:
            diagnostics["fit_valid"] = True
            diagnostics["acceptance"] = "local_objective_stationarity_certificate"
        else:
            reject("optimizer همگرا نشده و نامزد نهایی شرط ایستایی مقید را برآورده نمی‌کند.")

    return parameters, diagnostics


def fit_grouped_mle(
    name: str,
    samples: np.ndarray,
    edges: np.ndarray,
) -> dict[str, float]:
    """Fit grouped MLE and return parameters when the result is acceptable."""
    parameters, _ = _fit_grouped_mle_with_diagnostics(name, samples, edges)
    return parameters


def _evaluate_fit_and_score(
    fit_samples: np.ndarray,
    score_samples: np.ndarray,
    bin_count: int,
) -> dict[str, Any]:
    """Fit on one sample and score probability RMSE on another sample."""
    edges = _bin_edges(fit_samples, bin_count)
    observed = _observed_probabilities(score_samples, edges)
    results: dict[str, dict[str, Any]] = {}
    for name in DISTRIBUTION_ORDER:
        optimizer_diagnostics: dict[str, Any] | None = None
        try:
            parameters, optimizer_diagnostics = _fit_grouped_mle_with_diagnostics(name, fit_samples, edges)
            expected = _model_bin_probabilities(name, parameters, edges)
            rmse = float(np.sqrt(np.mean(np.square(observed - expected))))
            results[name] = {
                "parameters": parameters,
                "rmse": rmse,
                "optimizer": optimizer_diagnostics,
            }
        except _GroupedMLEFitError as error:
            results[name] = {
                "parameters": {},
                "rmse": float("inf"),
                "optimizer": error.diagnostics,
                "error": str(error),
            }
        except (ValueError, RuntimeError, FloatingPointError) as error:
            results[name] = {
                "parameters": {},
                "rmse": float("inf"),
                "optimizer": optimizer_diagnostics,
                "error": str(error),
            }
    ranking = sorted(DISTRIBUTION_ORDER, key=lambda candidate: results[candidate]["rmse"])
    if not np.isfinite(results[ranking[0]]["rmse"]):
        raise RuntimeError("هیچ‌یک از مدل‌ها با موفقیت برازش نشد.")
    exponential_rmse = results["exponential"]["rmse"]
    weibull_rmse = results["weibull"]["rmse"]
    relative_gap = abs(exponential_rmse - weibull_rmse) / max(
        abs(exponential_rmse), abs(weibull_rmse), 1e-12
    )
    return {
        "ranking": ranking,
        "best": ranking[0],
        "results": results,
        "edges": edges,
        "observed": observed,
        "exponential_weibull_close": relative_gap <= 0.05,
        "exponential_weibull_relative_gap": relative_gap,
    }


def evaluate_samples(
    samples: np.ndarray,
    bin_count: int = 50,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit candidates on training data and rank them by validation RMSE.

    For observed category i and fitted probability p_i, RMSE is
    sqrt(mean_i((n_i/N - p_i)^2)); categories are underflow, the same
    equal-width interior bins for every candidate, and overflow. The edges are
    derived from training values only; validation values outside them enter the
    tail categories. Continuous models use CDF differences over each bin.
    Poisson PMF mass is assigned to bins through the integer CDF. Probabilities
    are dimensionless and cover the full support, including both tails.
    """
    values = np.asarray(samples, dtype=float)
    training, validation = _split_samples(values, validation_fraction, seed)
    result = _evaluate_fit_and_score(training, validation, bin_count)
    result.update(
        {
            "training_samples": training,
            "validation_samples": validation,
            "training_count": training.size,
            "validation_count": validation.size,
            "split_seed": int(seed),
            "validation_fraction": validation_fraction,
            "bin_count": bin_count,
        }
    )
    return result


def random_generator_spec(seed: int) -> tuple[str, dict[str, float]]:
    """Randomly select a source law and valid parameters without user input."""
    generator = np.random.default_rng(seed)
    name = str(generator.choice(DISTRIBUTION_ORDER))
    if name == "uniform":
        lower = float(generator.uniform(-5.0, 0.0))
        parameters = {"a": lower, "b": lower + float(generator.uniform(1.0, 10.0))}
    elif name == "normal":
        # Keep the generated location positive so every candidate has support
        # over the observed range, while retaining random, valid normal shapes.
        parameters = {"mu": float(generator.uniform(8.0, 12.0)), "sigma": float(generator.uniform(0.5, 1.5))}
    elif name == "exponential":
        parameters = {"rate": float(generator.uniform(0.2, 2.0))}
    elif name == "poisson":
        parameters = {"rate": float(generator.uniform(1.0, 12.0))}
    else:
        parameters = {"k": float(generator.uniform(0.7, 3.0)), "scale": float(generator.uniform(0.7, 4.0))}
    return name, parameters


def run_random_experiment(sample_count: int, seed: int) -> dict[str, Any]:
    """Generate a reproducible hidden-source experiment, then identify blindly."""
    source_name, source_parameters = random_generator_spec(seed)
    source_samples = generate_samples(source_name, source_parameters, sample_count, seed + 1)
    result = evaluate_samples(source_samples, seed=seed)
    # Ground truth is attached only after fitting has completed.
    result["samples"] = source_samples
    result["truth"] = {"name": source_name, "parameters": source_parameters}
    return result


def run_sample_size_study(
    source_name: str,
    source_parameters: Mapping[str, float],
    seed: int,
    sample_sizes: tuple[int, ...] = BENCHMARK_SAMPLE_SIZES,
) -> list[dict[str, Any]]:
    """Refit all candidates at each sample size for one fixed source law."""
    study: list[dict[str, Any]] = []
    for sample_count in sample_sizes:
        samples = generate_samples(
            source_name, source_parameters, sample_count, (seed + sample_count) % 2**32
        )
        result = evaluate_samples(samples, seed=seed)
        study.append({"sample_count": sample_count, "best": result["best"], "results": result["results"]})
    return study


def benchmark_identification(
    seeds: tuple[int, ...] = BENCHMARK_SEEDS,
    sample_sizes: tuple[int, ...] = BENCHMARK_SAMPLE_SIZES,
) -> list[dict[str, Any]]:
    """Evaluate validation-based identification across a reproducible grid."""
    rows: list[dict[str, Any]] = []
    for source_index, source_name in enumerate(DISTRIBUTION_ORDER):
        for seed in seeds:
            _, parameters = random_generator_spec(seed + source_index * 1009)
            # Keep source family fixed while varying its valid parameters by seed.
            if source_name == "uniform":
                lower = -2.0 + (seed % 5) * 0.2
                parameters = {"a": lower, "b": lower + 4.0}
            elif source_name == "normal":
                parameters = {"mu": 8.0 + (seed % 7) * 0.2, "sigma": 0.6 + (seed % 4) * 0.15}
            elif source_name == "exponential":
                parameters = {"rate": 0.5 + (seed % 5) * 0.15}
            elif source_name == "poisson":
                parameters = {"rate": 2.0 + (seed % 6)}
            else:
                parameters = {"k": 0.8 + (seed % 5) * 0.3, "scale": 1.0 + (seed % 4) * 0.4}
            for sample_count in sample_sizes:
                generation_seed = (seed + sample_count) % 2**32
                split_seed = seed
                samples = generate_samples(source_name, parameters, sample_count, generation_seed)
                identified = evaluate_samples(samples, seed=split_seed)
                rows.append({
                    "truth": source_name,
                    "seed": seed,
                    "sample_count": sample_count,
                    "generation_seed": generation_seed,
                    "split_seed": split_seed,
                    "best": identified["best"],
                    "correct": identified["best"] == source_name,
                    "results": identified["results"],
                })
    return rows
