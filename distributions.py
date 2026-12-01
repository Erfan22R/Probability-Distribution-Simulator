"""SciPy-backed probability distributions and sample statistics."""
from collections.abc import Mapping
from typing import Any
import numpy as np
from scipy import stats

DISTRIBUTION_NAMES = {
    "uniform": "توزیع یکنواخت",
    "normal": "توزیع نرمال",
    "exponential": "توزیع نمایی",
    "poisson": "توزیع پواسون",
    "weibull": "توزیع وایبل",
}

def get_distribution(name: str, parameters: Mapping[str, float]) -> Any:
    """Return a frozen SciPy distribution after validating its parameters."""
    if name == "uniform":
        lower = float(parameters["a"])
        upper = float(parameters["b"])
        if not np.isfinite([lower, upper]).all() or upper <= lower:
            raise ValueError("کران بالا باید عددی متناهی و بزرگ‌تر از کران پایین باشد.")
        return stats.uniform(loc=lower, scale=upper - lower)

    if name == "normal":
        mean = float(parameters["mu"])
        sigma = float(parameters["sigma"])
        if not np.isfinite([mean, sigma]).all() or sigma <= 0:
            raise ValueError("میانگین باید متناهی و انحراف معیار مثبت باشد.")
        return stats.norm(loc=mean, scale=sigma)

    if name == "exponential":
        rate = float(parameters["rate"])
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("نرخ نمایی باید عددی متناهی و مثبت باشد.")
        return stats.expon(scale=1.0 / rate)

    if name == "poisson":
        rate = float(parameters["rate"])
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("پارامتر پواسون باید عددی متناهی و مثبت باشد.")
        return stats.poisson(mu=rate)

    if name == "weibull":
        shape = float(parameters["k"])
        scale = float(parameters["scale"])
        if not np.isfinite([shape, scale]).all() or shape <= 0 or scale <= 0:
            raise ValueError("پارامترهای شکل و مقیاس وایبل باید مثبت و متناهی باشند.")
        return stats.weibull_min(c=shape, scale=scale)

    raise ValueError(f"توزیع ناشناخته است: {name}")

def generate_samples(
    name: str,
    parameters: Mapping[str, float],
    sample_count: int,
    random_seed: int,
) -> np.ndarray:
    """Generate samples through the selected SciPy distribution's rvs method."""
    if isinstance(sample_count, bool) or not 100 <= sample_count <= 100_000:
        raise ValueError("تعداد نمونه باید بین ۱۰۰ تا ۱۰۰٬۰۰۰ باشد.")
    if isinstance(random_seed, bool) or not isinstance(random_seed, (int, np.integer)):
        raise ValueError("بذر تصادفی باید یک عدد صحیح باشد.")
    if not 0 <= random_seed <= 2**32 - 1:
        raise ValueError("بذر تصادفی باید بین صفر تا ۴٬۲۹۴٬۹۶۷٬۲۹۵ باشد.")

    distribution = get_distribution(name, parameters)
    return np.asarray(
        distribution.rvs(size=sample_count, random_state=int(random_seed)),
        dtype=float,
    )

def theoretical_values(name: str, parameters: Mapping[str, float]) -> tuple[float, float]:
    """Return theoretical mean and variance from SciPy."""
    distribution = get_distribution(name, parameters)
    mean, variance = distribution.stats(moments="mv")
    return float(mean), float(variance)


def sample_statistics(samples: np.ndarray) -> dict[str, float]:
    """Calculate empirical mean, unbiased variance, and sample standard deviation."""
    values = np.asarray(samples, dtype=float)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        raise ValueError("برای محاسبهٔ آمار، دست‌کم دو نمونهٔ متناهی لازم است.")
    return {
        "mean": float(np.mean(values)),
        "variance": float(np.var(values, ddof=1)),
        "std": float(np.std(values, ddof=1)),
    }

def continuous_curve(
    name: str,
    parameters: Mapping[str, float],
    points: int = 500,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return x, PDF, and CDF arrays for a continuous distribution."""
    if name == "poisson":
        raise ValueError("برای توزیع پواسون باید از PMF استفاده شود.")
    distribution = get_distribution(name, parameters)
    lower, upper = distribution.ppf([0.001, 0.999])
    if name == "uniform":
        width = upper - lower
        lower -= width * 0.05
        upper += width * 0.05
    else:
        lower = max(0.0, float(lower)) if name == "exponential" or name == "weibull" else float(lower)
        upper = float(upper)
    x_values = np.linspace(float(lower), float(upper), points)
    return x_values, distribution.pdf(x_values), distribution.cdf(x_values)

def discrete_curve(
    parameters: Mapping[str, float],
    maximum: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return integer support, PMF, and CDF arrays for a Poisson distribution."""
    distribution = get_distribution("poisson", parameters)
    quantile_maximum = int(distribution.ppf(0.999))
    upper = max(quantile_maximum, maximum or 0)
    x_values = np.arange(0, upper + 1)
    return x_values, distribution.pmf(x_values), distribution.cdf(x_values)
