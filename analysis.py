"""Persian, parameter-aware explanations for simulation results."""
from collections.abc import Mapping

def interpret_results(
    name: str,
    parameters: Mapping[str, float],
    theoretical_mean: float,
    theoretical_variance: float,
    sample_mean: float,
    sample_variance: float,
    sample_count: int,
) -> list[str]:
    """Build concise interpretations from the selected parameters and samples."""
    if name == "uniform":
        lower, upper = parameters["a"], parameters["b"]
        explanations = [
            f"بازهٔ انتخاب‌شده از {lower:.3g} تا {upper:.3g} است و عرض آن {upper - lower:.3g} واحد است.",
            "در توزیع یکنواخت، با بزرگ‌تر شدن عرض بازه، ارتفاع PDF کاهش می‌یابد؛ احتمال در کل بازه پخش می‌شود.",
        ]
    elif name == "normal":
        explanations = [
            f"مرکز توزیع نرمال روی μ={parameters['mu']:.3g} قرار دارد؛ افزایش μ منحنی را به سمت راست جابه‌جا می‌کند.",
            f"انحراف معیار σ={parameters['sigma']:.3g} پهنای منحنی را تعیین می‌کند؛ مقدار بزرگ‌تر منحنی را گسترده‌تر و کم‌ارتفاع‌تر می‌سازد.",
        ]
    elif name == "exponential":
        rate = parameters["rate"]
        explanations = [
            f"نرخ λ={rate:.3g} است؛ میانگین نظری برابر 1/λ={theoretical_mean:.3g} می‌شود.",
            "با افزایش λ، میانگین کاهش می‌یابد و چگالی احتمال سریع‌تر افت می‌کند.",
        ]
    elif name == "poisson":
        rate = parameters["rate"]
        explanations = [
            f"پارامتر λ={rate:.3g} است و میانگین و واریانس نظری هر دو برابر λ={rate:.3g} هستند.",
            "با افزایش λ، جرم احتمال به سمت اعداد صحیح بزرگ‌تر منتقل می‌شود.",
        ]
    elif name == "weibull":
        explanations = [
            f"پارامتر شکل k={parameters['k']:.3g} ظاهر منحنی وایبل را تغییر می‌دهد.",
            f"پارامتر مقیاس λ={parameters['scale']:.3g} مقیاس افقی توزیع را تعیین می‌کند.",
        ]
    else:
        raise ValueError(f"توزیع ناشناخته است: {name}")

    mean_difference = sample_mean - theoretical_mean
    variance_difference = sample_variance - theoretical_variance
    explanations.extend(
        [
            f"میانگین نمونه {sample_mean:.4g} است؛ اختلاف آن با میانگین نظری {mean_difference:+.4g} است.",
            f"واریانس نمونه {sample_variance:.4g} است؛ اختلاف آن با واریانس نظری {variance_difference:+.4g} است.",
            f"این اختلاف‌ها به نمونه‌گیری تصادفی مربوط‌اند. با {sample_count:,} نمونه، برآوردها معمولاً از نمونه‌های کم‌تر پایدارترند.",
        ]
    )
    return explanations
