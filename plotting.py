"""Matplotlib figures for theoretical and empirical distributions."""
from collections.abc import Mapping
import matplotlib.pyplot as plt
import numpy as np
from distributions import continuous_curve, discrete_curve, get_distribution

CANVAS_COLOR = "#ffffff"
PANEL_COLOR = "#ffffff"
TEXT_COLOR = "#17212b"
MUTED_COLOR = "#586779"
GRID_COLOR = "#cbd5e1"
SAMPLE_COLOR = "#0f766e"
COMPARISON_COLOR = "#7c3aed"
DISTRIBUTION_COLORS = {
    "uniform": "#2563eb",
    "normal": "#7c3aed",
    "exponential": "#0f766e",
    "poisson": "#2563eb",
    "weibull": "#be185d",
}
PANEL_FIGSIZE = (5.2, 4.8)

def _style_figure(figure: plt.Figure, axes: np.ndarray | list[plt.Axes] | plt.Axes) -> None:
    """Apply a high-contrast palette to a figure and its axes."""
    figure.set_facecolor(CANVAS_COLOR)
    for axis in np.atleast_1d(axes):
        axis.set_facecolor(PANEL_COLOR)
        axis.tick_params(colors=MUTED_COLOR, labelsize=9)
        axis.xaxis.label.set_color(TEXT_COLOR)
        axis.yaxis.label.set_color(TEXT_COLOR)
        axis.title.set_color(TEXT_COLOR)
        for spine in axis.spines.values():
            spine.set_color("#cbd5e1")
        axis.grid(True, linestyle="--", linewidth=0.7, color=GRID_COLOR, alpha=0.32)
        legend = axis.get_legend()
        if legend:
            legend.get_frame().set_facecolor(PANEL_COLOR)
            legend.get_frame().set_edgecolor("#334155")
            legend.get_frame().set_alpha(0.96)
            for label in legend.get_texts():
                label.set_color(TEXT_COLOR)

def build_results_figures(
    name: str,
    parameters: Mapping[str, float],
    samples: np.ndarray,
) -> tuple[plt.Figure, plt.Figure, plt.Figure]:
    """Plot the theoretical law, sample distribution, and cumulative law."""
    figures_and_axes = [
        plt.subplots(figsize=PANEL_FIGSIZE, constrained_layout=True)
        for _ in range(3)
    ]
    figures = [figure for figure, _ in figures_and_axes]
    axes = [axis for _, axis in figures_and_axes]
    distribution_color = DISTRIBUTION_COLORS[name]
    theory_axis, sample_axis, cdf_axis = axes

    if name == "poisson":
        support, probabilities, cumulative = discrete_curve(parameters, int(np.max(samples)))
        observed, counts = np.unique(samples.astype(int), return_counts=True)
        theory_axis.bar(support, probabilities, color=distribution_color, alpha=0.88, label="PMF نظری")
        sample_axis.bar(observed, counts, color=SAMPLE_COLOR, alpha=0.84, label="فراوانی نمونه‌ها")
        cdf_axis.step(support, cumulative, where="post", color=distribution_color, linewidth=2.2, label="CDF نظری")
        theory_axis.set(xlabel="مقدار صحیح", ylabel="احتمال", title="تابع جرم احتمال (PMF)")
        sample_axis.set(xlabel="مقدار صحیح", ylabel="فراوانی", title="فراوانی نمونه‌های تصادفی")
        cdf_axis.set(xlabel="مقدار صحیح", ylabel="احتمال تجمعی", title="تابع توزیع تجمعی (CDF)")
    else:
        x_values, density, cumulative = continuous_curve(name, parameters)
        theory_axis.plot(x_values, density, color=distribution_color, linewidth=2.5, label="PDF نظری")
        sample_axis.hist(
            samples,
            bins="auto",
            density=True,
            color=SAMPLE_COLOR,
            alpha=0.62,
            edgecolor="#b8fff5",
            label="چگالی نمونه‌ها",
        )
        cdf_axis.plot(x_values, cumulative, color=distribution_color, linewidth=2.5, label="CDF نظری")
        theory_axis.set(xlabel="مقدار", ylabel="چگالی احتمال", title="تابع چگالی احتمال (PDF)")
        sample_axis.set(xlabel="مقدار", ylabel="چگالی", title="هیستوگرام نمونه‌ها (density=True)")
        cdf_axis.set(xlabel="مقدار", ylabel="احتمال تجمعی", title="تابع توزیع تجمعی (CDF)")

    for axis in axes:
        axis.legend(frameon=True, facecolor=PANEL_COLOR, edgecolor="#334155")
    for figure, axis in zip(figures, axes):
        _style_figure(figure, axis)
    return tuple(figures)

def build_comparison_figure(
    name: str,
    first_parameters: Mapping[str, float],
    second_parameters: Mapping[str, float],
) -> plt.Figure:
    """Compare two theoretical configurations of the same distribution."""
    figure, axis = plt.subplots(figsize=PANEL_FIGSIZE, constrained_layout=True)
    configurations = (
        ("پیکربندی اول", first_parameters, "#60a5fa"),
        ("پیکربندی دوم", second_parameters, COMPARISON_COLOR),
    )

    if name == "poisson":
        maximum = max(
            int(get_distribution(name, first_parameters).ppf(0.999)),
            int(get_distribution(name, second_parameters).ppf(0.999)),
        )
        support = np.arange(maximum + 1)
        width = 0.38
        for index, (label, parameters, color) in enumerate(configurations):
            probabilities = get_distribution(name, parameters).pmf(support)
            axis.bar(support + (index - 0.5) * width, probabilities, width=width, color=color, alpha=0.8, label=label)
        axis.set(xlabel="مقدار صحیح", ylabel="احتمال", title="مقایسهٔ تابع جرم احتمال پواسون")
    else:
        curves = [continuous_curve(name, parameters) for _, parameters, _ in configurations]
        lower = min(float(curve[0][0]) for curve in curves)
        upper = max(float(curve[0][-1]) for curve in curves)
        x_values = np.linspace(lower, upper, 600)
        for (label, parameters, color) in configurations:
            distribution = get_distribution(name, parameters)
            axis.plot(x_values, distribution.pdf(x_values), color=color, linewidth=2.2, label=label)
        axis.set(xlabel="مقدار", ylabel="چگالی احتمال", title="مقایسهٔ PDF نظری")

    axis.legend(frameon=True, facecolor=PANEL_COLOR, edgecolor="#334155")
    _style_figure(figure, axis)
    return figure
