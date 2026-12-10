"""Persian Streamlit interface for the probability distribution simulator."""
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from analysis import interpret_results
from distributions import DISTRIBUTION_NAMES, generate_samples, get_distribution, sample_statistics, theoretical_values
from identification import (
    BENCHMARK_SAMPLE_SIZES,
    BENCHMARK_SEEDS,
    DISTRIBUTION_ORDER,
    benchmark_identification,
    run_random_experiment,
    run_sample_size_study,
)
from plotting import build_comparison_figure, build_results_figures

st.set_page_config(
    page_title="Probability Distribution Simulator",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    :root {
        --canvas: Canvas;
        --panel: color-mix(in srgb, CanvasText 4%, Canvas);
        --panel-soft: color-mix(in srgb, CanvasText 7%, Canvas);
        --line: color-mix(in srgb, CanvasText 20%, Canvas);
        --text: CanvasText;
        --muted: color-mix(in srgb, CanvasText 62%, Canvas);
        --violet: color-mix(in srgb, CanvasText 58%, #7c3aed);
        --blue: color-mix(in srgb, CanvasText 58%, #2563eb);
        --cyan: color-mix(in srgb, CanvasText 58%, #0f766e);
    }
    html, body, .stApp {
        direction: rtl;
        text-align: right;
        font-family: "Vazirmatn", "Segoe UI", sans-serif;
    }
    [data-testid="stAppViewContainer"] { background: var(--canvas); color: var(--text); }
    [data-testid="stHeader"] { background: color-mix(in srgb, var(--canvas) 92%, transparent); }
    [data-testid="stSidebar"] {
        background: var(--panel);
        color: var(--text);
        border-left: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }
    [data-testid="stSidebarCollapseButton"] { display: none; }
    body:has(.route-identifier) [data-testid="stSidebar"] { display: none; }
    [data-testid="stMainMenuItem-autoRerun"] { display: none; }
    .block-container { max-width: 1500px; padding-top: 2.2rem; padding-bottom: 3rem; }
    h1, h2, h3, p, label { color: inherit; }
    h1 { font-size: clamp(1.8rem, 3vw, 2.7rem); font-weight: 750; }
    h2 { font-size: 1.35rem; font-weight: 700; }
    .hero {
        position: relative;
        overflow: hidden;
        padding: 1.8rem 2rem;
        margin-bottom: 1.4rem;
        border: 1px solid var(--line);
        border-radius: 14px;
        background: linear-gradient(115deg, var(--panel-soft), var(--panel), var(--panel-soft));
        box-shadow: 0 16px 40px color-mix(in srgb, CanvasText 10%, transparent);
    }
    .hero:after {
        content: "";
        position: absolute;
        left: -38px;
        top: -90px;
        width: 240px;
        height: 240px;
        border: 1px solid color-mix(in srgb, var(--blue) 22%, transparent);
        border-radius: 50%;
        box-shadow: 0 0 0 28px color-mix(in srgb, var(--violet) 5%, transparent),
                    0 0 0 58px color-mix(in srgb, var(--cyan) 4%, transparent);
        pointer-events: none;
    }
    .eyebrow { color: var(--cyan); font-size: .78rem; font-weight: 700; }
    .hero h1 { margin: .45rem 0 .35rem; direction: ltr; text-align: right; }
    .hero p { margin: 0; color: var(--muted); max-width: 760px; line-height: 1.8; }
    .section-heading { display: flex; align-items: center; gap: .65rem; margin: 1.8rem 0 .8rem; }
    .section-mark { width: 4px; height: 1.25rem; border-radius: 4px; background: linear-gradient(var(--cyan), var(--violet)); }
    .section-heading h2 { margin: 0; }
    .section-note { color: var(--muted); font-size: .9rem; margin: -.25rem 0 1rem; }
    .metric-card {
        min-height: 112px;
        padding: 1rem 1.1rem;
        border: 1px solid var(--line);
        border-radius: 10px;
        background: linear-gradient(145deg, var(--panel-soft), var(--panel));
        box-shadow: 0 8px 24px rgba(0, 0, 0, .16);
    }
    .metric-label { color: var(--muted); font-size: .82rem; }
    .metric-value { margin-top: .5rem; direction: ltr; text-align: right; font-size: 1.45rem; font-weight: 700; color: var(--text); }
    .metric-card:nth-child(3n + 1) .metric-value { color: var(--cyan); }
    .metric-card:nth-child(3n + 2) .metric-value { color: var(--blue); }
    .metric-card:nth-child(3n) .metric-value { color: var(--violet); }
    .insight {
        padding: .8rem 1rem;
        margin: .45rem 0;
        border-right: 2px solid #536a91;
        border-radius: 4px;
        background: var(--panel-soft);
        color: var(--text);
        line-height: 1.8;
    }
    div[data-testid="stButton"] button[kind="primary"] {
        width: 100%;
        min-height: 2.8rem;
        color: #ffffff;
        border: 0;
        border-radius: 8px;
        background: linear-gradient(100deg, #0f766e, #0369a1);
        font-weight: 750;
    }
    div[data-testid="stButton"] button[kind="primary"]:hover { filter: brightness(1.08); }
    div[data-testid="stSelectbox"] > div > div,
    div[data-testid="stNumberInput"] > div > div,
    div[data-testid="stSlider"] [data-baseweb="slider"] { background-color: var(--panel-soft); color: var(--text); }
    [data-testid="stMetric"] { direction: rtl; text-align: right; }
    [data-testid="stAlert"] { direction: rtl; }
    .stTabs [data-baseweb="tab-list"] { gap: .4rem; }
    .stTabs [data-baseweb="tab"] { color: var(--muted); }
    [data-testid="stDataFrame"] { color-scheme: inherit; }
    body:has(.home-page) [data-testid="stAppViewContainer"] {
        background: radial-gradient(ellipse at 50% 0%, color-mix(in srgb, #2563eb 8%, Canvas), Canvas) !important;
        color: CanvasText;
    }
    body:has(.home-page) [data-testid="stHeader"] { background: color-mix(in srgb, Canvas 92%, transparent); }
    body:has(.home-page) .block-container { max-width: 1120px; padding: 1.4rem 1.5rem 2rem; }
    .home-page { display: none; }
    .home-topbar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: .75rem 1.5rem;
        padding-top: .35rem;
        direction: ltr;
        margin-bottom: 2rem;
    }
    .home-title {
        flex: 1 1 18rem;
        min-width: 0;
        margin: 0;
        color: CanvasText;
        font-size: 1.25rem;
        font-weight: 700;
        line-height: 1.4;
        overflow-wrap: anywhere;
    }
    .home-badge {
        flex: 0 0 auto;
        padding: .35rem .8rem;
        border: 1px solid color-mix(in srgb, #0f766e 28%, Canvas);
        border-radius: 999px;
        background: color-mix(in srgb, #0f766e 12%, Canvas);
        color: color-mix(in srgb, CanvasText 72%, #0f766e);
        font-size: .85rem;
        font-weight: 650;
        white-space: nowrap;
    }
    .home-welcome {
        padding: 2rem 1.5rem 2.2rem;
        margin: 0 auto 1.5rem;
        border: 1px solid color-mix(in srgb, CanvasText 10%, Canvas);
        border-radius: 18px;
        background: linear-gradient(145deg, color-mix(in srgb, CanvasText 3%, Canvas), Canvas);
        box-shadow: 0 16px 38px color-mix(in srgb, CanvasText 8%, transparent);
        text-align: center;
        direction: ltr;
    }
    .home-welcome h1 { margin: 0 0 .9rem; color: CanvasText; font-size: 2rem; font-weight: 750; line-height: 1.25; }
    .home-welcome p { max-width: 720px; margin: 0 auto; color: color-mix(in srgb, CanvasText 70%, Canvas); font-size: 1.05rem; line-height: 1.7; }
    .home-card {
        min-height: 180px;
        padding: .35rem .15rem .5rem;
        color: CanvasText;
        text-align: right;
        direction: ltr;
    }
    .home-card-icon {
        display: flex;
        align-items: center;
        justify-content: center;
        width: 48px;
        height: 48px;
        margin: 0 0 1.15rem auto;
        border: 1px solid color-mix(in srgb, var(--card-accent) 24%, Canvas);
        border-radius: 12px;
        background: color-mix(in srgb, var(--card-accent) 12%, Canvas);
        color: color-mix(in srgb, CanvasText 72%, var(--card-accent));
        font-size: 1.45rem;
    }
    .home-card h2 { margin: 0 0 .65rem; color: CanvasText; font-size: 1.25rem; font-weight: 700; }
    .home-card p { min-height: 3.2rem; margin: 0; color: color-mix(in srgb, CanvasText 72%, Canvas); line-height: 1.6; }
    .st-key-identifier_card { --card-accent: #0f766e; }
    .st-key-simulator_card { --card-accent: #2563eb; }
    .st-key-identifier_card,
    .st-key-simulator_card { transition: transform 160ms ease, box-shadow 160ms ease; }
    .st-key-identifier_card:hover,
    .st-key-simulator_card:hover { transform: translateY(-2px); box-shadow: 0 12px 28px color-mix(in srgb, CanvasText 12%, transparent); }
    .st-key-identifier_card button[kind="primary"],
    .st-key-simulator_card button[kind="primary"] {
        min-height: 2.9rem;
        border: 1px solid color-mix(in srgb, CanvasText 12%, transparent);
        border-radius: 9px;
        color: #ffffff;
        font-weight: 700;
        transition: filter 140ms ease, transform 140ms ease;
    }
    .st-key-identifier_card button[kind="primary"] { background: #087f70 !important; background-image: none !important; }
    .st-key-simulator_card button[kind="primary"] { background: #2563eb !important; background-image: none !important; }
    .st-key-identifier_card button[kind="primary"]:hover,
    .st-key-simulator_card button[kind="primary"]:hover { filter: brightness(1.1); transform: translateY(-1px); }
    .st-key-identifier_card button[kind="primary"]:focus-visible,
    .st-key-simulator_card button[kind="primary"]:focus-visible { outline: 3px solid color-mix(in srgb, var(--card-accent) 48%, Canvas); outline-offset: 3px; }
    .home-footer { margin-top: 1.6rem; color: color-mix(in srgb, CanvasText 64%, Canvas); text-align: center; direction: ltr; font-size: .9rem; }
    .home-footer-label { margin-right: .4rem; font-weight: 650; }
    .distribution-list { display: inline-flex; flex-wrap: wrap; justify-content: center; gap: .45rem; margin: .35rem 0 0; padding: 0; list-style: none; }
    .distribution-list li { padding: .3rem .65rem; border: 1px solid color-mix(in srgb, CanvasText 12%, Canvas); border-radius: 999px; background: color-mix(in srgb, CanvasText 4%, Canvas); color: CanvasText; }
    .route-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 1rem; }
    @media (max-width: 700px) {
        .block-container { padding: 1.2rem 1rem 2rem; }
        .hero { padding: 1.3rem; }
        .hero h1 { font-size: 1.65rem; }
        body:has(.home-page) .block-container { padding: 1rem 1rem 1.5rem; }
        .home-topbar { margin-bottom: 1.4rem; }
        .home-welcome { padding: 1.6rem 1rem 1.75rem; }
        .home-welcome h1 { font-size: 1.65rem; }
        .home-card { min-height: 0; }
        .home-card p { min-height: 0; margin-bottom: 1rem; }
        .distribution-list { display: flex; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def section_heading(title: str, note: str | None = None) -> None:
    st.markdown(
        f'<div class="section-heading"><span class="section-mark"></span><h2>{title}</h2></div>',
        unsafe_allow_html=True,
    )
    if note:
        st.markdown(f'<p class="section-note">{note}</p>', unsafe_allow_html=True)


def metric_card(label: str, value: float) -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value:.4g}</div></div>',
        unsafe_allow_html=True,
    )


st.session_state.setdefault("page", "home")
current_page = st.session_state["page"]

if current_page == "home":
    st.markdown('<div class="home-page"></div>', unsafe_allow_html=True)
    st.markdown(
        '<header class="home-topbar"><span class="home-badge">Home</span>'
        '<span class="home-title">Probability Distribution Simulator</span></header>'
        '<section class="home-welcome"><h1>Explore Probability Distributions</h1>'
        '<p>Simulate, visualize, analyze, and identify probability distributions through an interactive interface.</p></section>',
        unsafe_allow_html=True,
    )
    simulator_column, identifier_column = st.columns(2, gap="small")
    with identifier_column:
        with st.container(key="identifier_card", border=True):
            st.markdown(
                '<div class="home-card"><div class="home-card-icon">🧠</div>'
                '<h2>Distribution Identifier</h2>'
                '<p>Identify distribution families using grouped MLE and Validation RMSE.</p></div>',
                unsafe_allow_html=True,
            )
            if st.button("Open Identifier  →", type="primary", key="open_identifier", width="stretch"):
                st.session_state["page"] = "identifier"
                st.rerun()
    with simulator_column:
        with st.container(key="simulator_card", border=True):
            st.markdown(
                '<div class="home-card"><div class="home-card-icon">📊</div>'
                '<h2>Distribution Simulator</h2>'
                '<p>Generate samples, explore PDF/PMF and CDF plots, and compare parameters.</p></div>',
                unsafe_allow_html=True,
            )
            if st.button("Open Simulator  →", type="primary", key="open_simulator", width="stretch"):
                st.session_state["page"] = "simulator"
                st.rerun()
    st.markdown(
        '<footer class="home-footer"><span class="home-footer-label">Supported distributions</span>'
        '<ul class="distribution-list"><li>Uniform</li><li>Normal</li><li>Exponential</li>'
        '<li>Poisson</li><li>Weibull</li></ul></footer>',
        unsafe_allow_html=True,
    )
    st.stop()

st.markdown(f'<div class="route-{current_page}"></div>', unsafe_allow_html=True)
route_column, title_column = st.columns([1, 5])
with route_column:
    if st.button("← Home", key="return_home"):
        st.session_state["page"] = "home"
        st.rerun()
with title_column:
    st.markdown(
        f'<div class="route-header"><strong>Probability Distribution {"Simulator" if current_page == "simulator" else "Identifier"}</strong></div>',
        unsafe_allow_html=True,
    )

with st.sidebar:
    st.markdown("### ⚙️ تنظیم شبیه‌سازی")
    st.caption("پارامترها را تنظیم کنید و نتیجه را بسازید.")
    name = st.selectbox(
        "توزیع احتمال",
        options=tuple(DISTRIBUTION_NAMES),
        format_func=lambda value: f"{value.title()} · {DISTRIBUTION_NAMES[value]}",
    )

    st.markdown("#### پارامترهای توزیع")
    if name == "uniform":
        first = st.number_input("کران پایین (a)", value=0.0, step=0.5, key="uniform_a")
        second = st.number_input("کران بالا (b)", value=10.0, step=0.5, key="uniform_b")
        parameters = {"a": first, "b": second}
    elif name == "normal":
        mean = st.number_input("میانگین (μ)", value=0.0, step=0.5, key="normal_mu")
        sigma = st.number_input("انحراف معیار (σ)", min_value=0.0001, value=1.0, step=0.25, key="normal_sigma")
        parameters = {"mu": mean, "sigma": sigma}
    elif name == "exponential":
        rate = st.number_input("نرخ (λ)", min_value=0.0001, value=1.0, step=0.25, key="exponential_rate")
        parameters = {"rate": rate}
    elif name == "poisson":
        rate = st.number_input("پارامتر (λ)", min_value=0.0001, value=4.0, step=0.5, key="poisson_rate")
        parameters = {"rate": rate}
    else:
        shape = st.number_input("پارامتر شکل (k)", min_value=0.0001, value=1.5, step=0.25, key="weibull_k")
        scale = st.number_input("پارامتر مقیاس (λ)", min_value=0.0001, value=2.0, step=0.5, key="weibull_scale")
        parameters = {"k": shape, "scale": scale}

    st.markdown("#### نمونه‌گیری")
    sample_count = st.slider("تعداد داده‌های تصادفی", min_value=100, max_value=100_000, value=1000, step=100)
    random_seed = st.number_input(
        "Random Seed", min_value=0, max_value=2**32 - 1, value=42, step=1,
        help="برای بازتولید دقیق همین نمونه‌ها، seed را ثابت نگه دارید.",
    )
    st.markdown("#### مقایسه")
    comparison_enabled = st.checkbox("نمایش پیکربندی دوم")
    comparison_parameters = None
    if comparison_enabled:
        if name == "uniform":
            second_a = st.number_input("کران پایین دوم", value=float(parameters["a"] + 2), step=0.5, key="compare_uniform_a")
            second_b = st.number_input("کران بالای دوم", value=float(parameters["b"] + 2), step=0.5, key="compare_uniform_b")
            comparison_parameters = {"a": second_a, "b": second_b}
        elif name == "normal":
            second_mu = st.number_input("میانگین دوم (μ)", value=float(parameters["mu"] + 3), step=0.5, key="compare_normal_mu")
            second_sigma = st.number_input("انحراف معیار دوم (σ)", min_value=0.0001, value=float(parameters["sigma"] * 1.5), step=0.25, key="compare_normal_sigma")
            comparison_parameters = {"mu": second_mu, "sigma": second_sigma}
        elif name in {"exponential", "poisson"}:
            second_rate = st.number_input("نرخ دوم (λ)", min_value=0.0001, value=float(parameters["rate"] * 1.5), step=0.25, key=f"compare_{name}_rate")
            comparison_parameters = {"rate": second_rate}
        else:
            second_k = st.number_input("پارامتر شکل دوم (k)", min_value=0.0001, value=float(parameters["k"] * 1.5), step=0.25, key="compare_weibull_k")
            second_scale = st.number_input("پارامتر مقیاس دوم (λ)", min_value=0.0001, value=float(parameters["scale"] * 1.5), step=0.5, key="compare_weibull_scale")
            comparison_parameters = {"k": second_k, "scale": second_scale}

if current_page == "simulator":
    if name == "uniform" and parameters["b"] <= parameters["a"]:
        st.error("کران بالا باید بزرگ‌تر از کران پایین باشد.")
        st.stop()

    signature = (name, tuple(sorted(parameters.items())), sample_count, int(random_seed))
    if st.session_state.get("sample_signature") != signature:
        try:
            st.session_state["samples"] = generate_samples(name, parameters, sample_count, int(random_seed))
            st.session_state["sample_signature"] = signature
        except (ValueError, KeyError) as error:
            st.error(str(error))
            st.stop()

    samples = st.session_state["samples"]
    theoretical_mean, theoretical_variance = theoretical_values(name, parameters)
    empirical = sample_statistics(samples)

    section_heading("نمای کلی آماری", f"{name.title()}  /  {sample_count:,} نمونه  /  Seed {int(random_seed)}")
    metric_values = (
        ("میانگین نظری · Mean", theoretical_mean),
        ("میانگین نمونه · Mean", empirical["mean"]),
        ("واریانس نظری · Variance", theoretical_variance),
        ("واریانس نمونه · Variance", empirical["variance"]),
        ("انحراف معیار نظری · Std. Dev.", theoretical_variance**0.5),
        ("انحراف معیار نمونه · Std. Dev.", empirical["std"]),
    )
    metric_columns = st.columns(3)
    for index, (label, value) in enumerate(metric_values):
        with metric_columns[index % 3]:
            metric_card(label, value)

    section_heading("توزیع و نمونه‌ها", "چگالی یا جرم احتمال نظری را در کنار داده‌های تولیدشده و CDF بررسی کنید.")
    plot_columns = st.columns(3)
    for column, figure in zip(plot_columns, build_results_figures(name, parameters, samples)):
        with column:
            try:
                st.pyplot(figure, use_container_width=True)
            finally:
                plt.close(figure)

    if comparison_enabled and comparison_parameters is not None:
        section_heading("مقایسهٔ پیکربندی‌ها", "اثر تغییر پارامترها بر شکل توزیع را در یک نمودار ببینید.")
        if name == "uniform" and comparison_parameters["b"] <= comparison_parameters["a"]:
            st.warning("برای پیکربندی دوم، کران بالا باید از کران پایین بزرگ‌تر باشد.")
        else:
            comparison_column = st.columns(3)[1]
            with comparison_column:
                comparison_figure = build_comparison_figure(name, parameters, comparison_parameters)
                try:
                    st.pyplot(comparison_figure, use_container_width=True)
                finally:
                    plt.close(comparison_figure)

    section_heading("تفسیر", "برداشت کوتاه از پارامترها و اختلاف برآورد نمونه با مقدار نظری.")
    for explanation in interpret_results(
        name,
        parameters,
        theoretical_mean,
        theoretical_variance,
        empirical["mean"],
        empirical["variance"],
        sample_count,
    ):
        st.markdown(f'<div class="insight">{explanation}</div>', unsafe_allow_html=True)

if current_page == "identifier":
    section_heading("تشخیص خودکار توزیع", "برازش فقط روی Training انجام می‌شود؛ انتخاب مدل با احتمال‌های Validation و بدون دسترسی به برچسب مولد انجام می‌گیرد.")
    control_columns = st.columns(2)
    with control_columns[0]:
        identification_count = st.slider("تعداد نمونهٔ آزمایش", 100, 100_000, 1000, 100, key="identification_count")
    with control_columns[1]:
        identification_seed = st.number_input("Seed آزمایش", 0, 2**32 - 2, 42, 1, key="identification_seed")

    experiment_signature = (identification_count, int(identification_seed))
    if st.session_state.get("identification_signature") != experiment_signature:
        with st.spinner("تولید نمونه و برازش پنج مدل..."):
            st.session_state["identification_result"] = run_random_experiment(
                identification_count, int(identification_seed)
            )
            st.session_state["identification_signature"] = experiment_signature
            st.session_state.pop("sample_study_signature", None)

    result = st.session_state["identification_result"]
    truth = result["truth"]
    best_name = result["best"]
    correctly_identified = best_name == truth["name"]
    result_columns = st.columns(3)
    result_columns[0].metric("مدل تشخیص‌داده‌شده", best_name.title())
    result_columns[1].metric("مدل واقعی (پس از تشخیص)", truth["name"].title())
    result_columns[2].metric("ارزیابی", "درست" if correctly_identified else "نادرست")

    ranked_rows = []
    for rank, candidate in enumerate(result["ranking"], start=1):
        model_result = result["results"][candidate]
        ranked_rows.append({
            "رتبه": rank,
            "مدل": candidate.title(),
            "Validation RMSE": model_result["rmse"],
            "پارامترهای MLE": ", ".join(f"{key}={value:.5g}" for key, value in model_result["parameters"].items()),
        })
    st.dataframe(ranked_rows, hide_index=True, use_container_width=True)
    st.caption(
        "پارامترها با MLE دادهٔ گروه‌بندی‌شده و فقط روی Training برازش می‌شوند. "
        "Validation RMSE = sqrt((1/K) Σᵢ (nᵢ/Nᵥ − pᵢ)²)، روی K دستهٔ مشترک (۵۰ بازهٔ هم‌عرض و دو دُم)؛ "
        "مرزها فقط از Training ساخته می‌شوند. احتمال پیوسته از اختلاف CDF و احتمال پواسون از جرم PMF در بازه به‌دست می‌آید. "
        "هر دو بردار احتمال روی کل پشتیبان و با مجموع یک مقایسه می‌شوند."
    )
    if result["exponential_weibull_close"]:
        exponential_rmse = result["results"]["exponential"]["rmse"]
        weibull_rmse = result["results"]["weibull"]["rmse"]
        st.info(
            "عملکرد نمایی و وایبل نزدیک است: اختلاف نسبی Validation RMSE برابر "
            f"{100 * result['exponential_weibull_relative_gap']:.2f}% است (آستانهٔ گزارش ۵%). "
            f"مقادیر دقیق: Exponential={exponential_rmse:.6g}، Weibull={weibull_rmse:.6g}. "
            "رتبه‌بندی عددی همچنان بر اساس RMSE حفظ شده و هیچ برنده‌ای تحمیل نمی‌شود."
        )
    st.caption(
        "در نمونهٔ کوچک، به‌ویژه ۱۰۰ مشاهده که تنها ۲۰ مورد برای Validation می‌ماند، "
        "برآورد احتمال دسته‌ها و رتبه‌بندی می‌تواند پرنوسان باشد."
    )

    valid_models = tuple(
        candidate for candidate in DISTRIBUTION_ORDER
        if result["results"][candidate]["parameters"]
    )
    selected_model = st.selectbox(
        "مدل برای نمایش برازش",
        valid_models,
        index=valid_models.index(best_name),
        format_func=lambda value: f"{value.title()} · {DISTRIBUTION_NAMES[value]}",
    )
    chart_parameters = result["results"][selected_model]["parameters"]
    chart_figure, chart_axis = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    chart_figure.set_facecolor("#ffffff")
    chart_axis.set_facecolor("#ffffff")
    chart_axis.tick_params(colors="#586779")
    for spine in chart_axis.spines.values():
        spine.set_color("#cbd5e1")
    if selected_model == "poisson":
        observed_values = result["validation_samples"].astype(int)
        integer_maximum = max(int(np.max(observed_values)), int(get_distribution("poisson", chart_parameters).ppf(0.999)))
        support = np.arange(0, integer_maximum + 1)
        chart_axis.hist(observed_values, bins=np.arange(-0.5, integer_maximum + 1.5), density=True,
                        color="#2dd4bf", alpha=0.55, label="فراوانی نسبی داده‌ها")
        chart_axis.plot(support, get_distribution("poisson", chart_parameters).pmf(support),
                        color="#60a5fa", marker="o", markersize=3, linewidth=2, label="PMF مدل برازش‌شده")
        chart_axis.set_ylabel("احتمال")
    else:
        values = result["validation_samples"]
        chart_axis.hist(values, bins=40, density=True, color="#2dd4bf", alpha=0.55, label="چگالی تجربی")
        lower, upper = np.quantile(values, [0.001, 0.999])
        x_values = np.linspace(float(lower), float(upper), 500)
        chart_axis.plot(x_values, get_distribution(selected_model, chart_parameters).pdf(x_values),
                        color="#60a5fa", linewidth=2.4, label="PDF مدل برازش‌شده")
        chart_axis.set_ylabel("چگالی")
    chart_axis.set_xlabel("مقدار")
    chart_axis.set_title(f"{selected_model.title()} · fitted MLE")
    chart_axis.grid(True, linestyle="--", linewidth=0.7, color="#cbd5e1", alpha=0.65)
    chart_axis.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#17212b")
    st.pyplot(chart_figure, use_container_width=True)
    plt.close(chart_figure)

    section_heading("تأثیر اندازهٔ نمونه", "همان توزیع و پارامترها حفظ می‌شوند؛ در دو حجم ۵۰۰ و ۲۰۰۰، RMSE روی Validation گزارش می‌شود.")
    study_signature = (experiment_signature, truth["name"], tuple(sorted(truth["parameters"].items())))
    if st.session_state.get("sample_study_signature") != study_signature:
        with st.spinner("اجرای مطالعه برای دو حجم نمونه..."):
            st.session_state["sample_study"] = run_sample_size_study(
                truth["name"], truth["parameters"], int(identification_seed)
            )
            st.session_state["sample_study_signature"] = study_signature
    study = st.session_state["sample_study"]
    study_rows = []
    for entry in study:
        study_rows.append({
            "تعداد نمونه": entry["sample_count"],
            "بهترین مدل": entry["best"].title(),
            "تشخیص درست": "بله" if entry["best"] == truth["name"] else "خیر",
            "Validation RMSE بهترین مدل": entry["results"][entry["best"]]["rmse"],
        })
    st.dataframe(study_rows, hide_index=True, use_container_width=True)
    study_figure, study_axis = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    study_figure.set_facecolor("#ffffff")
    study_axis.set_facecolor("#ffffff")
    study_axis.tick_params(colors="#586779")
    study_axis.xaxis.label.set_color("#17212b")
    study_axis.yaxis.label.set_color("#17212b")
    study_axis.title.set_color("#17212b")
    for candidate in DISTRIBUTION_ORDER:
        study_axis.plot(
            [entry["sample_count"] for entry in study],
            [entry["results"][candidate]["rmse"] for entry in study],
            marker="o", linewidth=2, label=candidate.title(),
        )
    study_axis.set_xscale("log")
    study_axis.set_xlabel("تعداد نمونه (مقیاس لگاریتمی)")
    study_axis.set_ylabel("Validation RMSE")
    study_axis.grid(True, linestyle="--", linewidth=0.7, color="#cbd5e1", alpha=0.65)
    study_axis.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#17212b", ncol=3)
    st.pyplot(study_figure, use_container_width=True)
    plt.close(study_figure)

    benchmark_signature = (BENCHMARK_SEEDS, BENCHMARK_SAMPLE_SIZES)
    if st.session_state.get("identification_benchmark_signature") != benchmark_signature:
        st.session_state.pop("identification_benchmark", None)
        st.session_state["identification_benchmark_signature"] = benchmark_signature
    benchmark_count = len(DISTRIBUTION_ORDER) * len(BENCHMARK_SEEDS) * len(BENCHMARK_SAMPLE_SIZES)
    section_heading(
        "ارزیابی چندآزمایشی",
        f"۵ توزیع × {len(BENCHMARK_SEEDS)} seed × {len(BENCHMARK_SAMPLE_SIZES)} حجم نمونه.",
    )
    if st.button(f"اجرای ارزیابی داخلی ({benchmark_count} آزمایش)", key="run_identification_benchmark"):
        with st.spinner("اجرای آزمایش‌ها برای هر پنج توزیع..."):
            st.session_state["identification_benchmark"] = benchmark_identification()
    if "identification_benchmark" in st.session_state:
        benchmark_rows = st.session_state["identification_benchmark"]
        accuracy_rows = []
        for candidate in DISTRIBUTION_ORDER:
            matching = [row for row in benchmark_rows if row["truth"] == candidate]
            correct_count = sum(row["correct"] for row in matching)
            accuracy_rows.append({
                "توزیع واقعی": candidate.title(),
                "تشخیص صحیح": f"{correct_count}/{len(matching)}",
                "دقت (%)": 100 * correct_count / len(matching),
                "میانگین RMSE مدل در همه آزمایش‌ها": np.mean([
                    row["results"][candidate]["rmse"] for row in benchmark_rows
                ]),
                "میانگین RMSE مدل مولد": np.mean([
                    row["results"][candidate]["rmse"] for row in matching
                ]),
            })
        total_correct = sum(row["correct"] for row in benchmark_rows)
        total_columns = st.columns(3)
        total_columns[0].metric("کل آزمایش‌ها", f"{len(benchmark_rows):,}")
        total_columns[1].metric("تشخیص صحیح", f"{total_correct}/{len(benchmark_rows)}")
        total_columns[2].metric("دقت", f"{100 * total_correct / len(benchmark_rows):.1f}%")
        st.dataframe(accuracy_rows, hide_index=True, use_container_width=True)
        detail_rows = [{
            "توزیع واقعی": row["truth"].title(),
            "Seed": row["seed"],
            "حجم نمونه": row["sample_count"],
            "مدل منتخب": row["best"].title(),
            "درست؟": "بله" if row["correct"] else "خیر",
            "Validation RMSE": row["results"][row["best"]]["rmse"],
        } for row in benchmark_rows]
        st.dataframe(detail_rows, hide_index=True, use_container_width=True)
        st.caption(
            "Seed جداسازی برابر Seed ردیف است؛ seed تولید برابر Seed + حجم نمونه است. "
            "در ۱۰۰ نمونه، ۲۰ مشاهدهٔ Validation محدودیت مهمی برای پایداری برآوردهاست."
        )
