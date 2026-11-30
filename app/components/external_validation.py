
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "data/results"
REFERENCE_DIR = ROOT / "data/reference"

DATA_PATH = RESULTS_DIR / "external_validation.csv"
SUMMARY_PATH = RESULTS_DIR / "external_validation_summary.csv"
REFERENCE_PATH = REFERENCE_DIR / "aral_reference_areas.csv"

SOURCE_URL = (
    "https://www.cawater-info.net/aral/data/pdf/"
    "aral_1986-2006_en.pdf"
)

COLORS = {
    "Random Forest": "#3978C5",
    "NDVI": "#26966D",
    "CAWater-Info": "#E67E22"
}

METHODS = ["Random Forest", "NDVI"]


@st.cache_data
def load_validation():
    return pd.read_csv(DATA_PATH).sort_values(
        ["year", "method"]
    )


@st.cache_data
def load_summary():
    return pd.read_csv(SUMMARY_PATH)


@st.cache_data
def load_reference():
    return pd.read_csv(REFERENCE_PATH).sort_values("year")


def format_area(value):
    return f"{value:,.2f}".replace(",", " ") + " км²"


def render_overview(df, summary):
    rf = summary.loc[
        summary["method"] == "Random Forest"
    ].iloc[0]

    ndvi = summary.loc[
        summary["method"] == "NDVI"
    ].iloc[0]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Исторические наблюдения",
        df["year"].nunique()
    )

    col2.metric(
        "Внешние источники",
        df["source"].nunique()
    )

    col3.metric(
        "MAPE Random Forest",
        f"{rf['mape_percent']:.2f}%"
    )

    col4.metric(
        "MAPE NDVI",
        f"{ndvi['mape_percent']:.2f}%"
    )


def render_reference_data():
    st.subheader("Исходные данные внешнего источника")

    st.markdown(
        "Для внешнего сопоставления используются "
        "опубликованные характеристики Аральского моря "
        "из информационной базы CAWater-Info. "
        "Общая площадь определяется суммированием "
        "площадей Большого и Северного Арала."
    )

    if REFERENCE_PATH.exists():
        reference = load_reference()

        table = reference.rename(columns={
            "year": "Год",
            "south_aral_km2": "Большой Арал, км²",
            "north_aral_km2": "Северный Арал, км²",
            "reference_area_km2": "Общая площадь, км²",
            "source": "Источник"
        })

        st.dataframe(
            table,
            hide_index=True,
            width="stretch"
        )

    st.markdown(
        f"**Источник:** [CAWater-Info — характеристики "
        f"Аральского моря за 1986–2006 гг.]({SOURCE_URL})"
    )

    st.caption(
        "Опубликованные значения используются как "
        "внешний ориентир. Полная сезонная и территориальная "
        "сопоставимость наблюдений не установлена."
    )


def render_area_comparison(df):
    st.subheader("Сравнение с опубликованными площадями")

    fig = go.Figure()

    reference = df.drop_duplicates(
        subset="year"
    ).sort_values("year")

    fig.add_trace(
        go.Scatter(
            x=reference["year"],
            y=reference["reference_area_km2"],
            mode="lines+markers",
            name="CAWater-Info",
            line=dict(
                color=COLORS["CAWater-Info"],
                width=3,
                dash="dash"
            ),
            marker=dict(
                size=10,
                symbol="diamond"
            ),
            hovertemplate=(
                "%{y:,.2f} км²<extra></extra>"
            )
        )
    )

    for method in METHODS:
        group = df.loc[
            df["method"] == method
        ].sort_values("year")

        fig.add_trace(
            go.Scatter(
                x=group["year"],
                y=group["estimated_area_km2"],
                mode="lines+markers",
                name=method,
                line=dict(
                    color=COLORS[method],
                    width=3
                ),
                marker=dict(size=8),
                hovertemplate=(
                    "%{y:,.2f} км²<extra></extra>"
                )
            )
        )

    fig.update_layout(
        height=450,
        xaxis_title="Год",
        yaxis_title="Площадь воды, км²",
        hovermode="x unified",
        legend_title=None,
        xaxis=dict(
            tickmode="array",
            tickvals=reference["year"].tolist()
        ),
        yaxis=dict(rangemode="tozero")
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="external_area_comparison"
    )

    st.caption(
        "График отражает согласованность динамики "
        "площади водной поверхности по результатам "
        "моделирования и опубликованным данным."
    )


def render_relative_errors(df):
    st.subheader("Относительные отклонения площади")

    fig = go.Figure()

    for method in METHODS:
        group = df.loc[
            df["method"] == method
        ].sort_values("year")

        fig.add_trace(
            go.Bar(
                x=group["year"],
                y=group["difference_percent"],
                name=method,
                marker_color=COLORS[method],
                text=[
                    f"{value:+.2f}%"
                    for value in group["difference_percent"]
                ],
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "Отклонение: %{y:+.2f}%"
                    "<extra></extra>"
                )
            )
        )

    fig.add_hline(
        y=0,
        line_color="#777777",
        line_width=1
    )

    fig.update_layout(
        barmode="group",
        height=450,
        xaxis_title="Год",
        yaxis_title="Отклонение, %",
        hovermode="x unified",
        legend_title=None,
        xaxis=dict(
            tickmode="array",
            tickvals=sorted(
                df["year"].unique().tolist()
            )
        ),
        yaxis=dict(
            range=[
                min(
                    -5,
                    df["difference_percent"].min() - 3
                ),
                max(
                    5,
                    df["difference_percent"].max() + 4
                )
            ]
        )
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="external_relative_errors"
    )

    st.caption(
        "Положительное отклонение означает превышение "
        "опубликованной площади, отрицательное — "
        "получение меньшей оценки площади."
    )


def render_absolute_errors(df):
    st.subheader("Абсолютные отклонения площади")

    fig = go.Figure()

    for method in METHODS:
        group = df.loc[
            df["method"] == method
        ].sort_values("year")

        fig.add_trace(
            go.Bar(
                x=group["year"],
                y=group["absolute_difference_km2"],
                name=method,
                marker_color=COLORS[method],
                text=[
                    f"{value:,.0f}"
                    for value in group[
                        "absolute_difference_km2"
                    ]
                ],
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "Отклонение: %{y:,.2f} км²"
                    "<extra></extra>"
                )
            )
        )

    fig.update_layout(
        barmode="group",
        height=420,
        xaxis_title="Год",
        yaxis_title="Абсолютное отклонение, км²",
        hovermode="x unified",
        legend_title=None,
        xaxis=dict(
            tickmode="array",
            tickvals=sorted(
                df["year"].unique().tolist()
            )
        ),
        yaxis=dict(
            range=[
                0,
                max(
                    1,
                    df["absolute_difference_km2"].max()
                    * 1.2
                )
            ]
        )
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="external_absolute_errors"
    )


def render_statistical_metrics(summary):
    st.subheader("Статистическая оценка отклонений")

    rf = summary.loc[
        summary["method"] == "Random Forest"
    ].iloc[0]

    ndvi = summary.loc[
        summary["method"] == "NDVI"
    ].iloc[0]

    left, right = st.columns(2)

    with left:
        st.markdown("#### Random Forest")

        col1, col2 = st.columns(2)

        col1.metric(
            "MAE",
            format_area(rf["mae_km2"])
        )

        col2.metric(
            "RMSE",
            format_area(rf["rmse_km2"])
        )

        col3, col4 = st.columns(2)

        col3.metric(
            "MAPE",
            f"{rf['mape_percent']:.2f}%"
        )

        col4.metric(
            "Корреляция Пирсона",
            f"{rf['pearson_correlation']:.4f}"
        )

    with right:
        st.markdown("#### NDVI")

        col1, col2 = st.columns(2)

        col1.metric(
            "MAE",
            format_area(ndvi["mae_km2"])
        )

        col2.metric(
            "RMSE",
            format_area(ndvi["rmse_km2"])
        )

        col3, col4 = st.columns(2)

        col3.metric(
            "MAPE",
            f"{ndvi['mape_percent']:.2f}%"
        )

        col4.metric(
            "Корреляция Пирсона",
            f"{ndvi['pearson_correlation']:.4f}"
        )

    fig = go.Figure()

    for method in METHODS:
        row = summary.loc[
            summary["method"] == method
        ].iloc[0]

        fig.add_trace(
            go.Bar(
                x=["MAE", "RMSE"],
                y=[
                    row["mae_km2"],
                    row["rmse_km2"]
                ],
                name=method,
                marker_color=COLORS[method],
                text=[
                    f"{row['mae_km2']:.2f}",
                    f"{row['rmse_km2']:.2f}"
                ],
                textposition="outside",
                cliponaxis=False
            )
        )

    fig.update_layout(
        barmode="group",
        height=380,
        yaxis_title="Отклонение, км²",
        legend_title=None,
        yaxis=dict(
            range=[
                0,
                max(
                    1,
                    summary["rmse_km2"].max() * 1.2
                )
            ]
        )
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="external_statistical_metrics"
    )

    table = summary.rename(columns={
        "method": "Метод",
        "observations": "Наблюдения",
        "mae_km2": "MAE, км²",
        "rmse_km2": "RMSE, км²",
        "mape_percent": "MAPE, %",
        "bias_km2": "Bias, км²",
        "max_absolute_difference_percent":
            "Максимальное отклонение, %",
        "pearson_correlation": "Корреляция Пирсона"
    })

    st.dataframe(
        table.round(4),
        hide_index=True,
        width="stretch"
    )


def render_validation_table(df, summary):
    st.subheader("Подробные результаты внешней проверки")

    method = st.selectbox(
        "Отображаемые результаты",
        ["Все методы", "Random Forest", "NDVI"],
        key="external_validation_filter"
    )

    if method == "Все методы":
        filtered = df.copy()
    else:
        filtered = df.loc[
            df["method"] == method
        ].copy()

    table = filtered.rename(columns={
        "year": "Год",
        "method": "Метод",
        "reference_area_km2": "Источник, км²",
        "estimated_area_km2": "Модель, км²",
        "difference_km2": "Разница, км²",
        "absolute_difference_km2":
            "Абсолютная разница, км²",
        "difference_percent": "Отклонение, %",
        "absolute_difference_percent":
            "Абсолютное отклонение, %",
        "source": "Источник данных"
    })

    st.dataframe(
        table.round(4),
        hide_index=True,
        width="stretch"
    )

    left, right = st.columns(2)

    with left:
        st.download_button(
            label="Скачать результаты проверки (CSV)",
            data=filtered.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="external_validation.csv",
            mime="text/csv",
            key="download_external_validation"
        )

    with right:
        st.download_button(
            label="Скачать сводную статистику (CSV)",
            data=summary.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="external_validation_summary.csv",
            mime="text/csv",
            key="download_external_summary"
        )


def render_summary(df, summary):
    st.subheader("Основные результаты внешней проверки")

    best = summary.loc[
        summary["mape_percent"].idxmin()
    ]

    worst = summary.loc[
        summary["mape_percent"].idxmax()
    ]

    max_error = df.loc[
        df["absolute_difference_percent"].idxmax()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Минимальный MAPE",
        f"{best['mape_percent']:.2f}%"
    )

    col2.metric(
        "Максимальный MAPE",
        f"{worst['mape_percent']:.2f}%"
    )

    col3.metric(
        "Наибольшее отклонение",
        f"{max_error['absolute_difference_percent']:.2f}%"
    )

    st.markdown(
        f"Наименьшее среднее абсолютное относительное "
        f"отклонение демонстрирует метод "
        f"**{best['method']}** — "
        f"**{best['mape_percent']:.2f}%**."
    )

    if best["mape_percent"] > 0:
        ratio = (
            worst["mape_percent"]
            / best["mape_percent"]
        )

        st.markdown(
            f"Среднее относительное отклонение метода "
            f"{worst['method']} превышает соответствующее "
            f"значение метода {best['method']} "
            f"в {ratio:.2f} раза."
        )

    st.markdown(
        f"Наибольшее абсолютное относительное отклонение "
        f"зафиксировано для метода {max_error['method']} "
        f"в {int(max_error['year'])} году и составляет "
        f"{max_error['absolute_difference_percent']:.2f}%."
    )

    ndvi = df.loc[df["method"] == "NDVI"]

    if (ndvi["difference_percent"] > 0).all():
        st.markdown(
            "Метод NDVI во всех рассмотренных наблюдениях "
            "даёт более высокие оценки площади водной "
            "поверхности относительно опубликованных "
            "значений."
        )

    st.success(
        f"По результатам сопоставления с внешним "
        f"источником метод {best['method']} демонстрирует "
        "наибольшую согласованность оценок площади "
        "для рассмотренных исторических наблюдений."
    )

    st.info(
        "Высокая корреляция отражает согласованность "
        "динамики изменения площади, но сама по себе "
        "не свидетельствует о малой величине отклонений."
    )

    st.warning(
        "Внешняя проверка ограничена пятью историческими "
        "наблюдениями из одного источника. Различия "
        "в сезонах наблюдения, границах исследуемой "
        "территории и методах определения площади "
        "могут влиять на результаты. Полученные выводы "
        "нельзя автоматически распространять на весь "
        "период 1987–2025 гг."
    )


def render_methodology():
    with st.expander("Методика внешней верификации"):
        st.markdown(
            "Внешняя верификация выполняется путём "
            "сопоставления модельных оценок площади "
            "водной поверхности с опубликованными "
            "значениями за совпадающие годы."
        )

        st.markdown("**Абсолютное отклонение**")

        st.latex(
            r"\Delta S_i = S_i - S_i^{ref}"
        )

        st.markdown("**Относительное отклонение**")

        st.latex(
            r"\delta_i = "
            r"\frac{S_i-S_i^{ref}}{S_i^{ref}}"
            r"\cdot 100\%"
        )

        st.markdown("**MAE**")

        st.latex(
            r"MAE = \frac{1}{n}"
            r"\sum_{i=1}^{n}|S_i-S_i^{ref}|"
        )

        st.markdown("**RMSE**")

        st.latex(
            r"RMSE = \sqrt{\frac{1}{n}"
            r"\sum_{i=1}^{n}(S_i-S_i^{ref})^2}"
        )

        st.markdown("**MAPE**")

        st.latex(
            r"MAPE = \frac{100\%}{n}"
            r"\sum_{i=1}^{n}"
            r"\left|\frac{S_i-S_i^{ref}}"
            r"{S_i^{ref}}\right|"
        )

        st.markdown("**Систематическое отклонение (Bias)**")

        st.latex(
            r"Bias = \frac{1}{n}"
            r"\sum_{i=1}^{n}(S_i-S_i^{ref})"
        )

        st.markdown(
            "где S — модельная оценка площади, "
            "Sref — опубликованная площадь, "
            "n — количество сопоставляемых наблюдений."
        )

        st.markdown(
            "Дополнительно рассчитывается коэффициент "
            "корреляции Пирсона между модельным и "
            "опубликованным рядами площадей."
        )

        st.caption(
            "Статистические показатели характеризуют "
            "согласованность с внешним источником, "
            "а не абсолютную точность классификации."
        )


def render_external_validation():
    st.header("Внешняя верификация результатов")

    st.markdown(
        "Сопоставление результатов определения площади "
        "водной поверхности Аральского моря с "
        "опубликованными историческими данными."
    )

    if not DATA_PATH.exists() or not SUMMARY_PATH.exists():
        st.warning(
            "Результаты внешней верификации не найдены."
        )
        return

    df = load_validation()
    summary = load_summary()

    if df.empty or summary.empty:
        st.warning(
            "Таблицы внешней верификации пусты."
        )
        return

    render_overview(df, summary)

    st.divider()

    render_reference_data()

    st.divider()

    render_area_comparison(df)
    render_relative_errors(df)
    render_absolute_errors(df)

    st.divider()

    render_statistical_metrics(summary)
    render_validation_table(df, summary)

    st.divider()

    render_summary(df, summary)
    render_methodology()
