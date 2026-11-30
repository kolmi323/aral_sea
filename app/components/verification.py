from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "data/results"

DATA_PATH = RESULTS_DIR / "raster_area_verification.csv"
SUMMARY_PATH = RESULTS_DIR / "raster_verification_summary.csv"

COLORS = {
    "Random Forest": "#3978C5",
    "NDVI": "#26966D"
}


@st.cache_data
def load_verification_data():
    return pd.read_csv(DATA_PATH).sort_values(
        ["year", "method"]
    )


@st.cache_data
def load_verification_summary():
    return pd.read_csv(SUMMARY_PATH)


def render_verification_metrics(df, summary):
    rf = summary.loc[
        summary["method"] == "Random Forest"
    ].iloc[0]

    ndvi = summary.loc[
        summary["method"] == "NDVI"
    ].iloc[0]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Проверено растров",
        len(df)
    )

    col2.metric(
        "Исторические срезы",
        df["year"].nunique()
    )

    col3.metric(
        "Среднее отклонение RF",
        f"{rf['mean_absolute_difference_percent']:.2f}%"
    )

    col4.metric(
        "Среднее отклонение NDVI",
        f"{ndvi['mean_absolute_difference_percent']:.2f}%"
    )


def render_area_comparison(df):
    st.subheader(
        "Сравнение площадей GEE и GeoTIFF"
    )

    method = st.radio(
        "Метод классификации",
        ["Random Forest", "NDVI"],
        horizontal=True,
        key="verification_method"
    )

    selected = df.loc[
        df["method"] == method
    ].sort_values("year")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=selected["year"],
            y=selected["gee_area_km2"],
            mode="lines+markers",
            name="Google Earth Engine",
            line=dict(
                color=COLORS[method],
                width=3
            ),
            marker=dict(size=9)
        )
    )

    fig.add_trace(
        go.Scatter(
            x=selected["year"],
            y=selected["raster_area_km2"],
            mode="lines+markers",
            name="GeoTIFF",
            line=dict(
                color="#E67E22",
                width=2,
                dash="dash"
            ),
            marker=dict(
                size=8,
                symbol="diamond-open"
            )
        )
    )

    fig.update_layout(
        height=420,
        xaxis_title="Год",
        yaxis_title="Площадь воды, км²",
        hovermode="x unified",
        legend_title=None,
        xaxis=dict(
            tickmode="array",
            tickvals=selected["year"].tolist()
        )
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.caption(
        "Близкое расположение линий свидетельствует "
        "о согласованности расчётов Google Earth Engine "
        "и площадей, полученных по экспортированным растрам."
    )


def render_difference_chart(df):
    st.subheader(
        "Абсолютные относительные отклонения"
    )

    fig = px.bar(
        df,
        x="year",
        y="absolute_difference_percent",
        color="method",
        barmode="group",
        color_discrete_map=COLORS,
        text="absolute_difference_percent",
        labels={
            "year": "Год",
            "absolute_difference_percent": "Отклонение, %",
            "method": "Метод"
        }
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside",
        cliponaxis=False
    )

    fig.update_layout(
        height=430,
        legend_title=None,
        hovermode="x unified",
        yaxis=dict(
            range=[
                0,
                df["absolute_difference_percent"].max()
                * 1.25
            ]
        ),
        xaxis=dict(
            tickmode="array",
            tickvals=sorted(
                df["year"].unique().tolist()
            )
        )
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


def render_signed_difference(df):
    st.subheader(
        "Направление отклонений площади"
    )

    fig = px.bar(
        df,
        x="year",
        y="difference_km2",
        color="method",
        barmode="group",
        color_discrete_map=COLORS,
        labels={
            "year": "Год",
            "difference_km2": "Разница, км²",
            "method": "Метод"
        }
    )

    fig.add_hline(
        y=0,
        line_color="#808080",
        line_width=1
    )

    fig.update_layout(
        height=400,
        legend_title=None,
        hovermode="x unified",
        xaxis=dict(
            tickmode="array",
            tickvals=sorted(
                df["year"].unique().tolist()
            )
        )
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.caption(
        "Положительное значение означает, что площадь "
        "по GeoTIFF превышает исходную оценку GEE. "
        "Отрицательное значение означает обратное."
    )


def render_summary_table(summary):
    st.subheader(
        "Сводные результаты верификации"
    )

    table = summary.rename(columns={
        "method": "Метод",
        "observations": "Количество растров",
        "mean_absolute_difference_percent":
            "Среднее отклонение, %",
        "max_absolute_difference_percent":
            "Максимальное отклонение, %",
        "mean_absolute_difference_km2":
            "Среднее отклонение, км²"
    })

    st.dataframe(
        table.round(4),
        hide_index=True,
        width="stretch"
    )


def render_verification_table(df):
    st.subheader(
        "Подробные результаты проверки"
    )

    method_filter = st.selectbox(
        "Отображаемые результаты",
        ["Все методы", "Random Forest", "NDVI"],
        key="verification_table_filter"
    )

    if method_filter == "Все методы":
        selected = df.copy()
    else:
        selected = df.loc[
            df["method"] == method_filter
        ].copy()

    table = selected.rename(columns={
        "year": "Год",
        "method": "Метод",
        "gee_area_km2": "Площадь GEE, км²",
        "raster_area_km2": "Площадь GeoTIFF, км²",
        "difference_km2": "Разница, км²",
        "difference_percent": "Отклонение, %",
        "absolute_difference_percent":
            "Абсолютное отклонение, %"
    })

    st.dataframe(
        table.round(4),
        hide_index=True,
        width="stretch"
    )

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            label="Скачать подробные результаты (CSV)",
            data=selected.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="raster_area_verification.csv",
            mime="text/csv",
            key="download_verification"
        )

    with col2:
        st.download_button(
            label="Скачать сводную статистику (CSV)",
            data=SUMMARY_PATH.read_bytes(),
            file_name="raster_verification_summary.csv",
            mime="text/csv",
            key="download_verification_summary"
        )


def render_verification_conclusions(df, summary):
    st.subheader(
        "Основные результаты проверки"
    )

    rf = summary.loc[
        summary["method"] == "Random Forest"
    ].iloc[0]

    ndvi = summary.loc[
        summary["method"] == "NDVI"
    ].iloc[0]

    max_row = df.loc[
        df["absolute_difference_percent"].idxmax()
    ]

    col1, col2 = st.columns(2)

    col1.metric(
        "Максимальное отклонение RF",
        f"{rf['max_absolute_difference_percent']:.2f}%"
    )

    col2.metric(
        "Максимальное отклонение NDVI",
        f"{ndvi['max_absolute_difference_percent']:.2f}%"
    )

    st.markdown(
        f"В результате проверки установлено, что "
        f"среднее абсолютное относительное отклонение "
        f"для метода Random Forest составляет "
        f"{rf['mean_absolute_difference_percent']:.4f}%, "
        f"а для метода NDVI — "
        f"{ndvi['mean_absolute_difference_percent']:.4f}%."
    )

    st.markdown(
        f"Наибольшее отклонение зафиксировано "
        f"для метода {max_row['method']} "
        f"в {int(max_row['year'])} году "
        f"и составляет "
        f"{max_row['absolute_difference_percent']:.4f}%."
    )

    st.markdown(
        "Наблюдаемые различия могут быть обусловлены "
        "пространственным разрешением растров, "
        "перепроецированием и особенностями "
        "дискретизации границ водной поверхности."
    )

    st.success(
        "Полученные результаты свидетельствуют "
        "о высокой внутренней согласованности "
        "численных оценок площади и экспортированных "
        "спутниковых карт."
    )

    st.warning(
        "Внутренняя верификация не является независимой "
        "оценкой точности определения водной поверхности. "
        "Для внешней проверки необходимо сопоставление "
        "с независимыми наблюдениями и научными источниками."
    )


def render_verification_methodology():
    with st.expander(
        "Методика верификации результатов"
    ):
        st.markdown(
            "Внутренняя верификация основана на сравнении "
            "исходных оценок площади водной поверхности, "
            "полученных в Google Earth Engine, "
            "с результатами независимого расчёта "
            "площади по экспортированным GeoTIFF."
        )

        st.markdown(
            "Для расчёта площади растры переводятся "
            "в равновеликую систему координат EPSG:6933 "
            "с использованием метода ближайшего соседа."
        )

        st.latex(
            r"S_{raster} = \frac{N_w \cdot A_p}{10^6}"
        )

        st.markdown(
            "где Nw — количество водных пикселей, "
            "Ap — площадь одного пикселя в квадратных метрах."
        )

        st.markdown(
            "**Абсолютная разница площадей:**"
        )

        st.latex(
            r"\Delta S = S_{raster} - S_{GEE}"
        )

        st.markdown(
            "**Относительное отклонение:**"
        )

        st.latex(
            r"\delta = "
            r"\frac{S_{raster}-S_{GEE}}{S_{GEE}}"
            r"\cdot 100\%"
        )

        st.markdown(
            "**Среднее абсолютное относительное отклонение:**"
        )

        st.latex(
            r"MARE = \frac{1}{n}"
            r"\sum_{i=1}^{n}|\delta_i|"
        )

        st.caption(
            "При расчётах исключаются пиксели NoData. "
            "Исходные спутниковые карты экспортированы "
            "с заданным разрешением 120 м в EPSG:3857."
        )


def render_verification():
    st.header(
        "Верификация результатов"
    )

    st.markdown(
        "Проверка внутренней согласованности результатов "
        "расчёта площади водной поверхности Аральского моря "
        "по данным Google Earth Engine и экспортированным "
        "геопривязанным растрам GeoTIFF."
    )

    if not DATA_PATH.exists() or not SUMMARY_PATH.exists():
        st.warning(
            "Файлы результатов верификации не найдены."
        )
        return

    df = load_verification_data()
    summary = load_verification_summary()

    if df.empty or summary.empty:
        st.warning(
            "Результаты верификации отсутствуют."
        )
        return

    render_verification_metrics(df, summary)

    st.divider()

    render_area_comparison(df)
    render_difference_chart(df)
    render_signed_difference(df)

    st.divider()

    render_summary_table(summary)
    render_verification_table(df)

    st.divider()

    render_verification_conclusions(df, summary)
    render_verification_methodology()