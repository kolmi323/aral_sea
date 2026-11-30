
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components.spatial_analysis import render_spatial_analysis
from components.rf_validation import render_rf_validation


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "data/results"

DATA_PATH = RESULTS_DIR / "methods_area_comparison.csv"
METRICS_PATH = RESULTS_DIR / "method_comparison_2025.json"

COLORS = {
    "Random Forest": "#3978C5",
    "NDVI": "#26966D"
}


@st.cache_data
def load_comparison():
    return pd.read_csv(DATA_PATH).sort_values("year")


@st.cache_data
def load_metrics():
    with METRICS_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def render_accuracy_metrics(data):
    st.subheader("Оценка качества классификации")

    st.caption(
        f"Год валидации: {data['year']}. "
        f"Количество контрольных образцов: "
        f"{data['total_samples']}. "
        f"Порог NDVI: {data['ndvi_threshold']}."
    )

    methods = {
        "Random Forest": data["methods"]["random_forest"],
        "NDVI": data["methods"]["ndvi"]
    }

    left, right = st.columns(2)

    for container, (name, metrics) in zip(
        [left, right], methods.items()
    ):
        with container:
            st.markdown(f"#### {name}")

            col1, col2 = st.columns(2)

            col1.metric(
                "Accuracy",
                f"{metrics['accuracy']:.2%}"
            )

            col2.metric(
                "Precision",
                f"{metrics['precision']:.2%}"
            )

            col1.metric(
                "Recall",
                f"{metrics['recall']:.2%}"
            )

            col2.metric(
                "F1-score",
                f"{metrics['f1']:.2%}"
            )

    rows = []

    for name, metrics in methods.items():
        for key, label in [
            ("accuracy", "Accuracy"),
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1", "F1-score")
        ]:
            rows.append({
                "Метод": name,
                "Метрика": label,
                "Значение": metrics[key] * 100
            })

    fig = px.bar(
        pd.DataFrame(rows),
        x="Метрика",
        y="Значение",
        color="Метод",
        barmode="group",
        text_auto=".2f",
        color_discrete_map=COLORS
    )

    fig.update_layout(
        height=400,
        yaxis_title="Значение, %",
        yaxis_range=[0, 108],
        xaxis_title=None,
        legend_title=None
    )

    st.plotly_chart(fig, width="stretch")

    with st.expander("Описание метрик качества"):
        st.markdown("""
- **Accuracy** — доля правильно классифицированных образцов.
- **Precision** — доля действительных водных образцов среди образцов, классифицированных как вода.
- **Recall** — доля обнаруженных водных образцов среди всех действительных водных образцов.
- **F1-score** — гармоническое среднее Precision и Recall.
        """)

    st.subheader("Матрицы ошибок")

    left, right = st.columns(2)

    for container, (name, metrics) in zip(
        [left, right], methods.items()
    ):
        with container:
            fig = px.imshow(
                metrics["confusion_matrix"],
                x=["Не вода", "Вода"],
                y=["Не вода", "Вода"],
                text_auto=True,
                color_continuous_scale="Blues",
                zmin=0,
                zmax=300,
                aspect="equal",
                labels={
                    "x": "Предсказанный класс",
                    "y": "Фактический класс",
                    "color": "Образцы"
                }
            )

            fig.update_layout(
                title=name,
                height=350,
                coloraxis_showscale=False
            )

            st.plotly_chart(fig, width="stretch")

    st.info(
        "Оба метода демонстрируют высокое качество "
        "бинарной классификации на контрольной выборке "
        "2025 года. Random Forest имеет более высокие "
        "Accuracy, Precision и F1-score, а NDVI — Recall."
    )

    st.caption(
        "Результаты валидации за 2025 год не гарантируют "
        "аналогичную точность для всех исторических периодов."
    )


def render_area_comparison(df):
    st.subheader("Динамика площади водной поверхности")

    fig = go.Figure()

    for column, name in [
        ("rf_area_km2", "Random Forest"),
        ("ndvi_area_km2", "NDVI")
    ]:
        fig.add_trace(
            go.Scatter(
                x=df["year"],
                y=df[column],
                mode="lines+markers",
                name=name,
                line=dict(
                    color=COLORS[name],
                    width=3
                )
            )
        )

    fig.update_layout(
        xaxis_title="Год",
        yaxis_title="Площадь воды, км²",
        hovermode="x unified",
        height=450
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("Расхождения между методами")

    difference = df.copy()

    difference["direction"] = difference[
        "difference_percent"
    ].apply(
        lambda value: "NDVI выше"
        if value >= 0 else "Random Forest выше"
    )

    fig = px.bar(
        difference,
        x="year",
        y="difference_percent",
        color="direction",
        text_auto=".2f",
        color_discrete_map={
            "NDVI выше": COLORS["NDVI"],
            "Random Forest выше": COLORS["Random Forest"]
        }
    )

    fig.update_layout(
        xaxis_title="Год",
        yaxis_title="Расхождение, %",
        height=400,
        legend_title=None
    )

    fig.add_hline(y=0)

    st.plotly_chart(fig, width="stretch")

    max_difference = df.loc[
        df["difference_percent"].abs().idxmax()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Среднее абсолютное расхождение",
        f"{df['difference_percent'].abs().mean():.2f}%"
    )

    col2.metric(
        "Максимальное расхождение",
        f"{abs(max_difference['difference_percent']):.2f}%"
    )

    col3.metric(
        "Год максимального расхождения",
        int(max_difference["year"])
    )

    st.dataframe(
        df.rename(
            columns={
                "year": "Год",
                "rf_area_km2": "Random Forest, км²",
                "ndvi_area_km2": "NDVI, км²",
                "difference_percent": "Разница, %"
            }
        ),
        hide_index=True,
        width="stretch"
    )

    st.warning(
        f"Наибольшее расхождение наблюдается в "
        f"{int(max_difference['year'])} году. "
        "Это указывает на необходимость осторожной "
        "интерпретации исторических оценок площади."
    )

    st.download_button(
        label="Скачать результаты сравнения (CSV)",
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name="methods_comparison.csv",
        mime="text/csv"
    )



def render_method_comparison():
    st.header("Сравнение методов NDVI и Random Forest")

    st.markdown(
        "Сравнительный анализ результатов определения "
        "водной поверхности по спутниковым данным Landsat."
    )

    binary, multiclass, spatial = st.tabs([
        "Бинарная классификация и площади",
        "Трёхклассовая классификация",
        "Пространственный анализ"
    ])

    with binary:
        if METRICS_PATH.exists():
            render_accuracy_metrics(load_metrics())
        else:
            st.warning(
                "Результаты оценки точности не найдены."
            )

        st.divider()

        if DATA_PATH.exists():
            render_area_comparison(load_comparison())
        else:
            st.warning(
                "Исторические данные сравнения не найдены."
            )

    with multiclass:
        render_rf_validation()

    with spatial:
        render_spatial_analysis()
