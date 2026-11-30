
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "data/results"

COLORS = {
    "Random Forest": "#3978C5",
    "NDVI": "#26966D"
}

INDICATORS = {
    "mean_temp_c": "Среднегодовая температура",
    "summer_temp_c": "Летняя температура",
    "precipitation_mm": "Годовая сумма осадков"
}

FILES = {
    "area": "aral_area_history.csv",
    "comparison": "methods_area_comparison.csv",
    "spatial": "disagreement/disagreement_statistics.csv",
    "trends": "climate_trends.csv",
    "correlations": "climate_correlations.csv",
    "internal": "raster_verification_summary.csv",
    "external": "external_validation_summary.csv",
    "metrics": "method_comparison_2025.json",
    "climate": "climate_summary.json",
    "multiclass": "historical_rf_metrics_2025.json"
}


@st.cache_data
def load_csv(filename, modified_time):
    return pd.read_csv(RESULTS_DIR / filename)


@st.cache_data
def load_json(filename, modified_time):
    with open(
        RESULTS_DIR / filename,
        encoding="utf-8"
    ) as file:
        return json.load(file)


def load_research_data():
    data = {}

    for key, filename in FILES.items():
        path = RESULTS_DIR / filename

        if not path.exists():
            raise FileNotFoundError(filename)

        if path.suffix == ".json":
            data[key] = load_json(filename, path.stat().st_mtime_ns)
        else:
            data[key] = load_csv(filename, path.stat().st_mtime_ns)

    return data


def format_number(value, decimals=2):
    return f"{value:,.{decimals}f}".replace(",", " ")


def format_area(value, decimals=0):
    return f"{format_number(value, decimals)} км²"


def get_area_statistics(df):
    df = df.sort_values("year")

    start_year = int(df.iloc[0]["year"])
    end_year = int(df.iloc[-1]["year"])

    start_area = float(
        df.iloc[0]["water_area_km2"]
    )

    end_area = float(
        df.iloc[-1]["water_area_km2"]
    )

    loss = start_area - end_area
    duration = end_year - start_year

    return {
        "start_year": start_year,
        "end_year": end_year,
        "start_area": start_area,
        "end_area": end_area,
        "loss": loss,
        "loss_percent": loss / start_area * 100,
        "remaining_percent": end_area / start_area * 100,
        "duration": duration,
        "annual_loss": loss / duration,
        "observations": len(df)
    }


def calculate_periods(df):
    df = df.sort_values("year").reset_index(drop=True)

    records = []

    for index in range(1, len(df)):
        previous = df.iloc[index - 1]
        current = df.iloc[index]

        start_year = int(previous["year"])
        end_year = int(current["year"])

        start_area = float(
            previous["water_area_km2"]
        )

        end_area = float(
            current["water_area_km2"]
        )

        duration = end_year - start_year
        loss = start_area - end_area

        records.append({
            "period": f"{start_year}–{end_year}",
            "duration": duration,
            "start_area_km2": start_area,
            "end_area_km2": end_area,
            "loss_km2": loss,
            "loss_percent": loss / start_area * 100,
            "annual_loss_km2": loss / duration
        })

    return pd.DataFrame(records)


def render_main_metrics(stats):
    st.subheader("Ключевые результаты исследования")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Сокращение площади",
        f"{stats['loss_percent']:.2f}%"
    )

    col2.metric(
        "Утраченная площадь",
        format_area(stats["loss"])
    )

    col3.metric(
        f"Площадь в {stats['start_year']} г.",
        format_area(stats["start_area"])
    )

    col4.metric(
        f"Площадь в {stats['end_year']} г.",
        format_area(stats["end_area"])
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Продолжительность исследования",
        f"{stats['duration']} лет"
    )

    col2.metric(
        "Исторические срезы",
        stats["observations"]
    )

    col3.metric(
        "Оставшаяся доля площади",
        f"{stats['remaining_percent']:.2f}%"
    )

    col4.metric(
        "Среднегодовая потеря",
        f"{format_number(stats['annual_loss'])} км²/год"
    )

    st.caption(
        "Показатели рассчитаны на основе исторического "
        "ряда площадей, полученного методом Random Forest."
    )


def render_area_dynamics(df):
    st.subheader("Динамика водной поверхности")

    df = df.sort_values("year")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["year"],
            y=df["water_area_km2"],
            mode="lines+markers",
            name="Random Forest",
            line=dict(
                color=COLORS["Random Forest"],
                width=3
            ),
            marker=dict(size=9),
            fill="tozeroy",
            fillcolor="rgba(57, 120, 197, 0.12)",
            hovertemplate=(
                "%{y:,.2f} км²<extra></extra>"
            )
        )
    )

    fig.update_layout(
        height=430,
        xaxis_title="Год",
        yaxis_title="Площадь воды, км²",
        hovermode="x unified",
        xaxis=dict(
            tickmode="array",
            tickvals=df["year"].tolist()
        ),
        yaxis=dict(rangemode="tozero"),
        showlegend=False
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="research_area_dynamics"
    )


def render_area_structure(stats):
    st.subheader("Изменение площади относительно начала исследования")

    fig = go.Figure(
        go.Pie(
            labels=[
                "Оставшаяся водная поверхность",
                "Утраченная водная поверхность"
            ],
            values=[
                stats["end_area"],
                stats["loss"]
            ],
            hole=0.65,
            marker=dict(
                colors=["#3978C5", "#D8B365"]
            ),
            textinfo="percent",
            hovertemplate=(
                "%{label}<br>"
                "%{value:,.2f} км²<br>"
                "%{percent}<extra></extra>"
            )
        )
    )

    fig.add_annotation(
        text=f"{stats['remaining_percent']:.2f}%",
        x=0.5,
        y=0.5,
        font=dict(size=25),
        showarrow=False
    )

    fig.update_layout(
        height=350,
        legend=dict(
            orientation="h",
            y=-0.1
        ),
        margin=dict(
            t=20,
            b=40,
            l=20,
            r=20
        )
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="research_area_structure"
    )

    st.caption(
        "Диаграмма отражает изменение суммарной площади, "
        "а не пространственное совпадение водных контуров "
        "начального и конечного годов."
    )


def render_period_analysis(periods):
    st.subheader("Интенсивность сокращения площади по периодам")

    fastest = periods.loc[
        periods["annual_loss_km2"].idxmax()
    ]

    slowest = periods.loc[
        periods["annual_loss_km2"].idxmin()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Наиболее интенсивный период",
        fastest["period"]
    )

    col2.metric(
        "Максимальная среднегодовая потеря",
        f"{format_number(fastest['annual_loss_km2'])} км²/год"
    )

    col3.metric(
        "Минимальная среднегодовая потеря",
        f"{format_number(slowest['annual_loss_km2'])} км²/год"
    )

    colors = [
        "#C44E52"
        if period == fastest["period"]
        else "#3978C5"
        for period in periods["period"]
    ]

    fig = go.Figure(
        go.Bar(
            x=periods["period"],
            y=periods["annual_loss_km2"],
            marker_color=colors,
            text=[
                format_number(value, 0)
                for value in periods["annual_loss_km2"]
            ],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "%{x}<br>"
                "%{y:,.2f} км²/год"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        height=430,
        xaxis_title="Исторический период",
        yaxis_title="Средняя потеря площади, км²/год",
        yaxis=dict(
            range=[
                min(
                    0,
                    periods["annual_loss_km2"].min() * 1.2
                ),
                max(
                    1,
                    periods["annual_loss_km2"].max() * 1.2
                )
            ]
        )
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="research_period_analysis"
    )

    table = periods.rename(columns={
        "period": "Период",
        "duration": "Продолжительность, лет",
        "start_area_km2": "Начальная площадь, км²",
        "end_area_km2": "Конечная площадь, км²",
        "loss_km2": "Потеря площади, км²",
        "loss_percent": "Потеря площади, %",
        "annual_loss_km2": "Средняя потеря, км²/год"
    })

    st.dataframe(
        table.round(2),
        hide_index=True,
        width="stretch"
    )

    st.markdown(
        f"Наиболее высокая среднегодовая скорость "
        f"сокращения площади среди рассмотренных "
        f"интервалов наблюдалась в период "
        f"**{fastest['period']} гг.** и составила "
        f"**{format_number(fastest['annual_loss_km2'])} "
        f"км²/год**."
    )

    st.markdown(
        f"Наименьшая среднегодовая скорость сокращения "
        f"зафиксирована в период "
        f"**{slowest['period']} гг.** — "
        f"**{format_number(slowest['annual_loss_km2'])} "
        f"км²/год**."
    )

    st.info(
        "Снижение абсолютной скорости сокращения площади "
        "не является доказательством восстановления "
        "экологического состояния Аральского моря."
    )

    st.download_button(
        label="Скачать анализ исторических периодов (CSV)",
        data=periods.round(4).to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="research_periods.csv",
        mime="text/csv",
        key="download_research_periods"
    )


def render_method_efficiency(metrics, comparison, spatial):
    st.subheader("Эффективность методов классификации")

    rf = metrics["methods"]["random_forest"]
    ndvi = metrics["methods"]["ndvi"]

    mean_iou = spatial["water_iou"].mean() * 100

    mean_difference = comparison[
        "difference_percent"
    ].abs().mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy Random Forest",
        f"{rf['accuracy'] * 100:.2f}%"
    )

    col2.metric(
        "Accuracy NDVI",
        f"{ndvi['accuracy'] * 100:.2f}%"
    )

    col3.metric(
        "Средний IoU",
        f"{mean_iou:.2f}%"
    )

    col4.metric(
        "Среднее расхождение площадей",
        f"{mean_difference:.2f}%"
    )

    fig = go.Figure()

    metric_names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score"
    ]

    for name, values in [
        ("Random Forest", rf),
        ("NDVI", ndvi)
    ]:
        scores = [
            values["accuracy"] * 100,
            values["precision"] * 100,
            values["recall"] * 100,
            values["f1"] * 100
        ]

        fig.add_trace(
            go.Bar(
                x=metric_names,
                y=scores,
                name=name,
                marker_color=COLORS[name],
                text=[
                    f"{value:.2f}%"
                    for value in scores
                ],
                textposition="outside",
                cliponaxis=False
            )
        )

    fig.update_layout(
        barmode="group",
        height=420,
        yaxis_title="Значение показателя, %",
        yaxis=dict(range=[0, 110]),
        legend_title=None
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="research_classification_metrics"
    )

    st.caption(
        f"Метрики бинарного выделения воды рассчитаны "
        f"за {metrics['year']} год на контрольной выборке "
        f"из {metrics['total_samples']} наблюдений."
    )

    st.markdown(
        "#### Пространственная согласованность методов"
    )

    min_iou = spatial.loc[
        spatial["water_iou"].idxmin()
    ]

    max_iou = spatial.loc[
        spatial["water_iou"].idxmax()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Среднее совпадение пикселей",
        f"{spatial['agreement_percent'].mean():.2f}%"
    )

    col2.metric(
        f"Минимальный IoU ({int(min_iou['year'])})",
        f"{min_iou['water_iou'] * 100:.2f}%"
    )

    col3.metric(
        f"Максимальный IoU ({int(max_iou['year'])})",
        f"{max_iou['water_iou'] * 100:.2f}%"
    )

    spatial_chart = spatial.copy()

    spatial_chart["iou_percent"] = (
        spatial_chart["water_iou"] * 100
    )

    fig = px.line(
        spatial_chart.sort_values("year"),
        x="year",
        y="iou_percent",
        markers=True,
        labels={
            "year": "Год",
            "iou_percent": "IoU, %"
        }
    )

    fig.update_traces(
        line=dict(
            color="#756BB1",
            width=3
        ),
        marker=dict(size=8)
    )

    fig.update_layout(
        height=350,
        hovermode="x unified",
        yaxis=dict(range=[0, 105]),
        xaxis=dict(
            tickmode="array",
            tickvals=spatial_chart["year"].tolist()
        )
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="research_spatial_iou"
    )

    st.caption(
        "Пространственное совпадение характеризует "
        "согласованность двух методов, но не является "
        "независимой оценкой точности классификации."
    )


def multiclass_conclusion(data):
    water = data["classes"]["0"]
    return (
        f"На контрольной выборке за {data['validation_year']} год "
        f"из {data['total_samples']} образцов общая точность "
        f"трёхклассовой классификации Random Forest составила "
        f"{data['accuracy']:.2%}, коэффициент Cohen's Kappa — "
        f"{data['kappa']:.4f}, Macro F1 — {data['macro_f1']:.2%}. "
        f"F1-score класса воды составил {water['f1']:.2%}. "
        "Эти показатели относятся к контрольной выборке, "
        "а не ко всей территории и всем историческим годам."
    )


def render_multiclass_summary(data, metrics):
    st.subheader("Трёхклассовая оценка Random Forest")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy (3 класса)", f"{data['accuracy']:.2%}")
    col2.metric("Cohen's Kappa", f"{data['kappa']:.4f}")
    col3.metric("Macro F1", f"{data['macro_f1']:.2%}")
    col4.metric("F1-score воды", f"{data['classes']['0']['f1']:.2%}")

    rf = metrics["methods"]["random_forest"]
    table = pd.DataFrame([
        {
            "Тип классификации": "Бинарная",
            "Accuracy, %": rf["accuracy"] * 100,
            "Контрольных образцов": metrics["total_samples"],
            "Год": metrics["year"]
        },
        {
            "Тип классификации": "Трёхклассовая",
            "Accuracy, %": data["accuracy"] * 100,
            "Контрольных образцов": data["total_samples"],
            "Год": data["validation_year"]
        }
    ])
    st.dataframe(table.round(2), hide_index=True, width="stretch")

    st.caption(
        "Бинарная оценка различает воду и остальные поверхности; "
        "трёхклассовая дополнительно различает сушу и растительность. "
        "Поэтому значения Accuracy характеризуют разные задачи."
    )
    st.markdown(multiclass_conclusion(data))
    st.caption(
        "Подробные метрики и матрицы ошибок представлены "
        "во вкладке «Сравнение методов»."
    )


def render_climate_results(trends, correlations, climate):
    st.subheader("Результаты климатического анализа")

    trend_data = trends.set_index("indicator")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Среднегодовая температура",
        f"{trend_data.loc['mean_temp_c', 'trend_per_decade']:+.2f} °C"
    )

    col2.metric(
        "Летняя температура",
        f"{trend_data.loc['summer_temp_c', 'trend_per_decade']:+.2f} °C"
    )

    col3.metric(
        "Годовая сумма осадков",
        f"{trend_data.loc['precipitation_mm', 'trend_per_decade']:+.2f} мм"
    )

    st.caption(
        "Изменение климатических показателей за десятилетие "
        "по результатам линейного трендового анализа."
    )

    st.markdown("#### Статистическая оценка трендов")

    trend_table = trends.copy()

    trend_table["indicator"] = (
        trend_table["indicator"].map(INDICATORS)
    )

    trend_table["significance"] = trend_table[
        "p_value"
    ].apply(
        lambda value: (
            "Значим при p < 0,05"
            if value < 0.05
            else "Не подтверждён при p < 0,05"
        )
    )

    trend_table = trend_table.rename(columns={
        "indicator": "Показатель",
        "trend_per_year": "Тренд за год",
        "trend_per_decade": "Тренд за десятилетие",
        "r_squared": "R²",
        "p_value": "p-value",
        "significance": "Статистическая оценка"
    })

    st.dataframe(
        trend_table.round(6),
        hide_index=True,
        width="stretch"
    )

    st.markdown(
        "#### Взаимосвязь климатических показателей "
        "с площадью моря"
    )

    correlation_data = correlations.copy()

    correlation_data["indicator_name"] = (
        correlation_data["indicator"].map(INDICATORS)
    )

    fig = go.Figure()

    for name, column, color in [
        ("Пирсон", "pearson_r", "#3978C5"),
        ("Спирмен", "spearman_r", "#26966D")
    ]:
        fig.add_trace(
            go.Bar(
                x=correlation_data["indicator_name"],
                y=correlation_data[column],
                name=name,
                marker_color=color,
                text=[
                    f"{value:+.3f}"
                    for value in correlation_data[column]
                ],
                textposition="outside",
                cliponaxis=False
            )
        )

    fig.add_hline(
        y=0,
        line_color="#777777"
    )

    fig.update_layout(
        barmode="group",
        height=420,
        yaxis_title="Коэффициент корреляции",
        yaxis=dict(range=[-1.15, 1.15]),
        legend_title=None
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="research_climate_correlations"
    )

    correlation_table = correlations.copy()

    correlation_table["indicator"] = (
        correlation_table["indicator"].map(INDICATORS)
    )

    correlation_table = correlation_table.rename(columns={
        "indicator": "Показатель",
        "observations": "Наблюдения",
        "pearson_r": "Пирсон r",
        "pearson_p": "Пирсон p-value",
        "spearman_r": "Спирмен ρ",
        "spearman_p": "Спирмен p-value"
    })

    st.dataframe(
        correlation_table.round(6),
        hide_index=True,
        width="stretch"
    )

    st.caption(
        f"Климатический ряд включает "
        f"{climate['climate_observations']} годовых "
        f"наблюдений. Корреляционный анализ выполнен "
        f"по {climate['matched_observations']} совпадающим "
        f"историческим наблюдениям."
    )

    st.warning(
        "Корреляционные зависимости могут быть обусловлены "
        "общими временными трендами. Малый объём выборки "
        "и возможная временная автокорреляция ограничивают "
        "интерпретацию статистической значимости. "
        "Полученные зависимости не доказывают "
        "причинно-следственную связь."
    )


def render_verification_results(internal, external):
    st.subheader("Обобщённые результаты верификации")

    internal_data = internal.set_index("method")
    external_data = external.set_index("method")

    st.markdown("#### Внутренняя верификация")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Проверено растров",
        int(internal["observations"].sum())
    )

    col2.metric(
        "Среднее отклонение Random Forest",
        f"{internal_data.loc['Random Forest', 'mean_absolute_difference_percent']:.2f}%"
    )

    col3.metric(
        "Среднее отклонение NDVI",
        f"{internal_data.loc['NDVI', 'mean_absolute_difference_percent']:.2f}%"
    )

    st.markdown("#### Внешнее сопоставление")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Исторические наблюдения",
        int(external["observations"].min())
    )

    col2.metric(
        "MAPE Random Forest",
        f"{external_data.loc['Random Forest', 'mape_percent']:.2f}%"
    )

    col3.metric(
        "MAPE NDVI",
        f"{external_data.loc['NDVI', 'mape_percent']:.2f}%"
    )

    fig = go.Figure()

    for method in ["Random Forest", "NDVI"]:
        values = [
            internal_data.loc[
                method,
                "mean_absolute_difference_percent"
            ],
            external_data.loc[
                method,
                "mape_percent"
            ]
        ]

        fig.add_trace(
            go.Bar(
                x=[
                    "Внутренняя проверка",
                    "Внешнее сопоставление"
                ],
                y=values,
                name=method,
                marker_color=COLORS[method],
                text=[
                    f"{value:.2f}%"
                    for value in values
                ],
                textposition="outside",
                cliponaxis=False
            )
        )

    max_value = max(
        internal["mean_absolute_difference_percent"].max(),
        external["mape_percent"].max()
    )

    fig.update_layout(
        barmode="group",
        height=400,
        yaxis_title="Среднее абсолютное отклонение, %",
        yaxis=dict(
            range=[0, max(1, max_value * 1.2)]
        ),
        legend_title=None
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="research_verification"
    )

    st.caption(
        "Внутренняя и внешняя проверки имеют различные "
        "цели и основания сравнения. Их показатели "
        "не являются взаимозаменяемыми оценками точности."
    )

    st.info(
        "Результаты внешнего сопоставления зависят "
        "от достоверности исходных исторических значений "
        "и сопоставимости условий наблюдения."
    )


def render_method_selection(metrics, external):
    st.subheader("Обоснование выбора основного метода")

    rf = metrics["methods"]["random_forest"]
    ndvi = metrics["methods"]["ndvi"]

    external_data = external.set_index("method")

    rf_mape = external_data.loc[
        "Random Forest",
        "mape_percent"
    ]

    ndvi_mape = external_data.loc[
        "NDVI",
        "mape_percent"
    ]

    st.markdown(
        "В качестве основного метода определения площади "
        "водной поверхности в разработанной системе "
        "используется Random Forest. NDVI применяется "
        "как дополнительный сравнительный метод."
    )

    table = pd.DataFrame([
        {
            "Критерий": "Accuracy, %",
            "Random Forest": f"{rf['accuracy'] * 100:.2f}",
            "NDVI": f"{ndvi['accuracy'] * 100:.2f}"
        },
        {
            "Критерий": "Precision, %",
            "Random Forest": f"{rf['precision'] * 100:.2f}",
            "NDVI": f"{ndvi['precision'] * 100:.2f}"
        },
        {
            "Критерий": "Recall, %",
            "Random Forest": f"{rf['recall'] * 100:.2f}",
            "NDVI": f"{ndvi['recall'] * 100:.2f}"
        },
        {
            "Критерий": "F1-score, %",
            "Random Forest": f"{rf['f1'] * 100:.2f}",
            "NDVI": f"{ndvi['f1'] * 100:.2f}"
        },
        {
            "Критерий": "MAPE, %",
            "Random Forest": f"{rf_mape:.2f}",
            "NDVI": f"{ndvi_mape:.2f}"
        },
        {
            "Критерий": "Количество классов",
            "Random Forest": "3",
            "NDVI": "2"
        },
        {
            "Критерий": "Обучающая выборка",
            "Random Forest": "Требуется",
            "NDVI": "Не требуется"
        }
    ])

    st.dataframe(
        table,
        hide_index=True,
        width="stretch"
    )

    if rf["f1"] >= ndvi["f1"]:
        st.info(
            "Выбор Random Forest в качестве основного метода "
            "поддерживается значением F1-score на контрольной "
            "выборке и возможностью выделения трёх классов. "
            "Это не доказывает превосходство метода для всех лет."
        )
    else:
        st.info(
            "Сравнительные показатели требуют "
            "дополнительной интерпретации при выборе "
            "основного метода классификации."
        )

    st.warning(
        "Показатели MAPE являются предварительными до подтверждения "
        "исходных исторических значений и сопоставимости наблюдений. "
        "Они не используются как подтверждённое основание выбора метода."
    )

    st.markdown(
        "Преимуществом NDVI является простота реализации "
        "и отсутствие необходимости обучения модели. "
        "Вместе с тем спектральный порог может приводить "
        "к ошибочному выделению отдельных участков суши "
        "и влажной поверхности."
    )


def render_scientific_conclusions(data, stats, periods):
    st.subheader("Основные научные результаты")

    metrics = data["metrics"]
    spatial = data["spatial"]
    trends = data["trends"].set_index("indicator")
    correlations = data["correlations"].set_index("indicator")
    internal = data["internal"].set_index("method")
    external = data["external"].set_index("method")

    rf = metrics["methods"]["random_forest"]
    ndvi = metrics["methods"]["ndvi"]

    fastest = periods.loc[
        periods["annual_loss_km2"].idxmax()
    ]

    mean_iou = spatial["water_iou"].mean() * 100

    rf_mape = external.loc[
        "Random Forest",
        "mape_percent"
    ]

    ndvi_mape = external.loc[
        "NDVI",
        "mape_percent"
    ]

    rf_internal = internal.loc[
        "Random Forest",
        "mean_absolute_difference_percent"
    ]

    ndvi_internal = internal.loc[
        "NDVI",
        "mean_absolute_difference_percent"
    ]

    temperature_trend = trends.loc[
        "mean_temp_c",
        "trend_per_decade"
    ]

    summer_trend = trends.loc[
        "summer_temp_c",
        "trend_per_decade"
    ]

    precipitation_trend = trends.loc[
        "precipitation_mm",
        "trend_per_decade"
    ]

    temperature_r = correlations.loc[
        "mean_temp_c",
        "pearson_r"
    ]

    summer_r = correlations.loc[
        "summer_temp_c",
        "pearson_r"
    ]

    precipitation_r = correlations.loc[
        "precipitation_mm",
        "pearson_r"
    ]

    precipitation_p = correlations.loc[
        "precipitation_mm",
        "pearson_p"
    ]

    conclusions = [
        (
            f"За период {stats['start_year']}–"
            f"{stats['end_year']} гг. модельная оценка "
            f"площади водной поверхности Аральского моря "
            f"сократилась с "
            f"{format_area(stats['start_area'], 2)} "
            f"до {format_area(stats['end_area'], 2)}, "
            f"что соответствует уменьшению площади "
            f"на {stats['loss_percent']:.2f}%."
        ),
        (
            f"Наиболее интенсивное сокращение площади "
            f"среди исследованных интервалов наблюдалось "
            f"в период {fastest['period']} гг. "
            f"Среднегодовая потеря составила "
            f"{format_number(fastest['annual_loss_km2'])} "
            f"км²/год."
        ),
        (
            f"На контрольной выборке за {metrics['year']} "
            f"год точность бинарного выделения воды "
            f"методом Random Forest составила "
            f"{rf['accuracy'] * 100:.2f}%, "
            f"методом NDVI — "
            f"{ndvi['accuracy'] * 100:.2f}%."
        ),
        (
            f"Средний коэффициент пространственного "
            f"совпадения водных поверхностей, выделенных "
            f"двумя методами, составил {mean_iou:.2f}%."
        ),
        (
            f"В исследуемом регионе выявлены линейные "
            f"климатические тренды: изменение "
            f"среднегодовой температуры на "
            f"{temperature_trend:+.2f} °C, "
            f"летней температуры на "
            f"{summer_trend:+.2f} °C и годовой суммы "
            f"осадков на {precipitation_trend:+.2f} мм "
            f"за десятилетие."
        ),
        (
            f"Коэффициент корреляции Пирсона между "
            f"площадью моря и среднегодовой температурой "
            f"составил {temperature_r:+.3f}, "
            f"летней температурой — {summer_r:+.3f}, "
            f"осадками — {precipitation_r:+.3f}. "
            f"Для осадков p-value составляет "
            f"{precipitation_p:.4f}. "
            f"Корреляции не устанавливают причинность."
        ),
        (
            f"Внутренняя проверка согласованности "
            f"расчётов площади в Google Earth Engine "
            f"и по экспортированным растрам показала "
            f"среднее абсолютное относительное "
            f"отклонение {rf_internal:.2f}% для "
            f"Random Forest и {ndvi_internal:.2f}% "
            f"для NDVI."
        ),
        (
            f"При внешнем сопоставлении по имеющемуся "
            f"историческому ряду показатель MAPE "
            f"составил {rf_mape:.2f}% для Random Forest "
            f"и {ndvi_mape:.2f}% для NDVI. "
            f"Интерпретация этих результатов зависит "
            f"от подтверждения исходных значений "
            f"и сопоставимости наблюдений."
        ),
        (
            "Разработана информационно-аналитическая "
            "система, объединяющая обработку спутниковых "
            "данных, машинное обучение, пространственный "
            "и климатический анализ, статистическую "
            "оценку результатов и интерактивную "
            "визуализацию."
        )
    ]

    conclusions.insert(3, multiclass_conclusion(data["multiclass"]))

    for index, conclusion in enumerate(
        conclusions,
        start=1
    ):
        st.markdown(
            f"**{index}.** {conclusion}"
        )

    return conclusions


def render_practical_significance():
    st.subheader("Практическая значимость")

    st.markdown("""
Разработанная информационно-аналитическая система позволяет:

- осуществлять ретроспективный мониторинг площади водной поверхности;
- визуализировать пространственные изменения Аральского моря;
- сопоставлять результаты различных методов классификации;
- выявлять периоды наиболее интенсивного сокращения площади;
- анализировать региональные климатические изменения;
- оценивать согласованность полученных результатов;
- экспортировать аналитические данные для дальнейших исследований;
- использовать результаты в научной и образовательной деятельности.
    """)


def render_limitations():
    st.subheader("Ограничения исследования")

    with st.expander(
        "Методологические ограничения",
        expanded=True
    ):
        st.markdown("""
- Спутниковые композиты отражают летний период наблюдений.
- Исторический ряд площади представлен отдельными временными срезами, а не непрерывными ежегодными измерениями.
- Результаты зависят от качества спутниковых данных, границ исследуемой территории и обучающих выборок.
- Оценка точности классификации за 2025 год не гарантирует аналогичную точность для остальных лет.
- Пространственная проверка выявила частичное пересечение обучающих и контрольных полигонов. Полученные показатели точности являются предварительными и не характеризуют независимую пространственную валидацию модели.
- Сбалансированная контрольная выборка не отражает реальные территориальные доли классов.
- Пространственное совпадение методов не заменяет независимую проверку точности.
- Внешнее сопоставление ограничено историческими наблюдениями одного источника; исходные значения и сопоставимость наблюдений требуют подтверждения.
- Климатические корреляции не доказывают причинно-следственные связи.
- Антропогенные факторы, объёмы водозабора и речного стока непосредственно не моделируются.
- Изменение площади водной поверхности не является исчерпывающей характеристикой экологического состояния региона.
        """)


def render_future_development():
    st.subheader("Перспективы развития системы")

    st.markdown("""
Дальнейшее развитие проекта может включать:

1. Расширение исторического ряда спутниковых наблюдений.
2. Формирование независимых контрольных выборок для разных лет.
3. Сравнение с дополнительными спектральными индексами NDWI и MNDWI.
4. Использование спутниковых данных Sentinel-2.
5. Раздельный анализ Северного и Южного Арала.
6. Интеграцию данных о речном стоке и антропогенном водопотреблении.
7. Дополнительное сопоставление с независимыми историческими источниками.
8. Автоматическое обновление результатов мониторинга.
    """)


def render_export(conclusions, stats):
    st.subheader("Экспорт итоговых результатов")

    summary_text = (
        "ARAL SEA MONITOR\n"
        "Итоговые результаты исследования\n"
        f"Период: {stats['start_year']}–"
        f"{stats['end_year']} гг.\n\n"
    )

    summary_text += "\n\n".join(
        f"{index}. {conclusion}"
        for index, conclusion in enumerate(
            conclusions,
            start=1
        )
    )

    st.download_button(
        label="Скачать научные выводы (TXT)",
        data=summary_text.encode("utf-8"),
        file_name="research_conclusions.txt",
        mime="text/plain",
        key="download_research_conclusions"
    )


def render_research_results():
    st.header("Итоговые результаты исследования")

    st.markdown(
        "Обобщение результатов спутникового, "
        "пространственного и климатического анализа "
        "Аральского моря, оценки эффективности методов "
        "классификации и верификации полученных данных."
    )

    try:
        data = load_research_data()
    except FileNotFoundError as error:
        st.warning(
            f"Не найден файл результатов: {error}"
        )
        return

    stats = get_area_statistics(data["area"])

    periods = calculate_periods(data["area"])

    render_main_metrics(stats)

    st.divider()

    left, right = st.columns([2, 1])

    with left:
        render_area_dynamics(data["area"])

    with right:
        render_area_structure(stats)

    render_period_analysis(periods)

    st.divider()

    render_method_efficiency(
        data["metrics"],
        data["comparison"],
        data["spatial"]
    )

    st.divider()

    render_multiclass_summary(data["multiclass"], data["metrics"])

    st.divider()

    render_climate_results(
        data["trends"],
        data["correlations"],
        data["climate"]
    )

    st.divider()

    render_verification_results(
        data["internal"],
        data["external"]
    )

    st.divider()

    render_method_selection(
        data["metrics"],
        data["external"]
    )

    st.divider()

    conclusions = render_scientific_conclusions(
        data,
        stats,
        periods
    )

    st.divider()

    render_practical_significance()
    render_limitations()
    render_future_development()

    st.divider()

    render_export(conclusions, stats)
