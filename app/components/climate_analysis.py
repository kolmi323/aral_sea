
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import linregress, pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "data/results"

CLIMATE_PATH = RESULTS_DIR / "climate_history.csv"
AREA_PATH = RESULTS_DIR / "aral_area_history.csv"

INDICATORS = {
    "mean_temp_c": "Среднегодовая температура, °C",
    "summer_temp_c": "Летняя температура, °C",
    "precipitation_mm": "Годовые осадки, мм"
}


@st.cache_data
def load_climate_data():
    return pd.read_csv(CLIMATE_PATH).sort_values("year")


@st.cache_data
def load_area_data():
    return pd.read_csv(AREA_PATH).sort_values("year")


def render_climate_analysis():

    st.header("Климатический анализ Аральского моря")

    st.markdown(
        "Исследование динамики климатических показателей "
        "Приаралья и их взаимосвязи с изменением "
        "площади водной поверхности."
    )

    if not CLIMATE_PATH.exists():
        st.warning("Климатические данные не найдены.")
        return

    df = load_climate_data()

    min_year = int(df["year"].min())
    max_year = int(df["year"].max())

    year_start, year_end = st.slider(
        "Период климатического анализа",
        min_value=min_year,
        max_value=max_year,
        value=(min_year, max_year),
        key="climate_period"
    )

    filtered = df[
        df["year"].between(year_start, year_end)
    ].copy()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Среднегодовая температура",
        f"{filtered['mean_temp_c'].mean():.2f} °C"
    )

    col2.metric(
        "Средняя летняя температура",
        f"{filtered['summer_temp_c'].mean():.2f} °C"
    )

    col3.metric(
        "Средние годовые осадки",
        f"{filtered['precipitation_mm'].mean():.2f} мм"
    )

    st.caption(
        f"Период: {year_start}–{year_end}. "
        f"Количество наблюдений: {len(filtered)}."
    )

    st.divider()

    st.subheader("Динамика климатических показателей")

    indicator = st.selectbox(
        "Выберите климатический показатель",
        options=list(INDICATORS.keys()),
        format_func=lambda x: INDICATORS[x],
        key="climate_indicator"
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=filtered["year"],
            y=filtered[indicator],
            mode="lines+markers",
            name="Наблюдения"
        )
    )

    if len(filtered) >= 3:
        trend = linregress(
            filtered["year"],
            filtered[indicator]
        )

        fig.add_trace(
            go.Scatter(
                x=filtered["year"],
                y=trend.intercept
                + trend.slope * filtered["year"],
                mode="lines",
                name="Линейный тренд",
                line=dict(dash="dash", color="red")
            )
        )

        unit = "мм" if indicator == "precipitation_mm" else "°C"

        st.info(
            f"Изменение за 10 лет: "
            f"{trend.slope * 10:+.3f} {unit}. "
            f"R² = {trend.rvalue ** 2:.3f}. "
            f"p-value = {trend.pvalue:.4g}."
        )

    fig.update_layout(
        xaxis_title="Год",
        yaxis_title=INDICATORS[indicator],
        hovermode="x unified",
        height=450
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("Климатические тенденции")

    trends = []

    if len(filtered) >= 3:
        for column, label in INDICATORS.items():

            result = linregress(
                filtered["year"],
                filtered[column]
            )

            trends.append({
                "Показатель": label,
                "Изменение за год": round(result.slope, 4),
                "Изменение за 10 лет": round(
                    result.slope * 10, 4
                ),
                "R²": round(result.rvalue ** 2, 4),
                "p-value": float(f"{result.pvalue:.4g}"),
                "Значимость": (
                    "Да" if result.pvalue < 0.05 else "Нет"
                )
            })

        st.dataframe(
            pd.DataFrame(trends),
            hide_index=True,
            width="stretch"
        )
    else:
        st.info("Для расчёта тренда выберите минимум три года.")

    st.divider()

    st.subheader("Связь климата с площадью Аральского моря")

    if AREA_PATH.exists():

        area = load_area_data()

        merged = filtered.merge(
            area,
            on="year",
            how="inner"
        )

        st.caption(
            f"Количество совпадающих наблюдений: {len(merged)}."
        )

        if len(merged) >= 3:

            correlation_results = []

            for column, label in INDICATORS.items():

                pearson = pearsonr(
                    merged[column],
                    merged["water_area_km2"]
                )

                spearman = spearmanr(
                    merged[column],
                    merged["water_area_km2"]
                )

                correlation_results.append({
                    "Показатель": label,
                    "Пирсон": round(pearson.statistic, 3),
                    "p-value Пирсона": round(
                        pearson.pvalue, 4
                    ),
                    "Спирмен": round(spearman.statistic, 3),
                    "p-value Спирмена": round(
                        spearman.pvalue, 4
                    )
                })

            st.dataframe(
                pd.DataFrame(correlation_results),
                hide_index=True,
                width="stretch"
            )

            scatter = px.scatter(
                merged,
                x=indicator,
                y="water_area_km2",
                hover_data=["year"],
                labels={
                    indicator: INDICATORS[indicator],
                    "water_area_km2": "Площадь воды, км²"
                }
            )

            scatter.update_layout(height=450)

            st.plotly_chart(
                scatter,
                width="stretch"
            )

            columns = list(INDICATORS.keys()) + [
                "water_area_km2"
            ]

            labels = {
                **INDICATORS,
                "water_area_km2": "Площадь воды, км²"
            }

            matrix = merged[columns].corr().rename(
                index=labels,
                columns=labels
            )

            heatmap = px.imshow(
                matrix,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                aspect="auto"
            )

            heatmap.update_layout(
                title="Корреляционная матрица",
                height=500
            )

            st.plotly_chart(
                heatmap,
                width="stretch"
            )

        else:
            st.info(
                "Недостаточно совпадающих наблюдений. "
                "Увеличьте период исследования."
            )

    else:
        st.warning("Данные о площади моря отсутствуют.")

    st.divider()

    st.subheader("Исходные климатические данные")

    st.dataframe(
        filtered.rename(
            columns={"year": "Год", **INDICATORS}
        ),
        hide_index=True,
        width="stretch"
    )

    st.download_button(
        label="Скачать климатические данные (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8-sig"),
        file_name="climate_data.csv",
        mime="text/csv"
    )

    st.subheader("Методология исследования")

    with st.expander("Источники данных и методы анализа"):

        st.markdown("""
- Источник климатических данных: ERA5-Land Monthly Aggregated.
- Платформа получения данных: Google Earth Engine.
- Методы анализа: описательная статистика, линейная регрессия,
  корреляция Пирсона и Спирмена.
- Территория исследования: выбранный полигон Приаралья.
- Уровень статистической значимости: 0,05.
        """)

    st.warning(
        "Корреляция не доказывает причинно-следственную связь. "
        "Происхождение данных о площади моря требует проверки. "
        "Необходимо учитывать антропогенные факторы и "
        "ограниченное количество совпадающих наблюдений."
    )
