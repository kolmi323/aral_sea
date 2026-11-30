
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

from components.map_view import create_map
from components.climate_analysis import render_climate_analysis
from services.data_loader import map_exists


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "data/results"
DATA_PATH = RESULTS_DIR / "aral_area_history.csv"
COMPARISON_PATH = RESULTS_DIR / "methods_area_comparison.csv"


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH).sort_values("year")


@st.cache_data
def load_comparison():
    return pd.read_csv(COMPARISON_PATH).sort_values("year")


def format_area(value):
    return f"{value:,.0f}".replace(",", " ") + " км²"


def render_area_metrics(start_year, end_year, start_area, end_area):
    change = (end_area - start_area) / start_area * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        f"Площадь в {start_year} г.",
        format_area(start_area)
    )

    col2.metric(
        f"Площадь в {end_year} г.",
        format_area(end_area)
    )

    col3.metric(
        "Изменение площади",
        f"{change:+.2f}%"
    )

    col4.metric(
        "Абсолютное изменение",
        format_area(end_area - start_area)
    )


def render_area_chart(df):
    fig = px.line(
        df,
        x="year",
        y="water_area_km2",
        markers=True,
        labels={
            "year": "Год",
            "water_area_km2": "Площадь воды, км²"
        }
    )

    fig.update_traces(
        line=dict(color="#2166AC", width=3),
        marker=dict(size=8),
        fill="tozeroy",
        fillcolor="rgba(33, 102, 172, 0.10)"
    )

    fig.update_layout(
        height=450,
        hovermode="x unified",
        xaxis=dict(dtick=5),
        yaxis=dict(rangemode="tozero")
    )

    st.plotly_chart(fig, width="stretch")


def render_overview(df):
    st.header("Обзор исследования")

    st.markdown(
        "Информационно-аналитическая система предназначена "
        "для исследования динамики площади водной поверхности "
        "Аральского моря на основе спутниковых и климатических "
        "данных за период 1987–2025 гг."
    )

    start_year = int(df.iloc[0]["year"])
    end_year = int(df.iloc[-1]["year"])

    start_area = df.iloc[0]["water_area_km2"]
    end_area = df.iloc[-1]["water_area_km2"]

    render_area_metrics(
        start_year,
        end_year,
        start_area,
        end_area
    )

    st.caption(
        "Предварительные оценки площади получены "
        "методом Random Forest."
    )

    st.subheader("Динамика площади Аральского моря")

    render_area_chart(df)

    st.subheader("Основные параметры исследования")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Период исследования", "38 лет")
    col2.metric("Исторические срезы", len(df))
    col3.metric("Методы классификации", 2)
    col4.metric("Климатические показатели", 3)

    st.subheader("Исторические данные")

    table = df.rename(columns={
        "year": "Год",
        "water_area_km2": "Площадь воды, км²",
        "change_percent": "Изменение, %"
    })

    st.dataframe(
        table,
        width="stretch",
        hide_index=True
    )

    st.download_button(
        label="Скачать исторические данные (CSV)",
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name="aral_area_history.csv",
        mime="text/csv",
        key="download_history"
    )


def render_legend(method):
    if method == "Random Forest":
        items = [
            ("#2166AC", "Вода"),
            ("#1A9641", "Растительность"),
            ("#F4D03F", "Суша")
        ]
    else:
        items = [
            ("#2166AC", "Вода"),
            ("#F4D03F", "Не вода")
        ]

    html = ""

    for color, label in items:
        html += f"""
        <span style="display:inline-flex;
                     align-items:center;
                     margin-right:25px;">
            <span style="background:{color};
                         width:18px;
                         height:18px;
                         border-radius:3px;
                         margin-right:8px;">
            </span>
            {label}
        </span>
        """

    st.markdown(html, unsafe_allow_html=True)

    st.caption(
        "Прозрачные участки — территория вне полигона "
        "исследования или отсутствие данных."
    )


def render_satellite_analysis(df):
    st.header("Спутниковый мониторинг")

    st.markdown(
        "Интерактивное сравнение результатов классификации "
        "спутниковых изображений Landsat за разные годы."
    )

    method = st.radio(
        "Метод классификации",
        ["Random Forest", "NDVI"],
        horizontal=True,
        key="satellite_method"
    )

    years = df["year"].astype(int).tolist()

    available_years = [
        year for year in years
        if map_exists(year, method)
    ]

    if not available_years:
        st.warning(
            "Карты выбранного метода пока отсутствуют."
        )
        return

    if len(available_years) < len(years):
        st.info(
            f"Доступно карт: {len(available_years)} "
            f"из {len(years)}."
        )

    left, right = st.columns(2)

    with left:
        year_start = st.selectbox(
            "Начальный год",
            available_years,
            index=0,
            key=f"start_{method}"
        )

    with right:
        year_end = st.selectbox(
            "Конечный год",
            available_years,
            index=len(available_years) - 1,
            key=f"end_{method}"
        )

    if year_start > year_end:
        st.warning(
            "Начальный год должен быть не позднее конечного."
        )
        return

    if method == "Random Forest":
        area_df = df
        area_column = "water_area_km2"
    elif COMPARISON_PATH.exists():
        area_df = load_comparison()
        area_column = "ndvi_area_km2"
    else:
        area_df = None

    if area_df is not None:
        start_values = area_df.loc[
            area_df["year"] == year_start,
            area_column
        ]

        end_values = area_df.loc[
            area_df["year"] == year_end,
            area_column
        ]

        if not start_values.empty and not end_values.empty:
            render_area_metrics(
                year_start,
                year_end,
                start_values.iloc[0],
                end_values.iloc[0]
            )

    map_left, map_right = st.columns(2)

    with map_left:
        st.subheader(f"{year_start} год")

        st_folium(
            create_map(year_start, method),
            height=550,
            width=None,
            returned_objects=[],
            key=f"map_left_{method}_{year_start}"
        )

    with map_right:
        st.subheader(f"{year_end} год")

        st_folium(
            create_map(year_end, method),
            height=550,
            width=None,
            returned_objects=[],
            key=f"map_right_{method}_{year_end}"
        )

    render_legend(method)

    if method == "Random Forest":
        st.info(
            "Random Forest выполняет классификацию "
            "поверхности по трём классам: вода, "
            "растительность и суша."
        )
    else:
        st.info(
            "NDVI используется для бинарного выделения "
            "водной поверхности. Порог классификации — 0,0."
        )

    st.caption(
        "Источник: Landsat Collection 2 Level 2. "
        "Период формирования композитов: июнь–август. "
        "Разрешение экспортированных карт: 120 м."
    )


def render_comparison():
    st.header("Сравнение методов классификации")
    if not COMPARISON_PATH.exists():
        st.info("Данные сравнения методов отсутствуют.")
        return
    df = load_comparison()
    st.markdown("Random Forest выделяет воду, растительность и сушу. NDVI используется для бинарного выделения воды.")
    fig = px.line(df, x="year", y=["rf_area_km2", "ndvi_area_km2"], markers=True,
                  labels={"year": "Год", "value": "Площадь воды, км²", "variable": "Метод"})
    for trace in fig.data:
        trace.name = {"rf_area_km2": "Random Forest", "ndvi_area_km2": "NDVI"}.get(trace.name, trace.name)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(df.rename(columns={"year": "Год", "rf_area_km2": "Random Forest, км²", "ndvi_area_km2": "NDVI, км²", "difference_percent": "Разница, %"}), hide_index=True, width="stretch")
    max_difference = df.loc[df["difference_percent"].abs().idxmax()]
    st.warning(
        f"Наибольшее расхождение наблюдается в "
        f"{int(max_difference['year'])} году: "
        f"{max_difference['difference_percent']:+.2f}%."
    )
    path = RESULTS_DIR / "method_comparison_2025.json"
    if path.exists():
        metrics = json.loads(path.read_text(encoding="utf-8"))["methods"]
        st.subheader("Оценка классификации воды за 2025 год")
        a, b = st.columns(2)
        a.metric("Accuracy Random Forest", f"{metrics['random_forest']['accuracy']:.2%}")
        b.metric("Accuracy NDVI", f"{metrics['ndvi']['accuracy']:.2%}")
        st.caption("Предварительная оценка на контрольной выборке: выявлено частичное пересечение обучающих и контрольных полигонов. Пространственная независимость не обеспечена.")


def render_results(df):
    st.header("Итоги исследования")
    first, last = df.iloc[0], df.iloc[-1]
    start, end = float(first.water_area_km2), float(last.water_area_km2)
    years = int(last.year - first.year)
    loss = start - end
    st.markdown(f"""
1. За {int(first.year)}–{int(last.year)} гг. расчётная площадь водной поверхности сократилась на **{loss:,.2f} км² ({loss/start:.2%})**.
2. Среднегодовое сокращение за весь период составило **{loss/years:,.2f} км²**.
3. Random Forest позволяет выделять три класса поверхности и сравнивать состояние территории по годам. NDVI служит дополнительным способом оценки водной поверхности.
4. Климатический анализ выявил тенденцию к повышению температуры и уменьшению количества осадков. Корреляция не доказывает причинность; водозабор также необходимо учитывать.
5. Разработанная веб-ГИС объединяет спутниковые карты, динамику площади и климатические показатели для мониторинга Аральского моря.
""")
    with st.expander("Краткая методология"):
        st.markdown("Источники: Landsat 5, 7, 8, 9 и ERA5-Land. Обработка в Google Earth Engine: маскирование облаков, сезонные медианные композиты, Random Forest (100 деревьев), NDVI с порогом 0, расчёт площади водных пикселей. Климатический анализ включает тренды и корреляции Пирсона и Спирмена.")
        st.latex(r"NDVI = \frac{NIR-RED}{NIR+RED}")
    with st.expander("Ограничения исследования"):
        st.markdown("""
- Девять временных срезов с 1987 по 2025 год, а не ежегодные наблюдения.
- Контрольные и обучающие полигоны частично пересекаются; метрики предварительные. В одном историческом полигоне выявлено самопересечение.
- Класс суши не является самостоятельной картой деградации или пустыни Аралкум.
- SAVI, испаряемость и автоматическое обновление карт не реализованы. Обновление выполняется скриптами вручную.
- Климатические корреляции не устанавливают причинно-следственную связь.
""")


def main():
    st.set_page_config(page_title="Aral Sea Monitor", page_icon="🌍", layout="wide", initial_sidebar_state="collapsed")
    st.title("🌍 Aral Sea Monitor")
    st.markdown("Цифровые зеркала Арала — спутниковый и климатический мониторинг")
    df = load_data()
    overview, satellite, comparison, climate, results = st.tabs([
        "Обзор", "Спутниковый мониторинг", "Сравнение методов", "Климатический анализ", "Итоги исследования"
    ])
    with overview:
        render_overview(df)
    with satellite:
        render_satellite_analysis(df)
    with comparison:
        render_comparison()
    with climate:
        render_climate_analysis()
    with results:
        render_results(df)
    st.divider()
    st.caption("Aral Sea Monitor | Landsat · Google Earth Engine · ERA5-Land | 1987–2025")


if __name__ == "__main__":
    main()
