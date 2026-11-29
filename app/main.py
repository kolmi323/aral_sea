from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

from components.map_view import create_map
from components.method_comparison import render_method_comparison


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/results/aral_area_history.csv"


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH).sort_values("year")


def main():
    st.set_page_config(
        page_title="Aral Sea Monitor",
        page_icon="🌍",
        layout="wide"
    )

    st.title("Aral Sea Monitor")
    st.subheader("Мониторинг экологической катастрофы Аральского моря")

    df = load_data()

    years = df["year"].tolist()

    left, right = st.columns(2)

    with left:
        year_start = st.selectbox(
            "Начальный год",
            years,
            index=0
        )

    with right:
        year_end = st.selectbox(
            "Конечный год",
            years,
            index=len(years) - 1
        )

    start_area = df.loc[
        df["year"] == year_start,
        "water_area_km2"
    ].iloc[0]

    end_area = df.loc[
        df["year"] == year_end,
        "water_area_km2"
    ].iloc[0]

    change = (end_area - start_area) / start_area * 100

    col1, col2, col3 = st.columns(3)

    col1.metric(
        f"Площадь в {year_start} году",
        f"{start_area:,.0f} км²"
    )

    col2.metric(
        f"Площадь в {year_end} году",
        f"{end_area:,.0f} км²"
    )

    col3.metric(
        "Изменение площади",
        f"{change:+.2f}%"
    )

    st.header("Сравнение спутниковой классификации")

    map_left, map_right = st.columns(2)

    with map_left:
        st.subheader(f"{year_start} год")

        st_folium(
            create_map(year_start),
            height=500,
            width=None,
            returned_objects=[],
            key=f"map_left_{year_start}"
        )

    with map_right:
        st.subheader(f"{year_end} год")

        st_folium(
            create_map(year_end),
            height=500,
            width=None,
            returned_objects=[],
            key=f"map_right_{year_end}"
        )

    st.caption(
        "Синий — вода | Зелёный — растительность | "
        "Жёлтый — суша. "
        "Классификация выполнена методом Random Forest."
    )

    st.divider()

    st.header("Динамика площади Аральского моря")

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

    fig.update_layout(
        height=450,
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.header("Исторические данные")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Источник: Landsat, Google Earth Engine. "
        "Классификация Random Forest. "
        "Площади являются предварительными модельными оценками."
    )

    st.divider()

    render_method_comparison()


if __name__ == "__main__":
    main()
