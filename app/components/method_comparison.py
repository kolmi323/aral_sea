from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data/results/methods_area_comparison.csv"


@st.cache_data
def load_comparison():
    return pd.read_csv(DATA_PATH).sort_values("year")


def render_method_comparison():
    df = load_comparison()

    st.header("Сравнение методов NDVI и Random Forest")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["year"],
            y=df["rf_area_km2"],
            mode="lines+markers",
            name="Random Forest"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["year"],
            y=df["ndvi_area_km2"],
            mode="lines+markers",
            name="NDVI"
        )
    )

    fig.update_layout(
        xaxis_title="Год",
        yaxis_title="Площадь воды, км²",
        hovermode="x unified",
        height=500
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Расхождения между методами")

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
        use_container_width=True
    )

    max_difference = df.loc[
        df["difference_percent"].abs().idxmax()
    ]

    st.warning(
        f"Наибольшее расхождение наблюдается в "
        f"{int(max_difference['year'])} году: "
        f"{max_difference['difference_percent']:+.2f}%."
    )
