
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/results/disagreement"
DATA_PATH = DATA_DIR / "disagreement_statistics.csv"

COLORS = {
    "both_water_pixels": "#2166AC",
    "ndvi_only_pixels": "#E74C3C",
    "rf_only_pixels": "#8E44AD",
    "both_nonwater_pixels": "#D9D9D9"
}

LABELS = {
    "both_water_pixels": "Вода по обоим методам",
    "ndvi_only_pixels": "Вода только по NDVI",
    "rf_only_pixels": "Вода только по Random Forest",
    "both_nonwater_pixels": "Не вода по обоим методам"
}


@st.cache_data
def load_spatial_statistics():
    return pd.read_csv(DATA_PATH).sort_values("year")


def format_number(value):
    return f"{int(value):,}".replace(",", " ")


def render_spatial_metrics(row):
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Совпадение методов",
        f"{row['agreement_percent']:.2f}%"
    )

    col2.metric(
        "Расхождение методов",
        f"{row['disagreement_percent']:.2f}%"
    )

    col3.metric(
        "IoU водной поверхности",
        f"{row['water_iou']:.2%}"
    )

    col4.metric(
        "Несовпадающие пиксели",
        format_number(
            row["ndvi_only_pixels"] + row["rf_only_pixels"]
        )
    )


def render_spatial_legend():
    html = ""

    for key, color in COLORS.items():
        html += f"""
        <div style="display:flex;
                    align-items:center;
                    margin-bottom:12px;">
            <span style="background:{color};
                         width:18px;
                         height:18px;
                         border-radius:3px;
                         margin-right:10px;">
            </span>
            {LABELS[key]}
        </div>
        """

    st.markdown(html, unsafe_allow_html=True)


def render_pixel_distribution(row):
    columns = [
        "both_water_pixels",
        "ndvi_only_pixels",
        "rf_only_pixels"
    ]

    distribution = pd.DataFrame({
        "Категория": [LABELS[key] for key in columns],
        "Пиксели": [int(row[key]) for key in columns]
    })

    fig = px.pie(
        distribution,
        names="Категория",
        values="Пиксели",
        hole=0.45,
        color="Категория",
        color_discrete_map={
            LABELS[key]: COLORS[key]
            for key in columns
        }
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent",
        hovertemplate=(
            "%{label}<br>"
            "Пиксели: %{value:,}<br>"
            "Доля: %{percent}<extra></extra>"
        )
    )

    fig.update_layout(
        height=350,
        showlegend=False,
        margin=dict(l=10, r=10, t=20, b=20)
    )

    st.plotly_chart(fig, width="stretch")


def render_disagreement_map(year, row):
    image_path = DATA_DIR / f"disagreement_{year}.png"

    left, right = st.columns([1.2, 1])

    with left:
        st.markdown(f"#### Карта расхождений за {year} год")

        if image_path.exists():
            st.image(
                str(image_path),
                width="stretch"
            )

            st.download_button(
                label="Скачать карту (PNG)",
                data=image_path.read_bytes(),
                file_name=image_path.name,
                mime="image/png",
                key=f"download_disagreement_{year}"
            )
        else:
            st.warning("Карта расхождений не найдена.")

    with right:
        st.markdown("#### Условные обозначения")

        render_spatial_legend()

        st.caption(
            "Прозрачные участки исключены из сравнения."
        )

        st.markdown("#### Структура водных пикселей")

        render_pixel_distribution(row)

        st.caption(
            "Диаграмма учитывает только пиксели, "
            "отнесённые к воде хотя бы одним методом."
        )

        st.metric(
            "Вода только по NDVI",
            format_number(row["ndvi_only_pixels"])
        )

        st.metric(
            "Вода только по Random Forest",
            format_number(row["rf_only_pixels"])
        )


def render_iou_chart(df):
    st.subheader("Динамика пространственного совпадения")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["year"],
            y=df["water_iou"] * 100,
            mode="lines+markers",
            name="IoU водной поверхности",
            line=dict(color="#2166AC", width=3),
            marker=dict(size=9)
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["year"],
            y=df["agreement_percent"],
            mode="lines+markers",
            name="Общее совпадение",
            line=dict(
                color="#26966D",
                width=2,
                dash="dash"
            ),
            marker=dict(size=7)
        )
    )

    fig.update_layout(
        height=420,
        xaxis_title="Год",
        yaxis_title="Совпадение, %",
        yaxis_range=[0, 105],
        hovermode="x unified",
        legend_title=None,
        xaxis=dict(
            tickmode="array",
            tickvals=df["year"].tolist()
        )
    )

    st.plotly_chart(fig, width="stretch")

    st.caption(
        "Общее совпадение учитывает водные и неводные "
        "пиксели. IoU характеризует совпадение "
        "непосредственно водной поверхности."
    )


def render_disagreement_chart(df):
    st.subheader("Динамика несовпадающих пикселей")

    fig = go.Figure()

    for column in [
        "ndvi_only_pixels",
        "rf_only_pixels"
    ]:
        fig.add_trace(
            go.Bar(
                x=df["year"],
                y=df[column],
                name=LABELS[column],
                marker_color=COLORS[column]
            )
        )

    fig.update_layout(
        barmode="stack",
        height=420,
        xaxis_title="Год",
        yaxis_title="Количество пикселей",
        hovermode="x unified",
        legend_title=None,
        xaxis=dict(
            tickmode="array",
            tickvals=df["year"].tolist()
        )
    )

    st.plotly_chart(fig, width="stretch")


def render_spatial_table(df):
    st.subheader("Результаты пространственного анализа")

    table = df.copy()

    table["water_iou"] = table["water_iou"] * 100

    table = table.rename(columns={
        "year": "Год",
        "valid_pixels": "Исследуемые пиксели",
        "both_water_pixels": "Вода по обоим методам",
        "ndvi_only_pixels": "Только NDVI",
        "rf_only_pixels": "Только Random Forest",
        "both_nonwater_pixels": "Не вода по обоим методам",
        "agreement_percent": "Совпадение, %",
        "disagreement_percent": "Расхождение, %",
        "water_iou": "IoU, %"
    })

    st.dataframe(
        table.round(2),
        hide_index=True,
        width="stretch"
    )

    st.download_button(
        label="Скачать пространственный анализ (CSV)",
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name="disagreement_statistics.csv",
        mime="text/csv",
        key="download_spatial_statistics"
    )


def render_spatial_summary(df):
    st.subheader("Основные результаты анализа")

    min_iou = df.loc[df["water_iou"].idxmin()]
    max_iou = df.loc[df["water_iou"].idxmax()]

    max_disagreement = df.loc[
        df["disagreement_percent"].idxmax()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Средний IoU",
        f"{df['water_iou'].mean():.2%}"
    )

    col2.metric(
        f"Минимальный IoU ({int(min_iou['year'])} г.)",
        f"{min_iou['water_iou']:.2%}"
    )

    col3.metric(
        f"Максимальный IoU ({int(max_iou['year'])} г.)",
        f"{max_iou['water_iou']:.2%}"
    )

    st.markdown(
        f"Наибольшее общее пространственное расхождение "
        f"между методами наблюдается в "
        f"{int(max_disagreement['year'])} году "
        f"и составляет "
        f"{max_disagreement['disagreement_percent']:.2f}% "
        "от числа совместно анализируемых пикселей."
    )

    st.markdown(
        "Пространственные расхождения могут быть связаны "
        "с особенностями спектрального отражения мелководья, "
        "влажных грунтов, солончаков и переходных участков "
        "между водной поверхностью и сушей."
    )

    st.info(
        "Близкие значения общей площади водной поверхности "
        "не обязательно свидетельствуют о высоком "
        "пространственном совпадении результатов. "
        "Поэтому сравнение площадей необходимо дополнять "
        "попиксельным анализом и расчётом IoU."
    )

    st.caption(
        "Пространственное совпадение характеризует "
        "согласованность методов, но не является "
        "независимой оценкой их точности."
    )


def render_spatial_methodology():
    with st.expander("Методика пространственного анализа"):
        st.markdown(
            "Сравнение выполняется попиксельно на основе "
            "геопривязанных растров Random Forest и NDVI "
            "с одинаковой системой координат, "
            "разрешением и пространственным охватом."
        )

        st.markdown(
            "В анализ включаются только пиксели, "
            "для которых имеются данные обоих методов."
        )

        st.latex(
            r"IoU = \frac{|W_{RF} \cap W_{NDVI}|}"
            r"{|W_{RF} \cup W_{NDVI}|}"
        )

        st.markdown(
            "IoU (Intersection over Union) — отношение "
            "числа совпадающих водных пикселей к числу "
            "пикселей, определённых как вода хотя бы "
            "одним из методов."
        )

        st.latex(
            r"A = \frac{N_{ww}+N_{nn}}{N_{valid}}"
            r"\cdot 100\%"
        )

        st.markdown(
            "Общее совпадение определяется отношением "
            "количества совпадающих водных и неводных "
            "пикселей к общему числу анализируемых пикселей."
        )

        st.caption(
            "Исходное разрешение экспортированных "
            "растров — 120 м в проекции EPSG:3857. "
            "Метрики рассчитываются до уменьшения "
            "изображений для визуализации."
        )


def render_spatial_analysis():
    st.header("Пространственный анализ расхождений")

    st.markdown(
        "Попиксельное сравнение результатов классификации "
        "Random Forest и NDVI для выявления территорий "
        "с различающимися оценками водной поверхности."
    )

    if not DATA_PATH.exists():
        st.warning(
            "Результаты пространственного анализа не найдены."
        )
        return

    df = load_spatial_statistics()

    if df.empty:
        st.warning("Таблица пространственного анализа пуста.")
        return

    years = df["year"].astype(int).tolist()

    default_year = 2010 if 2010 in years else years[-1]

    year = st.selectbox(
        "Год пространственного сравнения",
        years,
        index=years.index(default_year),
        key="spatial_analysis_year"
    )

    row = df.loc[df["year"] == year].iloc[0]

    render_spatial_metrics(row)
    render_disagreement_map(year, row)

    st.divider()

    render_iou_chart(df)
    render_disagreement_chart(df)
    render_spatial_table(df)
    render_spatial_summary(df)
    render_spatial_methodology()
