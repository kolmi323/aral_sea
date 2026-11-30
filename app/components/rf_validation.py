
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "data/results"

METRICS_PATH = RESULTS_DIR / "historical_rf_metrics_2025.json"
BINARY_PATH = RESULTS_DIR / "method_comparison_2025.json"

COLORS = {
    "Precision": "#3978C5",
    "Recall": "#26966D",
    "F1-score": "#D6A23D"
}


@st.cache_data
def load_json(path, modified_time):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def render_overview(data):
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{data['accuracy']:.2%}"
    )

    col2.metric(
        "Cohen's Kappa",
        f"{data['kappa']:.4f}"
    )

    col3.metric(
        "Macro F1",
        f"{data['macro_f1']:.2%}"
    )

    col4.metric(
        "Balanced Accuracy",
        f"{data['balanced_accuracy']:.2%}"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Weighted F1",
        f"{data['weighted_f1']:.2%}"
    )

    col2.metric(
        "Обучающих образцов",
        f"{data['training_samples']:,}".replace(",", " ")
    )

    col3.metric(
        "Контрольных образцов",
        data["total_samples"]
    )

    col4.metric(
        "Год валидации",
        data["validation_year"]
    )

    years = ", ".join(
        str(year)
        for year in data["training_years"]
    )

    st.caption(
        f"Годы формирования обучающей выборки: {years}. "
        "Оценка выполнена на контрольных образцах "
        f"за {data['validation_year']} год."
    )


def render_sample_distribution(data):
    st.subheader("Характеристики выборок")

    rows = []

    for class_id in data["class_order"]:
        key = str(class_id)

        rows.append({
            "Класс": data["classes"][key]["name"],
            "Обучающая выборка": data[
                "training_distribution"
            ][key],
            "Контрольная выборка": data[
                "validation_distribution"
            ][key]
        })

    df = pd.DataFrame(rows)

    chart_data = df.melt(
        id_vars="Класс",
        var_name="Выборка",
        value_name="Количество образцов"
    )

    fig = px.bar(
        chart_data,
        x="Класс",
        y="Количество образцов",
        color="Выборка",
        barmode="group",
        text_auto=True,
        color_discrete_map={
            "Обучающая выборка": "#3978C5",
            "Контрольная выборка": "#26966D"
        }
    )

    fig.update_layout(
        height=380,
        xaxis_title=None,
        legend_title=None
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="rf_sample_distribution"
    )

    st.dataframe(
        df,
        hide_index=True,
        width="stretch"
    )


def render_confusion_matrix(data):
    st.subheader("Матрица ошибок Random Forest")

    names = [
        data["classes"][str(class_id)]["name"]
        for class_id in data["class_order"]
    ]

    matrix = data["confusion_matrix"]

    fig = px.imshow(
        matrix,
        x=names,
        y=names,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="equal",
        labels={
            "x": "Предсказанный класс",
            "y": "Фактический класс",
            "color": "Количество образцов"
        }
    )

    fig.update_layout(
        height=480,
        coloraxis_showscale=False
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="rf_multiclass_confusion"
    )

    correct = sum(
        matrix[index][index]
        for index in range(len(matrix))
    )

    total = sum(
        sum(row)
        for row in matrix
    )

    errors = total - correct

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Верных предсказаний",
        correct
    )

    col2.metric(
        "Ошибочных предсказаний",
        errors
    )

    col3.metric(
        "Доля ошибок",
        f"{errors / total:.2%}" if total else "—"
    )

    st.caption(
        "Строки матрицы соответствуют фактическим "
        "классам, столбцы — предсказанным. "
        "Диагональные элементы отражают "
        "правильно классифицированные образцы."
    )


def build_class_table(data):
    rows = []

    for class_id in data["class_order"]:
        values = data["classes"][str(class_id)]

        rows.append({
            "Класс": values["name"],
            "Precision, %": values["precision"] * 100,
            "Recall, %": values["recall"] * 100,
            "F1-score, %": values["f1"] * 100,
            "Support": values["support"]
        })

    return pd.DataFrame(rows)


def render_class_metrics(data):
    st.subheader("Качество классификации по классам")

    df = build_class_table(data)

    rows = []

    for _, row in df.iterrows():
        for metric in [
            "Precision",
            "Recall",
            "F1-score"
        ]:
            rows.append({
                "Класс": row["Класс"],
                "Метрика": metric,
                "Значение": row[f"{metric}, %"]
            })

    fig = px.bar(
        pd.DataFrame(rows),
        x="Класс",
        y="Значение",
        color="Метрика",
        barmode="group",
        text_auto=".2f",
        color_discrete_map=COLORS
    )

    fig.update_layout(
        height=420,
        xaxis_title=None,
        yaxis_title="Значение, %",
        yaxis_range=[0, 110],
        legend_title=None
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="rf_class_metrics"
    )

    st.dataframe(
        df.round(2),
        hide_index=True,
        width="stretch"
    )

    best = df.loc[df["F1-score, %"].idxmax()]
    worst = df.loc[df["F1-score, %"].idxmin()]

    st.markdown(
        f"Наибольшее значение F1-score получено "
        f"для класса **{best['Класс']}** "
        f"({best['F1-score, %']:.2f}%). "
        f"Наименьшее значение наблюдается "
        f"для класса **{worst['Класс']}** "
        f"({worst['F1-score, %']:.2f}%)."
    )


def collapse_confusion_matrix(data):
    matrix = data["confusion_matrix"]
    order = data["class_order"]

    water = order.index(0)

    nonwater = [
        index
        for index in range(len(order))
        if index != water
    ]

    true_negative = sum(
        matrix[i][j]
        for i in nonwater
        for j in nonwater
    )

    false_positive = sum(
        matrix[i][water]
        for i in nonwater
    )

    false_negative = sum(
        matrix[water][j]
        for j in nonwater
    )

    true_positive = matrix[water][water]

    return [
        [true_negative, false_positive],
        [false_negative, true_positive]
    ]


def render_binary_comparison(data):
    st.subheader(
        "Согласованность бинарной "
        "и трёхклассовой оценки"
    )

    if not BINARY_PATH.exists():
        st.warning(
            "Результаты бинарной классификации не найдены."
        )
        return

    binary = load_json(
        str(BINARY_PATH),
        BINARY_PATH.stat().st_mtime_ns
    )

    binary_metrics = binary["methods"]["random_forest"]

    collapsed = collapse_confusion_matrix(data)

    tn, fp = collapsed[0]
    fn, tp = collapsed[1]

    total = tn + fp + fn + tp

    if not total:
        st.warning("Матрица ошибок не содержит образцов.")
        return

    accuracy = (tn + tp) / total

    precision = (
        tp / (tp + fp)
        if tp + fp else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    calculated = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

    labels = {
        "accuracy": "Accuracy",
        "precision": "Precision воды",
        "recall": "Recall воды",
        "f1": "F1-score воды"
    }

    rows = []

    for key, label in labels.items():
        rows.append({
            "Показатель": label,
            "Бинарная оценка, %":
                binary_metrics[key] * 100,
            "Свёртка трёхклассовой матрицы, %":
                calculated[key] * 100,
            "Расхождение, п.п.":
                abs(
                    binary_metrics[key] - calculated[key]
                ) * 100
        })

    st.dataframe(
        pd.DataFrame(rows).round(4),
        hide_index=True,
        width="stretch"
    )

    fig = px.imshow(
        collapsed,
        x=["Не вода", "Вода"],
        y=["Не вода", "Вода"],
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="equal",
        labels={
            "x": "Предсказанный класс",
            "y": "Фактический класс",
            "color": "Количество образцов"
        }
    )

    fig.update_layout(
        height=360,
        coloraxis_showscale=False
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="rf_collapsed_confusion"
    )

    matrices_match = (
        collapsed == binary_metrics["confusion_matrix"]
    )

    metrics_match = all(
        abs(
            calculated[key] - binary_metrics[key]
        ) < 1e-8
        for key in calculated
    )

    samples_match = (
        total == binary["total_samples"]
    )

    years_match = (
        data["validation_year"] == binary["year"]
    )

    if (
        matrices_match
        and metrics_match
        and samples_match
        and years_match
    ):
        st.success(
            "Бинарная и трёхклассовая оценки "
            "полностью согласуются. Свёртка матрицы "
            "3 × 3 воспроизводит ранее полученную "
            "матрицу 2 × 2 и соответствующие метрики."
        )
    else:
        st.warning(
            "Обнаружено расхождение между результатами. "
            "Необходимо проверить модель, год валидации "
            "и контрольную выборку."
        )

    st.caption(
        "Согласованность расчётов не является "
        "независимой оценкой точности модели."
    )


def render_error_analysis(data):
    st.subheader("Анализ ошибок классификации")

    matrix = data["confusion_matrix"]

    names = [
        data["classes"][str(class_id)]["name"]
        for class_id in data["class_order"]
    ]

    rows = []

    for i, actual in enumerate(names):
        for j, predicted in enumerate(names):
            if i != j and matrix[i][j] > 0:
                rows.append({
                    "Фактический класс": actual,
                    "Предсказанный класс": predicted,
                    "Количество ошибок": matrix[i][j]
                })

    if not rows:
        st.success(
            "Ошибки на контрольной выборке отсутствуют."
        )
        return

    df = pd.DataFrame(rows).sort_values(
        "Количество ошибок",
        ascending=False
    )

    df["Направление ошибки"] = (
        df["Фактический класс"]
        + " → "
        + df["Предсказанный класс"]
    )

    fig = px.bar(
        df,
        x="Количество ошибок",
        y="Направление ошибки",
        orientation="h",
        text_auto=True,
        color_discrete_sequence=["#D6A23D"]
    )

    fig.update_layout(
        height=330,
        yaxis_title=None,
        yaxis_autorange="reversed"
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="rf_error_analysis"
    )

    st.dataframe(
        df.drop(columns="Направление ошибки"),
        hide_index=True,
        width="stretch"
    )

    total_errors = int(
        df["Количество ошибок"].sum()
    )

    water_index = data["class_order"].index(0)

    water_errors = (
        sum(matrix[water_index])
        - matrix[water_index][water_index]
        + sum(
            row[water_index]
            for row in matrix
        )
        - matrix[water_index][water_index]
    )

    other_errors = total_errors - water_errors

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Всего ошибок",
        total_errors
    )

    col2.metric(
        "Ошибок выделения воды",
        water_errors
    )

    col3.metric(
        "Ошибок между сушей и растительностью",
        other_errors
    )

    st.markdown(
        f"Из {total_errors} ошибок классификации "
        f"{other_errors} связаны с разграничением "
        "суши и растительности, а "
        f"{water_errors} — с выделением "
        "водной поверхности."
    )

    st.caption(
        "Ошибки между сушей и растительностью "
        "не изменяют бинарную классификацию воды, "
        "но влияют на общую точность "
        "трёхклассовой модели."
    )


def render_conclusions(data):
    st.subheader("Результаты оценки Random Forest")

    water = data["classes"]["0"]

    st.markdown(
        f"""
1. Общая точность трёхклассовой классификации
   составила **{data['accuracy']:.2%}**.

2. Коэффициент Cohen's Kappa составил
   **{data['kappa']:.4f}**.

3. Среднее значение F1-score по трём классам
   составило **{data['macro_f1']:.2%}**.

4. Для класса водной поверхности получены
   Precision **{water['precision']:.2%}**,
   Recall **{water['recall']:.2%}**
   и F1-score **{water['f1']:.2%}**.

5. Полученные показатели характеризуют качество
   классификации на используемой контрольной
   выборке за {data['validation_year']} год.
        """
    )


def render_methodology(data):
    with st.expander(
        "Методология и ограничения трёхклассовой оценки"
    ):
        st.markdown(
            """
### Методика оценки

Модель Random Forest обучается на объединённой
исторической выборке спутниковых наблюдений.

Контрольная выборка включает три класса:

- вода;
- растительность;
- суша.

На основе матрицы ошибок рассчитываются общая
точность, коэффициент Cohen's Kappa, Precision,
Recall и F1-score для каждого класса.

Macro F1 представляет собой среднее арифметическое
значений F1-score по всем классам.

Weighted F1 учитывает количество контрольных
образцов каждого класса.

Balanced Accuracy представляет собой среднее
значение Recall по всем классам.
            """
        )

        st.latex(
            r"Accuracy = \frac{\sum_i M_{ii}}{N}"
        )

        st.latex(
            r"Precision_i = \frac{TP_i}{TP_i+FP_i}"
        )

        st.latex(
            r"Recall_i = \frac{TP_i}{TP_i+FN_i}"
        )

        st.latex(
            r"F1_i = "
            r"\frac{2 Precision_i Recall_i}"
            r"{Precision_i+Recall_i}"
        )

        st.latex(
            r"MacroF1 = \frac{1}{K}\sum_{i=1}^{K}F1_i"
        )

        st.latex(
            r"\kappa = \frac{p_o-p_e}{1-p_e}"
        )

        st.markdown(
            """
### Ограничения

- Оценка выполнена для одного года наблюдений.
- Контрольная выборка сбалансирована по классам,
  но не отражает их реальные территориальные доли.
- Пространственная независимость обучающих
  и контрольных образцов требует отдельной проверки.
- Полученные показатели нельзя автоматически
  распространять на остальные исторические годы.
- Точность классификации образцов не является
  прямой оценкой погрешности площади моря.
            """
        )


def render_downloads(data):
    st.subheader("Экспорт результатов классификации")

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            label="Скачать полные метрики (JSON)",
            data=json.dumps(
                data,
                ensure_ascii=False,
                indent=4
            ).encode("utf-8"),
            file_name="historical_rf_metrics_2025.json",
            mime="application/json",
            key="download_rf_metrics_json"
        )

    with col2:
        st.download_button(
            label="Скачать метрики по классам (CSV)",
            data=build_class_table(data).to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="rf_class_metrics_2025.csv",
            mime="text/csv",
            key="download_rf_class_metrics"
        )


def render_rf_validation():
    st.header(
        "Трёхклассовая классификация Random Forest"
    )

    st.markdown(
        "Оценка качества исторической модели "
        "Random Forest при выделении водной поверхности, "
        "растительности и суши по спутниковым данным Landsat."
    )

    if not METRICS_PATH.exists():
        st.warning(
            "Файл результатов трёхклассовой "
            "классификации не найден."
        )
        return

    try:
        data = load_json(
            str(METRICS_PATH),
            METRICS_PATH.stat().st_mtime_ns
        )
    except (OSError, ValueError) as error:
        st.error(
            f"Ошибка загрузки результатов: {error}"
        )
        return

    render_overview(data)

    st.divider()

    render_sample_distribution(data)

    st.divider()

    render_confusion_matrix(data)
    render_class_metrics(data)

    st.divider()

    render_binary_comparison(data)

    st.divider()

    render_error_analysis(data)

    st.divider()

    render_conclusions(data)
    render_methodology(data)
    render_downloads(data)
