
import json
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress, pearsonr, spearmanr


# 1. Настройка путей

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "data/results"
PLOTS_DIR = RESULTS_DIR / "climate_plots"

CLIMATE_PATH = RESULTS_DIR / "climate_history.csv"
AREA_PATH = RESULTS_DIR / "aral_area_history.csv"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# 2. Загрузка данных

climate = pd.read_csv(CLIMATE_PATH)
area = pd.read_csv(AREA_PATH)

climate = climate.sort_values("year")
area = area.sort_values("year")

indicators = {
    "mean_temp_c": "Среднегодовая температура, °C",
    "summer_temp_c": "Летняя температура, °C",
    "precipitation_mm": "Годовые осадки, мм"
}


# 3. Проверка данных

print("\n=== ПРОВЕРКА ДАННЫХ ===")

print("Размер климатической таблицы:", climate.shape)
print("Размер таблицы площадей:", area.shape)

print("\nПропущенные значения:")
print(climate.isna().sum())

assert not climate.isna().any().any(), \
    "Обнаружены пропущенные значения"

assert climate["year"].tolist() == list(range(1987, 2026)), \
    "Неполный период климатических данных"

assert not area["year"].duplicated().any(), \
    "Обнаружены повторяющиеся годы"

assert not area[["year", "water_area_km2"]].isna().any().any(), \
    "Пропущенные значения в таблице площадей"


# 4. Описательная статистика

print("\n=== ОПИСАТЕЛЬНАЯ СТАТИСТИКА ===")

statistics = climate[list(indicators)].describe()

print(statistics.round(2))

statistics.to_csv(
    RESULTS_DIR / "climate_statistics.csv"
)


# 5. Анализ климатических трендов

print("\n=== КЛИМАТИЧЕСКИЕ ТРЕНДЫ ===")

trends = []

for column, label in indicators.items():

    regression = linregress(
        climate["year"],
        climate[column]
    )

    result = {
        "indicator": column,
        "trend_per_year": float(regression.slope),
        "trend_per_decade": float(regression.slope * 10),
        "r_squared": float(regression.rvalue ** 2),
        "p_value": float(regression.pvalue)
    }

    trends.append(result)

    print(f"\n{label}")
    print(f"Тренд за десятилетие: {regression.slope * 10:.3f}")
    print(f"R²: {regression.rvalue ** 2:.3f}")
    print(f"p-value: {regression.pvalue:.4f}")

trends_df = pd.DataFrame(trends)

trends_df.to_csv(
    RESULTS_DIR / "climate_trends.csv",
    index=False
)


# 6. Объединение таблиц по годам

merged = pd.merge(
    climate,
    area,
    on="year",
    how="inner",
    validate="one_to_one"
)

merged.to_csv(
    RESULTS_DIR / "climate_area_history.csv",
    index=False
)

print("\n=== ОБЪЕДИНЕННЫЕ ДАННЫЕ ===")
print(merged.to_string(index=False))

print("\nКоличество общих наблюдений:", len(merged))


# 7. Корреляционный анализ

print("\n=== КОРРЕЛЯЦИОННЫЙ АНАЛИЗ ===")

correlations = []

for column, label in indicators.items():

    x = merged[column]
    y = merged["water_area_km2"]

    pearson_r, pearson_p = pearsonr(x, y)
    spearman_r, spearman_p = spearmanr(x, y)

    result = {
        "indicator": column,
        "observations": len(merged),
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
        "spearman_r": float(spearman_r),
        "spearman_p": float(spearman_p)
    }

    correlations.append(result)

    print(f"\n{label}")
    print(f"Пирсон: {pearson_r:.3f}")
    print(f"Спирмен: {spearman_r:.3f}")
    print(f"p-value Пирсона: {pearson_p:.4f}")
    print(f"p-value Спирмена: {spearman_p:.4f}")

correlations_df = pd.DataFrame(correlations)

correlations_df.to_csv(
    RESULTS_DIR / "climate_correlations.csv",
    index=False
)


# 8. Графики климатических трендов

plt.rcParams["font.family"] = "DejaVu Sans"

for number, (column, label) in enumerate(
    indicators.items(), start=1
):

    regression = linregress(
        climate["year"],
        climate[column]
    )

    trend_line = (
        regression.intercept
        + regression.slope * climate["year"]
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(
        climate["year"],
        climate[column],
        marker="o",
        label="Фактические значения"
    )

    ax.plot(
        climate["year"],
        trend_line,
        linestyle="--",
        label="Линейный тренд"
    )

    ax.set_title(label + " (1987–2025)")
    ax.set_xlabel("Год")
    ax.set_ylabel(label)

    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / f"0{number}_{column}.png",
        dpi=200
    )

    plt.close(fig)


# 9. График площади Аральского моря

fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    area["year"],
    area["water_area_km2"],
    marker="o"
)

ax.set_title("Динамика площади Аральского моря")
ax.set_xlabel("Год")
ax.set_ylabel("Площадь, км²")

ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    PLOTS_DIR / "04_water_area.png",
    dpi=200
)

plt.close(fig)


# 10. Сопоставление температуры и площади

fig, ax = plt.subplots(figsize=(10, 6))

ax.scatter(
    merged["mean_temp_c"],
    merged["water_area_km2"],
    s=65
)

for _, row in merged.iterrows():

    ax.annotate(
        str(int(row["year"])),
        (
            row["mean_temp_c"],
            row["water_area_km2"]
        ),
        xytext=(5, 5),
        textcoords="offset points"
    )

ax.set_title("Связь температуры и площади моря")
ax.set_xlabel("Среднегодовая температура, °C")
ax.set_ylabel("Площадь моря, км²")

ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    PLOTS_DIR / "05_temperature_vs_area.png",
    dpi=200
)

plt.close(fig)


# 11. Корреляционная матрица

columns = [
    "mean_temp_c",
    "summer_temp_c",
    "precipitation_mm",
    "water_area_km2"
]

labels = [
    "Средняя температура",
    "Летняя температура",
    "Осадки",
    "Площадь моря"
]

matrix = merged[columns].corr()

fig, ax = plt.subplots(figsize=(9, 7))

image = ax.imshow(
    matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

ax.set_xticks(range(len(labels)))
ax.set_yticks(range(len(labels)))

ax.set_xticklabels(labels, rotation=30, ha="right")
ax.set_yticklabels(labels)

for i in range(len(labels)):
    for j in range(len(labels)):

        ax.text(
            j,
            i,
            f"{matrix.iloc[i, j]:.2f}",
            ha="center",
            va="center"
        )

fig.colorbar(image, ax=ax)

ax.set_title("Корреляционная матрица Пирсона")

fig.tight_layout()

fig.savefig(
    PLOTS_DIR / "06_correlation_matrix.png",
    dpi=200
)

plt.close(fig)


# 12. Сохранение итоговых результатов

summary = {
    "start_year": int(climate["year"].min()),
    "end_year": int(climate["year"].max()),
    "climate_observations": len(climate),
    "matched_observations": len(merged),
    "mean_temperature": float(climate["mean_temp_c"].mean()),
    "mean_summer_temperature": float(climate["summer_temp_c"].mean()),
    "mean_precipitation": float(climate["precipitation_mm"].mean()),
    "trends": trends,
    "correlations": correlations,
    "limitations": [
        "Only nine historical water area observations",
        "Water area data provenance requires verification",
        "Correlation does not establish causation",
        "Analysis covers the selected regional polygon"
    ]
}

with open(
    RESULTS_DIR / "climate_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        ensure_ascii=False,
        indent=4
    )

print("\n=== АНАЛИЗ УСПЕШНО ЗАВЕРШЕН ===")
print("Результаты сохранены:", RESULTS_DIR)
print("Графики сохранены:", PLOTS_DIR)
