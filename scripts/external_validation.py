
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

REFERENCE_PATH = (
    ROOT / "data/reference/aral_reference_areas.csv"
)

COMPARISON_PATH = (
    ROOT / "data/results/methods_area_comparison.csv"
)

OUTPUT_PATH = (
    ROOT / "data/results/external_validation.csv"
)

SUMMARY_PATH = (
    ROOT / "data/results/external_validation_summary.csv"
)


def load_data():
    reference = pd.read_csv(REFERENCE_PATH)
    comparison = pd.read_csv(COMPARISON_PATH)

    merged = reference.merge(
        comparison,
        on="year",
        how="inner",
        validate="one_to_one"
    )

    if merged.empty:
        raise ValueError("Нет совпадающих годов наблюдений.")

    if (merged["reference_area_km2"] <= 0).any():
        raise ValueError("Некорректная эталонная площадь.")

    return merged.sort_values("year")


def calculate_validation(df):
    records = []

    methods = {
        "Random Forest": "rf_area_km2",
        "NDVI": "ndvi_area_km2"
    }

    for _, row in df.iterrows():
        reference_area = float(row["reference_area_km2"])

        for method, column in methods.items():
            estimated_area = float(row[column])

            difference = estimated_area - reference_area

            difference_percent = (
                difference / reference_area * 100
            )

            records.append({
                "year": int(row["year"]),
                "method": method,
                "reference_area_km2": reference_area,
                "estimated_area_km2": estimated_area,
                "difference_km2": difference,
                "absolute_difference_km2": abs(difference),
                "difference_percent": difference_percent,
                "absolute_difference_percent": abs(
                    difference_percent
                ),
                "source": row["source"]
            })

    return pd.DataFrame(records)


def calculate_summary(df):
    records = []

    for method, group in df.groupby("method"):
        errors = group["difference_km2"].to_numpy()

        mae = np.mean(np.abs(errors))

        rmse = np.sqrt(
            np.mean(np.square(errors))
        )

        mape = group[
            "absolute_difference_percent"
        ].mean()

        bias = np.mean(errors)

        max_error = group[
            "absolute_difference_percent"
        ].max()

        correlation = group[
            "estimated_area_km2"
        ].corr(
            group["reference_area_km2"]
        )

        records.append({
            "method": method,
            "observations": len(group),
            "mae_km2": mae,
            "rmse_km2": rmse,
            "mape_percent": mape,
            "bias_km2": bias,
            "max_absolute_difference_percent": max_error,
            "pearson_correlation": correlation
        })

    return pd.DataFrame(records)


def main():
    df = load_data()

    results = calculate_validation(df)

    summary = calculate_summary(results)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.round(4).to_csv(
        OUTPUT_PATH,
        index=False
    )

    summary.round(4).to_csv(
        SUMMARY_PATH,
        index=False
    )

    print("\nВнешняя верификация результатов")
    print("=" * 65)

    for _, row in results.iterrows():
        print(
            f"{int(row['year'])} | "
            f"{row['method']:<15} | "
            f"Источник: {row['reference_area_km2']:.2f} | "
            f"Модель: {row['estimated_area_km2']:.2f} | "
            f"Отклонение: {row['difference_percent']:+.3f}%"
        )

    print("\nСводные результаты:")

    print(
        summary.round(4).to_string(index=False)
    )

    print(f"\nПодробные результаты: {OUTPUT_PATH}")
    print(f"Сводные результаты: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
