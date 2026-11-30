
import json
from pathlib import Path

from gee.client import initialize
from gee.region import get_aral_region
from gee.landsat import get_landsat_collection
from gee.preprocessing import create_composite
from gee.historical_training import (
    TRAINING_YEARS,
    get_combined_training_samples
)
from gee.training_data import (
    load_validation_polygons,
    extract_training_samples
)
from gee.random_forest import train_classifier
from gee.validation import (
    calculate_validation_metrics,
    calculate_f1_scores
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_PATH = (
    ROOT
    / "data"
    / "results"
    / "historical_rf_metrics_2025.json"
)

VALIDATION_YEAR = 2025

CLASS_NAMES = {
    "0": "Вода",
    "1": "Растительность",
    "2": "Суша"
}


def calculate_summary(scores):
    total_support = sum(
        values["support"]
        for values in scores.values()
    )

    macro_f1 = sum(
        values["f1"]
        for values in scores.values()
    ) / len(scores)

    weighted_f1 = (
        sum(
            values["f1"] * values["support"]
            for values in scores.values()
        ) / total_support
        if total_support else 0
    )

    balanced_accuracy = sum(
        values["recall"]
        for values in scores.values()
    ) / len(scores)

    return {
        "total_samples": total_support,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "balanced_accuracy": balanced_accuracy
    }


def save_results(results):
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=4
        )


def print_results(results):
    print("\n" + "=" * 60)
    print("ТРЁХКЛАССОВАЯ ВАЛИДАЦИЯ RANDOM FOREST")
    print("=" * 60)

    print(
        f"Год валидации: "
        f"{results['validation_year']}"
    )

    print(
        f"Обучающие годы: "
        f"{results['training_years']}"
    )

    print(
        f"Обучающих образцов: "
        f"{results['training_samples']}"
    )

    print(
        f"Контрольных образцов: "
        f"{results['total_samples']}"
    )

    print(
        f"Accuracy: "
        f"{results['accuracy']:.4f}"
    )

    print(
        f"Kappa: "
        f"{results['kappa']:.4f}"
    )

    print(
        f"Macro F1: "
        f"{results['macro_f1']:.4f}"
    )

    print(
        f"Weighted F1: "
        f"{results['weighted_f1']:.4f}"
    )

    print(
        f"Balanced Accuracy: "
        f"{results['balanced_accuracy']:.4f}"
    )

    print("\nМатрица ошибок:")

    for row in results["confusion_matrix"]:
        print(row)

    print("\nМетрики по классам:")

    for class_id, values in results["classes"].items():
        print(f"\nКласс {class_id}: {values['name']}")
        print(f"Precision: {values['precision']:.4f}")
        print(f"Recall: {values['recall']:.4f}")
        print(f"F1-score: {values['f1']:.4f}")
        print(f"Support: {values['support']}")


def main():
    initialize()

    region = get_aral_region()

    print("Формирование исторической обучающей выборки...")

    training_samples = get_combined_training_samples()

    training_count = training_samples.size().getInfo()

    training_distribution = (
        training_samples
        .aggregate_histogram("class")
        .getInfo()
    )

    print(f"Обучающих образцов: {training_count}")
    print(f"Распределение: {training_distribution}")

    print("\nОбучение Random Forest...")

    classifier = train_classifier(training_samples)

    print("\nПодготовка спутникового композита...")

    collection = get_landsat_collection(
        VALIDATION_YEAR
    )

    composite = create_composite(
        collection,
        region
    )

    print("\nФормирование контрольной выборки...")

    validation_polygons = load_validation_polygons()

    validation_samples = extract_training_samples(
        composite,
        validation_polygons,
        samples_per_class=150
    )

    validation_count = (
        validation_samples.size().getInfo()
    )

    validation_distribution = (
        validation_samples
        .aggregate_histogram("class")
        .getInfo()
    )

    print(f"Контрольных образцов: {validation_count}")
    print(f"Распределение: {validation_distribution}")

    print("\nРасчёт метрик классификации...")

    metrics = calculate_validation_metrics(
        classifier,
        validation_samples
    )

    scores = calculate_f1_scores(metrics)

    summary = calculate_summary(scores)

    if summary["total_samples"] != validation_count:
        raise ValueError(
            "Количество образцов не соответствует "
            "размеру матрицы ошибок"
        )

    for class_id, values in scores.items():
        if values["support"] == 0:
            raise ValueError(
                f"Отсутствуют контрольные образцы "
                f"класса {class_id}"
            )

        values["name"] = CLASS_NAMES[class_id]

    results = {
        "method": "Random Forest",
        "classification_type": "multiclass",
        "validation_year": VALIDATION_YEAR,
        "training_years": list(TRAINING_YEARS),
        "training_samples": training_count,
        "training_distribution": training_distribution,
        "validation_distribution": validation_distribution,
        "class_order": [0, 1, 2],
        "accuracy": metrics["accuracy"],
        "kappa": metrics["kappa"],
        "confusion_matrix": metrics["confusion_matrix"],
        "classes": scores,
        **summary
    }

    save_results(results)

    print_results(results)

    print(f"\nРезультаты сохранены: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
