import json
from pathlib import Path

from gee.client import initialize
from gee.region import get_aral_region
from gee.landsat import get_landsat_collection
from gee.preprocessing import create_composite
from gee.training_data import (
    load_training_polygons,
    load_validation_polygons,
    extract_training_samples
)
from gee.random_forest import train_classifier
from gee.validation import (
    calculate_validation_metrics,
    calculate_f1_scores
)


def save_metrics(metrics, path):
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)


def main():
    initialize()

    year = 2025
    region = get_aral_region()

    collection = get_landsat_collection(year)
    composite = create_composite(collection, region)

    training_polygons = load_training_polygons()
    validation_polygons = load_validation_polygons()

    training_samples = extract_training_samples(
        composite,
        training_polygons,
        samples_per_class=300
    )

    validation_samples = extract_training_samples(
        composite,
        validation_polygons,
        samples_per_class=150
    )

    classifier = train_classifier(training_samples)

    print("Random Forest обучен")
    print(f"Обучающих образцов: {training_samples.size().getInfo()}")
    print(f"Проверочных образцов: {validation_samples.size().getInfo()}")

    metrics = calculate_validation_metrics(
        classifier,
        validation_samples
    )

    metrics["classes"] = calculate_f1_scores(metrics)
    metrics["year"] = year

    print(f"\nAccuracy: {metrics['accuracy']:.4f}")
    print(f"Kappa: {metrics['kappa']:.4f}")

    for class_id, values in metrics["classes"].items():
        print(f"\nКласс {class_id}:")
        print(f"Precision: {values['precision']:.4f}")
        print(f"Recall: {values['recall']:.4f}")
        print(f"F1-score: {values['f1']:.4f}")

    print(f"\nМатрица ошибок: {metrics['confusion_matrix']}")

    save_metrics(
        metrics,
        "data/results/random_forest_metrics.json"
    )

    print("\nМетрики сохранены")


if __name__ == "__main__":
    main()
