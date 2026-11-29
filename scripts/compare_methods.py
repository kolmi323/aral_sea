import json
from pathlib import Path

from gee.client import initialize
from gee.region import get_aral_region
from gee.landsat import get_landsat_collection
from gee.preprocessing import create_composite
from gee.historical_training import get_combined_training_samples
from gee.training_data import (
    load_validation_polygons,
    extract_training_samples
)
from gee.random_forest import train_classifier
from gee.method_comparison import (
    NDVI_THRESHOLD,
    compare_methods,
    calculate_metrics
)


def main():
    initialize()

    region = get_aral_region()

    training_samples = get_combined_training_samples()
    classifier = train_classifier(training_samples)

    collection = get_landsat_collection(2025)
    composite = create_composite(collection, region)

    validation_polygons = load_validation_polygons()

    validation_samples = extract_training_samples(
        composite,
        validation_polygons,
        samples_per_class=150
    )

    comparison = compare_methods(
        classifier,
        validation_samples
    )

    results = {
        "year": 2025,
        "ndvi_threshold": NDVI_THRESHOLD,
        "total_samples": comparison["total_samples"],
        "class_distribution": comparison["class_distribution"],
        "ndvi_valid_samples": comparison["ndvi_valid_samples"],
        "ndvi_valid_distribution": comparison["ndvi_valid_distribution"],
        "methods": {}
    }

    print(f"Всего образцов: {results['total_samples']}")
    print(f"Распределение: {results['class_distribution']}")

    coverage = (
        results["ndvi_valid_samples"]
        / results["total_samples"] * 100
    )

    print(f"NDVI: корректных значений {results['ndvi_valid_samples']}")
    print(f"Покрытие NDVI: {coverage:.2f}%")
    print(f"Распределение NDVI: {results['ndvi_valid_distribution']}")

    for name in ["random_forest", "ndvi"]:
        metrics = calculate_metrics(comparison[name])

        results["methods"][name] = metrics

        print(f"\nМетод: {name}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1-score: {metrics['f1']:.4f}")
        print(f"Матрица ошибок: {metrics['confusion_matrix']}")

    valid_metrics = calculate_metrics(
        comparison["ndvi_valid_only"]
    )

    results["ndvi_valid_only"] = valid_metrics

    print("\nNDVI только на пикселях с допустимыми значениями:")
    print(f"Accuracy: {valid_metrics['accuracy']:.4f}")
    print(f"F1-score воды: {valid_metrics['f1']:.4f}")

    path = Path("data/results/method_comparison_2025.json")
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print(f"\nРезультаты сохранены: {path}")


if __name__ == "__main__":
    main()
