from gee.client import initialize
from gee.region import get_aral_region
from gee.landsat import get_landsat_collection
from gee.preprocessing import create_composite
from gee.training_data import (
    load_training_polygons,
    extract_training_samples
)
from gee.random_forest import (
    train_classifier,
    classify_image,
    get_training_accuracy
)
from gee.visualization import save_classification_map


def main():
    initialize()

    year = 2025

    region = get_aral_region()

    collection = get_landsat_collection(year)
    composite = create_composite(collection, region)

    polygons = load_training_polygons()

    samples = extract_training_samples(
        composite,
        polygons
    )

    print(f"Количество обучающих образцов: {samples.size().getInfo()}")

    classifier = train_classifier(samples)

    print("Random Forest обучен")

    metrics = get_training_accuracy(classifier, samples)

    print(f"Точность на обучающей выборке: {metrics['accuracy']:.4f}")
    print(f"Матрица ошибок: {metrics['matrix']}")

    classified = classify_image(
        composite,
        classifier
    )

    output_path = save_classification_map(
        composite,
        classified,
        f"data/results/classification_{year}.html"
    )

    print(f"Карта сохранена: {output_path}")


if __name__ == "__main__":
    main()
