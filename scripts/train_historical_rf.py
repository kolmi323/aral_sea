from gee.client import initialize
from gee.region import get_aral_region
from gee.landsat import get_landsat_collection
from gee.preprocessing import create_composite
from gee.training_data import (
    load_validation_polygons,
    extract_training_samples
)
from gee.historical_training import (
    TRAINING_YEARS,
    get_combined_training_samples
)
from gee.random_forest import (
    train_classifier,
    classify_image
)
from gee.validation import (
    calculate_validation_metrics,
    calculate_f1_scores
)
from gee.area import calculate_water_area
from gee.visualization import save_classification_map


def validate_classifier(classifier, image):
    polygons = load_validation_polygons()

    samples = extract_training_samples(
        image,
        polygons,
        samples_per_class=150
    )

    metrics = calculate_validation_metrics(
        classifier,
        samples
    )

    scores = calculate_f1_scores(metrics)

    print(f"\nAccuracy 2025: {metrics['accuracy']:.4f}")
    print(f"Матрица ошибок: {metrics['confusion_matrix']}")

    for class_id, values in scores.items():
        print(f"Класс {class_id}: F1 = {values['f1']:.4f}")


def main():
    initialize()

    region = get_aral_region()

    samples = get_combined_training_samples()

    print("Количество обучающих образцов:", samples.size().getInfo())
    print("Распределение:", samples.aggregate_histogram("class").getInfo())

    classifier = train_classifier(samples)

    print("Random Forest обучен")

    for year in TRAINING_YEARS:
        print(f"\nОбработка {year} года")

        collection = get_landsat_collection(year)
        composite = create_composite(collection, region)

        classified = classify_image(composite, classifier)

        area = calculate_water_area(classified, region)

        path = save_classification_map(
            composite,
            classified,
            f"data/results/classification_multiyear_{year}.html"
        )

        print(f"Предварительная площадь воды: {area:.2f} км²")
        print(f"Карта: {path}")

        if year == 2025:
            validate_classifier(classifier, composite)


if __name__ == "__main__":
    main()
