from gee.client import initialize
from gee.region import get_aral_region
from gee.landsat import get_landsat_collection
from gee.preprocessing import create_composite
from gee.training_data import (
    load_training_polygons,
    extract_training_samples
)
from gee.random_forest import train_classifier, classify_image
from gee.area import calculate_water_area
from gee.visualization import save_classification_map


YEARS = [1987, 2005]


def analyze_year(year, classifier, region):
    print(f"\nОбработка {year} года")

    collection = get_landsat_collection(year)
    composite = create_composite(collection, region)

    classified = classify_image(composite, classifier)

    area = calculate_water_area(classified, region)

    output_path = save_classification_map(
        composite,
        classified,
        f"data/results/classification_{year}.html"
    )

    print(f"Площадь воды: {area:.2f} км²")
    print(f"Карта: {output_path}")


def main():
    initialize()

    region = get_aral_region()

    training_collection = get_landsat_collection(2025)
    training_image = create_composite(training_collection, region)

    polygons = load_training_polygons()
    samples = extract_training_samples(training_image, polygons)

    classifier = train_classifier(samples)

    for year in YEARS:
        analyze_year(year, classifier, region)


if __name__ == "__main__":
    main()
