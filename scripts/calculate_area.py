from gee.client import initialize
from gee.region import get_aral_region
from gee.landsat import get_landsat_collection
from gee.preprocessing import create_composite
from gee.training_data import load_training_polygons, extract_training_samples
from gee.random_forest import train_classifier, classify_image
from gee.area import calculate_water_area


def main():
    initialize()

    year = 2025
    region = get_aral_region()

    collection = get_landsat_collection(year)
    composite = create_composite(collection, region)

    polygons = load_training_polygons()
    samples = extract_training_samples(composite, polygons)

    classifier = train_classifier(samples)
    classified = classify_image(composite, classifier)

    area = calculate_water_area(classified, region)

    print(f"Год: {year}")
    print(f"Площадь водной поверхности: {area:.2f} км²")


if __name__ == "__main__":
    main()
