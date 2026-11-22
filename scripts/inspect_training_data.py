import ee

from gee.client import initialize
from gee.region import get_aral_region
from gee.landsat import get_landsat_collection
from gee.preprocessing import create_composite
from gee.training_data import (
    load_training_polygons,
    extract_training_samples
)


def main():
    initialize()

    region = get_aral_region()
    collection = get_landsat_collection(2025)
    image = create_composite(collection, region)

    polygons = load_training_polygons()

    samples = extract_training_samples(image, polygons)

    statistics = ee.Dictionary({
        "polygons": polygons.size(),
        "samples": samples.size(),
        "classes": samples.aggregate_histogram("class")
    }).getInfo()

    print(f"Количество полигонов: {statistics['polygons']}")
    print(f"Количество образцов: {statistics['samples']}")

    for class_id, count in statistics["classes"].items():
        print(f"Класс {class_id}: {count}")

    print("Пример обучающего образца:")
    print(samples.first().toDictionary().getInfo())


if __name__ == "__main__":
    main()