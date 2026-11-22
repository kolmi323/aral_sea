import json
from pathlib import Path

import ee


CLASS_CONFIG = {
    "water": 0,
    "vegetation": 1,
    "land": 2
}

FEATURE_BANDS = [
    "blue",
    "green",
    "red",
    "nir",
    "swir1",
    "swir2"
]


def load_class_polygons(class_name, class_id):
    path = Path(f"data/training/labels/training_{class_name}.geojson")

    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    features = []

    for feature in data["features"]:
        geometry = ee.Geometry(feature["geometry"])

        features.append(
            ee.Feature(geometry, {"class": class_id})
        )

    return ee.FeatureCollection(features)


def load_training_polygons():
    collections = [
        load_class_polygons(name, class_id)
        for name, class_id in CLASS_CONFIG.items()
    ]

    result = collections[0]

    for collection in collections[1:]:
        result = result.merge(collection)

    return result


def extract_training_samples(image, polygons, samples_per_class=300):
    collections = []

    for class_id in CLASS_CONFIG.values():
        class_polygons = polygons.filter(
            ee.Filter.eq("class", class_id)
        )

        samples = (
            image
            .select(FEATURE_BANDS)
            .sample(
                region=class_polygons.geometry(),
                scale=30,
                numPixels=samples_per_class,
                seed=42,
                geometries=False,
                tileScale=8
            )
            .map(
                lambda feature: feature.set("class", class_id)
            )
        )

        collections.append(samples)

    result = collections[0]

    for collection in collections[1:]:
        result = result.merge(collection)

    return result
