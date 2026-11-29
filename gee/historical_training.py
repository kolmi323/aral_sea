import json
from pathlib import Path

import ee

from gee.region import get_aral_region
from gee.landsat import get_landsat_collection
from gee.preprocessing import create_composite
from gee.training_data import (
    CLASS_CONFIG,
    load_training_polygons,
    extract_training_samples
)


HISTORICAL_YEARS = [1987, 2005]
TRAINING_YEARS = [1987, 2005, 2025]


def load_historical_polygons(year):
    features = []

    for class_name, class_id in CLASS_CONFIG.items():
        path = Path(
            f"data/training/historical/labels/training_{year}_{class_name}.geojson"
        )

        with path.open(encoding="utf-8") as file:
            data = json.load(file)

        for feature in data["features"]:
            features.append(
                ee.Feature(
                    ee.Geometry(feature["geometry"]),
                    {"class": class_id}
                )
            )

    return ee.FeatureCollection(features)


def get_year_training_samples(year, samples_per_class=300):
    region = get_aral_region()

    collection = get_landsat_collection(year)
    composite = create_composite(collection, region)

    if year in HISTORICAL_YEARS:
        polygons = load_historical_polygons(year)
    elif year == 2025:
        polygons = load_training_polygons()
    else:
        raise ValueError(f"Год {year} не поддерживается")

    return extract_training_samples(
        composite,
        polygons,
        samples_per_class=samples_per_class
    )


def get_combined_training_samples(samples_per_class=300):
    combined = ee.FeatureCollection([])

    for year in TRAINING_YEARS:
        samples = get_year_training_samples(
            year,
            samples_per_class
        )

        combined = combined.merge(samples)

    return combined
