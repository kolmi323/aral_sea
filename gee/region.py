import ee
import json
from pathlib import Path

ARAL_BOUNDS = [57.5, 43.0, 62.0, 47.0]


def get_aral_sea_region():
    path = Path("data/region/aral_region.geojson")

    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    if data["type"] == "FeatureCollection":
        features = [
            ee.Feature(ee.Geometry(feature["geometry"]))
            for feature in data["features"]
        ]

        return ee.FeatureCollection(features).geometry()

    if data["type"] == "Feature":
        return ee.Geometry(data["geometry"])

    return ee.Geometry(data)

def get_aral_region():
    return ee.Geometry.Rectangle(ARAL_BOUNDS)