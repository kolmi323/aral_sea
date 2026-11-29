import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds

from config.settings import YEARS


ROOT = Path(__file__).resolve().parents[1]
MAPS_DIR = ROOT / "data/results/maps"

COLORS = {
    0: (33, 102, 172, 255),
    1: (26, 150, 65, 255),
    2: (244, 208, 63, 255)
}


def prepare_map(year):
    source_path = MAPS_DIR / f"classification_{year}.tif"
    image_path = MAPS_DIR / f"classification_{year}.png"
    metadata_path = MAPS_DIR / f"classification_{year}.json"

    with rasterio.open(source_path) as dataset:
        ratio = min(
            1.0,
            1800 / max(dataset.width, dataset.height)
        )

        width = max(1, round(dataset.width * ratio))
        height = max(1, round(dataset.height * ratio))

        data = dataset.read(
            1,
            out_shape=(height, width),
            resampling=Resampling.nearest
        )

        west, south, east, north = transform_bounds(
            dataset.crs,
            "EPSG:4326",
            *dataset.bounds
        )

    rgba = np.zeros(
        (height, width, 4),
        dtype=np.uint8
    )

    for class_id, color in COLORS.items():
        rgba[data == class_id] = color

    Image.fromarray(rgba, mode="RGBA").save(image_path)

    metadata = {
        "year": year,
        "bounds": [
            [south, west],
            [north, east]
        ]
    }

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print(f"Подготовлена карта: {year}")


def main():
    for year in YEARS:
        prepare_map(year)


if __name__ == "__main__":
    main()
