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

METHODS = {
    "classification": {
        0: (33, 102, 172, 255),
        1: (26, 150, 65, 255),
        2: (244, 208, 63, 255)
    },
    "ndvi": {
        0: (33, 102, 172, 255),
        1: (244, 208, 63, 255)
    }
}


def prepare_map(year, method):
    source_path = MAPS_DIR / f"{method}_{year}.tif"
    image_path = MAPS_DIR / f"{method}_{year}.png"
    metadata_path = MAPS_DIR / f"{method}_{year}.json"

    if not source_path.exists():
        print(f"Файл пока отсутствует: {source_path.name}")
        return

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
            resampling=Resampling.nearest,
            masked=True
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

    valid = ~np.ma.getmaskarray(data)

    for class_id, color in METHODS[method].items():
        rgba[(data.data == class_id) & valid] = color

    Image.fromarray(rgba).save(image_path)

    metadata = {
        "year": year,
        "method": method,
        "bounds": [
            [south, west],
            [north, east]
        ]
    }

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print(f"Подготовлена карта: {method}_{year}")


def main():
    for method in METHODS:
        for year in YEARS:
            prepare_map(year, method)


if __name__ == "__main__":
    main()