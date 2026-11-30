from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
MAPS_DIR = ROOT / "data/results/maps"
OUTPUT_DIR = ROOT / "data/results/disagreement"

YEARS = [
    1987, 1990, 1995, 2000, 2005,
    2010, 2015, 2020, 2025
]

COLORS = {
    0: (217, 217, 217, 255),
    1: (33, 102, 172, 255),
    2: (231, 76, 60, 255),
    3: (142, 68, 173, 255)
}


def analyze_year(year):
    rf_path = MAPS_DIR / f"classification_{year}.tif"
    ndvi_path = MAPS_DIR / f"ndvi_{year}.tif"

    with rasterio.open(rf_path) as rf_src:
        with rasterio.open(ndvi_path) as ndvi_src:
            if (
                rf_src.shape != ndvi_src.shape
                or rf_src.crs != ndvi_src.crs
                or rf_src.transform != ndvi_src.transform
            ):
                raise ValueError(
                    f"Несовпадение растров за {year} год"
                )

            rf = rf_src.read(1, masked=True)
            ndvi = ndvi_src.read(1, masked=True)

    valid = (
        ~np.ma.getmaskarray(rf)
        & ~np.ma.getmaskarray(ndvi)
    )

    rf_water = (rf.data == 0) & valid
    ndvi_water = (ndvi.data == 0) & valid

    both_water = rf_water & ndvi_water
    ndvi_only = ndvi_water & ~rf_water
    rf_only = rf_water & ~ndvi_water
    both_nonwater = valid & ~rf_water & ~ndvi_water

    valid_count = int(valid.sum())
    both_water_count = int(both_water.sum())
    ndvi_only_count = int(ndvi_only.sum())
    rf_only_count = int(rf_only.sum())
    both_nonwater_count = int(both_nonwater.sum())

    disagreement_count = ndvi_only_count + rf_only_count

    disagreement_percent = (
        disagreement_count / valid_count * 100
    )

    agreement_percent = 100 - disagreement_percent

    water_union = (
        both_water_count
        + ndvi_only_count
        + rf_only_count
    )

    iou = (
        both_water_count / water_union
        if water_union else np.nan
    )

    rgba = np.zeros(
        (*rf.shape, 4),
        dtype=np.uint8
    )

    rgba[both_nonwater] = COLORS[0]
    rgba[both_water] = COLORS[1]
    rgba[ndvi_only] = COLORS[2]
    rgba[rf_only] = COLORS[3]

    image = Image.fromarray(rgba)
    image.thumbnail(
        (1800, 1800),
        Image.Resampling.NEAREST
    )

    image.save(
        OUTPUT_DIR / f"disagreement_{year}.png"
    )

    print(
        f"{year}: "
        f"совпадение {agreement_percent:.2f}% | "
        f"расхождение {disagreement_percent:.2f}% | "
        f"IoU {iou:.4f}"
    )

    return {
        "year": year,
        "valid_pixels": valid_count,
        "both_water_pixels": both_water_count,
        "ndvi_only_pixels": ndvi_only_count,
        "rf_only_pixels": rf_only_count,
        "both_nonwater_pixels": both_nonwater_count,
        "agreement_percent": agreement_percent,
        "disagreement_percent": disagreement_percent,
        "water_iou": iou
    }


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = [
        analyze_year(year)
        for year in YEARS
    ]

    df = pd.DataFrame(results)

    df.to_csv(
        OUTPUT_DIR / "disagreement_statistics.csv",
        index=False
    )

    print("\nАнализ завершён")
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()