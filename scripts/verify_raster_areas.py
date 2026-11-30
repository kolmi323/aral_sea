from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from config.settings import YEARS


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "data/results"
MAPS_DIR = RESULTS_DIR / "maps"

COMPARISON_PATH = RESULTS_DIR / "methods_area_comparison.csv"
OUTPUT_PATH = RESULTS_DIR / "raster_area_verification.csv"
SUMMARY_PATH = RESULTS_DIR / "raster_verification_summary.csv"

METHODS = {
    "classification": {
        "name": "Random Forest",
        "column": "rf_area_km2"
    },
    "ndvi": {
        "name": "NDVI",
        "column": "ndvi_area_km2"
    }
}


def calculate_raster_area(path):
    with rasterio.open(path) as src:
        with WarpedVRT(
            src,
            crs="EPSG:6933",
            resampling=Resampling.nearest,
            src_nodata=255,
            nodata=255
        ) as dataset:
            data = dataset.read(1, masked=True)

            valid = ~np.ma.getmaskarray(data)

            water_pixels = np.count_nonzero(
                (data.data == 0) & valid
            )

            pixel_area = abs(
                dataset.transform.a * dataset.transform.e
                - dataset.transform.b * dataset.transform.d
            )

            return water_pixels * pixel_area / 1_000_000


def main():
    comparison = pd.read_csv(COMPARISON_PATH)
    results = []

    for year in YEARS:
        source = comparison.loc[
            comparison["year"] == year
        ]

        if source.empty:
            raise ValueError(
                f"Нет исходных данных за {year} год"
            )

        source = source.iloc[0]

        for prefix, settings in METHODS.items():
            method = settings["name"]
            column = settings["column"]

            path = MAPS_DIR / f"{prefix}_{year}.tif"

            if not path.exists():
                raise FileNotFoundError(path)

            gee_area = float(source[column])
            raster_area = calculate_raster_area(path)

            difference = raster_area - gee_area

            difference_percent = (
                difference / gee_area * 100
                if gee_area != 0
                else np.nan
            )

            results.append({
                "year": year,
                "method": method,
                "gee_area_km2": gee_area,
                "raster_area_km2": raster_area,
                "difference_km2": difference,
                "difference_percent": difference_percent,
                "absolute_difference_percent": abs(
                    difference_percent
                )
            })

            print(
                f"{year} | {method:15} | "
                f"GEE: {gee_area:10.2f} | "
                f"GeoTIFF: {raster_area:10.2f} | "
                f"Отклонение: {difference_percent:+.3f}%"
            )

    result = pd.DataFrame(results)

    summary = result.groupby(
        "method",
        as_index=False
    ).agg(
        observations=("year", "count"),
        mean_absolute_difference_percent=(
            "absolute_difference_percent", "mean"
        ),
        max_absolute_difference_percent=(
            "absolute_difference_percent", "max"
        ),
        mean_absolute_difference_km2=(
            "difference_km2",
            lambda values: values.abs().mean()
        )
    )

    result.round(4).to_csv(
        OUTPUT_PATH,
        index=False
    )

    summary.round(4).to_csv(
        SUMMARY_PATH,
        index=False
    )

    print("\nИтоговые результаты проверки:")
    print(summary.round(4).to_string(index=False))

    print(f"\nПодробные результаты: {OUTPUT_PATH}")
    print(f"Сводные результаты: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()