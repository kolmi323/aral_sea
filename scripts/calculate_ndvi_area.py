import csv
from pathlib import Path

from config.settings import YEARS
from gee.client import initialize
from gee.region import get_aral_region, get_aral_sea_region
from gee.landsat import get_landsat_collection
from gee.preprocessing import create_composite
from gee.ndvi_water import calculate_ndvi_water_mask
from gee.area import calculate_mask_area


RESULTS_DIR = Path("data/results")


def load_rf_results():
    path = RESULTS_DIR / "aral_area_history.csv"

    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        return {
            int(row["year"]): float(row["water_area_km2"])
            for row in reader
        }


def calculate_year(year, region, sea_region):
    collection = get_landsat_collection(year)

    composite = create_composite(
        collection,
        region
    )

    water_mask = calculate_ndvi_water_mask(composite)

    return calculate_mask_area(
        water_mask,
        sea_region
    )


def save_results(results):
    path = RESULTS_DIR / "methods_area_comparison.csv"

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "year",
                "rf_area_km2",
                "ndvi_area_km2",
                "difference_percent"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nРезультаты сохранены: {path}")


def main():
    initialize()

    region = get_aral_region()
    sea_region = get_aral_sea_region()

    rf_results = load_rf_results()

    results = []

    for year in YEARS:
        print(f"\nОбработка {year} года")

        ndvi_area = calculate_year(
            year,
            region,
            sea_region
        )

        rf_area = rf_results[year]

        difference = (
            (ndvi_area - rf_area) / rf_area * 100
        )

        results.append({
            "year": year,
            "rf_area_km2": round(rf_area, 2),
            "ndvi_area_km2": round(ndvi_area, 2),
            "difference_percent": round(difference, 2)
        })

        print(f"Random Forest: {rf_area:.2f} км²")
        print(f"NDVI: {ndvi_area:.2f} км²")
        print(f"Разница: {difference:+.2f}%")

    save_results(results)


if __name__ == "__main__":
    main()
