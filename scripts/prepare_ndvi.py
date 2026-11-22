import csv
from pathlib import Path

from gee.client import initialize
from gee.region import get_aral_region
from gee.landsat import get_landsat_collection
from gee.preprocessing import create_composite
from gee.ndvi import calculate_ndvi, get_ndvi_statistics
from gee.visualization import save_ndvi_preview


YEARS = [1987, 2005, 2025]


def process_year(year, region):
    collection = get_landsat_collection(year)

    composite = create_composite(collection, region)

    ndvi = calculate_ndvi(composite)

    statistics = get_ndvi_statistics(ndvi, region)

    save_ndvi_preview(
        ndvi,
        region,
        f"data/results/ndvi_{year}.png"
    )

    return {
        "year": year,
        "ndvi_min": statistics["ndvi_min"],
        "ndvi_max": statistics["ndvi_max"],
        "ndvi_mean": statistics["ndvi_mean"]
    }


def save_statistics(results):
    path = Path("data/results/ndvi_statistics.csv")
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "year",
                "ndvi_min",
                "ndvi_max",
                "ndvi_mean"
            ]
        )

        writer.writeheader()
        writer.writerows(results)


def main():
    initialize()

    region = get_aral_region()
    results = []

    for year in YEARS:
        print(f"Обработка {year} года")

        result = process_year(year, region)
        results.append(result)

        print(result)

    save_statistics(results)

    print("Статистика сохранена")


if __name__ == "__main__":
    main()
