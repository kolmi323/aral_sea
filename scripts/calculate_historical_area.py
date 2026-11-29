import csv
from pathlib import Path

from config.settings import YEARS
from gee.client import initialize
from gee.region import (
    get_aral_region,
    get_aral_sea_region
)
from gee.landsat import get_landsat_collection
from gee.preprocessing import create_composite
from gee.historical_training import get_combined_training_samples
from gee.random_forest import train_classifier, classify_image
from gee.area import calculate_water_area


def calculate_year_area(year, classifier, region, sea_region):
    collection = get_landsat_collection(year)
    composite = create_composite(collection, region)

    classified = classify_image(composite, classifier)

    return calculate_water_area(classified, sea_region)


def save_results(results, output_path):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["year", "water_area_km2", "change_percent"]
        )

        writer.writeheader()
        writer.writerows(results)


def main():
    initialize()

    region = get_aral_region()
    sea_region = get_aral_sea_region()

    samples = get_combined_training_samples()
    classifier = train_classifier(samples)

    print("Random Forest обучен")

    results = []
    baseline_area = None

    for year in YEARS:
        print(f"Обработка {year} года")

        area = calculate_year_area(
            year,
            classifier,
            region,
            sea_region
        )

        if baseline_area is None:
            baseline_area = area

        change = (area - baseline_area) / baseline_area * 100

        results.append({
            "year": year,
            "water_area_km2": round(area, 2),
            "change_percent": round(change, 2)
        })

        print(f"Площадь воды: {area:.2f} км²")
        print(f"Изменение: {change:+.2f}%")

    save_results(
        results,
        "data/results/aral_area_history.csv"
    )

    print("\nРезультаты сохранены")


if __name__ == "__main__":
    main()
