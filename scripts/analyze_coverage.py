from gee.client import initialize
from gee.region import get_aral_region
from gee.landsat import get_landsat_collection
from gee.coverage import (
    calculate_observation_count,
    calculate_coverage_percentage
)
from gee.visualization import save_coverage_preview


YEARS = [1985, 1986, 1987]


def analyze_year(year, region):
    collection = get_landsat_collection(year)

    observation_count = calculate_observation_count(
        collection,
        region
    )

    coverage = calculate_coverage_percentage(
        observation_count,
        region
    )

    output_path = save_coverage_preview(
        observation_count,
        region,
        f"data/results/coverage_{year}.png"
    )

    print(f"Год: {year}")
    print(f"Покрытие территории: {coverage:.2f}%")
    print(f"Карта: {output_path}")
    print()


def main():
    initialize()

    region = get_aral_region()

    for year in YEARS:
        analyze_year(year, region)


if __name__ == "__main__":
    main()
