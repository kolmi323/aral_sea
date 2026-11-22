from gee.client import initialize
from gee.region import get_aral_region
from gee.landsat import get_landsat_collection
from gee.preprocessing import create_composite
from gee.coverage import (
    calculate_observation_count,
    calculate_coverage_percentage
)
from gee.visualization import save_rgb_preview


YEARS = [1987, 2005]


def prepare_year(year, region):
    collection = get_landsat_collection(year)

    count = collection.size().getInfo()

    print(f"\nГод: {year}")
    print(f"Количество снимков: {count}")

    if count == 0:
        return

    observations = calculate_observation_count(
        collection,
        region
    )

    coverage = calculate_coverage_percentage(
        observations,
        region
    )

    print(f"Покрытие: {coverage:.2f}%")

    composite = create_composite(collection, region)

    output_path = save_rgb_preview(
        composite,
        region,
        f"data/results/landsat_{year}.png"
    )

    print(f"Изображение сохранено: {output_path}")


def main():
    initialize()

    region = get_aral_region()

    for year in YEARS:
        prepare_year(year, region)


if __name__ == "__main__":
    main()
