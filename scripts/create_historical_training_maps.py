from gee.client import initialize
from gee.region import get_aral_region
from gee.landsat import get_landsat_collection
from gee.preprocessing import create_composite
from gee.training_map import CLASSES, create_training_map


YEARS = [1987, 2005]


def create_maps(year, region):
    collection = get_landsat_collection(year)
    composite = create_composite(collection, region)

    for class_name in CLASSES:
        output_path = create_training_map(
            composite,
            f"{year}_{class_name}",
            f"data/training/historical/maps/{year}_{class_name}.html"
        )

        print(output_path)


def main():
    initialize()

    region = get_aral_region()

    for year in YEARS:
        create_maps(year, region)


if __name__ == "__main__":
    main()
