from gee.client import initialize
from gee.region import get_aral_region
from gee.landsat import get_landsat_collection
from gee.preprocessing import create_composite
from gee.training_map import (
    CLASSES,
    create_training_map
)


def main():
    initialize()

    region = get_aral_region()
    collection = get_landsat_collection(2025)

    composite = create_composite(collection, region)

    for class_name, description in CLASSES.items():
        output_path = create_training_map(
            composite,
            class_name,
            f"data/training/maps/{class_name}.html"
        )

        print(f"{description}: {output_path}")


if __name__ == "__main__":
    main()

