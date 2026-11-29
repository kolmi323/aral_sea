from gee.client import initialize
from gee.region import get_aral_region
from gee.landsat import get_landsat_collection
from gee.preprocessing import create_composite
from gee.training_map import create_training_map


def main():
    initialize()

    region = get_aral_region()
    collection = get_landsat_collection(1987)
    composite = create_composite(collection, region)

    path = create_training_map(
        composite,
        "aral_region",
        "data/region/aral_region_map.html"
    )

    print(path)


if __name__ == "__main__":
    main()
