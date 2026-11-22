import ee

from gee.client import initialize
from gee.region import get_aral_region


COLLECTIONS = {
    "Landsat 4 T1": "LANDSAT/LT04/C02/T1_L2",
    "Landsat 5 T1": "LANDSAT/LT05/C02/T1_L2",
    "Landsat 5 T2": "LANDSAT/LT05/C02/T2_L2",
    "Landsat 7 T1": "LANDSAT/LE07/C02/T1_L2",
    "Landsat 7 T2": "LANDSAT/LE07/C02/T2_L2"
}


def get_image_count(collection_id, region, start, end):
    collection = (
        ee.ImageCollection(collection_id)
        .filterBounds(region)
        .filterDate(start, end)
    )

    return collection.size().getInfo()


def inspect_year(year, region):
    print(f"\nГод: {year}")

    for name, collection_id in COLLECTIONS.items():
        count = get_image_count(
            collection_id,
            region,
            f"{year}-06-01",
            f"{year}-09-01"
        )

        print(f"{name}: {count}")


def inspect_extended_period(year, region):
    print(f"\nРасширенный период: {year}")

    for name, collection_id in COLLECTIONS.items():
        count = get_image_count(
            collection_id,
            region,
            f"{year}-04-01",
            f"{year}-11-01"
        )

        print(f"{name}: {count}")


def main():
    initialize()

    region = get_aral_region()

    for year in [1985, 2005]:
        inspect_year(year, region)
        inspect_extended_period(year, region)


if __name__ == "__main__":
    main()
