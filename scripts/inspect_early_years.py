import ee

from gee.client import initialize
from gee.region import get_aral_region


COLLECTION_ID = "LANDSAT/LT05/C02/T1_L2"

YEARS = range(1984, 2026)


def get_collection(year, region):
    return (
        ee.ImageCollection(COLLECTION_ID)
        .filterBounds(region)
        .filterDate(
            f"{year}-06-01",
            f"{year}-09-01"
        )
    )


def get_statistics(collection):
    return ee.Dictionary({
        "count": collection.size(),
        "cloud_mean": collection.aggregate_mean("CLOUD_COVER"),
        "cloud_min": collection.aggregate_min("CLOUD_COVER")
    }).getInfo()


def main():
    initialize()

    region = get_aral_region()

    for year in YEARS:
        collection = get_collection(year, region)
        statistics = get_statistics(collection)

        print(f"\nГод: {year}")
        print(f"Количество снимков: {statistics['count']}")
        print(f"Средняя облачность: {statistics['cloud_mean']}")
        print(f"Минимальная облачность: {statistics['cloud_min']}")


if __name__ == "__main__":
    main()
