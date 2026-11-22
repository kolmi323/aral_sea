from config.settings import YEARS
from gee.client import initialize
from gee.landsat import (
    get_landsat_collection,
    get_collection_size,
    get_collection_ids
)


def main():
    initialize()

    for year in YEARS:
        collection = get_landsat_collection(year)
        count = get_collection_size(collection)

        satellites = [
            collection_id
            for collection_id, _ in get_collection_ids(year)
        ]

        print(f"\nГод: {year}")
        print(f"Количество снимков: {count}")
        print(f"Коллекции: {satellites}")


if __name__ == "__main__":
    main()
