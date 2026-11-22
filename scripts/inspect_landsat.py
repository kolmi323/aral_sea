from gee.client import initialize
from gee.landsat import (
    get_landsat_collection,
    get_collection_size,
    get_image_dates,
    get_cloud_coverage
)


def main():
    initialize()

    year = 2025

    collection = get_landsat_collection(year)

    count = get_collection_size(collection)
    dates = get_image_dates(collection)
    cloud_coverage = get_cloud_coverage(collection)

    print(f"Год: {year}")
    print(f"Количество снимков: {count}")
    print(f"Статистика облачности: {cloud_coverage}")

    print("\nДаты съёмки:")

    for date in sorted(set(dates)):
        print(date)


if __name__ == "__main__":
    main()