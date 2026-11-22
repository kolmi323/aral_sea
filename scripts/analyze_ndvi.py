from gee.client import initialize
from gee.region import get_aral_region
from gee.landsat import get_landsat_collection
from gee.preprocessing import create_composite
from gee.ndvi import calculate_ndvi, get_ndvi_statistics
from gee.visualization import save_ndvi_preview


def main():
    initialize()

    year = 2025

    region = get_aral_region()
    collection = get_landsat_collection(year)

    composite = create_composite(collection, region)

    ndvi = calculate_ndvi(composite)

    statistics = get_ndvi_statistics(ndvi, region)

    output_path = save_ndvi_preview(
        ndvi,
        region,
        f"data/results/ndvi_{year}.png"
    )

    print(f"Год: {year}")
    print(f"Статистика NDVI: {statistics}")
    print(f"Карта сохранена: {output_path}")


if __name__ == "__main__":
    main()
