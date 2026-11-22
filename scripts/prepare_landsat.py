from gee.client import initialize
from gee.region import get_aral_region
from gee.landsat import get_landsat_collection
from gee.preprocessing import create_composite
from gee.visualization import save_rgb_preview


def main():
    initialize()

    year = 2025

    region = get_aral_region()
    collection = get_landsat_collection(year)

    composite = create_composite(collection, region)

    print(f"Год: {year}")
    print(f"Спектральные каналы: {composite.bandNames().getInfo()}")

    output_path = save_rgb_preview(
        composite,
        region,
        f"data/results/landsat_{year}.png"
    )

    print(f"Изображение сохранено: {output_path}")


if __name__ == "__main__":
    main()