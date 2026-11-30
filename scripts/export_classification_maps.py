import ee

from config.settings import YEARS
from gee.client import initialize
from gee.region import get_aral_region, get_aral_sea_region
from gee.landsat import get_landsat_collection
from gee.preprocessing import create_composite
from gee.historical_training import get_combined_training_samples
from gee.random_forest import train_classifier, classify_image


def export_map(year, classifier, region, sea_region):
    collection = get_landsat_collection(year)
    composite = create_composite(collection, region)

    classified = classify_image(composite, classifier)

    image = (
        classified
        .clip(sea_region)
        .unmask(value=255, sameFootprint=False)
        .toByte()
    )

    name = f"classification_{year}"

    task = ee.batch.Export.image.toDrive(
        image=image,
        description=name,
        folder="AralSeaMonitor_RF",
        fileNamePrefix=name,
        region=sea_region.bounds(),
        scale=120,
        crs="EPSG:3857",
        maxPixels=1e10,
        fileFormat="GeoTIFF",
        formatOptions={"noData": 255}
    )

    task.start()

    print(f"{year}: экспорт запущен, task ID: {task.id}")


def main():
    initialize()

    region = get_aral_region()
    sea_region = get_aral_sea_region()

    samples = get_combined_training_samples()
    classifier = train_classifier(samples)

    print("Random Forest обучен")

    for year in YEARS:
        if year == 2025:
            continue

        export_map(year, classifier, region, sea_region)


if __name__ == "__main__":
    main()