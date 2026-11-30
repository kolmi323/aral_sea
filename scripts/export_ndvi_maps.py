import ee

from config.settings import YEARS
from gee.client import initialize
from gee.region import get_aral_region, get_aral_sea_region
from gee.landsat import get_landsat_collection
from gee.preprocessing import create_composite
from gee.ndvi_water import calculate_ndvi_water_mask


def export_map(year, region, sea_region):
    collection = get_landsat_collection(year)
    composite = create_composite(collection, region)

    water_mask = calculate_ndvi_water_mask(composite)

    image = (
        water_mask
        .Not()
        .rename("classification")
        .clip(sea_region)
        .unmask(value=255, sameFootprint=False)
        .toByte()
    )

    name = f"ndvi_{year}"

    task = ee.batch.Export.image.toDrive(
        image=image,
        description=name,
        folder="AralSeaMonitor_NDVI",
        fileNamePrefix=name,
        region=sea_region.bounds(),
        scale=120,
        crs="EPSG:3857",
        maxPixels=1e10,
        fileFormat="GeoTIFF",
        formatOptions={"noData": 255}
    )

    task.start()

    print(f"{year}: экспорт NDVI запущен, task ID: {task.id}")


def main():
    initialize()

    region = get_aral_region()
    sea_region = get_aral_sea_region()

    for year in YEARS:
        export_map(year, region, sea_region)


if __name__ == "__main__":
    main()