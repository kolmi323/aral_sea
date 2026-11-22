import ee

from gee.region import get_aral_region


BANDS = [
    "blue",
    "green",
    "red",
    "nir",
    "swir1",
    "swir2",
    "QA_PIXEL",
    "QA_RADSAT"
]

LANDSAT_5_BANDS = [
    "SR_B1",
    "SR_B2",
    "SR_B3",
    "SR_B4",
    "SR_B5",
    "SR_B7",
    "QA_PIXEL",
    "QA_RADSAT"
]

LANDSAT_7_BANDS = [
    "SR_B1",
    "SR_B2",
    "SR_B3",
    "SR_B4",
    "SR_B5",
    "SR_B7",
    "QA_PIXEL",
    "QA_RADSAT"
]

LANDSAT_8_9_BANDS = [
    "SR_B2",
    "SR_B3",
    "SR_B4",
    "SR_B5",
    "SR_B6",
    "SR_B7",
    "QA_PIXEL",
    "QA_RADSAT"
]


def get_collection_ids(year):
    if 1984 <= year <= 1998:
        return [
            ("LANDSAT/LT05/C02/T1_L2", LANDSAT_5_BANDS)
        ]

    if 1999 <= year <= 2011:
        return [
            ("LANDSAT/LT05/C02/T1_L2", LANDSAT_5_BANDS),
            ("LANDSAT/LE07/C02/T1_L2", LANDSAT_7_BANDS)
        ]

    if 2013 <= year <= 2021:
        return [
            ("LANDSAT/LC08/C02/T1_L2", LANDSAT_8_9_BANDS)
        ]

    if year >= 2022:
        return [
            ("LANDSAT/LC08/C02/T1_L2", LANDSAT_8_9_BANDS),
            ("LANDSAT/LC09/C02/T1_L2", LANDSAT_8_9_BANDS)
        ]

    raise ValueError(f"Не поддерживается год: {year}")


def get_landsat_collection(year):
    region = get_aral_region()

    start_date = f"{year}-06-01"
    end_date = f"{year}-09-01"

    collections = []

    for collection_id, source_bands in get_collection_ids(year):
        collection = (
            ee.ImageCollection(collection_id)
            .filterBounds(region)
            .filterDate(start_date, end_date)
            .select(source_bands, BANDS)
        )

        collections.append(collection)

    result = collections[0]

    for collection in collections[1:]:
        result = result.merge(collection)

    return result


def get_collection_size(collection):
    return collection.size().getInfo()


def get_image_dates(collection):
    timestamps = collection.aggregate_array("system:time_start")

    dates = timestamps.map(
        lambda timestamp: ee.Date(timestamp).format("YYYY-MM-dd")
    )

    return dates.getInfo()


def get_cloud_coverage(collection):
    return collection.aggregate_stats("CLOUD_COVER").getInfo()