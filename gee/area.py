import ee


def calculate_water_area(classified, region):
    water = classified.eq(0)

    area = (
        ee.Image.pixelArea()
        .updateMask(water)
        .rename("water_area")
    )

    result = area.reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=region,
        scale=60,
        maxPixels=1e10,
        tileScale=8
    )

    return ee.Number(result.get("water_area")).divide(1e6).getInfo()

def calculate_mask_area(mask, region):
    area = (
        ee.Image.pixelArea()
        .updateMask(mask)
        .rename("area")
    )

    result = area.reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=region,
        scale=60,
        maxPixels=1e10,
        tileScale=8
    )

    return ee.Number(result.get("area")).divide(1e6).getInfo()

