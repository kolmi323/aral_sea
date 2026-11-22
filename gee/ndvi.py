import ee


def calculate_ndvi(image):
    nir = image.select("nir")
    red = image.select("red")

    denominator = nir.add(red)

    valid_mask = (
        nir.gte(0)
        .And(red.gte(0))
        .And(denominator.gt(0.02))
    )

    ndvi = nir.subtract(red).divide(denominator)

    return (
        ndvi
        .updateMask(valid_mask)
        .rename("ndvi")
    )


def get_ndvi_statistics(ndvi, region):
    reducer = (
        ee.Reducer.mean()
        .combine(
            reducer2=ee.Reducer.minMax(),
            sharedInputs=True
        )
    )

    return ndvi.reduceRegion(
        reducer=reducer,
        geometry=region,
        scale=120,
        maxPixels=1e9,
        tileScale=4
    ).getInfo()