NDVI_THRESHOLD = 0.0


def calculate_ndvi_water_mask(image, threshold=NDVI_THRESHOLD):
    nir = image.select("nir")
    red = image.select("red")

    denominator = nir.add(red)

    valid = denominator.abs().gt(0.001)

    safe_denominator = denominator.where(
        valid.Not(),
        1
    )

    ndvi = nir.subtract(red).divide(safe_denominator)

    return (
        ndvi.lt(threshold)
        .And(valid)
        .rename("water")
    )
