BANDS = [
    "blue",
    "green",
    "red",
    "nir",
    "swir1",
    "swir2"
]


def preprocess_image(image):
    qa = image.select("QA_PIXEL")

    cloud_mask = qa.bitwiseAnd(63).eq(0)
    saturation_mask = image.select("QA_RADSAT").eq(0)

    optical = (
        image
        .select(BANDS)
        .multiply(0.0000275)
        .add(-0.2)
    )

    return (
        optical
        .updateMask(cloud_mask)
        .updateMask(saturation_mask)
        .copyProperties(image, ["system:time_start"])
    )


def create_composite(collection, region):
    return (
        collection
        .map(preprocess_image)
        .median()
        .clip(region)
    )