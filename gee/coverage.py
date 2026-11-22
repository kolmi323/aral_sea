import ee

from gee.preprocessing import preprocess_image


def calculate_observation_count(collection, region):
    return (
        collection
        .map(preprocess_image)
        .select("red")
        .count()
        .unmask(0, False)
        .clip(region)
        .rename("observations")
    )


def calculate_coverage_percentage(observation_count, region):
    coverage = (
        observation_count
        .gt(0)
        .rename("coverage")
        .multiply(100)
    )

    statistics = coverage.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=region,
        scale=300,
        maxPixels=1e8,
        tileScale=4
    )

    return statistics.get("coverage").getInfo()