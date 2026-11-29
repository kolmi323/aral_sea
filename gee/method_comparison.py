import ee


NDVI_THRESHOLD = 0.0


def add_predictions(feature, threshold):
    nir = ee.Number(feature.get("nir"))
    red = ee.Number(feature.get("red"))

    denominator = nir.add(red)

    valid = denominator.abs().gt(0.001)

    safe_denominator = ee.Number(
        ee.Algorithms.If(valid, denominator, 1)
    )

    ndvi = nir.subtract(red).divide(safe_denominator)

    actual_water = ee.Number(feature.get("class")).eq(0)
    rf_water = ee.Number(feature.get("classification")).eq(0)

    ndvi_water = valid.And(ndvi.lt(threshold))

    return feature.set({
        "actual_water": ee.Number(actual_water).int(),
        "rf_water": ee.Number(rf_water).int(),
        "ndvi_water": ee.Number(ndvi_water).int(),
        "ndvi_valid": ee.Number(valid).int()
    })


def compare_methods(classifier, samples, threshold=NDVI_THRESHOLD):
    predictions = (
        samples
        .classify(classifier)
        .map(lambda feature: add_predictions(feature, threshold))
    )

    rf_matrix = predictions.errorMatrix(
        actual="actual_water",
        predicted="rf_water",
        order=[0, 1]
    )

    ndvi_matrix = predictions.errorMatrix(
        actual="actual_water",
        predicted="ndvi_water",
        order=[0, 1]
    )

    valid_samples = predictions.filter(
        ee.Filter.eq("ndvi_valid", 1)
    )

    ndvi_valid_matrix = valid_samples.errorMatrix(
        actual="actual_water",
        predicted="ndvi_water",
        order=[0, 1]
    )

    return ee.Dictionary({
        "total_samples": predictions.size(),
        "class_distribution": predictions.aggregate_histogram("class"),
        "ndvi_valid_samples": valid_samples.size(),
        "ndvi_valid_distribution": valid_samples.aggregate_histogram("class"),
        "random_forest": rf_matrix.array(),
        "ndvi": ndvi_matrix.array(),
        "ndvi_valid_only": ndvi_valid_matrix.array()
    }).getInfo()


def calculate_metrics(matrix):
    tn, fp = matrix[0]
    fn, tp = matrix[1]

    total = tn + fp + fn + tp

    accuracy = (tp + tn) / total if total else 0
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": matrix
    }