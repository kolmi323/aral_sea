import ee


CLASS_IDS = [0, 1, 2]


def calculate_validation_metrics(classifier, samples):
    predictions = samples.classify(classifier)

    matrix = predictions.errorMatrix(
        actual="class",
        predicted="classification",
        order=CLASS_IDS
    )

    return ee.Dictionary({
        "confusion_matrix": matrix.array(),
        "accuracy": matrix.accuracy(),
        "kappa": matrix.kappa(),
        "precision": matrix.consumersAccuracy(),
        "recall": matrix.producersAccuracy()
    }).getInfo()


def calculate_f1_scores(metrics):
    matrix = metrics["confusion_matrix"]
    results = {}

    for index, class_id in enumerate(CLASS_IDS):
        true_positive = matrix[index][index]
        actual_count = sum(matrix[index])
        predicted_count = sum(row[index] for row in matrix)

        precision = (
            true_positive / predicted_count
            if predicted_count else 0
        )

        recall = (
            true_positive / actual_count
            if actual_count else 0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        results[str(class_id)] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": actual_count
        }

    return results
