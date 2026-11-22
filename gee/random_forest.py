import ee

from gee.training_data import FEATURE_BANDS


def train_classifier(samples, trees=100):
    classifier = ee.Classifier.smileRandomForest(
        numberOfTrees=trees,
        seed=42
    )

    return classifier.train(
        features=samples,
        classProperty="class",
        inputProperties=FEATURE_BANDS
    )


def classify_image(image, classifier):
    return (
        image
        .select(FEATURE_BANDS)
        .classify(classifier)
        .rename("classification")
    )


def get_training_accuracy(classifier, samples):
    predictions = samples.classify(classifier)

    matrix = predictions.errorMatrix(
        actual="class",
        predicted="classification",
        order=[0, 1, 2]
    )

    return {
        "accuracy": matrix.accuracy().getInfo(),
        "matrix": matrix.array().getInfo()
    }
