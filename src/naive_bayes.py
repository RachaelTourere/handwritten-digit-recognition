
import numpy as np

from data_loader import load_train_val_test


# Convert normalized pixel values into 0s and 1s.
def binarize_images(images):
    return (np.asarray(images) > 0.5).astype(np.int8)


# Calculate the prior probability of each digit.
def calculate_priors(labels):
    labels = np.asarray(labels, dtype=np.int64)

    class_counts = np.bincount(labels, minlength=10)

    # Laplace smoothing also prevents zero class priors.
    priors = (class_counts + 1) / (len(labels) + 10)

    return priors


# Calculate the probability that each pixel is on for each digit.
def calculate_pixel_probabilities(images, labels):
    binary_images = binarize_images(images)
    binary_images = binary_images.reshape(len(images), 784)

    labels = np.asarray(labels, dtype=np.int64)

    pixel_probabilities = np.zeros((10, 784), dtype=np.float64)

    for digit in range(10):
        digit_images = binary_images[labels == digit]

        pixel_counts = np.sum(digit_images, axis=0)

        # Laplace smoothing for Bernoulli features.
        pixel_probabilities[digit] = (
            pixel_counts + 1
        ) / (len(digit_images) + 2)

    return pixel_probabilities


# Calculate log scores for all ten digits.
def calculate_log_scores(images, priors, pixel_probabilities):
    binary_images = binarize_images(images)

    # Accept one image or a batch of images.
    if binary_images.shape in ((28, 28), (784,)):
        binary_images = binary_images.reshape(1, 784)
    else:
        binary_images = binary_images.reshape(len(binary_images), 784)

    log_prior = np.log(priors)
    log_pixel_on = np.log(pixel_probabilities)
    log_pixel_off = np.log(1 - pixel_probabilities)

    # Vectorized Bernoulli Naive Bayes calculation.
    scores = (
        binary_images @ log_pixel_on.T
        + (1 - binary_images) @ log_pixel_off.T
        + log_prior
    )

    return scores


# Predict one digit using Naive Bayes.
def predict_one(image, priors, pixel_probabilities):
    scores = calculate_log_scores(
        image, priors, pixel_probabilities
    )

    return int(np.argmax(scores[0]))


# Evaluate predictions against their actual labels.
def evaluate_naive_bayes(images, labels, priors, pixel_probabilities):
    scores = calculate_log_scores(
        images, priors, pixel_probabilities
    )

    predictions = np.argmax(scores, axis=1)

    return np.mean(predictions == labels)


# Reusable Naive Bayes classifier for our interactive application.
class NaiveBayesClassifier:
    def __init__(self):
        self.priors = None
        self.pixel_probabilities = None

    def fit(self, X_train, y_train):
        self.priors = calculate_priors(y_train)

        self.pixel_probabilities = calculate_pixel_probabilities(
            X_train, y_train
        )

        return self

    def predict(self, images):
        if self.priors is None or self.pixel_probabilities is None:
            raise RuntimeError(
                "The model must be fitted before prediction."
            )

        scores = calculate_log_scores(
            images, self.priors, self.pixel_probabilities
        )

        return np.argmax(scores, axis=1).astype(np.int64)

    def predict_proba(self, images):
        if self.priors is None or self.pixel_probabilities is None:
            raise RuntimeError(
                "The model must be fitted before prediction."
            )

        scores = calculate_log_scores(
            images, self.priors, self.pixel_probabilities
        )

        # Normalize log scores into class probabilities.
        scores = scores - np.max(scores, axis=1, keepdims=True)

        probabilities = np.exp(scores)

        probabilities /= np.sum(
            probabilities, axis=1, keepdims=True
        )

        return probabilities


if __name__ == "__main__":
    print("Loading official MNIST dataset...")

    X_train, X_val, X_test, y_train, y_val, y_test = (
        load_train_val_test()
    )

    model = NaiveBayesClassifier()

    # Fit the classifier using the training dataset only.
    print("\nTraining Naive Bayes classifier...")
    model.fit(X_train, y_train)

    print(
        "Pixel probability matrix:",
        model.pixel_probabilities.shape
    )

    # Test ten validation images.
    predictions = model.predict(X_val[:10])

    print("\nNaive Bayes functionality test:")
    print("Predictions:", predictions)
    print("Actual labels:", y_val[:10])

    accuracy = np.mean(predictions == y_val[:10])

    print(f"Sample accuracy: {accuracy * 100:.2f}%")

    # Test prediction probabilities.
    probabilities = model.predict_proba(X_val[:1])

    print("\nPrediction probabilities for first image:")
    print(np.round(probabilities[0], 4))
    print("Probability sum:", probabilities[0].sum())

    # Evaluate on 1,000 validation images.
    print("\nEvaluating 1,000 validation images...")

    validation_predictions = model.predict(X_val[:1000])

    validation_accuracy = np.mean(
        validation_predictions == y_val[:1000]
    )

    print(
        f"Validation accuracy: {validation_accuracy * 100:.2f}%"
    )

    print("\nNaive Bayes model is working!")
