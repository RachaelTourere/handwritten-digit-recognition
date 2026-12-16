
import numpy as np
from pathlib import Path

from data_loader import load_train_val_test


# Calculate Euclidean distance between two images.
def euclidean_distance(image1, image2):
    difference = image1 - image2
    squared_difference = difference ** 2
    return np.sqrt(np.sum(squared_difference))


# Choose the most common digit among the nearest neighbors.
def majority_vote(nearest_labels, k):
    selected_labels = nearest_labels[:k]
    votes = np.bincount(selected_labels, minlength=10)
    return int(np.argmax(votes))


# Find the nearest training examples.
def find_nearest_neighbors(X_train, y_train, test_image, max_k=5):
    differences = X_train - test_image
    squared_distances = np.sum(differences ** 2, axis=1)

    nearest_indices = np.argpartition(
        squared_distances, max_k - 1
    )[:max_k]

    nearest_indices = nearest_indices[
        np.argsort(squared_distances[nearest_indices])
    ]

    return y_train[nearest_indices]


# Predict one digit.
def predict_one(X_train, y_train, test_image, k=1):
    nearest_labels = find_nearest_neighbors(
        X_train, y_train, test_image, max_k=k
    )

    return majority_vote(nearest_labels, k)


# Calculate classification accuracy.
def calculate_accuracy(predictions, actual_labels):
    predictions = np.asarray(predictions)
    actual_labels = np.asarray(actual_labels)

    return np.mean(predictions == actual_labels)


# Evaluate multiple k values efficiently.
def evaluate_knn_batched(
    X_train, y_train, X_test, y_test,
    k_values=(1, 3, 5), batch_size=32,
    verbose=True
):
    # Flatten images and use float64 for distance calculations.
    train = np.asarray(X_train, dtype=np.float64).reshape(len(X_train), -1)
    test = np.asarray(X_test, dtype=np.float64).reshape(len(X_test), -1)

    train_norms = np.sum(train ** 2, axis=1)

    correct = {k: 0 for k in k_values}
    all_predictions = {k: [] for k in k_values}
    max_k = max(k_values)

    for start in range(0, len(test), batch_size):
        batch = test[start:start + batch_size]

        batch_norms = np.sum(batch ** 2, axis=1)

        distances = (
            batch_norms[:, None]
            + train_norms[None, :]
            - 2 * (batch @ train.T)
        )

        np.maximum(distances, 0, out=distances)

        nearest_indices = np.argpartition(
            distances, max_k - 1, axis=1
        )[:, :max_k]

        nearest_distances = np.take_along_axis(
            distances, nearest_indices, axis=1
        )

        order = np.argsort(nearest_distances, axis=1)

        nearest_indices = np.take_along_axis(
            nearest_indices, order, axis=1
        )

        nearest_labels = y_train[nearest_indices]

        for k in k_values:
            predictions = np.array([
                majority_vote(labels, k)
                for labels in nearest_labels
            ])

            all_predictions[k].extend(predictions.tolist())

            correct[k] += np.sum(
                predictions == y_test[start:start + len(batch)]
            )

        if verbose:
            print(
            f"Evaluated {min(start + batch_size, len(test))}"
            f"/{len(test)} images",
            flush=True
        )

    accuracies = {
        k: correct[k] / len(test)
        for k in k_values
    }

    all_predictions = {
        k: np.asarray(all_predictions[k], dtype=np.int64)
        for k in k_values
    }

    return accuracies, all_predictions


# Reusable KNN model for our future interactive application.
class KNNClassifier:
    def __init__(self, k=3):
        if not 1 <= k:
            raise ValueError("k must be a positive integer.")

        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        X_train = np.asarray(X_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.int64)

        self.X_train = X_train.reshape(len(X_train), -1)
        self.y_train = y_train

        return self

    def predict(self, images):
        if self.X_train is None:
            raise RuntimeError("The model must be fitted before prediction.")

        images = np.asarray(images, dtype=np.float32)

        # A single 28x28 image or flattened 784-pixel image.
        if images.shape in ((28, 28), (784,)):
            images = images.reshape(1, -1)
        else:
            images = images.reshape(len(images), -1)

        predictions = [
            predict_one(
                self.X_train,
                self.y_train,
                image,
                k=self.k
            )
            for image in images
        ]

        return np.asarray(predictions, dtype=np.int64)


if __name__ == "__main__":
    print("Loading official MNIST dataset...")

    X_train, X_val, X_test, y_train, y_val, y_test = (
        load_train_val_test()
    )

    # Start with a smaller dataset for a quick functionality test.
    model = KNNClassifier(k=3)

    model.fit(X_train[:1000], y_train[:1000])

    predictions = model.predict(X_val[:10])

    print("\nKNN functionality test:")
    print("Predictions:", predictions)
    print("Actual labels:", y_val[:10])

    accuracy = calculate_accuracy(predictions, y_val[:10])

    print(f"Sample accuracy: {accuracy * 100:.2f}%")
    print("\nKNN model is working!")
