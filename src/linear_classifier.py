import numpy as np
from pathlib import Path

from data_loader import load_train_val_test


# Project directories.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


# Initialize weights and biases.
def initialize_parameters(input_size=784, num_classes=10, seed=42):
    rng = np.random.default_rng(seed)

    weights = rng.normal(
        0, 0.01, size=(input_size, num_classes)
    )

    biases = np.zeros(num_classes)

    return weights, biases


# Prepare images for the linear classifier.
def prepare_images(images):
    images = np.asarray(images, dtype=np.float32)

    # Accept a single image or a batch of images.
    if images.shape in ((28, 28), (784,)):
        return images.reshape(1, 784)

    return images.reshape(len(images), 784)


# Calculate the scores for each digit.
def forward_pass(images, weights, biases):
    return images @ weights + biases


# Calculate L2 squared-error loss.
def calculate_loss(scores, labels):
    num_classes = scores.shape[1]

    targets = np.eye(num_classes)[labels]

    differences = scores - targets

    return np.mean(np.sum(differences ** 2, axis=1))


# Calculate gradients for the weights and biases.
def calculate_gradients(images, scores, labels):
    num_samples = len(images)
    num_classes = scores.shape[1]

    targets = np.eye(num_classes)[labels]

    differences = scores - targets

    grad_weights = (
        (2 / num_samples) * (images.T @ differences)
    )

    grad_biases = (
        (2 / num_samples) * np.sum(differences, axis=0)
    )

    return grad_weights, grad_biases


# Evaluate classification accuracy.
def evaluate_linear_classifier(images, labels, weights, biases):
    images = prepare_images(images)

    scores = forward_pass(images, weights, biases)

    predictions = np.argmax(scores, axis=1)

    return np.mean(predictions == labels)


# Reusable linear classifier.
class LinearClassifier:
    def __init__(self, learning_rate=0.001, epochs=500, seed=42):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.seed = seed

        self.weights = None
        self.biases = None

        self.history = {
            "train_loss": [],
            "train_accuracy": [],
            "val_loss": [],
            "val_accuracy": []
        }

    # Train the classifier using gradient descent.
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        X_train = prepare_images(X_train)
        y_train = np.asarray(y_train, dtype=np.int64)

        if X_val is not None and y_val is not None:
            X_val = prepare_images(X_val)
            y_val = np.asarray(y_val, dtype=np.int64)

        self.weights, self.biases = initialize_parameters(
            seed=self.seed
        )

        # Reset training history.
        for key in self.history:
            self.history[key] = []

        for epoch in range(self.epochs):

            # Forward pass.
            scores = forward_pass(
                X_train, self.weights, self.biases
            )

            # Calculate gradients.
            grad_weights, grad_biases = calculate_gradients(
                X_train, scores, y_train
            )

            # Update model parameters.
            self.weights -= self.learning_rate * grad_weights
            self.biases -= self.learning_rate * grad_biases

            # Calculate updated training scores.
            train_scores = forward_pass(
                X_train, self.weights, self.biases
            )

            train_loss = calculate_loss(
                train_scores, y_train
            )

            train_predictions = np.argmax(
                train_scores, axis=1
            )

            train_accuracy = np.mean(
                train_predictions == y_train
            )

            # Record training metrics.
            self.history["train_loss"].append(train_loss)

            self.history["train_accuracy"].append(
                train_accuracy
            )

            # Check for unstable training.
            if not np.isfinite(train_loss):
                raise RuntimeError(
                    "Training became unstable. "
                    "Try reducing the learning rate."
                )

            # Calculate validation metrics when provided.
            if X_val is not None and y_val is not None:
                val_scores = forward_pass(
                    X_val, self.weights, self.biases
                )

                val_loss = calculate_loss(
                    val_scores, y_val
                )

                val_predictions = np.argmax(
                    val_scores, axis=1
                )

                val_accuracy = np.mean(
                    val_predictions == y_val
                )

                self.history["val_loss"].append(val_loss)

                self.history["val_accuracy"].append(
                    val_accuracy
                )

            # Display progress without printing every epoch.
            if (
                epoch == 0
                or (epoch + 1) % 10 == 0
                or epoch + 1 == self.epochs
            ):
                message = (
                    f"Epoch {epoch + 1}/{self.epochs}"
                    f" | Loss: {train_loss:.4f}"
                    f" | Train accuracy: "
                    f"{train_accuracy * 100:.2f}%"
                )

                if X_val is not None and y_val is not None:
                    message += (
                        f" | Val accuracy: "
                        f"{val_accuracy * 100:.2f}%"
                    )

                print(message, flush=True)

        return self

    # Return the raw classification scores.
    def predict_scores(self, images):
        if self.weights is None or self.biases is None:
            raise RuntimeError(
                "The model must be fitted before prediction."
            )

        images = prepare_images(images)

        return forward_pass(
            images, self.weights, self.biases
        )

    # Predict one digit or a batch of digits.
    def predict(self, images):
        scores = self.predict_scores(images)

        return np.argmax(scores, axis=1).astype(np.int64)

    # Save trained model parameters.
    def save(self, file_path):
        if self.weights is None or self.biases is None:
            raise RuntimeError(
                "The model must be fitted before saving."
            )

        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        np.savez(
            file_path,
            weights=self.weights,
            biases=self.biases
        )

        print("Model saved to:", file_path)

    # Load previously saved model parameters.
    def load(self, file_path):
        with np.load(file_path, allow_pickle=False) as model_data:
            self.weights = model_data["weights"]
            self.biases = model_data["biases"]

        return self


# Preserve the original training function for compatibility.
def train_linear_classifier(
    images, labels, learning_rate=0.001, epochs=500
):
    model = LinearClassifier(
        learning_rate=learning_rate,
        epochs=epochs
    )

    model.fit(images, labels)

    return model.weights, model.biases


if __name__ == "__main__":
    print("Loading official MNIST dataset...")

    X_train, X_val, X_test, y_train, y_val, y_test = (
        load_train_val_test()
    )

    # Use a smaller dataset for the initial functionality test.
    model = LinearClassifier(
        learning_rate=0.001,
        epochs=50
    )

    print("\nTraining linear classifier...")

    model.fit(
        X_train[:5000],
        y_train[:5000],
        X_val[:1000],
        y_val[:1000]
    )

    # Test ten validation images.
    predictions = model.predict(X_val[:10])

    print("\nLinear classifier functionality test:")
    print("Predictions:", predictions)
    print("Actual labels:", y_val[:10])

    sample_accuracy = np.mean(
        predictions == y_val[:10]
    )

    print(f"Sample accuracy: {sample_accuracy * 100:.2f}%")

    # Evaluate 1,000 validation images.
    validation_predictions = model.predict(X_val[:1000])

    validation_accuracy = np.mean(
        validation_predictions == y_val[:1000]
    )

    print(
        f"\nValidation accuracy: "
        f"{validation_accuracy * 100:.2f}%"
    )

    # Test saving the trained model.
    model_path = MODELS_DIR / "linear_classifier_demo.npz"

    model.save(model_path)

    # Test loading the saved model.
    loaded_model = LinearClassifier()
    loaded_model.load(model_path)

    loaded_predictions = loaded_model.predict(X_val[:10])

    predictions_match = np.array_equal(
        predictions, loaded_predictions
    )

    print("\nSaved model verification:")
    print("Predictions match:", predictions_match)

    if not predictions_match:
        raise RuntimeError("Saved model verification failed.")

    print("\nLinear classifier is working!")