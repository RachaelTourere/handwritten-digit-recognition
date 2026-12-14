import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from data_loader import load_train_val_test


# Project directories.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


# Select an available computing device.
def get_device():
    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


# Set random seeds for reproducible training.
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Prepare images for the CNN.
def prepare_images(images):
    images = torch.as_tensor(images, dtype=torch.float32)

    # Single flattened image.
    if images.ndim == 1 and images.shape[0] == 784:
        return images.reshape(1, 1, 28, 28)

    # Single 28x28 image.
    if tuple(images.shape) == (28, 28):
        return images.unsqueeze(0).unsqueeze(0)

    # Batch of flattened images.
    if images.ndim == 2 and images.shape[1] == 784:
        return images.reshape(-1, 1, 28, 28)

    # Batch of grayscale images without a channel dimension.
    if images.ndim == 3 and tuple(images.shape[1:]) == (28, 28):
        return images.unsqueeze(1)

    # Batch of images with a grayscale channel.
    if images.ndim == 4 and tuple(images.shape[1:]) == (1, 28, 28):
        return images

    raise ValueError(
        "Images must contain 28x28 grayscale pixel values."
    )


# Original CNN architecture.
class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            # First convolutional block.
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Second convolutional block.
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Classification layer.
            nn.Flatten(),
            nn.Linear(16 * 7 * 7, 10)
        )

    def forward(self, x):
        return self.network(x)


# Calculate loss and accuracy for a dataset.
def calculate_metrics(
    model, images, labels, criterion, batch_size=256
):
    model.eval()

    device = next(model.parameters()).device

    images = prepare_images(images)
    labels = torch.as_tensor(labels, dtype=torch.long)

    dataset = torch.utils.data.TensorDataset(
        images, labels
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False
    )

    total_loss = 0.0
    total_correct = 0

    with torch.no_grad():
        for batch_images, batch_labels in loader:
            batch_images = batch_images.to(device)
            batch_labels = batch_labels.to(device)

            outputs = model(batch_images)

            loss = criterion(outputs, batch_labels)

            predictions = torch.argmax(outputs, dim=1)

            total_loss += loss.item() * len(batch_images)

            total_correct += (
                predictions == batch_labels
            ).sum().item()

    average_loss = total_loss / len(dataset)
    accuracy = total_correct / len(dataset)

    return average_loss, accuracy


# Train the CNN using mini-batches.
def train_cnn(
    model,
    X_train,
    y_train,
    criterion,
    optimizer,
    epochs=10,
    batch_size=64,
    X_val=None,
    y_val=None,
    seed=42
):
    device = next(model.parameters()).device

    X_train = prepare_images(X_train)
    y_train = torch.as_tensor(y_train, dtype=torch.long)

    dataset = torch.utils.data.TensorDataset(
        X_train, y_train
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator
    )

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    for epoch in range(epochs):
        model.train()

        for batch_images, batch_labels in loader:
            batch_images = batch_images.to(device)
            batch_labels = batch_labels.to(device)

            # Clear previous gradients.
            optimizer.zero_grad()

            # Forward pass.
            outputs = model(batch_images)

            # Calculate classification loss.
            loss = criterion(outputs, batch_labels)

            # Backpropagation and parameter updates.
            loss.backward()
            optimizer.step()

        # Calculate training metrics after each epoch.
        train_loss, train_accuracy = calculate_metrics(
            model,
            X_train,
            y_train,
            criterion
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)

        message = (
            f"Epoch {epoch + 1}/{epochs}"
            f" | Loss: {train_loss:.4f}"
            f" | Train accuracy: {train_accuracy * 100:.2f}%"
        )

        # Calculate validation metrics.
        if X_val is not None and y_val is not None:
            val_loss, val_accuracy = calculate_metrics(
                model,
                X_val,
                y_val,
                criterion
            )

            history["val_loss"].append(val_loss)
            history["val_accuracy"].append(val_accuracy)

            message += (
                f" | Val loss: {val_loss:.4f}"
                f" | Val accuracy: {val_accuracy * 100:.2f}%"
            )

        print(message, flush=True)

    return history


# Preserve the original evaluation function.
def evaluate_cnn(model, X_val, y_val):
    criterion = nn.CrossEntropyLoss()

    _, accuracy = calculate_metrics(
        model,
        X_val,
        y_val,
        criterion
    )

    return accuracy


# Reusable CNN classifier for our interactive application.
class CNNClassifier:
    def __init__(
        self,
        learning_rate=0.01,
        epochs=10,
        batch_size=64,
        seed=42,
        device=None
    ):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

        self.device = (
            torch.device(device)
            if device is not None
            else get_device()
        )

        self.model = None
        self.history = {}

    # Train the neural network.
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        set_seed(self.seed)

        self.model = CNN().to(self.device)

        criterion = nn.CrossEntropyLoss()

        optimizer = optim.SGD(
            self.model.parameters(),
            lr=self.learning_rate
        )

        self.history = train_cnn(
            self.model,
            X_train,
            y_train,
            criterion,
            optimizer,
            epochs=self.epochs,
            batch_size=self.batch_size,
            X_val=X_val,
            y_val=y_val,
            seed=self.seed
        )

        return self

    # Return raw classification scores.
    def predict_scores(self, images):
        if self.model is None:
            raise RuntimeError(
                "The model must be fitted or loaded before prediction."
            )

        images = prepare_images(images)

        self.model.eval()

        scores = []

        with torch.no_grad():
            for start in range(0, len(images), 256):
                batch = images[start:start + 256]

                batch = batch.to(self.device)

                outputs = self.model(batch)

                scores.append(outputs.cpu())

        return torch.cat(scores, dim=0).numpy()

    # Predict one digit or a batch of digits.
    def predict(self, images):
        scores = self.predict_scores(images)

        return np.argmax(scores, axis=1).astype(np.int64)

    # Convert classification scores into probabilities.
    def predict_proba(self, images):
        scores = self.predict_scores(images)

        scores = torch.as_tensor(scores)

        probabilities = torch.softmax(scores, dim=1)

        return probabilities.numpy()

    # Save trained model parameters.
    def save(self, file_path):
        if self.model is None:
            raise RuntimeError(
                "The model must be fitted before saving."
            )

        file_path = Path(file_path)

        file_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        torch.save(
            self.model.state_dict(),
            file_path
        )

        print("Model saved to:", file_path)

    # Load previously saved model parameters.
    def load(self, file_path):
        self.model = CNN().to(self.device)

        state_dict = torch.load(
            file_path,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(state_dict)
        self.model.eval()

        return self


if __name__ == "__main__":
    print("Loading official MNIST dataset...")

    X_train, X_val, X_test, y_train, y_val, y_test = (
        load_train_val_test()
    )

    # Reduced settings for the initial functionality test.
    model = CNNClassifier(
        learning_rate=0.01,
        epochs=5,
        batch_size=64
    )

    print("\nComputing device:", model.device)

    print("\nTraining CNN classifier...")

    model.fit(
        X_train[:10000],
        y_train[:10000],
        X_val[:1000],
        y_val[:1000]
    )

    # Count trainable parameters.
    parameter_count = sum(
        parameter.numel()
        for parameter in model.model.parameters()
        if parameter.requires_grad
    )

    print("\nTrainable parameters:", parameter_count)

    # Test ten validation images.
    predictions = model.predict(X_val[:10])

    print("\nCNN functionality test:")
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

    # Test prediction probabilities.
    probabilities = model.predict_proba(X_val[:1])

    print("\nPrediction probabilities for first image:")
    print(np.round(probabilities[0], 4))
    print("Probability sum:", probabilities[0].sum())

    # Save the trained demonstration model.
    model_path = MODELS_DIR / "cnn_demo.pth"

    model.save(model_path)

    # Reload the saved model.
    loaded_model = CNNClassifier()
    loaded_model.load(model_path)

    loaded_predictions = loaded_model.predict(X_val[:10])

    predictions_match = np.array_equal(
        predictions,
        loaded_predictions
    )

    print("\nSaved model verification:")
    print("Predictions match:", predictions_match)

    if not predictions_match:
        raise RuntimeError("Saved model verification failed.")

    print("\nCNN classifier is working!")