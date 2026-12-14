
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision.datasets import MNIST


# Project directories.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


# Load a single image and normalize its pixel values.
# This will also be useful for our future interactive application.
def load_image(image_path):
    image = Image.open(image_path).convert("L")

    image_array = np.array(image, dtype=np.float32)
    image_array /= 255.0

    return image_array


# Load the official MNIST training or testing dataset.
def load_dataset(data_dir=DATA_DIR, train=True):
    dataset = MNIST(
        root=str(data_dir),
        train=train,
        download=True
    )

    images = dataset.data.numpy().astype(np.float32)
    images /= 255.0

    labels = dataset.targets.numpy().astype(np.int64)

    print("Images loaded:", len(images))
    print("Labels loaded:", len(labels))

    return images, labels


# Preserve the original two-way splitting function.
# Some existing classifier scripts may still depend on it.
def train_test_split(images, labels, train_ratio=0.8, seed=42):
    rng = np.random.default_rng(seed)

    indices = np.arange(len(images))
    rng.shuffle(indices)

    split_index = int(len(images) * train_ratio)

    train_indices = indices[:split_index]
    test_indices = indices[split_index:]

    X_train = images[train_indices]
    y_train = labels[train_indices]

    X_test = images[test_indices]
    y_test = labels[test_indices]

    return X_train, X_test, y_train, y_test


# Preserve the original three-way splitting function for compatibility.
def train_val_test_split(images, labels, seed=123):
    rng = np.random.default_rng(seed)

    indices = np.arange(len(images))
    rng.shuffle(indices)

    train_end = int(len(images) * 0.70)
    val_end = int(len(images) * 0.85)

    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]

    X_train = images[train_indices]
    X_val = images[val_indices]
    X_test = images[test_indices]

    y_train = labels[train_indices]
    y_val = labels[val_indices]
    y_test = labels[test_indices]

    return X_train, X_val, X_test, y_train, y_val, y_test


# New portfolio dataset preparation function.
# Keep the official MNIST test set completely separate.
def load_train_val_test(val_ratio=0.15, seed=42):
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1.")

    # Load the official 60,000 training examples.
    train_images, train_labels = load_dataset(train=True)

    # Load the official 10,000 testing examples.
    test_images, test_labels = load_dataset(train=False)

    # Randomly divide the official training examples.
    rng = np.random.default_rng(seed)

    indices = np.arange(len(train_images))
    rng.shuffle(indices)

    val_size = int(len(train_images) * val_ratio)

    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    X_train = train_images[train_indices]
    y_train = train_labels[train_indices]

    X_val = train_images[val_indices]
    y_val = train_labels[val_indices]

    # Official test data remains untouched.
    X_test = test_images
    y_test = test_labels

    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    # Test the new portfolio dataset preparation.
    X_train, X_val, X_test, y_train, y_val, y_test = (
        load_train_val_test()
    )

    print("\nOfficial MNIST dataset split:")
    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    print("\nTraining labels:", y_train.shape)
    print("Validation labels:", y_val.shape)
    print("Testing labels:", y_test.shape)

    print("\nPixel range:", X_train.min(), "to", X_train.max())
