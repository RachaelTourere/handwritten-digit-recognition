import sys
import time
import numpy as np

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_DIR))


from cnn import CNNClassifier
from mlp import MLPClassifier
from linear_classifier import LinearClassifier
from naive_bayes import NaiveBayesClassifier
from data_loader import DATA_DIR
from torchvision.datasets import MNIST


MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "development"
    / "baseline"
    / "all"
)


MODEL_INFORMATION = {
    "cnn": {
        "name": "CNN",
        "full_name": "Convolutional Neural Network",
        "family": "CNN",
        "configuration": "baseline",
        "validation_accuracy": 0.9681,
        "parameters": 9098,
        "score_type": "uncalibrated_softmax",
    },
    "mlp": {
        "name": "MLP",
        "full_name": "Multilayer Perceptron",
        "family": "MLP",
        "configuration": "baseline",
        "validation_accuracy": 0.9202,
        "parameters": 50890,
        "score_type": "uncalibrated_softmax",
    },
    "linear": {
        "name": "Linear Classifier",
        "full_name": "Linear Classifier",
        "family": "Linear",
        "configuration": "baseline",
        "validation_accuracy": 0.8014,
        "parameters": 7850,
        "score_type": "raw_scores",
    },
    "naive_bayes": {
        "name": "Naive Bayes",
        "full_name": "Bernoulli Naive Bayes",
        "family": "Naive Bayes",
        "configuration": "baseline",
        "validation_accuracy": 0.8339,
        "parameters": None,
        "score_type": "estimated_posterior",
    },
    "knn_1": {
        "name": "KNN (k=1)",
        "full_name": "K-Nearest Neighbors",
        "family": "KNN",
        "configuration": "k=1",
        "validation_accuracy": 0.9751,
        "parameters": None,
        "score_type": "neighbor_vote_fraction",
    },
    "knn_3": {
        "name": "KNN (k=3)",
        "full_name": "K-Nearest Neighbors",
        "family": "KNN",
        "configuration": "k=3",
        "validation_accuracy": 0.9743,
        "parameters": None,
        "score_type": "neighbor_vote_fraction",
    },
    "knn_5": {
        "name": "KNN (k=5)",
        "full_name": "K-Nearest Neighbors",
        "family": "KNN",
        "configuration": "k=5",
        "validation_accuracy": 0.9722,
        "parameters": None,
        "score_type": "neighbor_vote_fraction",
    },
}


class ModelService:

    def __init__(self):
        self.cnn = None
        self.mlp = None
        self.linear = None
        self.naive_bayes = None

        self.knn_images = None
        self.knn_labels = None
        self.knn_norms = None

        self.ready = False

    def load_models(self):
        self.ready = False

        required_files = [
            "cnn_model.pth",
            "mlp_model.pth",
            "linear_model.npz",
            "naive_bayes_model.npz",
        ]

        for filename in required_files:
            if not (MODEL_DIR / filename).is_file():
                raise FileNotFoundError(
                    f"Required model file is missing: {filename}"
                )

        print("Loading PatternLab classifiers...", flush=True)

        # Convolutional Neural Network.
        self.cnn = CNNClassifier(device="cpu")
        self.cnn.load(MODEL_DIR / "cnn_model.pth")

        print("CNN loaded successfully.", flush=True)

        # Multilayer Perceptron.
        self.mlp = MLPClassifier(device="cpu")
        self.mlp.load(MODEL_DIR / "mlp_model.pth")

        print("MLP loaded successfully.", flush=True)

        # Linear classifier.
        self.linear = LinearClassifier()
        self.linear.load(MODEL_DIR / "linear_model.npz")

        print("Linear classifier loaded successfully.", flush=True)

        # Bernoulli Naive Bayes.
        self.naive_bayes = NaiveBayesClassifier()

        with np.load(
            MODEL_DIR / "naive_bayes_model.npz",
            allow_pickle=False,
        ) as model_data:

            self.naive_bayes.priors = model_data["priors"]

            self.naive_bayes.pixel_probabilities = (
                model_data["pixel_probabilities"]
            )

        print("Naive Bayes loaded successfully.", flush=True)

        # Load the original development training partition.
        print("Preparing KNN training data...", flush=True)

        dataset = MNIST(
            root=str(DATA_DIR),
            train=True,
            download=True,
        )

        # Reproduce the original development dataset split.
        rng = np.random.default_rng(42)

        indices = np.arange(len(dataset))
        rng.shuffle(indices)

        val_size = int(len(dataset) * 0.15)
        train_indices = indices[val_size:]

        raw_images = dataset.data.numpy()
        raw_labels = dataset.targets.numpy()

        # Allocate only the required training array.
        self.knn_images = np.empty(
            (len(train_indices), 784),
            dtype=np.float32,
        )

        # Process small chunks to reduce peak memory usage.
        chunk_size = 1000

        for start in range(0, len(train_indices), chunk_size):
            end = min(
                start + chunk_size,
                len(train_indices),
            )

            selected_indices = train_indices[start:end]

            self.knn_images[start:end] = (
                raw_images[selected_indices]
                .reshape(-1, 784)
            )

        # Normalize the selected training images in place.
        self.knn_images /= 255.0

        self.knn_labels = raw_labels[train_indices].astype(
            np.int64
        )

        # Release the original dataset references.
        del raw_images, raw_labels, dataset

        # Cache squared norms for efficient distance calculations.
        self.knn_norms = np.einsum(
            "ij,ij->i",
            self.knn_images,
            self.knn_images,
        )

        print(
            f"KNN prepared with {len(self.knn_labels):,} "
            "training images.",
            flush=True,
        )

        # Warm up every classifier before serving requests.
        sample = np.zeros((28, 28), dtype=np.float32)

        self.cnn.predict_proba(sample)
        self.mlp.predict_proba(sample)
        self.linear.predict_scores(sample)
        self.naive_bayes.predict_proba(sample)
        self.predict_knn(sample, k=5)

        self.ready = True

        print(
            "All seven PatternLab model variants are ready.",
            flush=True,
        )

    def is_ready(self):
        return self.ready

    def get_models(self):
        return [
            {
                "id": model_id,
                **information,
                "available": self.is_ready(),
            }
            for model_id, information
            in MODEL_INFORMATION.items()
        ]

    def predict_knn(self, image, k):
        image = np.asarray(
            image,
            dtype=np.float32,
        ).reshape(784)

        image_norm = np.dot(image, image)

        distances = (
            self.knn_norms
            + image_norm
            - 2 * (self.knn_images @ image)
        )

        np.maximum(distances, 0, out=distances)

        nearest_indices = np.argpartition(
            distances,
            k - 1,
        )[:k]

        nearest_indices = nearest_indices[
            np.argsort(distances[nearest_indices])
        ]

        nearest_labels = self.knn_labels[nearest_indices]

        votes = np.bincount(
            nearest_labels,
            minlength=10,
        )

        return votes.astype(np.float64) / k

    def predict(self, image, model_id="cnn"):
        if not self.is_ready():
            raise RuntimeError(
                "The classification models are not ready."
            )

        if model_id not in MODEL_INFORMATION:
            raise ValueError("Unknown classifier.")

        information = MODEL_INFORMATION[model_id]

        start_time = time.perf_counter()

        if model_id == "cnn":
            scores = self.cnn.predict_proba(image)[0]

        elif model_id == "mlp":
            scores = self.mlp.predict_proba(image)[0]

        elif model_id == "linear":
            scores = self.linear.predict_scores(image)[0]

        elif model_id == "naive_bayes":
            scores = self.naive_bayes.predict_proba(image)[0]

        elif model_id.startswith("knn_"):
            k = int(model_id.split("_")[1])
            scores = self.predict_knn(image, k)

        predicted_digit = int(np.argmax(scores))

        elapsed_time = (
            time.perf_counter() - start_time
        ) * 1000

        score_type = information["score_type"]

        class_scores = [
            {
                "digit": digit,
                "score": float(scores[digit]),
            }
            for digit in range(10)
        ]

        # Raw linear scores are not probabilities.
        probabilities = None
        confidence_score = None

        if score_type != "raw_scores":
            probabilities = [
                {
                    "digit": digit,
                    "probability": float(scores[digit]),
                }
                for digit in range(10)
            ]

            confidence_score = float(scores[predicted_digit])

        return {
            "model_id": model_id,
            "model": information["name"],
            "family": information["family"],
            "configuration": information["configuration"],
            "predicted_digit": predicted_digit,
            "model_score": float(scores[predicted_digit]),
            "confidence_score": confidence_score,
            "score_type": score_type,
            "class_scores": class_scores,
            "probabilities": probabilities,
            "prediction_time_ms": round(elapsed_time, 4),
            "validation_accuracy": information[
                "validation_accuracy"
            ],
        }

    def compare_all(self, image):
        if not self.is_ready():
            raise RuntimeError(
                "The classification models are not ready."
            )

        start_time = time.perf_counter()

        predictions = [
            self.predict(image, model_id)
            for model_id in MODEL_INFORMATION
        ]

        digits = np.asarray([
            prediction["predicted_digit"]
            for prediction in predictions
        ])

        votes = np.bincount(digits, minlength=10)

        highest_vote_count = int(np.max(votes))

        leading_digits = np.flatnonzero(
            votes == highest_vote_count
        ).tolist()

        consensus_digit = (
            int(leading_digits[0])
            if len(leading_digits) == 1
            else None
        )

        model_count = len(predictions)

        elapsed_time = (
            time.perf_counter() - start_time
        ) * 1000

        return {
            "predictions": predictions,
            "model_count": model_count,
            "consensus_digit": consensus_digit,
            "leading_digits": leading_digits,
            "agreement_count": highest_vote_count,
            "agreement_fraction": (
                highest_vote_count / model_count
            ),
            "unanimous": highest_vote_count == model_count,
            "tied": len(leading_digits) > 1,
            "vote_distribution": [
                {
                    "digit": digit,
                    "votes": int(votes[digit]),
                }
                for digit in range(10)
            ],
            "comparison_time_ms": round(elapsed_time, 4),
        }