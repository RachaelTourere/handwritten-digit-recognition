import argparse
import hashlib
import json
import time

import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from data_loader import load_train_val_test

from knn import evaluate_knn_batched

from naive_bayes import (
    calculate_priors,
    calculate_pixel_probabilities,
    predict_one as nb_predict
)

from linear_classifier import LinearClassifier
from mlp import MLPClassifier
from cnn import CNNClassifier


# Project directories.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"


# Create the evaluation settings.
def get_config(mode, profile="baseline"):
    quick = mode == "quick"

    config = {
        "profile": profile,
        "train_size": 5000 if quick else 51000,
        "val_size": 1000 if quick else 9000,
        "evaluation_split": "test" if mode == "full" else "validation",
        "linear_epochs": 50 if quick else 500,
        "mlp_epochs": 5 if quick else 10,
        "cnn_epochs": 5 if quick else 10,
        "linear_learning_rate": 0.001,
        "mlp_learning_rate": 0.01,
        "cnn_learning_rate": 0.01,
        "mlp_batch_size": 64,
        "cnn_batch_size": 64,
        "seed": 42,
        "knn_k_values": [1, 3, 5],
        "knn_batch_size": 32,
    }

    if profile == "optimized":
        config.update({
            "linear_epochs": 1000,
            "linear_learning_rate": 0.01,
            "mlp_epochs": 50,
            "mlp_learning_rate": 0.1,
            "mlp_batch_size": 32,
            "cnn_epochs": 30,
            "cnn_learning_rate": 0.05,
            "cnn_batch_size": 16,
        })

    return config


# Generate a SHA-256 fingerprint for a NumPy array.
def calculate_array_hash(array):
    array = np.ascontiguousarray(array)

    return hashlib.sha256(array.tobytes()).hexdigest()


# Save evaluation dataset integrity information.
def save_dataset_integrity(
    X_eval,
    y_eval,
    config,
    mode,
    results_dir
):
    if len(X_eval) != len(y_eval):
        raise ValueError(
            "Evaluation image and label counts do not match."
        )

    integrity = {
        "dataset": "MNIST",
        "mode": mode,
        "configuration": config["profile"],
        "dataset_seed": 42,
        "validation_ratio": 0.15,
        "evaluation_split": config["evaluation_split"],
        "sample_count": len(X_eval),
        "image_shape": list(X_eval.shape),
        "label_shape": list(y_eval.shape),
        "image_dtype": str(X_eval.dtype),
        "label_dtype": str(y_eval.dtype),
        "image_sha256": calculate_array_hash(X_eval),
        "label_sha256": calculate_array_hash(y_eval)
    }

    file_path = results_dir / "dataset_integrity.json"

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(integrity, file, indent=4)

    print("\nDATASET INTEGRITY")
    print("=" * 40)

    print("Dataset:", integrity["dataset"])
    print("Evaluation split:", integrity["evaluation_split"])
    print("Sample count:", integrity["sample_count"])

    print("\nEvaluation image SHA-256:")
    print(integrity["image_sha256"])

    print("\nEvaluation label SHA-256:")
    print(integrity["label_sha256"])

    print("\nIntegrity record saved in:", file_path)

    return integrity


# Calculate classification performance metrics.
def calculate_metrics(actual, predicted):
    return {
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "precision": float(
            precision_score(
                actual,
                predicted,
                labels=list(range(10)),
                average="macro",
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                actual,
                predicted,
                labels=list(range(10)),
                average="macro",
                zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                actual,
                predicted,
                labels=list(range(10)),
                average="macro",
                zero_division=0
            )
        )
    }


# Create and save a confusion matrix.
def save_confusion_matrix(
    actual, predicted, name, figures_dir
):
    matrix = confusion_matrix(
        actual,
        predicted,
        labels=list(range(10))
    )

    fig, ax = plt.subplots(figsize=(8, 7))

    plot = ax.imshow(matrix, cmap="Blues")

    fig.colorbar(plot, ax=ax)

    ax.set_xlabel("Predicted digit")
    ax.set_ylabel("Actual digit")
    ax.set_title(f"{name} Confusion Matrix")

    ax.set_xticks(range(10))
    ax.set_yticks(range(10))

    # Display the number of predictions in each cell.
    threshold = matrix.max() / 2

    for row in range(10):
        for col in range(10):
            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[row, col] > threshold
                    else "black"
                )
            )

    fig.tight_layout()

    fig.savefig(
        figures_dir / f"{name}_confusion.png",
        dpi=150
    )

    plt.close(fig)


# Save the training history of a classifier.
def save_history(history, name, results_dir):
    history = {
        key: [float(value) for value in values]
        for key, values in history.items()
    }

    file_path = results_dir / f"{name}_history.json"

    with open(file_path, "w") as file:
        json.dump(history, file, indent=4)


# Record the results of one classifier.
def record_results(
    name,
    actual,
    predicted,
    training_time,
    prediction_time,
    results,
    results_dir,
    figures_dir
):
    predicted = np.asarray(predicted, dtype=np.int64)

    metrics = calculate_metrics(actual, predicted)

    metrics["training_time_seconds"] = float(training_time)

    metrics["prediction_time_seconds"] = float(
        prediction_time
    )

    metrics["sample_count"] = len(actual)

    results[name] = metrics

    # Save predictions for future analysis.
    np.save(
        results_dir / f"{name}_predictions.npy",
        predicted
    )

    save_confusion_matrix(
        actual,
        predicted,
        name,
        figures_dir
    )

    print(f"\n{name} Results")
    print(f"Accuracy: {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision: {metrics['precision'] * 100:.2f}%")
    print(f"Recall: {metrics['recall'] * 100:.2f}%")
    print(f"F1-score: {metrics['f1_score'] * 100:.2f}%")
    print(f"Training time: {training_time:.4f} seconds")
    print(f"Prediction time: {prediction_time:.4f} seconds")


# Evaluate KNN for multiple values of k.
def run_knn(
    X_train,
    y_train,
    X_eval,
    y_eval,
    results,
    results_dir,
    figures_dir,
    config
):
    print("\nEvaluating KNN...", flush=True)

    X_train_flat = X_train.reshape(-1, 784)
    X_eval_flat = X_eval.reshape(-1, 784)

    start = time.perf_counter()

    _, predictions = evaluate_knn_batched(
        X_train_flat,
        y_train,
        X_eval_flat,
        y_eval,
        k_values=tuple(config["knn_k_values"]),
        batch_size=config["knn_batch_size"]
    )

    elapsed = time.perf_counter() - start

    for k in config["knn_k_values"]:
        record_results(
            f"KNN_k{k}",
            y_eval,
            predictions[k],
            0.0,
            elapsed,
            results,
            results_dir,
            figures_dir
        )

        # The neighbor search is shared across all k values.
        results[f"KNN_k{k}"]["timing_note"] = (
            "Shared evaluation time for k=1, 3, and 5."
        )


# Train and evaluate Naive Bayes.
def run_naive_bayes(
    X_train,
    y_train,
    X_eval,
    y_eval,
    results,
    results_dir,
    figures_dir,
    models_dir
):
    print("\nTraining Naive Bayes...", flush=True)

    start = time.perf_counter()

    priors = calculate_priors(y_train)

    pixel_probs = calculate_pixel_probabilities(
        X_train,
        y_train
    )

    training_time = time.perf_counter() - start

    print("Evaluating Naive Bayes...", flush=True)

    start = time.perf_counter()

    predictions = np.array([
        nb_predict(image, priors, pixel_probs)
        for image in X_eval
    ])

    prediction_time = time.perf_counter() - start

    np.savez(
        models_dir / "naive_bayes_model.npz",
        priors=priors,
        pixel_probabilities=pixel_probs
    )

    record_results(
        "Naive_Bayes",
        y_eval,
        predictions,
        training_time,
        prediction_time,
        results,
        results_dir,
        figures_dir
    )


# Train and evaluate a reusable classifier.
def run_classifier(
    name,
    model,
    model_filename,
    X_train,
    y_train,
    X_val,
    y_val,
    X_eval,
    y_eval,
    results,
    results_dir,
    figures_dir,
    models_dir
):
    print(f"\nTraining {name}...", flush=True)

    start = time.perf_counter()

    model.fit(
        X_train,
        y_train,
        X_val,
        y_val
    )

    training_time = time.perf_counter() - start

    print(f"\nEvaluating {name}...", flush=True)

    start = time.perf_counter()

    predictions = model.predict(X_eval)

    prediction_time = time.perf_counter() - start

    model.save(models_dir / model_filename)

    save_history(
        model.history,
        name,
        results_dir
    )

    record_results(
        name,
        y_eval,
        predictions,
        training_time,
        prediction_time,
        results,
        results_dir,
        figures_dir
    )


# Create an accuracy comparison chart.
def save_accuracy_comparison(
    results, figures_dir, evaluation_split
):
    names = list(results.keys())

    accuracies = [
        results[name]["accuracy"] * 100
        for name in names
    ]

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.bar(names, accuracies)

    ax.set_ylabel("Accuracy (%)")

    ax.set_title(
        f"MNIST Classifier Comparison "
        f"({evaluation_split.capitalize()} Set)"
    )

    ax.set_ylim(0, 110)

    ax.tick_params(axis="x", rotation=30)

    for bar, value in zip(bars, accuracies):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1,
            f"{value:.2f}%",
            ha="center"
        )

    fig.tight_layout()

    fig.savefig(
        figures_dir / "accuracy_comparison.png",
        dpi=150
    )

    plt.close(fig)


# Save evaluation results in JSON and text formats.
def save_results(results, config, mode, results_dir):
    output = {
        "mode": mode,
        "configuration": config,
        "classifiers": results
    }

    with open(results_dir / "evaluation_results.json", "w") as file:
        json.dump(output, file, indent=4)

    with open(results_dir / "evaluation_results.txt", "w") as file:
        file.write("MNIST CLASSIFIER EVALUATION\n")
        file.write("=" * 40 + "\n")

        file.write(f"Mode: {mode}\n")
        file.write(f"Configuration: {config['profile']}\n")
        file.write(json.dumps(config, indent=4) + "\n")

        file.write(
            f"Evaluation split: "
            f"{config['evaluation_split']}\n\n"
        )

        for name, metrics in results.items():
            file.write(f"{name}\n")

            file.write(
                f"Accuracy: "
                f"{metrics['accuracy'] * 100:.2f}%\n"
            )

            file.write(
                f"Precision: "
                f"{metrics['precision'] * 100:.2f}%\n"
            )

            file.write(
                f"Recall: "
                f"{metrics['recall'] * 100:.2f}%\n"
            )

            file.write(
                f"F1-score: "
                f"{metrics['f1_score'] * 100:.2f}%\n"
            )

            file.write(
                f"Training time: "
                f"{metrics['training_time_seconds']:.4f}s\n"
            )

            file.write(
                f"Prediction time: "
                f"{metrics['prediction_time_seconds']:.4f}s\n"
            )

            file.write(
                f"Evaluation images: "
                f"{metrics['sample_count']}\n"
            )

            if "timing_note" in metrics:
                file.write(
                    metrics["timing_note"] + "\n"
                )

            file.write("\n")


# Main evaluation pipeline.
def main():
    parser = argparse.ArgumentParser(
        description="Evaluate MNIST classifiers."
    )

    parser.add_argument(
        "--mode",
        choices=["quick", "development", "full"],
        default="quick",
        help=(
            "quick: subset training and validation; "
            "development: full training and validation; "
            "full: final official test evaluation"
        )
    )

    parser.add_argument(
        "--model",
        choices=[
            "all",
            "knn",
            "naive_bayes",
            "linear",
            "mlp",
            "cnn"
        ],
        default="all"
    )

    parser.add_argument(
        "--config",
        choices=["baseline", "optimized"],
        default="baseline"
    )

    args = parser.parse_args()

    config = get_config(args.mode, args.config)

    # Separate results by mode, configuration, and model.
    results_dir = (
        RESULTS_DIR
        / args.mode
        / args.config
        / args.model
    )

    figures_dir = results_dir / "figures"

    models_dir = (
        MODELS_DIR
        / args.mode
        / args.config
        / args.model
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    print("\nMNIST CLASSIFIER EVALUATION")
    print("=" * 40)
    print("Mode:", args.mode)
    print("Configuration:", args.config)
    print("Settings:", json.dumps(config, indent=4))
    print("Selected model:", args.model)

    print("\nLoading official MNIST dataset...")

    X_train, X_val, X_test, y_train, y_val, y_test = (
        load_train_val_test()
    )

    # Apply the selected training settings.
    X_train = X_train[:config["train_size"]]
    y_train = y_train[:config["train_size"]]

    X_val = X_val[:config["val_size"]]
    y_val = y_val[:config["val_size"]]

    # Quick and development modes use validation data.
    # Only full mode uses the official MNIST test set.
    if config["evaluation_split"] == "validation":
        X_eval = X_val
        y_eval = y_val

    elif config["evaluation_split"] == "test":
        X_eval = X_test
        y_eval = y_test

    else:
        raise ValueError(
            "Unsupported evaluation dataset split."
        )

    print("\nDataset configuration:")
    print("Training images:", len(X_train))
    print("Validation images:", len(X_val))
    print("Evaluation images:", len(X_eval))
    print("Evaluation split:", config["evaluation_split"])

    np.save(
        results_dir / "actual_labels.npy",
        y_eval
    )

    # Record the exact evaluation dataset before classification.
    save_dataset_integrity(
        X_eval,
        y_eval,
        config,
        args.mode,
        results_dir
    )

    results = {}

    if args.model in ("all", "knn"):
        run_knn(
            X_train,
            y_train,
            X_eval,
            y_eval,
            results,
            results_dir,
            figures_dir,
            config
        )

    if args.model in ("all", "naive_bayes"):
        run_naive_bayes(
            X_train,
            y_train,
            X_eval,
            y_eval,
            results,
            results_dir,
            figures_dir,
            models_dir
        )

    if args.model in ("all", "linear"):
        model = LinearClassifier(
            learning_rate=config["linear_learning_rate"],
            epochs=config["linear_epochs"],
            seed=config["seed"]
        )

        run_classifier(
            "Linear",
            model,
            "linear_model.npz",
            X_train,
            y_train,
            X_val,
            y_val,
            X_eval,
            y_eval,
            results,
            results_dir,
            figures_dir,
            models_dir
        )

    if args.model in ("all", "mlp"):
        model = MLPClassifier(
            learning_rate=config["mlp_learning_rate"],
            epochs=config["mlp_epochs"],
            batch_size=config["mlp_batch_size"],
            seed=config["seed"]
        )

        run_classifier(
            "MLP",
            model,
            "mlp_model.pth",
            X_train,
            y_train,
            X_val,
            y_val,
            X_eval,
            y_eval,
            results,
            results_dir,
            figures_dir,
            models_dir
        )

    if args.model in ("all", "cnn"):
        model = CNNClassifier(
            learning_rate=config["cnn_learning_rate"],
            epochs=config["cnn_epochs"],
            batch_size=config["cnn_batch_size"],
            seed=config["seed"]
        )

        run_classifier(
            "CNN",
            model,
            "cnn_model.pth",
            X_train,
            y_train,
            X_val,
            y_val,
            X_eval,
            y_eval,
            results,
            results_dir,
            figures_dir,
            models_dir
        )

    save_accuracy_comparison(
        results,
        figures_dir,
        config["evaluation_split"]
    )

    save_results(
        results,
        config,
        args.mode,
        results_dir
    )

    print("\nFINAL EVALUATION RESULTS")
    print("=" * 40)

    for name, metrics in results.items():
        print(
            f"{name}: "
            f"{metrics['accuracy'] * 100:.2f}%"
        )

    print("\nResults saved in:", results_dir)
    print("Models saved in:", models_dir)

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()