import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data_loader import load_train_val_test

from linear_classifier import LinearClassifier
from mlp import MLPClassifier
from cnn import CNNClassifier

from final_evaluation import (
    calculate_metrics,
    save_confusion_matrix,
    save_history,
    get_config,
)

from training_analysis import calculate_summary


# --------------------------------------------------
# Project directories and experimental settings
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPERIMENTS_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "hyperparameter_tuning"
)

MODELS_DIR = (
    PROJECT_ROOT
    / "models"
    / "hyperparameter_tuning"
)

DATASET_SEED = 42
MODEL_SEED = 42
VALIDATION_RATIO = 0.15


# --------------------------------------------------
# Define supported experiments
# --------------------------------------------------

EXPERIMENTS = {
    "linear_epochs": {
        "model": "linear",
        "parameter": "epochs",
        "values": [50, 100, 250, 500, 1000],
        "fixed_parameters": {
            "learning_rate": 0.001,
            "seed": MODEL_SEED,
        },
    },

    "linear_learning_rate": {
        "model": "linear",
        "parameter": "learning_rate",
        "values": [0.0001, 0.0005, 0.001, 0.005, 0.01],
        "fixed_parameters": {
            "epochs": 50,
            "seed": MODEL_SEED,
        },
    },

    "linear_combined": {
    "model": "linear",
    "parameter": "epochs",
    "values": [50, 100, 250, 500, 1000],
    "fixed_parameters": {
        "learning_rate": 0.01,
        "seed": MODEL_SEED,
        },
    },

    "mlp_epochs": {
        "model": "mlp",
        "parameter": "epochs",
        "values": [5, 10, 20, 30, 50],
        "fixed_parameters": {
            "learning_rate": 0.1,
            "batch_size": 64,
            "seed": MODEL_SEED,
        },
    },

    "mlp_learning_rate": {
        "model": "mlp",
        "parameter": "learning_rate",
        "values": [0.001, 0.005, 0.01, 0.05, 0.1],
        "fixed_parameters": {
            "epochs": 5,
            "batch_size": 64,
            "seed": MODEL_SEED,
        },
    },

    "cnn_learning_rate": {
        "model": "cnn",
        "parameter": "learning_rate",
        "values": [0.0001, 0.001, 0.005, 0.01, 0.05],
        "fixed_parameters": {
            "epochs": 5,
            "batch_size": 64,
            "seed": MODEL_SEED,
        },
    },

    "cnn_combined": {
    "model": "cnn",
    "parameter": "epochs",
    "values": [5, 10, 20, 30, 50],
    "fixed_parameters": {
        "learning_rate": 0.05,
        "batch_size": 64,
        "seed": MODEL_SEED,
        },
    },

    "mlp_batch_size": {
        "model": "mlp",
        "parameter": "batch_size",
        "values": [16, 32, 64, 128, 256],
        "fixed_parameters": {
            "epochs": 50,
            "learning_rate": 0.1,
            "seed": MODEL_SEED,
        },
    },

    "cnn_batch_size": {
        "model": "cnn",
        "parameter": "batch_size",
        "values": [16, 32, 64, 128, 256],
        "fixed_parameters": {
            "epochs": 30,
            "learning_rate": 0.05,
            "seed": MODEL_SEED,
        },
    },
}


# --------------------------------------------------
# Create classifier instances
# --------------------------------------------------

def create_model(model_name, parameters):

    if model_name == "linear":
        return LinearClassifier(**parameters)

    if model_name == "mlp":
        return MLPClassifier(**parameters)

    if model_name == "cnn":
        return CNNClassifier(**parameters)

    raise ValueError(
        f"Unsupported classifier: {model_name}"
    )


# --------------------------------------------------
# Load the controlled development dataset
# --------------------------------------------------

def load_experiment_data():

    config = get_config("quick")

    X_train, X_val, _, y_train, y_val, _ = (
        load_train_val_test(
            val_ratio=VALIDATION_RATIO,
            seed=DATASET_SEED,
        )
    )

    X_train = X_train[:config["train_size"]]
    y_train = y_train[:config["train_size"]]

    X_val = X_val[:config["val_size"]]
    y_val = y_val[:config["val_size"]]

    print("\nExperiment dataset configuration")
    print("-" * 50)
    print("Training images:", len(X_train))
    print("Validation images:", len(X_val))
    print("Dataset seed:", DATASET_SEED)
    print("Official test set: Not used for evaluation")

    return X_train, X_val, y_train, y_val


# --------------------------------------------------
# Generate a dataset fingerprint
# --------------------------------------------------

def calculate_dataset_fingerprint(*arrays):

    fingerprint = hashlib.sha256()

    for array in arrays:

        array = np.ascontiguousarray(array)

        fingerprint.update(
            str(array.shape).encode("utf-8")
        )

        fingerprint.update(
            str(array.dtype).encode("utf-8")
        )

        fingerprint.update(array.tobytes())

    return fingerprint.hexdigest()


# --------------------------------------------------
# Save JSON files
# --------------------------------------------------

def save_json(data, file_path):

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
        )


# --------------------------------------------------
# Execute one experimental configuration
# --------------------------------------------------

def run_experiment(
    model_name,
    parameter_name,
    parameter_value,
    fixed_parameters,
    X_train,
    y_train,
    X_val,
    y_val,
    output_dir,
    models_dir,
):

    parameters = fixed_parameters.copy()
    parameters[parameter_name] = parameter_value

    run_name = f"{parameter_name}_{parameter_value}"

    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    print("\n" + "=" * 60)
    print("Experiment:", run_name)
    print("Classifier:", model_name)
    print("Parameters:", parameters)
    print("=" * 60)

    result = {
        "run_name": run_name,
        "model": model_name,
        "parameter": parameter_name,
        "parameter_value": parameter_value,
        "configuration": parameters,
        "status": "started",
    }

    save_json(
        result,
        run_dir / "configuration.json",
    )

    model = create_model(model_name, parameters)

    # Measure training time.
    start = time.perf_counter()

    try:

        model.fit(
            X_train,
            y_train,
            X_val,
            y_val,
        )

        training_time = time.perf_counter() - start

        # Validate all recorded training metrics.
        for key, values in model.history.items():

            values = np.asarray(values, dtype=float)

            if (
                values.size == 0
                or not np.all(np.isfinite(values))
            ):
                raise RuntimeError(
                    f"Invalid training history: {key}"
                )

        # Measure prediction time.
        start = time.perf_counter()

        predictions = model.predict(X_val)

        prediction_time = time.perf_counter() - start

        # Reuse our existing classification metrics.
        metrics = calculate_metrics(
            y_val,
            predictions,
        )

        # Reuse our convergence analysis.
        convergence = calculate_summary(
            model.history
        )

    except (RuntimeError, FloatingPointError) as error:

        result["status"] = "failed"
        result["error"] = str(error)

        result["elapsed_seconds"] = (
            time.perf_counter() - start
        )

        save_json(
            result,
            run_dir / "experiment_results.json",
        )

        print("Experiment failed:", error)

        return result

    # Save trained model outside the tracked archive.
    extension = (
        ".npz" if model_name == "linear" else ".pth"
    )

    model_path = models_dir / f"{run_name}{extension}"

    model.save(model_path)

    # Save predictions.
    np.save(
        run_dir / "predictions.npy",
        predictions,
    )

    # Save training history.
    save_history(
        model.history,
        model_name,
        run_dir,
    )

    # Save confusion matrix.
    save_confusion_matrix(
        y_val,
        predictions,
        model_name,
        run_dir,
    )

    result.update({
        "status": "completed",
        "metrics": metrics,
        "convergence": convergence,
        "training_time_seconds": float(training_time),
        "prediction_time_seconds": float(prediction_time),
        "model_size_bytes": model_path.stat().st_size,
        "training_samples": len(X_train),
        "validation_samples": len(X_val),
    })

    save_json(
        result,
        run_dir / "experiment_results.json",
    )

    print("\nExperiment results")
    print("-" * 50)

    print(
        f"Accuracy: "
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    print(
        f"Precision: "
        f"{metrics['precision'] * 100:.2f}%"
    )

    print(
        f"Recall: "
        f"{metrics['recall'] * 100:.2f}%"
    )

    print(
        f"F1-score: "
        f"{metrics['f1_score'] * 100:.2f}%"
    )

    print(
        f"Training time: "
        f"{training_time:.4f} seconds"
    )

    print(
        f"Prediction time: "
        f"{prediction_time:.4f} seconds"
    )

    return result


# --------------------------------------------------
# Save experiment comparison tables
# --------------------------------------------------

def save_comparison(results, output_dir):

    save_json(
        results,
        output_dir / "comparison_results.json",
    )

    fieldnames = [
        "run_name",
        "model",
        "parameter",
        "parameter_value",
        "status",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "training_time_seconds",
        "prediction_time_seconds",
        "best_val_accuracy",
        "best_accuracy_epoch",
        "peak_to_final_drop_pp",
        "model_size_bytes",
        "error",
    ]

    csv_path = output_dir / "comparison_results.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for result in results:

            metrics = result.get("metrics", {})
            convergence = result.get("convergence", {})

            writer.writerow({
                "run_name": result["run_name"],
                "model": result["model"],
                "parameter": result["parameter"],
                "parameter_value": result["parameter_value"],
                "status": result["status"],
                "accuracy": metrics.get("accuracy"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1_score": metrics.get("f1_score"),
                "training_time_seconds": result.get(
                    "training_time_seconds"
                ),
                "prediction_time_seconds": result.get(
                    "prediction_time_seconds"
                ),
                "best_val_accuracy": convergence.get(
                    "best_val_accuracy"
                ),
                "best_accuracy_epoch": convergence.get(
                    "best_accuracy_epoch"
                ),
                "peak_to_final_drop_pp": convergence.get(
                    "peak_to_final_drop_pp"
                ),
                "model_size_bytes": result.get(
                    "model_size_bytes"
                ),
                "error": result.get("error", ""),
            })


# --------------------------------------------------
# Generate comparison visualizations
# --------------------------------------------------

def plot_comparisons(
    results,
    parameter_name,
    output_dir,
):

    completed = [
        result for result in results
        if result["status"] == "completed"
    ]

    if not completed:
        print("No completed experiments to visualize.")
        return

    completed.sort(
        key=lambda result: result["parameter_value"]
    )

    values = [
        result["parameter_value"]
        for result in completed
    ]

    labels = [str(value) for value in values]

    positions = np.arange(len(values))

    plot_settings = [
        (
            "accuracy",
            [
                result["metrics"]["accuracy"] * 100
                for result in completed
            ],
            "Validation Accuracy (%)",
            "Validation Accuracy",
        ),
        (
            "f1_score",
            [
                result["metrics"]["f1_score"] * 100
                for result in completed
            ],
            "Macro F1-score (%)",
            "Macro F1-score",
        ),
        (
            "training_time",
            [
                result["training_time_seconds"]
                for result in completed
            ],
            "Training Time (seconds)",
            "Training Time",
        ),
        (
            "prediction_time",
            [
                result["prediction_time_seconds"]
                for result in completed
            ],
            "Prediction Time (seconds)",
            "Prediction Time",
        ),
    ]

    parameter_label = (
        parameter_name.replace("_", " ").title()
    )

    for filename, measurements, ylabel, title in plot_settings:

        plt.figure(figsize=(10, 6))

        plt.plot(
            positions,
            measurements,
            marker="o",
            linewidth=2,
        )

        plt.xticks(positions, labels)

        plt.xlabel(parameter_label)
        plt.ylabel(ylabel)

        plt.title(
            f"{parameter_label} vs. {title}"
        )

        if filename in ("accuracy", "f1_score"):
            plt.ylim(0, 100)

        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            output_dir / f"{filename}_comparison.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()


# --------------------------------------------------
# Compare validation accuracy during training
# --------------------------------------------------

def plot_convergence_comparison(
    results,
    output_dir,
):

    plt.figure(figsize=(10, 6))

    plotted = False

    for result in results:

        if result["status"] != "completed":
            continue

        history_path = (
            output_dir
            / result["run_name"]
            / f"{result['model']}_history.json"
        )

        with open(
            history_path,
            "r",
            encoding="utf-8",
        ) as file:

            history = json.load(file)

        accuracy = (
            np.asarray(history["val_accuracy"]) * 100
        )

        epochs = np.arange(
            1,
            len(accuracy) + 1,
        )

        plt.plot(
            epochs,
            accuracy,
            linewidth=2,
            label=(
                f"{result['parameter']} = "
                f"{result['parameter_value']}"
            ),
        )

        plotted = True

    if not plotted:
        plt.close()
        return

    plt.title("Validation Accuracy Across Configurations")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy (%)")
    plt.ylim(0, 100)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "convergence_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# --------------------------------------------------
# Print final experiment summary
# --------------------------------------------------

def print_summary(results):

    print("\n" + "=" * 75)
    print("HYPERPARAMETER EXPERIMENT SUMMARY")
    print("=" * 75)

    print(
        f"{'Configuration':<25}"
        f"{'Accuracy':>12}"
        f"{'F1-score':>12}"
        f"{'Train (s)':>12}"
    )

    print("-" * 75)

    for result in results:

        if result["status"] != "completed":

            print(
                f"{result['run_name']:<25}"
                f"{'FAILED':>12}"
            )

            continue

        accuracy = (
            result["metrics"]["accuracy"] * 100
        )

        f1 = (
            result["metrics"]["f1_score"] * 100
        )

        training_time = result["training_time_seconds"]

        print(
            f"{result['run_name']:<25}"
            f"{accuracy:>11.2f}%"
            f"{f1:>11.2f}%"
            f"{training_time:>12.4f}"
        )

    completed = [
        result for result in results
        if result["status"] == "completed"
    ]

    if not completed:
        print("\nNo experiments completed successfully.")
        return

    best = max(
        completed,
        key=lambda result: result["metrics"]["accuracy"],
    )

    print("\nHighest observed final validation accuracy:")
    print("Configuration:", best["run_name"])

    print(
        f"Accuracy: "
        f"{best['metrics']['accuracy'] * 100:.2f}%"
    )


# --------------------------------------------------
# Main experimentation pipeline
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Run controlled hyperparameter experiments."
    )

    parser.add_argument(
        "--experiment",
        choices=list(EXPERIMENTS.keys()),
        required=True,
    )

    parser.add_argument(
        "--run-id",
        default="run_001",
        help="Unique identifier for the experiment run.",
    )

    args = parser.parse_args()

    if (
        not args.run_id
        or not all(
            character.isalnum() or character in "_-"
            for character in args.run_id
        )
    ):
        parser.error(
            "Run ID must contain only letters, "
            "numbers, underscores, or hyphens."
        )

    experiment = EXPERIMENTS[args.experiment]

    output_dir = (
        EXPERIMENTS_DIR
        / args.experiment
        / args.run_id
    )

    models_dir = (
        MODELS_DIR
        / args.experiment
        / args.run_id
    )

    if output_dir.exists() or models_dir.exists():
        raise FileExistsError(
            "Experiment already exists. "
            "Choose a different --run-id."
        )

    X_train, X_val, y_train, y_val = (
        load_experiment_data()
    )

    fingerprint = calculate_dataset_fingerprint(
        X_train,
        y_train,
        X_val,
        y_val,
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    models_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    save_json(
        {
            "experiment": args.experiment,
            "run_id": args.run_id,
            "settings": experiment,
            "dataset_seed": DATASET_SEED,
            "validation_ratio": VALIDATION_RATIO,
            "training_samples": len(X_train),
            "validation_samples": len(X_val),
            "dataset_fingerprint": fingerprint,
            "evaluation_split": "validation",
        },
        output_dir / "experiment_configuration.json",
    )

    np.save(
        output_dir / "actual_labels.npy",
        y_val,
    )

    results = []

    for value in experiment["values"]:

        result = run_experiment(
            model_name=experiment["model"],
            parameter_name=experiment["parameter"],
            parameter_value=value,
            fixed_parameters=experiment["fixed_parameters"],
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            output_dir=output_dir,
            models_dir=models_dir,
        )

        results.append(result)

        # Preserve completed results after every run.
        save_comparison(
            results,
            output_dir,
        )

    plot_comparisons(
        results,
        experiment["parameter"],
        output_dir,
    )

    plot_convergence_comparison(
        results,
        output_dir,
    )

    print_summary(results)

    print("\nExperiment processing completed.")
    print("Results saved to:", output_dir)
    print("Models saved to:", models_dir)


if __name__ == "__main__":
    main()