"""
PatternLab Advanced Research Data Exporter.

Exports aggregate experimental measurements for the
interactive research dashboard.

Original experimental results remain unchanged.
Raw images, individual predictions, sample indices,
and machine-identifying metadata are not exported.
"""

import json
import math
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
EXPORT_DIR = PROJECT_ROOT / "frontend" / "src" / "data"

SCHEMA_VERSION = 1

MODEL_METADATA = {
    "KNN_k1": ("knn_1", "KNN (k=1)"),
    "KNN_k3": ("knn_3", "KNN (k=3)"),
    "KNN_k5": ("knn_5", "KNN (k=5)"),
    "Naive_Bayes": ("naive_bayes", "Naive Bayes"),
    "Linear": ("linear", "Linear Classifier"),
    "MLP": ("mlp", "MLP"),
    "CNN": ("cnn", "CNN"),
}

PROFILES = ("baseline", "optimized")

QUICK_COMPARISON_PATH = (
    "benchmarks/comparisons/quick/all/"
    "baseline_run_0002_vs_optimized_run_0002/"
    "comparison_0003/benchmark_comparison.json"
)

DEVELOPMENT_COMPARISON_PATH = (
    "benchmarks/comparisons/development/naive_bayes/"
    "baseline_run_0001_vs_optimized_run_0001/"
    "comparison_0001/benchmark_comparison.json"
)


# =========================================================
# Utilities
# =========================================================

def load_json(relative_path):

    path = RESULTS_DIR / relative_path

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing research file: {relative_path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(filename, data):

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    with (EXPORT_DIR / filename).open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

        file.write("\n")

    print(f"Exported: frontend/src/data/{filename}")


def select_fields(data, fields):

    return {
        field: data[field]
        for field in fields
    }


def model_identity(model_key):

    model_id, name = MODEL_METADATA[model_key]

    return {
        "id": model_id,
        "name": name,
        "source_key": model_key,
    }


def validate_number(value, name):

    if isinstance(value, bool) or not isinstance(
        value, (int, float)
    ):
        raise ValueError(f"Invalid measurement: {name}")

    if not math.isfinite(value):
        raise ValueError(f"Non-finite measurement: {name}")

    return float(value)


def load_labels(relative_path):

    path = RESULTS_DIR / relative_path

    labels = np.load(path, allow_pickle=False)

    if labels.ndim != 1:
        raise ValueError("Expected one-dimensional labels.")

    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Expected integer digit labels.")

    if np.any(labels < 0) or np.any(labels > 9):
        raise ValueError("Digit labels must be between 0 and 9.")

    return labels.astype(np.int64)


# =========================================================
# Confusion matrices
# =========================================================

def calculate_confusion_matrix(actual, predicted):

    if actual.shape != predicted.shape:
        raise ValueError(
            "Actual and predicted label shapes differ."
        )

    matrix = np.zeros((10, 10), dtype=np.int64)

    np.add.at(matrix, (actual, predicted), 1)

    if matrix.sum() != len(actual):
        raise ValueError("Invalid confusion matrix total.")

    return matrix


# =========================================================
# Optimization and error analysis
# =========================================================

def export_error_analysis():

    baseline_labels = load_labels(
        "quick/baseline/all/actual_labels.npy"
    )

    optimized_labels = load_labels(
        "quick/optimized/all/actual_labels.npy"
    )

    if not np.array_equal(
        baseline_labels, optimized_labels
    ):
        raise ValueError(
            "Baseline and optimized labels do not match."
        )

    sample_count = len(baseline_labels)

    if sample_count != 1000:
        raise ValueError(
            "Unexpected quick evaluation sample count."
        )

    error_results = []
    optimization_results = []

    baseline_error_counts = np.zeros(
        sample_count, dtype=np.int64
    )

    optimized_error_counts = np.zeros(
        sample_count, dtype=np.int64
    )

    digit_fields = (
        "digit",
        "support",
        "correct",
        "incorrect",
        "precision",
        "recall",
        "f1_score",
        "recognition_rate",
    )

    confusion_pair_fields = (
        "actual_digit",
        "predicted_digit",
        "count",
        "percentage_of_actual_digit",
    )

    for model_key in MODEL_METADATA:

        source = load_json(
            f"quick/error_analysis/all/"
            f"{model_key}/error_analysis.json"
        )

        baseline_predictions = load_labels(
            f"quick/baseline/all/"
            f"{model_key}_predictions.npy"
        )

        optimized_predictions = load_labels(
            f"quick/optimized/all/"
            f"{model_key}_predictions.npy"
        )

        baseline_matrix = calculate_confusion_matrix(
            baseline_labels,
            baseline_predictions,
        )

        optimized_matrix = calculate_confusion_matrix(
            optimized_labels,
            optimized_predictions,
        )

        baseline_correct = (
            baseline_predictions == baseline_labels
        )

        optimized_correct = (
            optimized_predictions == optimized_labels
        )

        baseline_error_counts += ~baseline_correct
        optimized_error_counts += ~optimized_correct

        baseline_errors = int(
            np.count_nonzero(~baseline_correct)
        )

        optimized_errors = int(
            np.count_nonzero(~optimized_correct)
        )

        corrected = int(np.count_nonzero(
            ~baseline_correct & optimized_correct
        ))

        new_errors = int(np.count_nonzero(
            baseline_correct & ~optimized_correct
        ))

        persistent_errors = int(np.count_nonzero(
            ~baseline_correct & ~optimized_correct
        ))

        both_correct = int(np.count_nonzero(
            baseline_correct & optimized_correct
        ))

        net_errors_removed = (
            baseline_errors - optimized_errors
        )

        relative_error_reduction = (
            net_errors_removed / baseline_errors * 100
            if baseline_errors > 0
            else None
        )

        transitions = {
            "total_samples": sample_count,
            "baseline_errors": baseline_errors,
            "optimized_errors": optimized_errors,
            "both_correct": both_correct,
            "corrected": corrected,
            "new_errors": new_errors,
            "persistent_errors": persistent_errors,
            "net_errors_removed": net_errors_removed,
        }

        # Verify reconstructed measurements against
        # the original error analysis.

        for field, value in transitions.items():

            if source["error_transitions"][field] != value:
                raise ValueError(
                    f"Error transition mismatch: "
                    f"{model_key}.{field}"
                )

        transitions[
            "relative_error_reduction_percent"
        ] = relative_error_reduction

        baseline_accuracy = float(
            baseline_correct.mean()
        )

        optimized_accuracy = float(
            optimized_correct.mean()
        )

        error_results.append({
            **model_identity(model_key),

            "transitions": transitions,

            "baseline": {
                "confusion_matrix":
                    baseline_matrix.tolist(),

                "digit_metrics": [
                    select_fields(item, digit_fields)
                    for item in source[
                        "baseline_digit_metrics"
                    ]
                ],

                "confusion_pairs": [
                    select_fields(
                        item, confusion_pair_fields
                    )
                    for item in source[
                        "baseline_confusion_pairs"
                    ]
                ],
            },

            "optimized": {
                "confusion_matrix":
                    optimized_matrix.tolist(),

                "digit_metrics": [
                    select_fields(item, digit_fields)
                    for item in source[
                        "optimized_digit_metrics"
                    ]
                ],

                "confusion_pairs": [
                    select_fields(
                        item, confusion_pair_fields
                    )
                    for item in source[
                        "optimized_confusion_pairs"
                    ]
                ],
            },
        })

        optimization_results.append({
            **model_identity(model_key),

            "baseline_accuracy": baseline_accuracy,

            "optimized_accuracy": optimized_accuracy,

            "accuracy_gain_percentage_points": (
                optimized_accuracy - baseline_accuracy
            ) * 100,

            "baseline_errors": baseline_errors,

            "optimized_errors": optimized_errors,

            "net_errors_removed": net_errors_removed,

            "relative_error_reduction_percent":
                relative_error_reduction,
        })

    shared_error_distribution = []

    for count in range(8):

        shared_error_distribution.append({
            "incorrect_classifiers": count,

            "baseline": int(np.count_nonzero(
                baseline_error_counts == count
            )),

            "optimized": int(np.count_nonzero(
                optimized_error_counts == count
            )),
        })

    save_json("errorAnalysis.json", {
        "schema_version": SCHEMA_VERSION,
        "dataset": "MNIST",
        "mode": "quick",
        "evaluation_split": "validation",
        "sample_count": sample_count,
        "classifier_count": len(error_results),

        "matrix_orientation": {
            "rows": "actual_digit",
            "columns": "predicted_digit",
        },

        "label_alignment_verified": True,

        "classifiers": error_results,

        "shared_error_distribution":
            shared_error_distribution,
    })

    save_json("optimizationResults.json", {
        "schema_version": SCHEMA_VERSION,
        "dataset": "MNIST",
        "mode": "quick",
        "evaluation_split": "validation",
        "training_samples": 5000,
        "validation_samples": sample_count,

        "classifiers": optimization_results,

        "methodological_notes": [
            "Both configurations use matching evaluation labels.",
            "Multiple training settings were changed together.",
            "Accuracy gain is expressed in percentage points.",
            "Relative error reduction is measured against baseline errors.",
            "These results do not represent official test-set performance.",
        ],
    })


# =========================================================
# Training convergence
# =========================================================

def export_convergence():

    history_fields = (
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
    )

    classifiers = []

    for model_key in ("Linear", "MLP", "CNN"):

        configurations = {}

        for profile in PROFILES:

            source = load_json(
                f"quick/{profile}/all/"
                f"{model_key}_history.json"
            )

            history = {
                field: [
                    validate_number(
                        value,
                        f"{model_key}.{field}",
                    )
                    for value in source[field]
                ]
                for field in history_fields
            }

            lengths = {
                len(values)
                for values in history.values()
            }

            if len(lengths) != 1 or not lengths:
                raise ValueError(
                    f"Inconsistent training history: "
                    f"{model_key}"
                )

            epoch_count = len(history["train_loss"])

            if epoch_count == 0:
                raise ValueError("Empty training history.")

            for field in (
                "train_accuracy",
                "val_accuracy",
            ):
                if any(
                    value < 0 or value > 1
                    for value in history[field]
                ):
                    raise ValueError(
                        "Expected accuracy fractions."
                    )

            epochs = []

            for index in range(epoch_count):

                epochs.append({
                    "epoch": index + 1,

                    **{
                        field: history[field][index]
                        for field in history_fields
                    },
                })

            best_accuracy_index = int(
                np.argmax(history["val_accuracy"])
            )

            lowest_loss_index = int(
                np.argmin(history["val_loss"])
            )

            configurations[profile] = {
                "epoch_count": epoch_count,
                "epochs": epochs,

                "summary": {
                    "best_validation_accuracy":
                        history["val_accuracy"][
                            best_accuracy_index
                        ],

                    "best_validation_accuracy_epoch":
                        best_accuracy_index + 1,

                    "minimum_validation_loss":
                        history["val_loss"][
                            lowest_loss_index
                        ],

                    "minimum_validation_loss_epoch":
                        lowest_loss_index + 1,

                    "final_training_accuracy":
                        history["train_accuracy"][-1],

                    "final_validation_accuracy":
                        history["val_accuracy"][-1],

                    "final_training_loss":
                        history["train_loss"][-1],

                    "final_validation_loss":
                        history["val_loss"][-1],

                    "final_accuracy_gap_percentage_points": (
                        history["train_accuracy"][-1]
                        - history["val_accuracy"][-1]
                    ) * 100,
                },
            }

        classifiers.append({
            **model_identity(model_key),

            "loss_function": (
                "Mean Squared Error"
                if model_key == "Linear"
                else "Cross-Entropy"
            ),

            "configurations": configurations,
        })

    save_json("convergenceResults.json", {
        "schema_version": SCHEMA_VERSION,
        "dataset": "MNIST",
        "mode": "quick",
        "accuracy_scale": "fraction",
        "classifiers": classifiers,

        "methodological_notes": [
            "Only iteratively trained classifiers have epoch histories.",
            "Baseline and optimized training budgets differ.",
            "Loss values from different objective functions are not directly comparable.",
            "A widening training-validation gap may indicate overfitting.",
        ],
    })


# =========================================================
# Computational benchmarking
# =========================================================

def export_benchmarks():

    measurement_fields = (
        "accuracy",
        "training_time_seconds",
        "batch_prediction_time_seconds",
        "throughput_images_per_second",
        "mean_individual_latency_milliseconds",
    )

    statistic_fields = (
        "count",
        "mean",
        "median",
        "standard_deviation",
        "minimum",
        "maximum",
    )

    configurations = {}

    for profile in PROFILES:

        source = load_json(
            f"benchmarks/quick/{profile}/all/"
            f"run_0002/benchmark_results.json"
        )

        if source["mode"] != "quick":
            raise ValueError("Unexpected benchmark mode.")

        if source["configuration"] != profile:
            raise ValueError(
                "Unexpected benchmark configuration."
            )

        if set(source["results"]) != set(MODEL_METADATA):
            raise ValueError(
                "Unexpected benchmark classifier set."
            )

        classifiers = []

        for model_key in MODEL_METADATA:

            model = source["results"][model_key]

            measurements = {}

            for field in measurement_fields:

                measurements[field] = select_fields(
                    model[field],
                    statistic_fields,
                )

            classifiers.append({
                **model_identity(model_key),

                "trial_count": model["trial_count"],

                "evaluation_sample_count":
                    model["evaluation_sample_count"],

                "measurements": measurements,
            })

        configurations[profile] = {
            "run_id": source["run_id"],

            "trial_count": source["trial_count"],

            "latency_samples": source["latency_samples"],

            "warmup_count": source["warmup_count"],

            "requested_thread_limit":
                source["requested_thread_limit"],

            "classifiers": classifiers,
        }

    comparison = load_json(QUICK_COMPARISON_PATH)

    pareto_results = {}

    for objective, result in comparison[
        "pareto_analysis"
    ].items():

        pareto_results[objective] = {
            "objectives": result["objectives"],

            "baseline": {
                "pareto_optimal_models": [
                    MODEL_METADATA[key][0]
                    for key in result["baseline"][
                        "pareto_optimal_models"
                    ]
                ],
            },

            "optimized": {
                "pareto_optimal_models": [
                    MODEL_METADATA[key][0]
                    for key in result["optimized"][
                        "pareto_optimal_models"
                    ]
                ],
            },
        }

    save_json("benchmarkResults.json", {
        "schema_version": SCHEMA_VERSION,
        "dataset": "MNIST",
        "mode": "quick",
        "training_samples": 5000,
        "validation_samples": 1000,

        "configurations": configurations,

        "pareto_analysis": pareto_results,

        "fingerprint_verification_status":
            comparison[
                "dataset_fingerprint_validation"
            ]["status"],

        "methodological_notes": [
            "Measurements summarize repeated benchmark trials.",
            "Accuracy is stored as a fraction.",
            "Latency is measured in milliseconds.",
            "Training and batch prediction times are measured in seconds.",
            "Throughput is measured in images per second.",
            "Timings exclude frontend and network overhead.",
            "KNN benchmark timings include repeated data preparation.",
            "Fixed seeds and datasets do not measure generalization variability.",
            "Requested thread limits are not a universal CPU thread cap.",
            "Quick benchmark fingerprints were not recorded in these legacy runs.",
        ],
    })


# =========================================================
# Dataset integrity
# =========================================================

def export_dataset_integrity():

    development = load_json(
        "development/baseline/all/dataset_integrity.json"
    )

    quick_comparison = load_json(
        QUICK_COMPARISON_PATH
    )

    development_comparison = load_json(
        DEVELOPMENT_COMPARISON_PATH
    )

    fingerprint_fields = (
        "training_image_sha256",
        "training_label_sha256",
        "validation_image_sha256",
        "validation_label_sha256",
        "evaluation_image_sha256",
        "evaluation_label_sha256",
    )

    fingerprints = select_fields(
        development_comparison["dataset"],
        fingerprint_fields,
    )

    for name, value in fingerprints.items():

        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(
                char not in "0123456789abcdef"
                for char in value.lower()
            )
        ):
            raise ValueError(
                f"Invalid SHA-256 fingerprint: {name}"
            )

    verification_fields = (
        "status",
        "verified",
        "fingerprint_algorithm",
        "fingerprints_checked",
    )

    save_json("datasetIntegrity.json", {
        "schema_version": SCHEMA_VERSION,
        "dataset": "MNIST",
        "algorithm": "SHA-256",

        "development_evaluation": select_fields(
            development,
            (
                "mode",
                "configuration",
                "dataset_seed",
                "validation_ratio",
                "evaluation_split",
                "sample_count",
                "image_shape",
                "label_shape",
                "image_dtype",
                "label_dtype",
                "image_sha256",
                "label_sha256",
            ),
        ),

        "development_benchmark": {
            "model_selection": "naive_bayes",

            "verification": select_fields(
                development_comparison[
                    "dataset_fingerprint_validation"
                ],
                verification_fields,
            ),

            "fingerprints": fingerprints,
        },

        "quick_benchmark": {
            "verification": select_fields(
                quick_comparison[
                    "dataset_fingerprint_validation"
                ],
                verification_fields,
            ),
        },

        "methodological_notes": [
            "Fingerprints are calculated from dataset array bytes.",
            "Matching fingerprints support dataset consistency verification.",
            "The development Naive Bayes comparison records six fingerprints.",
            "Legacy quick benchmark runs lack recorded dataset fingerprints.",
            "Matching recorded fingerprints do not independently authenticate the original data.",
        ],
    })


# =========================================================
# Main entry point
# =========================================================

def main():

    print("=" * 60)
    print("PATTERNLAB ADVANCED RESEARCH EXPORT")
    print("=" * 60)

    export_error_analysis()
    export_convergence()
    export_benchmarks()
    export_dataset_integrity()

    print("\nAdvanced research export completed.")
    print("Original experimental results remain unchanged.")


if __name__ == "__main__":
    main()