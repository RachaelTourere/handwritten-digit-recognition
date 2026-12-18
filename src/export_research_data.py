"""
PatternLab Research Data Exporter

Exports selected experimental measurements for the public-facing
research dashboard.

Original experimental results remain local and are not modified.
Only explicitly selected research fields are exported.
"""

import json
import math
from pathlib import Path


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_ROOT / "results"

EXPORT_DIR = PROJECT_ROOT / "frontend" / "src" / "data"

SCHEMA_VERSION = 1


# ---------------------------------------------------------
# Classifier metadata
# ---------------------------------------------------------

MODEL_METADATA = {
    "KNN_k1": {
        "id": "knn_1",
        "name": "KNN (k=1)",
        "family": "KNN",
    },
    "KNN_k3": {
        "id": "knn_3",
        "name": "KNN (k=3)",
        "family": "KNN",
    },
    "KNN_k5": {
        "id": "knn_5",
        "name": "KNN (k=5)",
        "family": "KNN",
    },
    "Naive_Bayes": {
        "id": "naive_bayes",
        "name": "Naive Bayes",
        "family": "Naive Bayes",
    },
    "Linear": {
        "id": "linear",
        "name": "Linear Classifier",
        "family": "Linear",
    },
    "MLP": {
        "id": "mlp",
        "name": "MLP",
        "family": "MLP",
    },
    "CNN": {
        "id": "cnn",
        "name": "CNN",
        "family": "CNN",
    },
}


METRIC_FIELDS = (
    "accuracy",
    "precision",
    "recall",
    "f1_score",
)


CONFIGURATION_FIELDS = (
    "profile",
    "train_size",
    "val_size",
    "evaluation_split",
    "linear_epochs",
    "mlp_epochs",
    "cnn_epochs",
    "linear_learning_rate",
    "mlp_learning_rate",
    "cnn_learning_rate",
    "mlp_batch_size",
    "cnn_batch_size",
    "seed",
    "knn_k_values",
    "knn_batch_size",
)


# ---------------------------------------------------------
# JSON utilities
# ---------------------------------------------------------

def load_json(relative_path):
    """Load a local experimental results file."""

    path = RESULTS_DIR / relative_path

    if not path.is_file():
        raise FileNotFoundError(
            f"Required research file is missing: {relative_path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(filename, data):
    """Write curated research data to the frontend."""

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    path = EXPORT_DIR / filename

    with path.open("w", encoding="utf-8") as file:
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
    """Copy only explicitly approved fields."""

    return {
        field: data[field]
        for field in fields
    }


# ---------------------------------------------------------
# Research validation
# ---------------------------------------------------------

def validate_metric(value, metric_name):
    """Validate a classification metric in the range [0, 1]."""

    if isinstance(value, bool) or not isinstance(
        value, (int, float)
    ):
        raise ValueError(
            f"Invalid numerical metric: {metric_name}"
        )

    if not math.isfinite(value):
        raise ValueError(
            f"Non-finite metric: {metric_name}"
        )

    if not 0 <= value <= 1:
        raise ValueError(
            f"Metric outside expected range: {metric_name}"
        )

    return float(value)


def validate_nonnegative(value, field_name):
    """Validate a finite, nonnegative measurement."""

    if isinstance(value, bool) or not isinstance(
        value, (int, float)
    ):
        raise ValueError(
            f"Invalid numerical measurement: {field_name}"
        )

    if not math.isfinite(value) or value < 0:
        raise ValueError(
            f"Invalid measurement: {field_name}"
        )

    return float(value)


def validate_classifier_set(classifiers):
    """Ensure that all seven expected variants are present."""

    expected = set(MODEL_METADATA)
    actual = set(classifiers)

    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)

        raise ValueError(
            "Classifier set does not match expectations. "
            f"Missing: {missing}. "
            f"Unexpected: {unexpected}."
        )


# ---------------------------------------------------------
# Evaluation data export
# ---------------------------------------------------------

def prepare_evaluation(
    relative_path,
    expected_mode,
    expected_profile,
    expected_train_size,
    expected_val_size,
):
    """Validate and curate one evaluation experiment."""

    source = load_json(relative_path)

    configuration = source["configuration"]
    classifiers = source["classifiers"]

    validate_classifier_set(classifiers)

    if source["mode"] != expected_mode:
        raise ValueError("Unexpected evaluation mode.")

    if configuration["profile"] != expected_profile:
        raise ValueError("Unexpected configuration profile.")

    if configuration["train_size"] != expected_train_size:
        raise ValueError("Unexpected training sample count.")

    if configuration["val_size"] != expected_val_size:
        raise ValueError("Unexpected validation sample count.")

    if configuration["evaluation_split"] != "validation":
        raise ValueError(
            "Expected validation results, not test results."
        )

    exported_classifiers = []

    for model_key, metadata in MODEL_METADATA.items():

        model = classifiers[model_key]

        if model["sample_count"] != expected_val_size:
            raise ValueError(
                f"Unexpected evaluation count for {model_key}."
            )

        metrics = {
            field: validate_metric(
                model[field],
                f"{model_key}.{field}",
            )
            for field in METRIC_FIELDS
        }

        exported_classifiers.append({
            "source_key": model_key,
            **metadata,
            **metrics,

            "training_time_seconds": validate_nonnegative(
                model["training_time_seconds"],
                f"{model_key}.training_time_seconds",
            ),

            "prediction_time_seconds": validate_nonnegative(
                model["prediction_time_seconds"],
                f"{model_key}.prediction_time_seconds",
            ),

            "sample_count": model["sample_count"],

            "shared_prediction_timing":
                metadata["family"] == "KNN",
        })

    return {
        "source": f"results/{relative_path}",
        "mode": expected_mode,
        "profile": expected_profile,
        "evaluation_split": "validation",

        "configuration": select_fields(
            configuration,
            CONFIGURATION_FIELDS,
        ),

        "classifier_count": len(exported_classifiers),

        "classifiers": exported_classifiers,
    }


# ---------------------------------------------------------
# Model performance export
# ---------------------------------------------------------

def export_model_performance():

    development = prepare_evaluation(
        relative_path=(
            "development/baseline/all/"
            "evaluation_results.json"
        ),
        expected_mode="development",
        expected_profile="baseline",
        expected_train_size=51000,
        expected_val_size=9000,
    )

    quick_baseline = prepare_evaluation(
        relative_path=(
            "quick/baseline/all/"
            "evaluation_results.json"
        ),
        expected_mode="quick",
        expected_profile="baseline",
        expected_train_size=5000,
        expected_val_size=1000,
    )

    quick_optimized = prepare_evaluation(
        relative_path=(
            "quick/optimized/all/"
            "evaluation_results.json"
        ),
        expected_mode="quick",
        expected_profile="optimized",
        expected_train_size=5000,
        expected_val_size=1000,
    )

    export = {
        "schema_version": SCHEMA_VERSION,
        "dataset": "MNIST",

        "classifier_family_count": 5,
        "classifier_variant_count": 7,

        "default_model": "cnn",

        "metric_scale": "fraction",
        "metric_averaging": "macro",

        "experiments": {
            "development_baseline": development,
            "quick_baseline": quick_baseline,
            "quick_optimized": quick_optimized,
        },

        "methodology": {
            "image_dimensions": [28, 28],
            "feature_count": 784,
            "class_count": 10,
            "normalization_range": [0, 1],

            "official_test_evaluated": False,

            "notes": [
                (
                    "Development experiments use 51,000 training "
                    "images and 9,000 validation images."
                ),
                (
                    "Quick experiments use 5,000 training images "
                    "and 1,000 validation images."
                ),
                (
                    "Precision, recall, and F1-score use macro "
                    "averaging across the ten digit classes."
                ),
                (
                    "KNN prediction timing is shared across "
                    "the three neighborhood configurations."
                ),
                (
                    "Evaluation timings are individual experimental "
                    "measurements, not repeated benchmark averages."
                ),
                (
                    "Validation performance does not establish "
                    "official test-set or user-drawn digit accuracy."
                ),
                (
                    "The optimized quick experiments change multiple "
                    "training settings and do not isolate the effect "
                    "of a single hyperparameter."
                ),
            ],
        },
    }

    save_json("modelPerformance.json", export)

    print("\nDevelopment validation leaderboard")
    print("-" * 48)

    ranked = sorted(
        development["classifiers"],
        key=lambda model: model["accuracy"],
        reverse=True,
    )

    for rank, model in enumerate(ranked, start=1):

        print(
            f"{rank}. "
            f"{model['name']:<22}"
            f"{model['accuracy'] * 100:>7.2f}%"
        )


# ---------------------------------------------------------
# Main entry point
# ---------------------------------------------------------

def main():

    print("=" * 55)
    print("PATTERNLAB RESEARCH DATA EXPORT")
    print("=" * 55)

    export_model_performance()

    print("\nExport completed successfully.")
    print("Original experimental results remain unchanged.")


if __name__ == "__main__":
    main()