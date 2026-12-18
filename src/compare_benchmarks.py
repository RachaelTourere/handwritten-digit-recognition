"""
Computational Benchmark Comparison

Compares baseline and optimized MNIST classifier benchmarks
using previously preserved experimental results.

Analysis includes:
- Classification accuracy improvements
- Training cost comparisons
- Batch prediction performance
- Computational throughput
- Individual prediction latency
- Statistical variability
- Pareto optimality
- Comparative reports and visualizations
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm, ListedColormap


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_ROOT = PROJECT_ROOT / "results" / "benchmarks"


# Comparative visualization settings.
FIGURE_DPI = 300

BASELINE_COLOR = "#64748B"
OPTIMIZED_COLOR = "#2563EB"

IMPROVEMENT_COLOR = "#16A34A"
DEGRADATION_COLOR = "#DC2626"
NEUTRAL_COLOR = "#94A3B8"

MODEL_DISPLAY_NAMES = {
    "KNN_k1": "KNN (k=1)",
    "KNN_k3": "KNN (k=3)",
    "KNN_k5": "KNN (k=5)",
    "Naive_Bayes": "Naive Bayes",
    "Linear": "Linear",
    "MLP": "MLP",
    "CNN": "CNN"
}


def load_benchmark_results(
    mode,
    configuration,
    run_id,
    model_selection="all"
):
    """
    Load a previously saved computational benchmark experiment.

    Parameters
    ----------
    mode : str
        Evaluation mode: quick or full.

    configuration : str
        Configuration profile: baseline or optimized.

    run_id : str
        Preserved experiment identifier.

    model_selection : str
        Classifier selection used during benchmarking.

    Returns
    -------
    dict
        Loaded benchmark results.
    """

    benchmark_path = (
        BENCHMARK_ROOT
        / mode
        / configuration
        / model_selection
        / run_id
        / "benchmark_results.json"
    )

    if not benchmark_path.is_file():
        raise FileNotFoundError(
            f"Benchmark results not found for "
            f"{mode}/{configuration}/{model_selection}/{run_id}"
        )

    with benchmark_path.open("r", encoding="utf-8") as file:
        benchmark_results = json.load(file)

    required_fields = (
        "mode",
        "configuration",
        "run_id",
        "model_selection",
        "trial_count",
        "latency_samples",
        "warmup_count",
        "dataset",
        "hyperparameters",
        "requested_thread_limit",
        "environment",
        "results"
    )

    missing_fields = [
        field
        for field in required_fields
        if field not in benchmark_results
    ]

    if missing_fields:
        raise ValueError(
            "Benchmark results are missing required fields: "
            + ", ".join(missing_fields)
        )

    expected_metadata = {
        "mode": mode,
        "configuration": configuration,
        "run_id": run_id,
        "model_selection": model_selection
    }

    for field, expected_value in expected_metadata.items():
        if benchmark_results[field] != expected_value:
            raise ValueError(
                f"Unexpected benchmark metadata for {field}: "
                f"expected {expected_value}, "
                f"received {benchmark_results[field]}"
            )

    print(
        f"Loaded benchmark: "
        f"{mode}/{configuration}/{model_selection}/{run_id}"
    )

    return benchmark_results


def validate_dataset_fingerprints(baseline, optimized):
    """
    Verify dataset fingerprints across benchmark experiments.

    Legacy quick-mode experiments without fingerprints may
    still be compared, but their dataset identity cannot be
    independently verified.

    Development and full-mode experiments require complete
    and matching SHA-256 fingerprints.
    """

    fingerprint_fields = (
        "training_image_sha256",
        "training_label_sha256",
        "validation_image_sha256",
        "validation_label_sha256",
        "evaluation_image_sha256",
        "evaluation_label_sha256"
    )

    required_fields = (
        "fingerprint_algorithm",
        *fingerprint_fields
    )

    baseline_dataset = baseline["dataset"]
    optimized_dataset = optimized["dataset"]

    mismatches = []

    baseline_has_metadata = any(
        field in baseline_dataset
        for field in required_fields
    )

    optimized_has_metadata = any(
        field in optimized_dataset
        for field in required_fields
    )

    # Preserve compatibility with legacy quick-mode results.
    if not baseline_has_metadata and not optimized_has_metadata:

        if (
            baseline["mode"] == "quick"
            and optimized["mode"] == "quick"
        ):
            print(
                "[WARNING] Legacy quick-mode experiments "
                "do not contain dataset fingerprints."
            )

            print(
                "[WARNING] Dataset identity cannot be "
                "independently verified."
            )

            return {
                "status": "legacy_unverified",
                "verified": False,
                "fingerprint_algorithm": None,
                "fingerprints_checked": 0,
                "mismatches": []
            }

        mismatches.append(
            "Dataset fingerprints are required for "
            "development and full-mode experiments."
        )

        return {
            "status": "failed",
            "verified": False,
            "fingerprint_algorithm": None,
            "fingerprints_checked": 0,
            "mismatches": mismatches
        }

    # Validate fingerprint metadata in both experiments.
    for configuration, dataset in (
        ("baseline", baseline_dataset),
        ("optimized", optimized_dataset)
    ):

        for field in required_fields:

            if field not in dataset:
                mismatches.append(
                    f"{configuration}: missing dataset "
                    f"fingerprint field '{field}'."
                )

        if dataset.get("fingerprint_algorithm") != "SHA-256":
            mismatches.append(
                f"{configuration}: unsupported or missing "
                "fingerprint algorithm."
            )

        # Verify that each fingerprint is a valid SHA-256
        # hexadecimal string.
        for field in fingerprint_fields:

            if field not in dataset:
                continue

            fingerprint = dataset[field]

            if (
                not isinstance(fingerprint, str)
                or len(fingerprint) != 64
                or any(
                    character not in "0123456789abcdefABCDEF"
                    for character in fingerprint
                )
            ):
                mismatches.append(
                    f"{configuration}: malformed "
                    f"fingerprint '{field}'."
                )

        # Validation-based experiments must evaluate
        # against the recorded validation partition.
        if dataset.get("evaluation_split") == "validation":

            for data_type in ("image", "label"):

                validation_field = (
                    f"validation_{data_type}_sha256"
                )

                evaluation_field = (
                    f"evaluation_{data_type}_sha256"
                )

                validation_hash = dataset.get(
                    validation_field
                )

                evaluation_hash = dataset.get(
                    evaluation_field
                )

                if (
                    isinstance(validation_hash, str)
                    and isinstance(evaluation_hash, str)
                    and validation_hash.lower()
                    != evaluation_hash.lower()
                ):
                    mismatches.append(
                        f"{configuration}: validation and "
                        f"evaluation {data_type} fingerprints "
                        "do not match."
                    )

    # Compare fingerprints only after metadata validation.
    fingerprints_checked = 0

    if not mismatches:

        for field in fingerprint_fields:

            fingerprints_checked += 1

            if (
                baseline_dataset[field].lower()
                != optimized_dataset[field].lower()
            ):
                mismatches.append(
                    f"Dataset fingerprint mismatch: {field}."
                )

            else:
                print(f"[PASS] Dataset fingerprint: {field}")

    verified = not mismatches

    return {
        "status": "verified" if verified else "failed",
        "verified": verified,
        "fingerprint_algorithm": "SHA-256",
        "fingerprints_checked": fingerprints_checked,
        "mismatches": mismatches
    }


def validate_benchmark_compatibility(baseline, optimized):
    """
    Verify that baseline and optimized benchmark experiments
    were conducted under comparable experimental conditions.

    Hyperparameters intentionally modified during optimization
    are permitted to differ.

    Raises
    ------
    ValueError
        If incompatible experimental conditions are detected.
    """

    print("\nEXPERIMENTAL COMPATIBILITY VALIDATION")
    print("=" * 60)

    mismatches = []

    def check_match(name, baseline_value, optimized_value):
        """
        Compare a required experimental parameter.
        """

        if baseline_value != optimized_value:
            mismatches.append(
                f"{name}: baseline={baseline_value}, "
                f"optimized={optimized_value}"
            )
        else:
            print(f"[PASS] {name}: {baseline_value}")

    # Verify configuration profiles.
    if baseline["configuration"] != "baseline":
        mismatches.append(
            "The baseline experiment does not use "
            "the baseline configuration."
        )

    if optimized["configuration"] != "optimized":
        mismatches.append(
            "The optimized experiment does not use "
            "the optimized configuration."
        )

    # Verify general experimental settings.
    experimental_fields = {
        "mode": "Evaluation mode",
        "model_selection": "Model selection",
        "trial_count": "Trials per classifier",
        "latency_samples": "Latency samples per trial",
        "warmup_count": "Warmup predictions",
        "requested_thread_limit": "Requested thread limit"
    }

    for field, description in experimental_fields.items():
        check_match(
            description,
            baseline[field],
            optimized[field]
        )

    # Verify dataset conditions.
    dataset_fields = {
        "training_samples": "Training samples",
        "validation_samples": "Validation samples",
        "evaluation_samples": "Evaluation samples",
        "evaluation_split": "Evaluation split"
    }

    for field, description in dataset_fields.items():
        check_match(
            description,
            baseline["dataset"][field],
            optimized["dataset"][field]
        )

    # Verify dataset fingerprints.
    fingerprint_validation = validate_dataset_fingerprints(
        baseline,
        optimized
    )

    mismatches.extend(
        fingerprint_validation["mismatches"]
    )

    # Verify unchanged hyperparameters.
    unchanged_hyperparameters = {
        "seed": "Random seed",
        "train_size": "Configured training size",
        "val_size": "Configured validation size",
        "evaluation_split": "Configured evaluation split",
        "knn_k_values": "KNN neighbor values",
        "knn_batch_size": "KNN batch size"
    }

    for field, description in unchanged_hyperparameters.items():
        check_match(
            description,
            baseline["hyperparameters"][field],
            optimized["hyperparameters"][field]
        )

    # Verify computational environment.
    environment_fields = {
        "operating_system": "Operating system",
        "device": "Execution device",
        "python_version": "Python version",
        "numpy_version": "NumPy version",
        "pytorch_version": "PyTorch version",
        "torchvision_version": "Torchvision version",
        "scikit_learn_version": "Scikit-learn version",
        "pytorch_intra_op_threads": "PyTorch intra-op threads",
        "pytorch_inter_op_threads": "PyTorch inter-op threads"
    }

    for field, description in environment_fields.items():
        check_match(
            description,
            baseline["environment"][field],
            optimized["environment"][field]
        )

    # Verify recorded computational library thread settings.
    def normalize_threadpools(environment):
        return sorted(
            (
                pool.get("user_api", ""),
                pool.get("internal_api", ""),
                pool.get("num_threads", -1)
            )
            for pool in environment["threadpool_information"]
        )

    check_match(
        "Computational library thread settings",
        normalize_threadpools(baseline["environment"]),
        normalize_threadpools(optimized["environment"])
    )

       # Verify classifier variants.
    baseline_models = list(baseline["results"].keys())
    optimized_models = list(optimized["results"].keys())

    check_match(
        "Classifier variants",
        sorted(baseline_models),
        sorted(optimized_models)
    )

    # Verify individual classifier metadata.
    for experiment in (baseline, optimized):

        for model_name, result in experiment["results"].items():

            # Verify classifier identity.
            if result["model"] != model_name:
                mismatches.append(
                    f"{experiment['configuration']} "
                    f"{model_name}: inconsistent classifier name."
                )

            # Verify trial count.
            if result["trial_count"] != experiment["trial_count"]:
                mismatches.append(
                    f"{experiment['configuration']} "
                    f"{model_name}: inconsistent trial count."
                )

            # Verify evaluation sample count.
            if (
                result["evaluation_sample_count"]
                != experiment["dataset"]["evaluation_samples"]
            ):
                mismatches.append(
                    f"{experiment['configuration']} "
                    f"{model_name}: inconsistent "
                    f"evaluation sample count."
                )

    # Reject incompatible experiments.
    if mismatches:

        print("\nCompatibility validation failed.")

        for mismatch in mismatches:
            print(f"[FAIL] {mismatch}")

        raise ValueError(
            "Benchmark experiments are not compatible."
        )

    print("\nAll required compatibility checks passed.")
    print("Experiments are compatible for comparison.")

    if fingerprint_validation["verified"]:
        print(
            "Dataset fingerprint verification: PASSED"
        )

    else:
        print(
            "Dataset fingerprint verification: "
            "LEGACY UNVERIFIED"
        )

    return fingerprint_validation


def calculate_accuracy_comparison(baseline_result, optimized_result):
    """
    Calculate classification accuracy improvements between
    baseline and optimized benchmark results.
    """

    baseline_accuracy = baseline_result["accuracy"]["mean"]
    optimized_accuracy = optimized_result["accuracy"]["mean"]

    # Absolute accuracy improvement in percentage points.
    accuracy_gain_pp = (
        optimized_accuracy - baseline_accuracy
    ) * 100

    # Relative accuracy improvement.
    if baseline_accuracy > 0:
        relative_accuracy_improvement = (
            (optimized_accuracy - baseline_accuracy)
            / baseline_accuracy
        ) * 100
    else:
        relative_accuracy_improvement = None

    # Classification error rates.
    baseline_error_rate = 1 - baseline_accuracy
    optimized_error_rate = 1 - optimized_accuracy

    # Relative reduction in classification errors.
    if baseline_error_rate > 0:
        relative_error_reduction = (
            (baseline_error_rate - optimized_error_rate)
            / baseline_error_rate
        ) * 100
    else:
        relative_error_reduction = None

    return {
        "baseline_accuracy_percent": baseline_accuracy * 100,
        "optimized_accuracy_percent": optimized_accuracy * 100,
        "accuracy_gain_percentage_points": accuracy_gain_pp,
        "relative_accuracy_improvement_percent":
            relative_accuracy_improvement,
        "baseline_error_rate_percent": baseline_error_rate * 100,
        "optimized_error_rate_percent": optimized_error_rate * 100,
        "relative_error_reduction_percent":
            relative_error_reduction
    }


def calculate_metric_comparison(
    baseline_statistics,
    optimized_statistics,
    higher_is_better=False
):
    """
    Compare a computational performance metric between
    baseline and optimized benchmark experiments.

    Positive performance improvement indicates improvement.
    Negative performance improvement indicates degradation.
    """

    baseline_mean = baseline_statistics["mean"]
    optimized_mean = optimized_statistics["mean"]

    # Absolute change in the original measurement units.
    absolute_change = optimized_mean - baseline_mean

    # Percentage change relative to the baseline.
    if baseline_mean != 0:
        percentage_change = (
            absolute_change / baseline_mean
        ) * 100
    else:
        percentage_change = None

    # Express change according to the preferred direction.
    if percentage_change is not None:

        if higher_is_better:
            performance_improvement = percentage_change
        else:
            performance_improvement = -percentage_change

    else:
        performance_improvement = None

    # Ratio of optimized performance to baseline performance.
    # A ratio greater than 1 indicates improvement.
    if higher_is_better:

        if baseline_mean > 0:
            performance_ratio = (
                optimized_mean / baseline_mean
            )
        else:
            performance_ratio = None

    else:

        if optimized_mean > 0:
            performance_ratio = (
                baseline_mean / optimized_mean
            )
        else:
            performance_ratio = None

    return {
        "baseline_mean": baseline_mean,
        "optimized_mean": optimized_mean,
        "absolute_change": absolute_change,
        "percentage_change": percentage_change,
        "performance_improvement_percent":
            performance_improvement,
        "performance_ratio": performance_ratio,
        "higher_is_better": higher_is_better
    }


def calculate_computational_comparison(
    baseline_result,
    optimized_result
):
    """
    Compare training cost, batch prediction performance,
    throughput, and individual prediction latency.
    """

    metric_definitions = {
        "training_time_seconds": False,
        "batch_prediction_time_seconds": False,
        "throughput_images_per_second": True,
        "mean_individual_latency_milliseconds": False
    }

    comparisons = {}

    for metric, higher_is_better in metric_definitions.items():

        comparisons[metric] = calculate_metric_comparison(
            baseline_result[metric],
            optimized_result[metric],
            higher_is_better=higher_is_better
        )

    return comparisons


def summarize_statistical_variability(statistics, scale=1.0):
    """
    Summarize the statistical variability of benchmark
    measurements.

    The scale parameter allows fractional accuracy values
    to be converted into percentages.
    """

    mean = statistics["mean"]
    median = statistics["median"]
    standard_deviation = statistics["standard_deviation"]
    minimum = statistics["minimum"]
    maximum = statistics["maximum"]

    # Calculate the observed measurement range.
    measurement_range = maximum - minimum

    # Calculate relative variability.
    if mean > 0 and standard_deviation is not None:
        coefficient_of_variation = (
            standard_deviation / mean
        ) * 100
    else:
        coefficient_of_variation = None

    return {
        "count": statistics["count"],
        "mean": mean * scale,
        "median": median * scale,
        "standard_deviation": (
            standard_deviation * scale
            if standard_deviation is not None
            else None
        ),
        "minimum": minimum * scale,
        "maximum": maximum * scale,
        "range": measurement_range * scale,
        "coefficient_of_variation_percent":
            coefficient_of_variation
    }


def calculate_statistical_comparison(
    baseline_result,
    optimized_result
):
    """
    Compare statistical variability between baseline
    and optimized classifier measurements.
    """

    metric_definitions = {
        "accuracy": 100.0,
        "training_time_seconds": 1.0,
        "batch_prediction_time_seconds": 1.0,
        "throughput_images_per_second": 1.0,
        "mean_individual_latency_milliseconds": 1.0
    }

    comparisons = {}

    for metric, scale in metric_definitions.items():

        baseline_summary = summarize_statistical_variability(
            baseline_result[metric],
            scale=scale
        )

        optimized_summary = summarize_statistical_variability(
            optimized_result[metric],
            scale=scale
        )

        baseline_cv = baseline_summary[
            "coefficient_of_variation_percent"
        ]

        optimized_cv = optimized_summary[
            "coefficient_of_variation_percent"
        ]

        # Compare relative measurement variability.
        if baseline_cv is not None and optimized_cv is not None:

            cv_change = optimized_cv - baseline_cv

            if np.isclose(
                baseline_cv,
                optimized_cv,
                rtol=0,
                atol=1e-9
            ):
                variability_change = "unchanged"

            elif cv_change < 0:
                variability_change = "decreased"

            else:
                variability_change = "increased"

        else:

            cv_change = None
            variability_change = "not_applicable"

        comparisons[metric] = {
            "baseline": baseline_summary,
            "optimized": optimized_summary,
            "cv_change_percentage_points": cv_change,
            "variability_change": variability_change
        }

    return comparisons


def dominates(candidate, reference, objectives):
    """
    Determine whether one classifier dominates another
    across a collection of performance objectives.

    A candidate dominates a reference when it is:

    1. At least as good across every objective.
    2. Strictly better in at least one objective.
    """

    strictly_better = False

    for metric, direction in objectives.items():

        candidate_value = candidate[metric]["mean"]
        reference_value = reference[metric]["mean"]

        if direction == "maximize":

            if candidate_value < reference_value:
                return False

            if candidate_value > reference_value:
                strictly_better = True

        elif direction == "minimize":

            if candidate_value > reference_value:
                return False

            if candidate_value < reference_value:
                strictly_better = True

        else:
            raise ValueError(
                f"Invalid objective direction: {direction}"
            )

    return strictly_better


def calculate_pareto_frontier(results, objectives):
    """
    Identify Pareto-optimal and dominated classifiers
    for a specified collection of performance objectives.
    """

    if not objectives:
        raise ValueError(
            "At least one performance objective is required."
        )

    for direction in objectives.values():
        if direction not in ("maximize", "minimize"):
            raise ValueError(
                f"Invalid objective direction: {direction}"
            )

    pareto_optimal = []
    dominated_models = {}

    for model_name, model_result in results.items():

        dominating_models = []

        for other_name, other_result in results.items():

            # Do not compare a classifier against itself.
            if model_name == other_name:
                continue

            if dominates(
                other_result,
                model_result,
                objectives
            ):
                dominating_models.append(other_name)

        if dominating_models:

            dominated_models[model_name] = dominating_models

        else:

            pareto_optimal.append(model_name)

    return {
        "objectives": objectives,
        "classifier_count": len(results),
        "pareto_optimal_count": len(pareto_optimal),
        "dominated_count": len(dominated_models),
        "pareto_optimal_models": pareto_optimal,
        "dominated_models": dominated_models
    }


def calculate_comprehensive_pareto_analysis(baseline, optimized):
    """
    Perform multiple Pareto optimality analyses for both
    baseline and optimized benchmark configurations.
    """

    analysis_definitions = {
        "accuracy_vs_latency": {
            "description": (
                "Maximize classification accuracy while "
                "minimizing individual prediction latency."
            ),
            "objectives": {
                "accuracy": "maximize",
                "mean_individual_latency_milliseconds": "minimize"
            }
        },

        "accuracy_vs_throughput": {
            "description": (
                "Maximize classification accuracy and "
                "batch prediction throughput."
            ),
            "objectives": {
                "accuracy": "maximize",
                "throughput_images_per_second": "maximize"
            }
        },

        "accuracy_vs_training_cost": {
            "description": (
                "Maximize classification accuracy while "
                "minimizing training time."
            ),
            "objectives": {
                "accuracy": "maximize",
                "training_time_seconds": "minimize"
            }
        },

        "multi_objective_performance": {
            "description": (
                "Maximize classification accuracy and throughput "
                "while minimizing training time and individual "
                "prediction latency."
            ),
            "objectives": {
                "accuracy": "maximize",
                "throughput_images_per_second": "maximize",
                "training_time_seconds": "minimize",
                "mean_individual_latency_milliseconds": "minimize"
            }
        }
    }

    comprehensive_results = {}

    for analysis_name, definition in analysis_definitions.items():

        objectives = definition["objectives"]

        baseline_analysis = calculate_pareto_frontier(
            baseline["results"],
            objectives
        )

        optimized_analysis = calculate_pareto_frontier(
            optimized["results"],
            objectives
        )

        baseline_models = set(
            baseline_analysis["pareto_optimal_models"]
        )

        optimized_models = set(
            optimized_analysis["pareto_optimal_models"]
        )

        comprehensive_results[analysis_name] = {
            "description": definition["description"],
            "objectives": objectives,

            "baseline": baseline_analysis,
            "optimized": optimized_analysis,

            "frontier_changes": {
                "retained_models": sorted(
                    baseline_models & optimized_models
                ),

                "newly_pareto_optimal_models": sorted(
                    optimized_models - baseline_models
                ),

                "no_longer_pareto_optimal_models": sorted(
                    baseline_models - optimized_models
                ),

                "pareto_optimal_count_change": (
                    len(optimized_models) - len(baseline_models)
                )
            }
        }

    return comprehensive_results


def create_benchmark_comparison(baseline, optimized):
    """
    Create a unified comparison of baseline and optimized
    computational benchmark experiments.

    Combines experimental metadata, classification accuracy,
    computational performance, statistical variability,
    and comprehensive Pareto optimality analysis.
    """

    # Verify experimental compatibility before comparison.
    fingerprint_validation = validate_benchmark_compatibility(
        baseline,
        optimized
    )

    print("\nGENERATING BENCHMARK COMPARISON")
    print("=" * 60)

    classifier_comparisons = {}

    # Compare each classifier across both configurations.
    for model_name in baseline["results"]:

        print(f"Comparing {model_name}...")

        baseline_result = baseline["results"][model_name]
        optimized_result = optimized["results"][model_name]

        classifier_comparisons[model_name] = {
            "model": model_name,

            "accuracy": calculate_accuracy_comparison(
                baseline_result,
                optimized_result
            ),

            "computational_performance":
                calculate_computational_comparison(
                    baseline_result,
                    optimized_result
                ),

            "statistical_variability":
                calculate_statistical_comparison(
                    baseline_result,
                    optimized_result
                )
        }

    # Generate comprehensive Pareto analyses.
    print("\nCalculating Pareto frontiers...")

    pareto_analysis = calculate_comprehensive_pareto_analysis(
        baseline,
        optimized
    )

    # Consolidate experimental results.
    comparison = {
        "mode": baseline["mode"],
        "model_selection": baseline["model_selection"],

        "baseline_run_id": baseline["run_id"],
        "optimized_run_id": optimized["run_id"],

        "compatibility_validated": True,

        "dataset_fingerprint_validation":
            fingerprint_validation,

        "classifier_count": len(classifier_comparisons),

        "experimental_settings": {
            "trials_per_classifier": baseline["trial_count"],
            "latency_samples_per_trial": baseline["latency_samples"],
            "warmup_count": baseline["warmup_count"],
            "requested_thread_limit":
                baseline["requested_thread_limit"],
            "random_seed":
                baseline["hyperparameters"]["seed"]
        },

        "dataset": baseline["dataset"],

        "environment": baseline["environment"],

        "hyperparameters": {
            "baseline": baseline["hyperparameters"],
            "optimized": optimized["hyperparameters"]
        },

        "classifier_comparisons": classifier_comparisons,

        "pareto_analysis": pareto_analysis,

        "methodological_notes": [
            (
                "All six SHA-256 dataset fingerprints "
                "matched across both benchmark experiments."
                if fingerprint_validation["verified"]
                else
                "Legacy quick-mode benchmark experiments "
                "lack dataset fingerprints. Dataset identity "
                "could not be independently verified."
            ),
            (
                "Baseline and optimized experiments were "
                "validated for compatible experimental conditions."
            ),
            (
                "Accuracy improvements are expressed in both "
                "percentage points and relative percentages."
            ),
            (
                "Computational comparisons use mean "
                "measurements across repeated trials."
            ),
            (
                "Positive performance improvement values "
                "indicate improvement in the preferred direction."
            ),
            (
                "Performance ratios greater than one "
                "indicate improved computational performance."
            ),
            (
                "Undefined relative changes and ratios "
                "are represented by null values."
            ),
            (
                "KNN has no separate training phase in "
                "the current benchmarking implementation."
            ),
            (
                "KNN prediction measurements include "
                "training-data preparation."
            ),
            (
                "Runtime differences may reflect computational "
                "variability rather than hyperparameter changes."
            ),
            (
                "Statistical comparisons are descriptive "
                "and do not establish statistical significance."
            ),
            (
                "Pareto optimality is determined using "
                "observed mean performance measurements."
            ),
            (
                "Pareto frontiers do not account for "
                "statistical uncertainty."
            ),
            (
                "Repeated accuracy measurements on the same "
                "dataset are not independent estimates "
                "of generalization."
            ),
            (
                "Prediction latency excludes application, "
                "network, and external preprocessing overhead."
            ),
            (
                "Hardware-identifying information is "
                "intentionally excluded for privacy."
            )
        ]
    }

    print("\nBenchmark comparison generated successfully.")
    print(
        f"Classifiers compared: "
        f"{comparison['classifier_count']}"
    )
    print(
        f"Pareto analysis categories: "
        f"{len(pareto_analysis)}"
    )

    return comparison


def create_comparison_output_directory(comparison):
    """
    Create a unique output directory for a computational
    benchmark comparison without overwriting previous results.
    """

    comparison_name = (
        f"baseline_{comparison['baseline_run_id']}"
        f"_vs_optimized_{comparison['optimized_run_id']}"
    )

    comparison_root = (
        BENCHMARK_ROOT
        / "comparisons"
        / comparison["mode"]
        / comparison["model_selection"]
        / comparison_name
    )

    comparison_root.mkdir(
        parents=True,
        exist_ok=True
    )

    # Find the next available comparison identifier.
    comparison_number = 1

    while True:

        comparison_id = (
            f"comparison_{comparison_number:04d}"
        )

        output_directory = (
            comparison_root / comparison_id
        )

        try:

            output_directory.mkdir(exist_ok=False)
            break

        except FileExistsError:

            comparison_number += 1

    # Preserve the identifier in the comparison metadata.
    comparison["comparison_id"] = comparison_id

    print(f"Comparison identifier: {comparison_id}")

    return output_directory


def save_comparison_json(comparison, output_directory):
    """
    Save the complete computational benchmark comparison
    as a structured JSON report.
    """

    output_path = (
        output_directory / "benchmark_comparison.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            comparison,
            file,
            indent=4,
            allow_nan=False
        )

    print(f"JSON comparison saved: {output_path.name}")

    return output_path


def create_comparison_csv_rows(comparison):
    """
    Convert the unified benchmark comparison into flat
    CSV-compatible rows, with one row per classifier.
    """

    rows = []

    for model_name, model_comparison in (
        comparison["classifier_comparisons"].items()
    ):

        # Experiment and classifier identification.
        row = {
            "comparison_id": comparison["comparison_id"],
            "mode": comparison["mode"],
            "model_selection": comparison["model_selection"],
            "baseline_run_id": comparison["baseline_run_id"],
            "optimized_run_id": comparison["optimized_run_id"],
            "trials_per_classifier": comparison[
                "experimental_settings"
            ]["trials_per_classifier"],
            "evaluation_samples": comparison[
                "dataset"
            ]["evaluation_samples"],
            "model": model_name
        }

        # Classification accuracy comparisons.
        for metric, value in (
            model_comparison["accuracy"].items()
        ):

            row[metric] = value

        # Computational performance comparisons.
        for metric, metric_comparison in (
            model_comparison["computational_performance"].items()
        ):

            for statistic, value in metric_comparison.items():

                row[f"{metric}_{statistic}"] = value

        # Statistical variability comparisons.
        for metric, statistical_comparison in (
            model_comparison["statistical_variability"].items()
        ):

            for configuration in ("baseline", "optimized"):

                statistics = statistical_comparison[
                    configuration
                ]

                for statistic, value in statistics.items():

                    column_name = (
                        f"{metric}_{configuration}_{statistic}"
                    )

                    row[column_name] = value

            row[f"{metric}_cv_change_percentage_points"] = (
                statistical_comparison[
                    "cv_change_percentage_points"
                ]
            )

            row[f"{metric}_variability_change"] = (
                statistical_comparison[
                    "variability_change"
                ]
            )

        # Pareto frontier membership.
        for analysis_name, analysis in (
            comparison["pareto_analysis"].items()
        ):

            baseline_pareto_optimal = (
                model_name in analysis["baseline"][
                    "pareto_optimal_models"
                ]
            )

            optimized_pareto_optimal = (
                model_name in analysis["optimized"][
                    "pareto_optimal_models"
                ]
            )

            row[
                f"{analysis_name}_baseline_pareto_optimal"
            ] = baseline_pareto_optimal

            row[
                f"{analysis_name}_optimized_pareto_optimal"
            ] = optimized_pareto_optimal

        rows.append(row)

    return rows


def save_comparison_csv(comparison, output_directory):
    """
    Save classifier-level benchmark comparisons
    as a structured CSV report.
    """

    rows = create_comparison_csv_rows(comparison)

    if not rows:
        raise ValueError(
            "No classifier comparisons are available."
        )

    output_path = (
        output_directory / "benchmark_comparison.csv"
    )

    fieldnames = list(rows[0].keys())

    with output_path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"CSV comparison saved: {output_path.name}")
    print(f"Classifier rows: {len(rows)}")
    print(f"CSV columns: {len(fieldnames)}")

    return output_path


def format_comparison_value(value, decimals=4, signed=False):
    """
    Format numerical comparison values for human-readable
    reports while handling undefined measurements.
    """

    if value is None:
        return "N/A"

    if signed:
        return f"{value:+,.{decimals}f}"

    return f"{value:,.{decimals}f}"


def save_comparison_text(comparison, output_directory):
    """
    Generate a human-readable computational benchmark
    comparison report.
    """

    lines = []

    def add_section(title):

        lines.append("")
        lines.append("=" * 100)
        lines.append(title)
        lines.append("=" * 100)

    def add_table(headers, rows):

        string_rows = [
            [str(value) for value in row]
            for row in rows
        ]

        widths = [
            max(
                len(header),
                max(
                    (len(row[index]) for row in string_rows),
                    default=0
                )
            )
            for index, header in enumerate(headers)
        ]

        lines.append(
            "  ".join(
                header.ljust(width)
                for header, width in zip(headers, widths)
            )
        )

        lines.append(
            "  ".join("-" * width for width in widths)
        )

        for row in string_rows:

            lines.append(
                "  ".join(
                    value.ljust(width)
                    for value, width in zip(row, widths)
                )
            )

    # Report title.
    lines.append("=" * 100)
    lines.append(
        "HANDWRITTEN DIGIT RECOGNITION"
    )
    lines.append(
        "COMPUTATIONAL BENCHMARK COMPARISON REPORT"
    )
    lines.append("=" * 100)

    # Experimental metadata.
    add_section("1. EXPERIMENTAL INFORMATION")

    lines.append(
        f"Comparison ID: {comparison['comparison_id']}"
    )

    lines.append(
        f"Evaluation mode: {comparison['mode']}"
    )

    lines.append(
        f"Model selection: {comparison['model_selection']}"
    )

    lines.append(
        f"Baseline run: {comparison['baseline_run_id']}"
    )

    lines.append(
        f"Optimized run: {comparison['optimized_run_id']}"
    )

    lines.append(
        f"Classifiers compared: "
        f"{comparison['classifier_count']}"
    )

    lines.append(
        f"Compatibility validated: "
        f"{comparison['compatibility_validated']}"
    )

    # Experimental settings.
    add_section("2. EXPERIMENTAL SETTINGS")

    for setting, value in (
        comparison["experimental_settings"].items()
    ):

        lines.append(
            f"{setting.replace('_', ' ').capitalize()}: {value}"
        )

    # Dataset information.
    add_section("3. DATASET INFORMATION")

    for setting, value in comparison["dataset"].items():

        lines.append(
            f"{setting.replace('_', ' ').capitalize()}: {value}"
        )

    # Hyperparameter comparison.
    add_section("4. HYPERPARAMETER COMPARISON")

    baseline_parameters = comparison[
        "hyperparameters"
    ]["baseline"]

    optimized_parameters = comparison[
        "hyperparameters"
    ]["optimized"]

    parameter_names = sorted(
        set(baseline_parameters)
        | set(optimized_parameters)
    )

    rows = []

    for parameter in parameter_names:

        rows.append([
            parameter,
            baseline_parameters.get(parameter, "N/A"),
            optimized_parameters.get(parameter, "N/A")
        ])

    add_table(
        ["Hyperparameter", "Baseline", "Optimized"],
        rows
    )

    # Classification accuracy comparison.
    add_section("5. CLASSIFICATION ACCURACY COMPARISON")

    rows = []

    for model_name, model in (
        comparison["classifier_comparisons"].items()
    ):

        accuracy = model["accuracy"]

        rows.append([
            model_name,

            format_comparison_value(
                accuracy["baseline_accuracy_percent"], 2
            ),

            format_comparison_value(
                accuracy["optimized_accuracy_percent"], 2
            ),

            format_comparison_value(
                accuracy["accuracy_gain_percentage_points"],
                2,
                signed=True
            ),

            format_comparison_value(
                accuracy["relative_accuracy_improvement_percent"],
                2,
                signed=True
            ),

            format_comparison_value(
                accuracy["relative_error_reduction_percent"],
                2,
                signed=True
            )
        ])

    add_table(
        [
            "Model",
            "Baseline (%)",
            "Optimized (%)",
            "Gain (pp)",
            "Relative gain (%)",
            "Error reduction (%)"
        ],
        rows
    )

    # Computational performance comparisons.
    add_section("6. COMPUTATIONAL PERFORMANCE COMPARISON")

    metric_definitions = {
        "training_time_seconds": (
            "Training time (seconds)", 6
        ),
        "batch_prediction_time_seconds": (
            "Batch prediction time (seconds)", 6
        ),
        "throughput_images_per_second": (
            "Throughput (images/second)", 2
        ),
        "mean_individual_latency_milliseconds": (
            "Individual prediction latency (milliseconds)", 6
        )
    }

    for metric, definition in metric_definitions.items():

        title, decimals = definition

        lines.append("")
        lines.append(title)
        lines.append("-" * len(title))

        rows = []

        for model_name, model in (
            comparison["classifier_comparisons"].items()
        ):

            performance = model[
                "computational_performance"
            ][metric]

            rows.append([
                model_name,

                format_comparison_value(
                    performance["baseline_mean"],
                    decimals
                ),

                format_comparison_value(
                    performance["optimized_mean"],
                    decimals
                ),

                format_comparison_value(
                    performance["percentage_change"],
                    2,
                    signed=True
                ),

                format_comparison_value(
                    performance["performance_improvement_percent"],
                    2,
                    signed=True
                ),

                format_comparison_value(
                    performance["performance_ratio"],
                    4
                )
            ])

        add_table(
            [
                "Model",
                "Baseline",
                "Optimized",
                "Change (%)",
                "Improvement (%)",
                "Ratio"
            ],
            rows
        )

    # Statistical variability comparisons.
    add_section("7. STATISTICAL VARIABILITY COMPARISON")

    statistical_metrics = {
        "accuracy": "Classification accuracy",
        **{
            metric: definition[0]
            for metric, definition
            in metric_definitions.items()
        }
    }

    for metric, title in statistical_metrics.items():

        lines.append("")
        lines.append(title)
        lines.append("-" * len(title))

        rows = []

        for model_name, model in (
            comparison["classifier_comparisons"].items()
        ):

            statistics = model[
                "statistical_variability"
            ][metric]

            rows.append([
                model_name,

                format_comparison_value(
                    statistics["baseline"][
                        "standard_deviation"
                    ],
                    6
                ),

                format_comparison_value(
                    statistics["optimized"][
                        "standard_deviation"
                    ],
                    6
                ),

                format_comparison_value(
                    statistics["baseline"][
                        "coefficient_of_variation_percent"
                    ],
                    2
                ),

                format_comparison_value(
                    statistics["optimized"][
                        "coefficient_of_variation_percent"
                    ],
                    2
                ),

                format_comparison_value(
                    statistics[
                        "cv_change_percentage_points"
                    ],
                    2,
                    signed=True
                ),

                statistics["variability_change"]
            ])

        add_table(
            [
                "Model",
                "Baseline SD",
                "Optimized SD",
                "Baseline CV (%)",
                "Optimized CV (%)",
                "CV change (pp)",
                "Variability"
            ],
            rows
        )

    # Comprehensive Pareto optimality analysis.
    add_section("8. PARETO OPTIMALITY ANALYSIS")

    for analysis_name, analysis in (
        comparison["pareto_analysis"].items()
    ):

        title = analysis_name.replace(
            "_", " "
        ).title()

        lines.append("")
        lines.append(title)
        lines.append("-" * len(title))
        lines.append(analysis["description"])

        for configuration in ("baseline", "optimized"):

            frontier = analysis[configuration]

            lines.append("")
            lines.append(configuration.capitalize())

            lines.append(
                f"Pareto-optimal classifiers "
                f"({frontier['pareto_optimal_count']}): "
                + ", ".join(
                    frontier["pareto_optimal_models"]
                )
            )

            lines.append(
                f"Dominated classifiers: "
                f"{frontier['dominated_count']}"
            )

            for model_name, dominating_models in (
                frontier["dominated_models"].items()
            ):

                lines.append(
                    f"  {model_name} dominated by: "
                    + ", ".join(dominating_models)
                )

        changes = analysis["frontier_changes"]

        lines.append("")
        lines.append("Frontier changes:")

        for category in (
            "retained_models",
            "newly_pareto_optimal_models",
            "no_longer_pareto_optimal_models"
        ):

            models = changes[category]

            lines.append(
                f"  {category.replace('_', ' ').capitalize()}: "
                + (", ".join(models) if models else "None")
            )

        lines.append(
            f"  Pareto-optimal count change: "
            f"{changes['pareto_optimal_count_change']:+d}"
        )

    # Methodological limitations.
    add_section("9. METHODOLOGICAL NOTES AND LIMITATIONS")

    for index, note in enumerate(
        comparison["methodological_notes"],
        start=1
    ):

        lines.append(f"{index}. {note}")

    lines.append("")
    lines.append("=" * 100)
    lines.append("END OF REPORT")
    lines.append("=" * 100)

    # Save the completed report.
    output_path = (
        output_directory / "benchmark_comparison.txt"
    )

    output_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    print(f"TXT comparison saved: {output_path.name}")

    return output_path


def get_model_display_name(model_name):
    """
    Return a readable classifier name for visualization.
    """

    return MODEL_DISPLAY_NAMES.get(
        model_name,
        model_name
    )


def create_comparison_figures_directory(output_directory):
    """
    Create the directory used to preserve comparative
    benchmark visualizations.
    """

    figures_directory = output_directory / "figures"

    figures_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    return figures_directory


def save_comparison_figure(
    figure,
    figures_directory,
    filename
):
    """
    Save a comparative benchmark visualization using
    consistent publication-quality settings.
    """

    output_path = figures_directory / filename

    figure.savefig(
        output_path,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(figure)

    print(f"Figure saved: {filename}")

    return output_path


def configure_comparison_axis(axis):
    """
    Apply consistent formatting to comparative plots.
    """

    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)

    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    axis.set_axisbelow(True)


def plot_accuracy_comparison(comparison, figures_directory):
    """
    Generate a grouped bar chart comparing baseline
    and optimized classification accuracy.
    """

    models = comparison["classifier_comparisons"]

    model_names = [
        get_model_display_name(name)
        for name in models
    ]

    baseline_accuracy = [
        model["accuracy"]["baseline_accuracy_percent"]
        for model in models.values()
    ]

    optimized_accuracy = [
        model["accuracy"]["optimized_accuracy_percent"]
        for model in models.values()
    ]

    positions = np.arange(len(model_names))
    bar_width = 0.36

    figure, axis = plt.subplots(figsize=(13, 7))

    baseline_bars = axis.bar(
        positions - bar_width / 2,
        baseline_accuracy,
        width=bar_width,
        color=BASELINE_COLOR,
        label="Baseline"
    )

    optimized_bars = axis.bar(
        positions + bar_width / 2,
        optimized_accuracy,
        width=bar_width,
        color=OPTIMIZED_COLOR,
        label="Optimized"
    )

    axis.bar_label(
        baseline_bars,
        fmt="%.1f%%",
        padding=3,
        fontsize=9
    )

    axis.bar_label(
        optimized_bars,
        fmt="%.1f%%",
        padding=3,
        fontsize=9
    )

    axis.set_title(
        "Baseline vs. Optimized Classification Accuracy",
        fontsize=16,
        fontweight="bold",
        pad=20
    )

    axis.set_xlabel("Classifier", fontsize=12)
    axis.set_ylabel("Classification Accuracy (%)", fontsize=12)

    axis.set_xticks(positions)
    axis.set_xticklabels(model_names)

    axis.set_ylim(0, 110)

    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=2,
        frameon=False
    )

    configure_comparison_axis(axis)

    figure.tight_layout()

    return save_comparison_figure(
        figure,
        figures_directory,
        "accuracy_comparison.png"
    )


def plot_accuracy_gain(comparison, figures_directory):
    """
    Visualize absolute classification accuracy changes
    in percentage points.
    """

    models = comparison["classifier_comparisons"]

    model_names = [
        get_model_display_name(name)
        for name in models
    ]

    accuracy_gains = [
        model["accuracy"]["accuracy_gain_percentage_points"]
        for model in models.values()
    ]

    colors = [
        IMPROVEMENT_COLOR if gain > 0
        else DEGRADATION_COLOR if gain < 0
        else NEUTRAL_COLOR
        for gain in accuracy_gains
    ]

    figure, axis = plt.subplots(figsize=(12, 7))

    bars = axis.bar(
        model_names,
        accuracy_gains,
        color=colors,
        width=0.6
    )

    axis.bar_label(
        bars,
        labels=[
            f"{gain:+.2f} pp" if gain != 0
            else "0.00 pp"
            for gain in accuracy_gains
        ],
        padding=5,
        fontsize=10
    )

    axis.axhline(
        0,
        color="#334155",
        linewidth=1
    )

    axis.set_title(
        "Classification Accuracy Improvement",
        fontsize=16,
        fontweight="bold",
        pad=20
    )

    axis.set_xlabel("Classifier", fontsize=12)

    axis.set_ylabel(
        "Accuracy Change (Percentage Points)",
        fontsize=12
    )

    lower_limit = min(0, min(accuracy_gains))
    upper_limit = max(0, max(accuracy_gains))

    padding = max(
        (upper_limit - lower_limit) * 0.15,
        2
    )

    axis.set_ylim(
        lower_limit - padding,
        upper_limit + padding
    )

    configure_comparison_axis(axis)

    figure.tight_layout()

    return save_comparison_figure(
        figure,
        figures_directory,
        "accuracy_gain.png"
    )


def plot_error_reduction(comparison, figures_directory):
    """
    Visualize relative reductions in classification error
    following hyperparameter optimization.
    """

    models = comparison["classifier_comparisons"]

    model_names = [
        get_model_display_name(name)
        for name in models
    ]

    error_reductions = [
        model["accuracy"]["relative_error_reduction_percent"]
        for model in models.values()
    ]

    plot_values = [
        value if value is not None else 0
        for value in error_reductions
    ]

    colors = [
        NEUTRAL_COLOR if value is None
        else IMPROVEMENT_COLOR if value > 0
        else DEGRADATION_COLOR if value < 0
        else NEUTRAL_COLOR
        for value in error_reductions
    ]

    figure, axis = plt.subplots(figsize=(12, 7))

    bars = axis.bar(
        model_names,
        plot_values,
        color=colors,
        width=0.6
    )

    axis.bar_label(
        bars,
        labels=[
            f"{value:.2f}%" if value is not None
            else "N/A"
            for value in error_reductions
        ],
        padding=5,
        fontsize=10
    )

    axis.axhline(
        0,
        color="#334155",
        linewidth=1
    )

    axis.set_title(
        "Relative Classification Error Reduction",
        fontsize=16,
        fontweight="bold",
        pad=20
    )

    axis.set_xlabel("Classifier", fontsize=12)

    axis.set_ylabel(
        "Relative Error Reduction (%)",
        fontsize=12
    )

    lower_limit = min(0, min(plot_values))
    upper_limit = max(100, max(plot_values))

    padding = max(
        (upper_limit - lower_limit) * 0.10,
        5
    )

    axis.set_ylim(
        lower_limit - padding,
        upper_limit + padding
    )

    configure_comparison_axis(axis)

    figure.tight_layout()

    return save_comparison_figure(
        figure,
        figures_directory,
        "error_reduction.png"
    )


def plot_computational_metric_comparison(
    comparison,
    figures_directory,
    metric,
    title,
    ylabel,
    filename,
    logarithmic=False,
    decimals=4
):
    """
    Generate a grouped computational performance comparison
    with standard deviation error bars.

    Supports both linear and logarithmic axis scales.
    """

    models = comparison["classifier_comparisons"]

    model_names = [
        get_model_display_name(name)
        for name in models
    ]

    baseline_means = np.array([
        model["computational_performance"][metric][
            "baseline_mean"
        ]
        for model in models.values()
    ])

    optimized_means = np.array([
        model["computational_performance"][metric][
            "optimized_mean"
        ]
        for model in models.values()
    ])

    baseline_std = np.array([
        model["statistical_variability"][metric][
            "baseline"
        ]["standard_deviation"] or 0
        for model in models.values()
    ])

    optimized_std = np.array([
        model["statistical_variability"][metric][
            "optimized"
        ]["standard_deviation"] or 0
        for model in models.values()
    ])

    # Logarithmic scales require positive values.
    if logarithmic:

        if (
            np.any(baseline_means <= 0)
            or np.any(optimized_means <= 0)
        ):

            logarithmic = False

    positions = np.arange(len(model_names))
    bar_width = 0.36

    figure, axis = plt.subplots(figsize=(14, 8))

    error_settings = {
        "ecolor": "#334155",
        "elinewidth": 1.2,
        "capsize": 4,
        "capthick": 1.2
    }

    baseline_bars = axis.bar(
        positions - bar_width / 2,
        baseline_means,
        width=bar_width,
        color=BASELINE_COLOR,
        yerr=baseline_std,
        error_kw=error_settings,
        label="Baseline"
    )

    optimized_bars = axis.bar(
        positions + bar_width / 2,
        optimized_means,
        width=bar_width,
        color=OPTIMIZED_COLOR,
        yerr=optimized_std,
        error_kw=error_settings,
        label="Optimized"
    )

    axis.bar_label(
        baseline_bars,
        labels=[
            f"{value:,.{decimals}f}"
            for value in baseline_means
        ],
        padding=5,
        fontsize=8
    )

    axis.bar_label(
        optimized_bars,
        labels=[
            f"{value:,.{decimals}f}"
            for value in optimized_means
        ],
        padding=5,
        fontsize=8
    )

    axis.set_title(
        title,
        fontsize=16,
        fontweight="bold",
        pad=20
    )

    axis.set_xlabel("Classifier", fontsize=12)

    axis.set_ylabel(
        ylabel + (" (log scale)" if logarithmic else ""),
        fontsize=12
    )

    axis.set_xticks(positions)
    axis.set_xticklabels(model_names)

    if logarithmic:

        axis.set_yscale("log")

        minimum = min(
            np.min(baseline_means),
            np.min(optimized_means)
        )

        maximum = max(
            np.max(baseline_means + baseline_std),
            np.max(optimized_means + optimized_std)
        )

        axis.set_ylim(
            minimum / 2,
            maximum * 3
        )

    else:

        maximum = max(
            np.max(baseline_means + baseline_std),
            np.max(optimized_means + optimized_std)
        )

        axis.set_ylim(
            0,
            maximum * 1.25 if maximum > 0 else 1
        )

    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=2,
        frameon=False
    )

    configure_comparison_axis(axis)

    figure.text(
        0.5,
        0.015,
        "Bars represent trial means; error bars represent "
        "one sample standard deviation where available.",
        ha="center",
        fontsize=10,
        color="#475569"
    )

    figure.tight_layout(
        rect=[0, 0.04, 1, 1]
    )

    return save_comparison_figure(
        figure,
        figures_directory,
        filename
    )


def plot_training_time_comparison(
    comparison,
    figures_directory
):
    """
    Compare baseline and optimized training costs.
    """

    return plot_computational_metric_comparison(
        comparison=comparison,
        figures_directory=figures_directory,
        metric="training_time_seconds",
        title="Baseline vs. Optimized Training Time",
        ylabel="Training Time (seconds)",
        filename="training_time_comparison.png",
        logarithmic=False,
        decimals=4
    )


def plot_batch_prediction_comparison(
    comparison,
    figures_directory
):
    """
    Compare baseline and optimized batch prediction times.
    """

    return plot_computational_metric_comparison(
        comparison=comparison,
        figures_directory=figures_directory,
        metric="batch_prediction_time_seconds",
        title="Baseline vs. Optimized Batch Prediction Time",
        ylabel="Batch Prediction Time (seconds)",
        filename="batch_prediction_comparison.png",
        logarithmic=True,
        decimals=6
    )


def plot_throughput_comparison(
    comparison,
    figures_directory
):
    """
    Compare baseline and optimized prediction throughput.
    """

    return plot_computational_metric_comparison(
        comparison=comparison,
        figures_directory=figures_directory,
        metric="throughput_images_per_second",
        title="Baseline vs. Optimized Prediction Throughput",
        ylabel="Throughput (images/second)",
        filename="throughput_comparison.png",
        logarithmic=True,
        decimals=0
    )


def plot_individual_latency_comparison(
    comparison,
    figures_directory
):
    """
    Compare baseline and optimized individual prediction
    latency.
    """

    return plot_computational_metric_comparison(
        comparison=comparison,
        figures_directory=figures_directory,
        metric="mean_individual_latency_milliseconds",
        title="Baseline vs. Optimized Individual Prediction Latency",
        ylabel="Individual Prediction Latency (milliseconds)",
        filename="individual_latency_comparison.png",
        logarithmic=True,
        decimals=6
    )


def plot_performance_improvement_heatmap(
    comparison,
    figures_directory
):
    """
    Visualize relative computational performance changes
    across baseline and optimized configurations.

    Positive values indicate improved performance.
    Negative values indicate degraded performance.
    Undefined comparisons are displayed as N/A.
    """

    models = comparison["classifier_comparisons"]

    metric_definitions = {
        "training_time_seconds":
            "Training\nTime",

        "batch_prediction_time_seconds":
            "Batch Prediction\nTime",

        "throughput_images_per_second":
            "Prediction\nThroughput",

        "mean_individual_latency_milliseconds":
            "Individual Prediction\nLatency"
    }

    model_names = [
        get_model_display_name(name)
        for name in models
    ]

    metric_names = list(metric_definitions.keys())

    metric_labels = list(metric_definitions.values())

    # Construct the performance improvement matrix.
    improvement_matrix = np.full(
        (len(models), len(metric_names)),
        np.nan,
        dtype=float
    )

    for row_index, model in enumerate(models.values()):

        for column_index, metric in enumerate(metric_names):

            improvement = model[
                "computational_performance"
            ][metric]["performance_improvement_percent"]

            if improvement is not None:

                improvement_matrix[
                    row_index,
                    column_index
                ] = improvement

    # Mask undefined comparisons.
    masked_matrix = np.ma.masked_invalid(
        improvement_matrix
    )

    valid_values = improvement_matrix[
        np.isfinite(improvement_matrix)
    ]

    maximum_absolute_value = (
        max(1.0, np.max(np.abs(valid_values)))
        if valid_values.size > 0
        else 1.0
    )

    # Use a symmetric logarithmic color scale to preserve
    # visibility across small and large percentage changes.
    normalization = SymLogNorm(
        linthresh=1.0,
        linscale=1.0,
        vmin=-maximum_absolute_value,
        vmax=maximum_absolute_value,
        base=10
    )

    colormap = plt.get_cmap("RdYlGn").copy()

    colormap.set_bad(color="#E2E8F0")

    figure, axis = plt.subplots(figsize=(13, 8))

    heatmap = axis.imshow(
        masked_matrix,
        cmap=colormap,
        norm=normalization,
        aspect="auto"
    )

    # Configure classifier and metric labels.
    axis.set_xticks(
        np.arange(len(metric_labels))
    )

    axis.set_xticklabels(
        metric_labels,
        fontsize=11
    )

    axis.set_yticks(
        np.arange(len(model_names))
    )

    axis.set_yticklabels(
        model_names,
        fontsize=11
    )

    # Display exact percentage changes in each cell.
    for row_index in range(len(model_names)):

        for column_index in range(len(metric_names)):

            value = improvement_matrix[
                row_index,
                column_index
            ]

            if not np.isfinite(value):

                label = "N/A"
                text_color = "#475569"

            else:

                label = f"{value:+,.2f}%"

                red, green, blue, _ = colormap(
                    normalization(value)
                )

                luminance = (
                    0.2126 * red
                    + 0.7152 * green
                    + 0.0722 * blue
                )

                text_color = (
                    "black"
                    if luminance > 0.5
                    else "white"
                )

            axis.text(
                column_index,
                row_index,
                label,
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color=text_color
            )

    # Add cell boundaries.
    axis.set_xticks(
        np.arange(-0.5, len(metric_labels), 1),
        minor=True
    )

    axis.set_yticks(
        np.arange(-0.5, len(model_names), 1),
        minor=True
    )

    axis.grid(
        which="minor",
        color="white",
        linewidth=2
    )

    axis.tick_params(
        which="minor",
        bottom=False,
        left=False
    )

    axis.tick_params(
        which="major",
        length=0
    )

    for spine in axis.spines.values():

        spine.set_visible(False)

    # Add color scale.
    colorbar = figure.colorbar(
        heatmap,
        ax=axis,
        fraction=0.045,
        pad=0.04
    )

    colorbar.set_label(
        "Performance Improvement (%)",
        fontsize=11
    )

    axis.set_title(
        "Computational Performance Improvement Heatmap",
        fontsize=16,
        fontweight="bold",
        pad=20
    )

    axis.set_xlabel(
        "Computational Metric",
        fontsize=12,
        labelpad=15
    )

    axis.set_ylabel(
        "Classifier",
        fontsize=12,
        labelpad=15
    )

    figure.text(
        0.5,
        0.045,
        "Positive = improvement | Negative = degradation "
        "| N/A = undefined comparison",
        ha="center",
        fontsize=10,
        color="#475569"
    )

    figure.text(
        0.5,
        0.020,
        "Colors use symmetric logarithmic normalization; "
        "cell labels show actual percentage changes.",
        ha="center",
        fontsize=10,
        color="#475569"
    )

    figure.tight_layout(
        rect=[0, 0.08, 1, 1]
    )

    return save_comparison_figure(
        figure,
        figures_directory,
        "performance_improvement_heatmap.png"
    )


def plot_variability_comparison_heatmap(
    comparison,
    figures_directory
):
    """
    Visualize changes in relative computational variability
    using the coefficient of variation (CV).

    Negative values indicate decreased relative variability.
    Positive values indicate increased relative variability.
    Undefined comparisons are displayed as N/A.
    """

    models = comparison["classifier_comparisons"]

    metric_definitions = {
        "training_time_seconds":
            "Training\nTime",

        "batch_prediction_time_seconds":
            "Batch Prediction\nTime",

        "throughput_images_per_second":
            "Prediction\nThroughput",

        "mean_individual_latency_milliseconds":
            "Individual Prediction\nLatency"
    }

    model_names = [
        get_model_display_name(name)
        for name in models
    ]

    metric_names = list(metric_definitions.keys())
    metric_labels = list(metric_definitions.values())

    # Construct the coefficient of variation change matrix.
    variability_matrix = np.full(
        (len(models), len(metric_names)),
        np.nan,
        dtype=float
    )

    for row_index, model in enumerate(models.values()):

        for column_index, metric in enumerate(metric_names):

            cv_change = model[
                "statistical_variability"
            ][metric]["cv_change_percentage_points"]

            if cv_change is not None:

                variability_matrix[
                    row_index,
                    column_index
                ] = cv_change

    # Mask undefined comparisons.
    masked_matrix = np.ma.masked_invalid(
        variability_matrix
    )

    valid_values = variability_matrix[
        np.isfinite(variability_matrix)
    ]

    maximum_absolute_value = (
        max(1.0, np.max(np.abs(valid_values)))
        if valid_values.size > 0
        else 1.0
    )

    # Preserve visibility across small and large CV changes.
    normalization = SymLogNorm(
        linthresh=1.0,
        linscale=1.0,
        vmin=-maximum_absolute_value,
        vmax=maximum_absolute_value,
        base=10
    )

    # Reverse the colormap because negative CV changes
    # represent decreased relative variability.
    colormap = plt.get_cmap("RdYlGn_r").copy()

    colormap.set_bad(color="#E2E8F0")

    figure, axis = plt.subplots(figsize=(13, 8))

    heatmap = axis.imshow(
        masked_matrix,
        cmap=colormap,
        norm=normalization,
        aspect="auto"
    )

    # Configure classifier and metric labels.
    axis.set_xticks(
        np.arange(len(metric_labels))
    )

    axis.set_xticklabels(
        metric_labels,
        fontsize=11
    )

    axis.set_yticks(
        np.arange(len(model_names))
    )

    axis.set_yticklabels(
        model_names,
        fontsize=11
    )

    # Display actual CV changes in each cell.
    for row_index in range(len(model_names)):

        for column_index in range(len(metric_names)):

            value = variability_matrix[
                row_index,
                column_index
            ]

            if not np.isfinite(value):

                label = "N/A"
                text_color = "#475569"

            else:

                label = f"{value:+.2f} pp"

                red, green, blue, _ = colormap(
                    normalization(value)
                )

                luminance = (
                    0.2126 * red
                    + 0.7152 * green
                    + 0.0722 * blue
                )

                text_color = (
                    "black"
                    if luminance > 0.5
                    else "white"
                )

            axis.text(
                column_index,
                row_index,
                label,
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color=text_color
            )

    # Add cell boundaries.
    axis.set_xticks(
        np.arange(-0.5, len(metric_labels), 1),
        minor=True
    )

    axis.set_yticks(
        np.arange(-0.5, len(model_names), 1),
        minor=True
    )

    axis.grid(
        which="minor",
        color="white",
        linewidth=2
    )

    axis.tick_params(
        which="minor",
        bottom=False,
        left=False
    )

    axis.tick_params(
        which="major",
        length=0
    )

    for spine in axis.spines.values():

        spine.set_visible(False)

    # Add color scale.
    colorbar = figure.colorbar(
        heatmap,
        ax=axis,
        fraction=0.045,
        pad=0.04
    )

    colorbar.set_label(
        "Coefficient of Variation Change (pp)",
        fontsize=11
    )

    axis.set_title(
        "Computational Variability Comparison Heatmap",
        fontsize=16,
        fontweight="bold",
        pad=20
    )

    axis.set_xlabel(
        "Computational Metric",
        fontsize=12,
        labelpad=15
    )

    axis.set_ylabel(
        "Classifier",
        fontsize=12,
        labelpad=15
    )

    figure.text(
        0.5,
        0.045,
        "Negative = decreased relative variability | "
        "Positive = increased relative variability | "
        "N/A = undefined",
        ha="center",
        fontsize=10,
        color="#475569"
    )

    figure.text(
        0.5,
        0.020,
        "CV changes are optimized minus baseline, "
        "expressed in percentage points; "
        "colors use symmetric logarithmic normalization.",
        ha="center",
        fontsize=10,
        color="#475569"
    )

    figure.tight_layout(
        rect=[0, 0.08, 1, 1]
    )

    return save_comparison_figure(
        figure,
        figures_directory,
        "variability_comparison_heatmap.png"
    )


def plot_pareto_frontier_comparison(
    comparison,
    figures_directory,
    analysis_name,
    metric,
    title,
    xlabel,
    filename,
    logarithmic=False
):
    """
    Compare baseline and optimized Pareto frontiers
    for classification accuracy and a computational metric.

    Filled markers identify Pareto-optimal classifiers.
    Hollow markers identify dominated classifiers.
    """

    models = comparison["classifier_comparisons"]

    analysis = comparison["pareto_analysis"][
        analysis_name
    ]

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(17, 8),
        sharex=True,
        sharey=True
    )

    configurations = {
        "baseline": BASELINE_COLOR,
        "optimized": OPTIMIZED_COLOR
    }

    # Collect measurements for consistent axis limits.
    all_metric_values = []
    all_accuracy_values = []

    for configuration in configurations:

        for model in models.values():

            all_metric_values.append(
                model["computational_performance"][
                    metric
                ][f"{configuration}_mean"]
            )

            all_accuracy_values.append(
                model["accuracy"][
                    f"{configuration}_accuracy_percent"
                ]
            )

    # Logarithmic scales require positive measurements.
    if logarithmic and min(all_metric_values) <= 0:

        logarithmic = False

    for axis, (configuration, color) in zip(
        axes,
        configurations.items()
    ):

        frontier = analysis[configuration]

        optimal_models = set(
            frontier["pareto_optimal_models"]
        )

        frontier_points = []

        # Plot each classifier.
        for model_name, model in models.items():

            metric_value = model[
                "computational_performance"
            ][metric][f"{configuration}_mean"]

            accuracy = model["accuracy"][
                f"{configuration}_accuracy_percent"
            ]

            is_optimal = model_name in optimal_models

            if is_optimal:

                axis.scatter(
                    metric_value,
                    accuracy,
                    s=110,
                    color=color,
                    edgecolors="#334155",
                    linewidths=1,
                    zorder=4
                )

                frontier_points.append(
                    (metric_value, accuracy)
                )

            else:

                axis.scatter(
                    metric_value,
                    accuracy,
                    s=85,
                    facecolors="white",
                    edgecolors=color,
                    linewidths=1.6,
                    zorder=3
                )

            # Stagger KNN labels to reduce overlap.
            label_offsets = {
                "KNN_k1": (10, 20),
                "KNN_k3": (10, 4),
                "KNN_k5": (10, -15)
            }

            offset = label_offsets.get(
                model_name,
                (8, 8)
            )

            axis.annotate(
                get_model_display_name(model_name),
                xy=(metric_value, accuracy),
                xytext=offset,
                textcoords="offset points",
                fontsize=9,
                fontweight=(
                    "bold" if is_optimal else "normal"
                ),
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#94A3B8",
                    "linewidth": 0.8
                },
                zorder=5
            )

        # Connect Pareto-optimal points.
        frontier_points.sort(
            key=lambda point: point[0]
        )

        if len(frontier_points) > 1:

            frontier_x, frontier_y = zip(
                *frontier_points
            )

            axis.plot(
                frontier_x,
                frontier_y,
                color=color,
                linestyle="--",
                linewidth=1.8,
                alpha=0.8,
                zorder=2
            )

        # Create legend entries.
        axis.scatter(
            [],
            [],
            s=90,
            color=color,
            edgecolors="#334155",
            label="Pareto-optimal"
        )

        axis.scatter(
            [],
            [],
            s=75,
            facecolors="white",
            edgecolors=color,
            linewidths=1.6,
            label="Dominated"
        )

        axis.plot(
            [],
            [],
            color=color,
            linestyle="--",
            label="Pareto frontier"
        )

        axis.set_title(
            f"{configuration.capitalize()} Configuration\n"
            f"{len(optimal_models)} Pareto-optimal "
            f"{'classifier' if len(optimal_models) == 1 else 'classifiers'}",
            fontsize=13,
            fontweight="bold",
            pad=15
        )

        axis.set_xlabel(
            xlabel + (
                " (log scale)" if logarithmic else ""
            ),
            fontsize=11
        )

        if logarithmic:

            axis.set_xscale("log")

        configure_comparison_axis(axis)

        axis.grid(
            axis="x",
            linestyle="--",
            alpha=0.2
        )

        axis.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, -0.18),
            ncol=3,
            fontsize=9,
            frameon=False
        )

    # Apply consistent horizontal limits.
    if logarithmic:

        axes[0].set_xlim(
            min(all_metric_values) / 2,
            max(all_metric_values) * 3
        )

    else:

        minimum = min(all_metric_values)
        maximum = max(all_metric_values)

        padding = max(
            (maximum - minimum) * 0.15,
            0.001
        )

        axes[0].set_xlim(
            minimum - padding,
            maximum + padding
        )

    # Apply consistent vertical limits.
    axes[0].set_ylim(
        max(0, min(all_accuracy_values) - 10),
        105
    )

    axes[0].set_ylabel(
        "Classification Accuracy (%)",
        fontsize=12
    )

    figure.suptitle(
        title,
        fontsize=17,
        fontweight="bold"
    )

    figure.text(
        0.5,
        0.025,
        "Pareto optimality is determined using measured trial "
        "means. Connecting lines guide the eye between "
        "non-dominated classifiers.",
        ha="center",
        fontsize=10,
        color="#475569"
    )

    figure.tight_layout(
        rect=[0, 0.07, 1, 0.94]
    )

    return save_comparison_figure(
        figure,
        figures_directory,
        filename
    )


def plot_pareto_accuracy_latency(
    comparison,
    figures_directory
):
    """
    Compare Pareto frontiers for classification accuracy
    and individual prediction latency.
    """

    return plot_pareto_frontier_comparison(
        comparison=comparison,
        figures_directory=figures_directory,
        analysis_name="accuracy_vs_latency",
        metric="mean_individual_latency_milliseconds",
        title="Pareto Analysis: Accuracy vs. Prediction Latency",
        xlabel="Individual Prediction Latency (ms)",
        filename="pareto_accuracy_latency.png",
        logarithmic=True
    )


def plot_pareto_accuracy_throughput(
    comparison,
    figures_directory
):
    """
    Compare Pareto frontiers for classification accuracy
    and prediction throughput.
    """

    return plot_pareto_frontier_comparison(
        comparison=comparison,
        figures_directory=figures_directory,
        analysis_name="accuracy_vs_throughput",
        metric="throughput_images_per_second",
        title="Pareto Analysis: Accuracy vs. Prediction Throughput",
        xlabel="Prediction Throughput (images/second)",
        filename="pareto_accuracy_throughput.png",
        logarithmic=True
    )


def plot_pareto_accuracy_training(
    comparison,
    figures_directory
):
    """
    Compare Pareto frontiers for classification accuracy
    and computational training cost.
    """

    return plot_pareto_frontier_comparison(
        comparison=comparison,
        figures_directory=figures_directory,
        analysis_name="accuracy_vs_training_cost",
        metric="training_time_seconds",
        title="Pareto Analysis: Accuracy vs. Training Cost",
        xlabel="Training Time (seconds)",
        filename="pareto_accuracy_training.png",
        logarithmic=False
    )


def plot_pareto_membership(comparison, figures_directory):
    """
    Visualize Pareto frontier membership across all
    analytical categories for baseline and optimized
    configurations.
    """

    models = comparison["classifier_comparisons"]

    pareto_analysis = comparison["pareto_analysis"]

    analysis_definitions = {
        "accuracy_vs_latency":
            "Accuracy vs.\nLatency",

        "accuracy_vs_throughput":
            "Accuracy vs.\nThroughput",

        "accuracy_vs_training_cost":
            "Accuracy vs.\nTraining Cost",

        "multi_objective_performance":
            "Multi-Objective\nPerformance"
    }

    model_names = list(models.keys())

    model_labels = [
        get_model_display_name(name)
        for name in model_names
    ]

    analysis_names = list(
        analysis_definitions.keys()
    )

    analysis_labels = list(
        analysis_definitions.values()
    )

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(17, 8),
        sharey=True
    )

    configurations = {
        "baseline": BASELINE_COLOR,
        "optimized": OPTIMIZED_COLOR
    }

    for axis, (configuration, color) in zip(
        axes,
        configurations.items()
    ):

        # Construct the Pareto membership matrix.
        membership_matrix = np.zeros(
            (len(model_names), len(analysis_names)),
            dtype=int
        )

        for column_index, analysis_name in enumerate(
            analysis_names
        ):

            optimal_models = set(
                pareto_analysis[analysis_name][
                    configuration
                ]["pareto_optimal_models"]
            )

            for row_index, model_name in enumerate(
                model_names
            ):

                if model_name in optimal_models:

                    membership_matrix[
                        row_index,
                        column_index
                    ] = 1

        # Configuration-specific categorical colors.
        colormap = ListedColormap([
            "#E2E8F0",
            color
        ])

        axis.imshow(
            membership_matrix,
            cmap=colormap,
            vmin=0,
            vmax=1,
            aspect="auto"
        )

        # Configure classifier and analysis labels.
        axis.set_xticks(
            np.arange(len(analysis_labels))
        )

        axis.set_xticklabels(
            analysis_labels,
            fontsize=10
        )

        axis.set_yticks(
            np.arange(len(model_labels))
        )

        axis.set_yticklabels(
            model_labels,
            fontsize=11
        )

        # Annotate each membership cell.
        for row_index in range(len(model_names)):

            for column_index in range(
                len(analysis_names)
            ):

                is_optimal = membership_matrix[
                    row_index,
                    column_index
                ] == 1

                label = (
                    "Optimal"
                    if is_optimal
                    else "Dominated"
                )

                text_color = (
                    "white"
                    if is_optimal
                    else "#475569"
                )

                axis.text(
                    column_index,
                    row_index,
                    label,
                    ha="center",
                    va="center",
                    fontsize=10,
                    fontweight=(
                        "bold"
                        if is_optimal
                        else "normal"
                    ),
                    color=text_color
                )

        # Add cell boundaries.
        axis.set_xticks(
            np.arange(
                -0.5,
                len(analysis_labels),
                1
            ),
            minor=True
        )

        axis.set_yticks(
            np.arange(
                -0.5,
                len(model_labels),
                1
            ),
            minor=True
        )

        axis.grid(
            which="minor",
            color="white",
            linewidth=2
        )

        axis.tick_params(
            which="minor",
            bottom=False,
            left=False
        )

        axis.tick_params(
            which="major",
            length=0
        )

        for spine in axis.spines.values():

            spine.set_visible(False)

        # Count Pareto-optimal memberships.
        optimal_membership_count = int(
            np.sum(membership_matrix)
        )

        total_memberships = membership_matrix.size

        axis.set_title(
            f"{configuration.capitalize()} Configuration\n"
            f"{optimal_membership_count} of "
            f"{total_memberships} optimal memberships",
            fontsize=13,
            fontweight="bold",
            pad=20
        )

        axis.set_xlabel(
            "Pareto Analysis Category",
            fontsize=11,
            labelpad=15
        )

    axes[0].set_ylabel(
        "Classifier",
        fontsize=12,
        labelpad=15
    )

    figure.suptitle(
        "Comprehensive Pareto Frontier Membership",
        fontsize=17,
        fontweight="bold"
    )

    figure.text(
        0.5,
        0.045,
        "Colored cells identify Pareto-optimal classifiers; "
        "light gray cells identify dominated classifiers.",
        ha="center",
        fontsize=10,
        color="#475569"
    )

    figure.text(
        0.5,
        0.020,
        "Multi-objective analysis maximizes accuracy and "
        "throughput while minimizing training time "
        "and individual prediction latency.",
        ha="center",
        fontsize=10,
        color="#475569"
    )

    figure.tight_layout(
        rect=[0, 0.08, 1, 0.93]
    )

    return save_comparison_figure(
        figure,
        figures_directory,
        "pareto_membership.png"
    )


def generate_comparison_figures(comparison, output_directory):
    """
    Generate all comparative benchmark visualizations.

    Returns
    -------
    list
        Paths to the successfully generated figures.
    """

    print("\nGENERATING COMPARATIVE VISUALIZATIONS")
    print("=" * 60)

    figures_directory = create_comparison_figures_directory(
        output_directory
    )

    # Define visualization functions and expected filenames.
    visualization_tasks = [
        (
            "Classification accuracy comparison",
            plot_accuracy_comparison,
            "accuracy_comparison.png"
        ),
        (
            "Classification accuracy improvement",
            plot_accuracy_gain,
            "accuracy_gain.png"
        ),
        (
            "Relative classification error reduction",
            plot_error_reduction,
            "error_reduction.png"
        ),
        (
            "Training time comparison",
            plot_training_time_comparison,
            "training_time_comparison.png"
        ),
        (
            "Batch prediction time comparison",
            plot_batch_prediction_comparison,
            "batch_prediction_comparison.png"
        ),
        (
            "Prediction throughput comparison",
            plot_throughput_comparison,
            "throughput_comparison.png"
        ),
        (
            "Individual prediction latency comparison",
            plot_individual_latency_comparison,
            "individual_latency_comparison.png"
        ),
        (
            "Computational performance improvement heatmap",
            plot_performance_improvement_heatmap,
            "performance_improvement_heatmap.png"
        ),
        (
            "Statistical variability comparison heatmap",
            plot_variability_comparison_heatmap,
            "variability_comparison_heatmap.png"
        ),
        (
            "Pareto analysis: accuracy vs. latency",
            plot_pareto_accuracy_latency,
            "pareto_accuracy_latency.png"
        ),
        (
            "Pareto analysis: accuracy vs. throughput",
            plot_pareto_accuracy_throughput,
            "pareto_accuracy_throughput.png"
        ),
        (
            "Pareto analysis: accuracy vs. training cost",
            plot_pareto_accuracy_training,
            "pareto_accuracy_training.png"
        ),
        (
            "Comprehensive Pareto frontier membership",
            plot_pareto_membership,
            "pareto_membership.png"
        )
    ]

    generated_figures = []

    total_figures = len(visualization_tasks)

    # Generate each visualization.
    for index, (
        description,
        plotting_function,
        filename
    ) in enumerate(visualization_tasks, start=1):

        print(
            f"\n[{index}/{total_figures}] "
            f"{description}"
        )

        plotting_function(
            comparison,
            figures_directory
        )

        figure_path = figures_directory / filename

        # Verify that the expected figure was created.
        if not figure_path.is_file():

            raise RuntimeError(
                f"Expected visualization was not generated: "
                f"{filename}"
            )

        # Verify that the generated file is not empty.
        if figure_path.stat().st_size == 0:

            raise RuntimeError(
                f"Generated visualization is empty: "
                f"{filename}"
            )

        generated_figures.append(figure_path)

    print("\n" + "=" * 60)
    print("Comparative visualization generation complete.")
    print(
        f"Figures generated: "
        f"{len(generated_figures)}/{total_figures}"
    )

    return generated_figures


def parse_arguments():
    """
    Parse and validate command-line arguments for
    benchmark comparison.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Compare baseline and optimized handwritten "
            "digit recognition benchmark experiments."
        ),
        epilog=(
            "This script analyzes existing benchmark results "
            "without retraining classifiers."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--mode",
        choices=["quick", "development", "full"],
        default="quick",
        help=(
            "quick: subset validation experiments; "
            "development: full-training validation experiments; "
            "full: official test experiments"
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
        default="all",
        help="Classifier selection used in both benchmark runs."
    )

    parser.add_argument(
        "--baseline-run",
        type=str,
        required=True,
        help="Baseline benchmark run identifier, such as run_0002."
    )

    parser.add_argument(
        "--optimized-run",
        type=str,
        required=True,
        help="Optimized benchmark run identifier, such as run_0002."
    )

    arguments = parser.parse_args()

    # Validate benchmark run identifiers.
    run_identifiers = {
        "--baseline-run": arguments.baseline_run,
        "--optimized-run": arguments.optimized_run
    }

    for argument_name, run_id in run_identifiers.items():

        numeric_part = run_id[4:]

        if (
            not run_id.startswith("run_")
            or len(numeric_part) < 4
            or not numeric_part.isascii()
            or not numeric_part.isdigit()
            or int(numeric_part) < 1
        ):

            parser.error(
                f"{argument_name} must be a valid benchmark "
                f"run identifier, such as run_0001 or run_0002."
            )

    return arguments


def print_completion_summary(
    comparison,
    output_directory,
    generated_figures
):
    """
    Display a concise summary of the completed benchmark
    comparison and its generated output files.
    """

    models = comparison["classifier_comparisons"]

    # Identify the highest optimized classification accuracy.
    best_accuracy_model = max(
        models,
        key=lambda name: models[name]["accuracy"][
            "optimized_accuracy_percent"
        ]
    )

    # Identify the largest classification accuracy improvement.
    best_improvement_model = max(
        models,
        key=lambda name: models[name]["accuracy"][
            "accuracy_gain_percentage_points"
        ]
    )

    # Identify the lowest optimized individual prediction latency.
    fastest_latency_model = min(
        models,
        key=lambda name: models[name][
            "computational_performance"
        ][
            "mean_individual_latency_milliseconds"
        ]["optimized_mean"]
    )

    # Identify the highest optimized prediction throughput.
    best_throughput_model = max(
        models,
        key=lambda name: models[name][
            "computational_performance"
        ][
            "throughput_images_per_second"
        ]["optimized_mean"]
    )

    print("\n" + "=" * 70)
    print("BENCHMARK COMPARISON COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print("\nEXPERIMENT INFORMATION")
    print("-" * 70)

    print(
        f"Comparison identifier: "
        f"{comparison['comparison_id']}"
    )

    print(f"Evaluation mode: {comparison['mode']}")
    print(f"Model selection: {comparison['model_selection']}")

    print(
        f"Baseline benchmark: "
        f"{comparison['baseline_run_id']}"
    )

    print(
        f"Optimized benchmark: "
        f"{comparison['optimized_run_id']}"
    )

    print(
        f"Classifiers compared: "
        f"{comparison['classifier_count']}"
    )

    print(
        f"Evaluation samples: "
        f"{comparison['dataset']['evaluation_samples']:,}"
    )

    print(
        f"Evaluation split: "
        f"{comparison['dataset']['evaluation_split']}"
    )

    print(
        "Experimental compatibility: "
        + (
            "Validated"
            if comparison["compatibility_validated"]
            else "Not validated"
        )
    )

    # Report dataset fingerprint verification separately.
    fingerprint_validation = comparison.get(
        "dataset_fingerprint_validation"
    )

    if fingerprint_validation is None:
        fingerprint_status = "Not recorded"

    elif fingerprint_validation["verified"]:
        fingerprints_checked = fingerprint_validation[
            "fingerprints_checked"
        ]

        fingerprint_status = (
            f"Verified ({fingerprints_checked}/6 SHA-256 fingerprints)"
        )

    elif fingerprint_validation["status"] == "legacy_unverified":
        fingerprint_status = "Legacy unverified"

    else:
        fingerprint_status = "Not verified"

    print(
        f"Dataset fingerprint verification: {fingerprint_status}"
    )

    print("\nKEY COMPARATIVE FINDINGS")
    print("-" * 70)

    best_accuracy = models[best_accuracy_model][
        "accuracy"
    ]["optimized_accuracy_percent"]

    print(
        f"Highest optimized accuracy: "
        f"{get_model_display_name(best_accuracy_model)} "
        f"({best_accuracy:.2f}%)"
    )

    best_improvement = models[best_improvement_model][
        "accuracy"
    ]["accuracy_gain_percentage_points"]

    print(
        f"Largest accuracy gain: "
        f"{get_model_display_name(best_improvement_model)} "
        f"({best_improvement:+.2f} pp)"
    )

    fastest_latency = models[fastest_latency_model][
        "computational_performance"
    ][
        "mean_individual_latency_milliseconds"
    ]["optimized_mean"]

    print(
        f"Lowest optimized prediction latency: "
        f"{get_model_display_name(fastest_latency_model)} "
        f"({fastest_latency:.6f} ms)"
    )

    best_throughput = models[best_throughput_model][
        "computational_performance"
    ][
        "throughput_images_per_second"
    ]["optimized_mean"]

    print(
        f"Highest optimized prediction throughput: "
        f"{get_model_display_name(best_throughput_model)} "
        f"({best_throughput:,.2f} images/sec)"
    )

    print("\nOPTIMIZED PARETO FRONTIERS")
    print("-" * 70)

    analysis_labels = {
        "accuracy_vs_latency":
            "Accuracy vs. latency",

        "accuracy_vs_throughput":
            "Accuracy vs. throughput",

        "accuracy_vs_training_cost":
            "Accuracy vs. training cost",

        "multi_objective_performance":
            "Multi-objective performance"
    }

    for analysis_name, label in analysis_labels.items():

        optimal_models = comparison["pareto_analysis"][
            analysis_name
        ]["optimized"]["pareto_optimal_models"]

        display_names = [
            get_model_display_name(name)
            for name in optimal_models
        ]

        print(
            f"{label}: "
            f"{', '.join(display_names)}"
        )

    print("\nGENERATED OUTPUT")
    print("-" * 70)

    expected_reports = [
        "benchmark_comparison.json",
        "benchmark_comparison.csv",
        "benchmark_comparison.txt"
    ]

    report_count = sum(
        (output_directory / filename).is_file()
        for filename in expected_reports
    )

    figure_count = len(generated_figures)

    print(f"Reports generated: {report_count}/3")
    print(f"Visualizations generated: {figure_count}/13")
    print(f"Total generated files: {report_count + figure_count}")

    # Display a project-relative path rather than an absolute
    # path that could expose personal directory information.
    relative_output_directory = (
        output_directory.resolve().relative_to(
            PROJECT_ROOT.resolve()
        )
    )

    print(
        f"\nOutput directory: "
        f"{relative_output_directory.as_posix()}"
    )

    print("\nNo classifiers were retrained.")

    print(
        "All comparisons were calculated using "
        "existing benchmark results."
    )

    print("=" * 70)


def main():
    """
    Execute the complete computational benchmark
    comparison pipeline.
    """

    arguments = parse_arguments()

    print("\n" + "=" * 70)
    print("HANDWRITTEN DIGIT RECOGNITION")
    print("COMPUTATIONAL BENCHMARK COMPARISON")
    print("=" * 70)

    print(f"Evaluation mode: {arguments.mode}")
    print(f"Model selection: {arguments.model}")
    print(f"Baseline run: {arguments.baseline_run}")
    print(f"Optimized run: {arguments.optimized_run}")

    try:

        # Step 1: Load the selected benchmark experiments.
        print("\nLOADING BENCHMARK EXPERIMENTS")
        print("=" * 60)

        baseline = load_benchmark_results(
            mode=arguments.mode,
            configuration="baseline",
            run_id=arguments.baseline_run,
            model_selection=arguments.model
        )

        optimized = load_benchmark_results(
            mode=arguments.mode,
            configuration="optimized",
            run_id=arguments.optimized_run,
            model_selection=arguments.model
        )

        # Step 2: Validate compatibility and calculate
        # comparative analytical results.
        comparison = create_benchmark_comparison(
            baseline,
            optimized
        )

        # Step 3: Create a unique output directory.
        print("\nPREPARING COMPARISON OUTPUT")
        print("=" * 60)

        output_directory = create_comparison_output_directory(
            comparison
        )

        # Step 4: Generate all comparison reports.
        print("\nGENERATING COMPARISON REPORTS")
        print("=" * 60)

        save_comparison_json(
            comparison,
            output_directory
        )

        save_comparison_csv(
            comparison,
            output_directory
        )

        save_comparison_text(
            comparison,
            output_directory
        )

        # Step 5: Generate all comparative visualizations.
        generated_figures = generate_comparison_figures(
            comparison,
            output_directory
        )

        # Step 6: Verify the generated output files.
        print("\nVERIFYING COMPARISON OUTPUT")
        print("=" * 60)

        expected_reports = [
            "benchmark_comparison.json",
            "benchmark_comparison.csv",
            "benchmark_comparison.txt"
        ]

        for filename in expected_reports:

            report_path = output_directory / filename

            if (
                not report_path.is_file()
                or report_path.stat().st_size == 0
            ):

                raise RuntimeError(
                    f"Missing or empty comparison report: "
                    f"{filename}"
                )

            print(f"[PASS] {filename}")

        if len(generated_figures) != 13:

            raise RuntimeError(
                "Unexpected number of comparative visualizations."
            )

        for figure_path in generated_figures:

            if (
                not figure_path.is_file()
                or figure_path.stat().st_size == 0
            ):

                raise RuntimeError(
                    f"Missing or empty visualization: "
                    f"{figure_path.name}"
                )

            print(f"[PASS] {figure_path.name}")

        print("\nAll 16 expected output files verified.")

        # Step 7: Display the completed comparison summary.
        print_completion_summary(
            comparison,
            output_directory,
            generated_figures
        )

        return 0

    except FileNotFoundError:

        print("\nBENCHMARK COMPARISON FAILED")
        print("=" * 60)

        print(
            "A required benchmark file could not be found. "
            "Verify the evaluation mode, model selection, "
            "and benchmark run identifiers."
        )

        return 1

    except ValueError:

        print("\nBENCHMARK COMPARISON FAILED")
        print("=" * 60)

        print(
            "Benchmark data is invalid or the selected "
            "experiments are incompatible."
        )

        print(
            "Verify that both benchmark files contain "
            "all required experimental metadata."
        )

        print(
            "If compatibility validation was performed, "
            "review the reported validation failures above."
        )

        return 1

    except (OSError, RuntimeError):

        print("\nBENCHMARK COMPARISON FAILED")
        print("=" * 60)

        print(
            "An error occurred while generating or verifying "
            "the comparison output files."
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())