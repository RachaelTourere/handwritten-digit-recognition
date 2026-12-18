import argparse
import csv
import json
import platform
import random
import statistics
import time

from pathlib import Path

import numpy as np
import torch
import torchvision
import sklearn
import matplotlib.pyplot as plt

from threadpoolctl import threadpool_info, threadpool_limits

from final_evaluation import (
    get_config,
    calculate_array_hash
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


# Supported classifier configurations.
MODELS = [
    "KNN_k1",
    "KNN_k3",
    "KNN_k5",
    "Naive_Bayes",
    "Linear",
    "MLP",
    "CNN"
]


# Supported evaluation profiles.
PROFILES = [
    "baseline",
    "optimized"
]


# Default benchmarking settings.
DEFAULT_TRAINING_REPETITIONS = 5
DEFAULT_PREDICTION_REPETITIONS = 10
DEFAULT_WARMUP_RUNS = 2
DEFAULT_THREADS = 6
DEFAULT_SEED = 42


# Configure the computational environment.
def configure_threads(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)

    limiter = threadpool_limits(
        limits=threads,
        user_api="blas"
    )

    return limiter


# Reset random seeds before each training experiment.
def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# Collect privacy-conscious computational environment information.
def collect_environment():
    pools = []

    # Only collect explicitly approved benchmarking fields.
    allowed_fields = (
        "user_api",
        "internal_api",
        "num_threads"
    )

    for pool in threadpool_info():
        pools.append({
            key: pool[key]
            for key in allowed_fields
            if key in pool
        })

    return {
        "operating_system": platform.system(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pytorch_version": str(torch.__version__),
        "torchvision_version": torchvision.__version__,
        "scikit_learn_version": sklearn.__version__,
        "device": "CPU",
        "pytorch_intra_op_threads": torch.get_num_threads(),
        "pytorch_inter_op_threads": torch.get_num_interop_threads(),
        "threadpool_information": pools
    }


# Calculate descriptive statistics for timing measurements.
def calculate_statistics(values):
    if not values:
        raise ValueError("No timing measurements provided.")

    values = [float(value) for value in values]

    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "standard_deviation": (
            statistics.stdev(values)
            if len(values) > 1
            else None
        ),
        "minimum": min(values),
        "maximum": max(values)
    }


# Measure the execution time of a callable.
def measure_execution(function, *args, **kwargs):
    start = time.perf_counter()

    result = function(*args, **kwargs)

    elapsed = time.perf_counter() - start

    return result, elapsed


# Prepare the dataset for computational benchmarking.
def prepare_dataset(mode, config):
    print("\nLoading official MNIST dataset...", flush=True)

    X_train, X_val, X_test, y_train, y_val, y_test = (
        load_train_val_test()
    )

    # Apply the configured training and validation sizes.
    X_train = X_train[:config["train_size"]]
    y_train = y_train[:config["train_size"]]

    X_val = X_val[:config["val_size"]]
    y_val = y_val[:config["val_size"]]

    # Select the evaluation dataset using the configuration.
    # Only full mode may use the official MNIST test set.
    if config["evaluation_split"] == "validation":
        X_eval = X_val
        y_eval = y_val

    elif config["evaluation_split"] == "test" and mode == "full":
        X_eval = X_test
        y_eval = y_test

    else:
        raise ValueError(
            "Unsupported evaluation dataset split for the selected mode."
        )

    # Verify image and label alignment.
    if len(X_train) != len(y_train):
        raise ValueError(
            "Training image and label counts do not match."
        )

    if len(X_val) != len(y_val):
        raise ValueError(
            "Validation image and label counts do not match."
        )

    if len(X_eval) != len(y_eval):
        raise ValueError(
            "Evaluation image and label counts do not match."
        )

    print("\nBENCHMARK DATASET")
    print("=" * 50)
    print("Training images:", len(X_train))
    print("Validation images:", len(X_val))
    print("Evaluation images:", len(X_eval))
    print("Evaluation split:", config["evaluation_split"])

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_eval": X_eval,
        "y_eval": y_eval
    }


# Record dataset metadata and reproducible fingerprints.
def collect_dataset_metadata(data, config):
    metadata = {
        "training_samples": len(data["X_train"]),
        "validation_samples": len(data["X_val"]),
        "evaluation_samples": len(data["X_eval"]),
        "evaluation_split": config["evaluation_split"],

        "fingerprint_algorithm": "SHA-256",

        "training_image_sha256": calculate_array_hash(
            data["X_train"]
        ),

        "training_label_sha256": calculate_array_hash(
            data["y_train"]
        ),

        "validation_image_sha256": calculate_array_hash(
            data["X_val"]
        ),

        "validation_label_sha256": calculate_array_hash(
            data["y_val"]
        ),

        "evaluation_image_sha256": calculate_array_hash(
            data["X_eval"]
        ),

        "evaluation_label_sha256": calculate_array_hash(
            data["y_eval"]
        )
    }

    print("\nBENCHMARK DATASET INTEGRITY")
    print("=" * 50)
    print("Fingerprint algorithm: SHA-256")

    print("\nTraining image SHA-256:")
    print(metadata["training_image_sha256"])

    print("\nTraining label SHA-256:")
    print(metadata["training_label_sha256"])

    print("\nValidation image SHA-256:")
    print(metadata["validation_image_sha256"])

    print("\nValidation label SHA-256:")
    print(metadata["validation_label_sha256"])

    print("\nEvaluation image SHA-256:")
    print(metadata["evaluation_image_sha256"])

    print("\nEvaluation label SHA-256:")
    print(metadata["evaluation_label_sha256"])

    return metadata


# Initialize an iterative classifier using existing settings.
def initialize_classifier(name, config):
    if name == "Linear":
        return LinearClassifier(
            learning_rate=config["linear_learning_rate"],
            epochs=config["linear_epochs"],
            seed=config["seed"]
        )

    elif name == "MLP":
        return MLPClassifier(
            learning_rate=config["mlp_learning_rate"],
            epochs=config["mlp_epochs"],
            batch_size=config["mlp_batch_size"],
            seed=config["seed"]
        )

    elif name == "CNN":
        return CNNClassifier(
            learning_rate=config["cnn_learning_rate"],
            epochs=config["cnn_epochs"],
            batch_size=config["cnn_batch_size"],
            seed=config["seed"]
        )

    else:
        raise ValueError(f"Unsupported classifier: {name}")


    # Benchmark individual image prediction latency.
def benchmark_individual_predictions(
    predict_function,
    X_eval,
    sample_count=100,
    warmup_count=10
):
    if len(X_eval) == 0:
        raise ValueError("Evaluation dataset is empty.")

    if sample_count <= 0:
        raise ValueError("Sample count must be positive.")

    if warmup_count < 0:
        raise ValueError("Warmup count cannot be negative.")

    sample_count = min(sample_count, len(X_eval))
    warmup_count = min(warmup_count, len(X_eval))

    # Warm up the prediction function before timing.
    for index in range(warmup_count):
        predict_function(X_eval[index:index + 1])

    # Record individual prediction times in milliseconds.
    latency_measurements = []

    for index in range(sample_count):
        image = X_eval[index:index + 1]

        _, elapsed = measure_execution(
            predict_function,
            image
        )

        latency_measurements.append(elapsed * 1000)

    return {
        "sample_count": sample_count,
        "warmup_count": warmup_count,
        "latency_milliseconds": calculate_statistics(
            latency_measurements
        )
    }


# Benchmark repeated training and prediction for an iterative classifier.
def benchmark_iterative_classifier(
    name,
    config,
    data,
    trials=5,
    latency_samples=100,
    warmup_count=10
):
    if trials <= 0:
        raise ValueError("Trial count must be positive.")

    if len(data["X_eval"]) == 0:
        raise ValueError("Evaluation dataset is empty.")

    training_times = []
    prediction_times = []
    throughput_measurements = []
    accuracy_measurements = []
    individual_latency_results = []

    print(f"\nBenchmarking {name}...", flush=True)

    for trial in range(trials):
        print(
            f"\nTrial {trial + 1}/{trials}",
            flush=True
        )

        # Initialize a fresh model for every trial.
        model = initialize_classifier(name, config)

        # Measure training time.
        _, training_time = measure_execution(
            model.fit,
            data["X_train"],
            data["y_train"],
            data["X_val"],
            data["y_val"]
        )

        # Warm up the prediction function.
        for index in range(
            min(warmup_count, len(data["X_eval"]))
        ):
            model.predict(
                data["X_eval"][index:index + 1]
            )

        # Measure batch prediction time.
        predictions, prediction_time = measure_execution(
            model.predict,
            data["X_eval"]
        )

        predictions = np.asarray(
            predictions,
            dtype=np.int64
        )

        if predictions.shape != data["y_eval"].shape:
            raise ValueError("Prediction and label shapes do not match.")

        # Calculate prediction accuracy.
        accuracy = float(
            np.mean(predictions == data["y_eval"])
        )

        # Calculate prediction throughput.
        throughput = (
            len(data["X_eval"]) / prediction_time
        )

        # Benchmark individual prediction latency.
        latency_results = benchmark_individual_predictions(
            model.predict,
            data["X_eval"],
            sample_count=latency_samples,
            warmup_count=warmup_count
        )

        # Store measurements.
        training_times.append(training_time)
        prediction_times.append(prediction_time)
        throughput_measurements.append(throughput)
        accuracy_measurements.append(accuracy)
        individual_latency_results.append(latency_results)

        print(f"Training time: {training_time:.4f}s")
        print(f"Batch prediction time: {prediction_time:.6f}s")
        print(f"Throughput: {throughput:.2f} images/sec")
        print(f"Accuracy: {accuracy * 100:.2f}%")

    # Summarize individual latency across trials.
    mean_latencies = [
        result["latency_milliseconds"]["mean"]
        for result in individual_latency_results
    ]

    return {
        "model": name,
        "trial_count": trials,
        "evaluation_sample_count": len(data["X_eval"]),

        "training_time_seconds": calculate_statistics(
            training_times
        ),

        "batch_prediction_time_seconds": calculate_statistics(
            prediction_times
        ),

        "throughput_images_per_second": calculate_statistics(
            throughput_measurements
        ),

        "accuracy": calculate_statistics(
            accuracy_measurements
        ),

        "mean_individual_latency_milliseconds": calculate_statistics(
            mean_latencies
        ),

        "raw_measurements": {
            "training_time_seconds": training_times,
            "batch_prediction_time_seconds": prediction_times,
            "throughput_images_per_second": throughput_measurements,
            "accuracy": accuracy_measurements,
            "individual_latency_results": individual_latency_results
        }
    }


# Train a Naive Bayes classifier.
def train_naive_bayes(X_train, y_train):
    priors = calculate_priors(y_train)

    pixel_probs = calculate_pixel_probabilities(
        X_train,
        y_train
    )

    return priors, pixel_probs


# Generate Naive Bayes predictions for a batch of images.
def predict_naive_bayes_batch(
    X_eval,
    priors,
    pixel_probs
):
    return np.array(
        [
            nb_predict(image, priors, pixel_probs)
            for image in X_eval
        ],
        dtype=np.int64
    )


# Benchmark repeated Naive Bayes training and prediction.
def benchmark_naive_bayes(
    data,
    trials=5,
    latency_samples=100,
    warmup_count=10
):
    if trials <= 0:
        raise ValueError("Trial count must be positive.")

    if len(data["X_eval"]) == 0:
        raise ValueError("Evaluation dataset is empty.")

    training_times = []
    prediction_times = []
    throughput_measurements = []
    accuracy_measurements = []
    individual_latency_results = []

    print("\nBenchmarking Naive Bayes...", flush=True)

    for trial in range(trials):
        print(
            f"\nTrial {trial + 1}/{trials}",
            flush=True
        )

        # Measure training time.
        trained_parameters, training_time = measure_execution(
            train_naive_bayes,
            data["X_train"],
            data["y_train"]
        )

        priors, pixel_probs = trained_parameters

        # Create a prediction function using the trained parameters.
        def predict_function(images):
            return predict_naive_bayes_batch(
                images,
                priors,
                pixel_probs
            )

        # Warm up the prediction function.
        for index in range(
            min(warmup_count, len(data["X_eval"]))
        ):
            predict_function(
                data["X_eval"][index:index + 1]
            )

        # Measure batch prediction time.
        predictions, prediction_time = measure_execution(
            predict_function,
            data["X_eval"]
        )

        if predictions.shape != data["y_eval"].shape:
            raise ValueError("Prediction and label shapes do not match.")

        # Calculate accuracy.
        accuracy = float(
            np.mean(predictions == data["y_eval"])
        )

        # Calculate throughput.
        throughput = (
            len(data["X_eval"]) / prediction_time
        )

        # Measure individual prediction latency.
        latency_results = benchmark_individual_predictions(
            predict_function,
            data["X_eval"],
            sample_count=latency_samples,
            warmup_count=warmup_count
        )

        # Store measurements.
        training_times.append(training_time)
        prediction_times.append(prediction_time)
        throughput_measurements.append(throughput)
        accuracy_measurements.append(accuracy)
        individual_latency_results.append(latency_results)

        print(f"Training time: {training_time:.4f}s")
        print(f"Batch prediction time: {prediction_time:.6f}s")
        print(f"Throughput: {throughput:.2f} images/sec")
        print(f"Accuracy: {accuracy * 100:.2f}%")

    mean_latencies = [
        result["latency_milliseconds"]["mean"]
        for result in individual_latency_results
    ]

    return {
        "model": "Naive_Bayes",
        "trial_count": trials,
        "evaluation_sample_count": len(data["X_eval"]),

        "training_time_seconds": calculate_statistics(
            training_times
        ),

        "batch_prediction_time_seconds": calculate_statistics(
            prediction_times
        ),

        "throughput_images_per_second": calculate_statistics(
            throughput_measurements
        ),

        "accuracy": calculate_statistics(
            accuracy_measurements
        ),

        "mean_individual_latency_milliseconds": calculate_statistics(
            mean_latencies
        ),

        "raw_measurements": {
            "training_time_seconds": training_times,
            "batch_prediction_time_seconds": prediction_times,
            "throughput_images_per_second": throughput_measurements,
            "accuracy": accuracy_measurements,
            "individual_latency_results": individual_latency_results
        }
    }


# Generate predictions using the existing batched KNN implementation.
def predict_knn_batch(
    X_train,
    y_train,
    images,
    k,
    batch_size
):
    # Placeholder labels are required by the evaluation function.
    placeholder_labels = np.full(
        len(images),
        -1,
        dtype=np.int64
    )

    _, predictions = evaluate_knn_batched(
        X_train,
        y_train,
        images,
        placeholder_labels,
        k_values=(k,),
        batch_size=batch_size,
        verbose=False
    )

    return predictions[k]


# Benchmark KNN independently for a specified value of k.
def benchmark_knn(
    data,
    k,
    batch_size=32,
    trials=5,
    latency_samples=100,
    warmup_count=10
):
    if trials <= 0:
        raise ValueError("Trial count must be positive.")

    if len(data["X_eval"]) == 0:
        raise ValueError("Evaluation dataset is empty.")

    if not 1 <= k <= len(data["X_train"]):
        raise ValueError("Invalid number of neighbors.")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    training_times = []
    prediction_times = []
    throughput_measurements = []
    accuracy_measurements = []
    individual_latency_results = []

    model_name = f"KNN_k{k}"

    print(f"\nBenchmarking {model_name}...", flush=True)

    for trial in range(trials):
        print(
            f"\nTrial {trial + 1}/{trials}",
            flush=True
        )

        # KNN does not perform conventional model training.
        training_time = 0.0

        # Create a prediction function for the selected k.
        def predict_function(images):
            return predict_knn_batch(
                data["X_train"],
                data["y_train"],
                images,
                k=k,
                batch_size=batch_size
            )

        # Warm up the prediction function.
        for index in range(
            min(warmup_count, len(data["X_eval"]))
        ):
            predict_function(
                data["X_eval"][index:index + 1]
            )

        # Measure batch prediction time.
        predictions, prediction_time = measure_execution(
            predict_function,
            data["X_eval"]
        )

        if predictions.shape != data["y_eval"].shape:
            raise ValueError(
                "Prediction and label shapes do not match."
            )

        # Calculate classification accuracy.
        accuracy = float(
            np.mean(predictions == data["y_eval"])
        )

        # Calculate prediction throughput.
        throughput = (
            len(data["X_eval"]) / prediction_time
        )

        # Measure individual prediction latency.
        latency_results = benchmark_individual_predictions(
            predict_function,
            data["X_eval"],
            sample_count=latency_samples,
            warmup_count=warmup_count
        )

        # Store measurements.
        training_times.append(training_time)
        prediction_times.append(prediction_time)
        throughput_measurements.append(throughput)
        accuracy_measurements.append(accuracy)
        individual_latency_results.append(latency_results)

        print(f"Training time: {training_time:.4f}s")
        print(f"Batch prediction time: {prediction_time:.6f}s")
        print(f"Throughput: {throughput:.2f} images/sec")
        print(f"Accuracy: {accuracy * 100:.2f}%")

    mean_latencies = [
        result["latency_milliseconds"]["mean"]
        for result in individual_latency_results
    ]

    return {
        "model": model_name,
        "k": k,
        "batch_size": batch_size,
        "trial_count": trials,
        "evaluation_sample_count": len(data["X_eval"]),

        "training_time_seconds": calculate_statistics(
            training_times
        ),

        "batch_prediction_time_seconds": calculate_statistics(
            prediction_times
        ),

        "throughput_images_per_second": calculate_statistics(
            throughput_measurements
        ),

        "accuracy": calculate_statistics(
            accuracy_measurements
        ),

        "mean_individual_latency_milliseconds": calculate_statistics(
            mean_latencies
        ),

        "raw_measurements": {
            "training_time_seconds": training_times,
            "batch_prediction_time_seconds": prediction_times,
            "throughput_images_per_second": throughput_measurements,
            "accuracy": accuracy_measurements,
            "individual_latency_results": individual_latency_results
        }
    }


# Run computational benchmarks for the selected classifiers.
def run_benchmarks(
    mode,
    profile,
    model="all",
    trials=5,
    latency_samples=100,
    warmup_count=10
):
    if mode not in ("quick", "development", "full"):
        raise ValueError("Invalid evaluation mode.")

    if profile not in ("baseline", "optimized"):
        raise ValueError("Invalid configuration profile.")

    valid_models = (
        "all",
        "knn",
        "naive_bayes",
        "linear",
        "mlp",
        "cnn"
    )

    if model not in valid_models:
        raise ValueError("Invalid model selection.")

    if trials <= 0:
        raise ValueError("Trial count must be positive.")

    if latency_samples <= 0:
        raise ValueError("Latency sample count must be positive.")

    if warmup_count < 0:
        raise ValueError("Warmup count cannot be negative.")

    # Retrieve the existing experimental configuration.
    config = get_config(mode, profile)

    # Prepare the dataset once for all selected classifiers.
    data = prepare_dataset(mode, config)

    # Record dataset integrity outside timed classifier operations.
    dataset_metadata = collect_dataset_metadata(data, config)

    results = {}

    print("\nCOMPUTATIONAL BENCHMARK")
    print("=" * 50)
    print("Mode:", mode)
    print("Configuration:", profile)
    print("Model selection:", model)
    print("Trials:", trials)
    print("Latency samples:", latency_samples)
    print("Warmup count:", warmup_count)

    # Benchmark each KNN configuration independently.
    if model in ("all", "knn"):
        for k in config["knn_k_values"]:
            set_random_seed(config["seed"])

            model_name = f"KNN_k{k}"

            results[model_name] = benchmark_knn(
                data,
                k=k,
                batch_size=config["knn_batch_size"],
                trials=trials,
                latency_samples=latency_samples,
                warmup_count=warmup_count
            )

    # Benchmark Naive Bayes.
    if model in ("all", "naive_bayes"):
        set_random_seed(config["seed"])

        results["Naive_Bayes"] = benchmark_naive_bayes(
            data,
            trials=trials,
            latency_samples=latency_samples,
            warmup_count=warmup_count
        )

    # Benchmark the iterative classifiers.
    iterative_models = {
        "linear": "Linear",
        "mlp": "MLP",
        "cnn": "CNN"
    }

    for model_key, model_name in iterative_models.items():
        if model in ("all", model_key):
            set_random_seed(config["seed"])

            results[model_name] = benchmark_iterative_classifier(
                model_name,
                config,
                data,
                trials=trials,
                latency_samples=latency_samples,
                warmup_count=warmup_count
            )

    # Assemble the complete benchmark results.
    return {
        "mode": mode,
        "configuration": profile,
        "hyperparameters": config.copy(),
        "model_selection": model,
        "trial_count": trials,
        "latency_samples": latency_samples,
        "warmup_count": warmup_count,

        "dataset": dataset_metadata,

        "environment": collect_environment(),

        "results": results
    }


# Create a unique directory for each benchmark experiment.
def create_benchmark_output_directory(benchmark_results):
    project_root = Path(__file__).resolve().parent.parent

    experiment_directory = (
        project_root
        / "results"
        / "benchmarks"
        / benchmark_results["mode"]
        / benchmark_results["configuration"]
        / benchmark_results["model_selection"]
    )

    experiment_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    # Find the next available experiment identifier.
    run_number = 1

    while True:
        run_id = f"run_{run_number:04d}"

        output_directory = (
            experiment_directory / run_id
        )

        try:
            output_directory.mkdir(exist_ok=False)
            break

        except FileExistsError:
            run_number += 1

    # Record the experiment identifier in the results.
    benchmark_results["run_id"] = run_id

    print("Experiment identifier:", run_id)

    return output_directory


# Save complete computational benchmark results as JSON.
def save_benchmark_json(
    benchmark_results,
    output_directory
):
    output_path = (
        output_directory / "benchmark_results.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            benchmark_results,
            file,
            indent=4,
            allow_nan=False
        )

    print(
        "JSON report saved:",
        output_path.name
    )

    return output_path


# Save summarized computational benchmark results as CSV.
def save_benchmark_csv(
    benchmark_results,
    output_directory
):
    output_path = (
        output_directory / "benchmark_summary.csv"
    )

    rows = []

    # Map benchmark result keys to CSV column prefixes.
    metric_fields = {
        "training_time_seconds": "training_time_seconds",
        "batch_prediction_time_seconds": "batch_prediction_time_seconds",
        "throughput_images_per_second": "throughput_images_per_second",
        "mean_individual_latency_milliseconds": "individual_latency_ms"
    }

    statistic_fields = (
        "mean",
        "median",
        "standard_deviation",
        "minimum",
        "maximum"
    )

    dataset = benchmark_results["dataset"]

    for model_name, result in benchmark_results["results"].items():

        row = {
            "run_id": benchmark_results["run_id"],
            "mode": benchmark_results["mode"],
            "configuration": benchmark_results["configuration"],
            "model": model_name,
            "training_samples": dataset["training_samples"],
            "validation_samples": dataset["validation_samples"],
            "evaluation_samples": dataset["evaluation_samples"],
            "evaluation_split": dataset["evaluation_split"],
            "trial_count": result["trial_count"],
            "latency_samples": benchmark_results["latency_samples"],
            "warmup_count": benchmark_results["warmup_count"],
            "accuracy_mean_percent": (
                result["accuracy"]["mean"] * 100
            ),
            "accuracy_std_percentage_points": (
                result["accuracy"]["standard_deviation"] * 100
                if result["accuracy"]["standard_deviation"] is not None
                else None
            )
        }

        # Add descriptive statistics for each computational metric.
        for result_key, column_prefix in metric_fields.items():

            for statistic in statistic_fields:

                column_name = (
                    f"{column_prefix}_{statistic}"
                )

                row[column_name] = (
                    result[result_key][statistic]
                )

        rows.append(row)

    if not rows:
        raise ValueError("No benchmark results available.")

    # Write one row per classifier.
    with output_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print(
        "CSV report saved:",
        output_path.name
    )

    return output_path


# Save a human-readable computational benchmark report.
def save_benchmark_text(
    benchmark_results,
    output_directory
):
    output_path = (
        output_directory / "benchmark_summary.txt"
    )

    dataset = benchmark_results["dataset"]
    environment = benchmark_results["environment"]
    results = benchmark_results["results"]

    lines = []

    # Report heading.
    lines.append("=" * 100)
    lines.append("MNIST COMPUTATIONAL BENCHMARK REPORT")
    lines.append("=" * 100)

    # Experimental settings.
    lines.append("\nEXPERIMENTAL CONFIGURATION")
    lines.append("-" * 60)

    lines.append(
        f"Experiment identifier: {benchmark_results['run_id']}"
    )

    lines.append(
        f"Evaluation mode: {benchmark_results['mode']}"
    )
    lines.append(
        f"Configuration: {benchmark_results['configuration']}"
    )
    lines.append(
        f"Model selection: {benchmark_results['model_selection']}"
    )
    lines.append(
        f"Trials per classifier: {benchmark_results['trial_count']}"
    )
    lines.append(
        f"Latency samples per trial: {benchmark_results['latency_samples']}"
    )
    lines.append(
        f"Warmup predictions: {benchmark_results['warmup_count']}"
    )

    # Document the exact experimental hyperparameters.
    hyperparameters = benchmark_results["hyperparameters"]

    lines.append("\nEXPERIMENTAL HYPERPARAMETERS")
    lines.append("-" * 60)

    lines.append(
        f"Random seed: {hyperparameters['seed']}"
    )

    lines.append("\nK-Nearest Neighbors")

    lines.append(
        f"  Neighbor values: "
        f"{hyperparameters['knn_k_values']}"
    )

    lines.append(
        f"  Batch size: "
        f"{hyperparameters['knn_batch_size']}"
    )

    lines.append("\nLinear Classifier")

    lines.append(
        f"  Training epochs: "
        f"{hyperparameters['linear_epochs']}"
    )

    lines.append(
        f"  Learning rate: "
        f"{hyperparameters['linear_learning_rate']}"
    )

    lines.append("\nMultilayer Perceptron (MLP)")

    lines.append(
        f"  Training epochs: "
        f"{hyperparameters['mlp_epochs']}"
    )

    lines.append(
        f"  Learning rate: "
        f"{hyperparameters['mlp_learning_rate']}"
    )

    lines.append(
        f"  Batch size: "
        f"{hyperparameters['mlp_batch_size']}"
    )

    lines.append("\nConvolutional Neural Network (CNN)")

    lines.append(
        f"  Training epochs: "
        f"{hyperparameters['cnn_epochs']}"
    )

    lines.append(
        f"  Learning rate: "
        f"{hyperparameters['cnn_learning_rate']}"
    )

    lines.append(
        f"  Batch size: "
        f"{hyperparameters['cnn_batch_size']}"
    )

    # Dataset information.
    lines.append("\nDATASET INFORMATION")
    lines.append("-" * 60)

    lines.append(
        f"Training samples: {dataset['training_samples']:,}"
    )
    lines.append(
        f"Validation samples: {dataset['validation_samples']:,}"
    )
    lines.append(
        f"Evaluation samples: {dataset['evaluation_samples']:,}"
    )
    lines.append(
        f"Evaluation split: {dataset['evaluation_split']}"
    )

    # Privacy-conscious computational environment.
    lines.append("\nCOMPUTATIONAL ENVIRONMENT")
    lines.append("-" * 60)

    lines.append(
        f"Requested thread limit: "
        f"{benchmark_results['requested_thread_limit']}"
    )

    lines.append(
        f"Operating system: {environment['operating_system']}"
    )
    lines.append(
        f"Execution device: {environment['device']}"
    )
    lines.append(
        f"Python version: {environment['python_version']}"
    )
    lines.append(
        f"NumPy version: {environment['numpy_version']}"
    )
    lines.append(
        f"PyTorch version: {environment['pytorch_version']}"
    )
    lines.append(
        f"Torchvision version: {environment['torchvision_version']}"
    )
    lines.append(
        f"Scikit-learn version: {environment['scikit_learn_version']}"
    )
    lines.append(
        f"PyTorch intra-op threads: "
        f"{environment['pytorch_intra_op_threads']}"
    )
    lines.append(
        f"PyTorch inter-op threads: "
        f"{environment['pytorch_inter_op_threads']}"
    )

    # Overall classifier comparison.
    lines.append("\nCLASSIFIER PERFORMANCE COMPARISON")
    lines.append("-" * 100)

    lines.append(
        f"{'Model':<15}"
        f"{'Accuracy':>12}"
        f"{'Training (s)':>16}"
        f"{'Batch (s)':>14}"
        f"{'Images/sec':>18}"
        f"{'Latency (ms)':>18}"
    )

    lines.append("-" * 100)

    for model_name, result in results.items():

        accuracy = result["accuracy"]["mean"] * 100

        training = (
            result["training_time_seconds"]["mean"]
        )

        prediction = (
            result["batch_prediction_time_seconds"]["mean"]
        )

        throughput = (
            result["throughput_images_per_second"]["mean"]
        )

        latency = (
            result["mean_individual_latency_milliseconds"]["mean"]
        )

        lines.append(
            f"{model_name:<15}"
            f"{accuracy:>11.2f}%"
            f"{training:>16.6f}"
            f"{prediction:>14.6f}"
            f"{throughput:>18,.2f}"
            f"{latency:>18.6f}"
        )

    # Detailed statistical measurements.
    lines.append("\nDETAILED BENCHMARK STATISTICS")
    lines.append("=" * 100)

    metric_fields = {
        "accuracy": "Accuracy (%)",
        "training_time_seconds": "Training time (seconds)",
        "batch_prediction_time_seconds": "Batch prediction time (seconds)",
        "throughput_images_per_second": "Throughput (images/second)",
        "mean_individual_latency_milliseconds": (
            "Per-trial mean individual latency (milliseconds)"
        )
    }

    for model_name, result in results.items():

        lines.append(f"\n{model_name}")
        lines.append("-" * 60)

        for metric_key, metric_name in metric_fields.items():

            statistics_data = result[metric_key]

            scale = 100 if metric_key == "accuracy" else 1

            lines.append(f"\n{metric_name}")

            for statistic in (
                "mean",
                "median",
                "standard_deviation",
                "minimum",
                "maximum"
            ):

                value = statistics_data[statistic]

                label = statistic.replace("_", " ").title()

                if value is None:
                    lines.append(f"  {label}: N/A")
                else:
                    lines.append(
                        f"  {label}: {value * scale:,.6f}"
                    )

    # Explain the experimental methodology.
    lines.append("\nMETHODOLOGICAL NOTES")
    lines.append("-" * 60)

    lines.append(
        "1. All classifiers use the same evaluation dataset "
        "within each experiment."
    )
    lines.append(
        "2. Timing measurements are collected using "
        "time.perf_counter()."
    )
    lines.append(
        "3. Standard deviations use sample standard deviation."
    )
    lines.append(
        "4. KNN has no separate training phase in this benchmark."
    )
    lines.append(
        "5. KNN prediction timing includes training-data preparation."
    )
    lines.append(
        "6. Throughput represents batch prediction performance."
    )
    lines.append(
        "7. Individual latency statistics summarize per-trial "
        "mean prediction latencies."
    )
    lines.append(
        "8. Iterative classifier training times include "
        "validation performed during training."
    )
    lines.append(
        "9. Runtime measurements may vary due to system "
        "activity and computational conditions."
    )
    lines.append(
        "10. Thread settings do not guarantee identical thread "
        "limits across all underlying libraries."
    )
    lines.append(
        "11. Hardware-identifying information is intentionally "
        "excluded for privacy."
    )
    lines.append(
        "12. Repeated accuracy measurements on the same dataset "
        "are not independent estimates of generalization."
    )

    lines.append("\n" + "=" * 100)
    lines.append("END OF BENCHMARK REPORT")
    lines.append("=" * 100)

    # Write the complete text report.
    output_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    print(
        "Text report saved:",
        output_path.name
    )

    return output_path


# Generate a reusable benchmark metric comparison chart.
def plot_benchmark_metric(
    benchmark_results,
    figures_directory,
    metric_key,
    title,
    ylabel,
    filename,
    scale=1,
    logarithmic=False,
    value_format=".4f"
):
    results = benchmark_results["results"]

    model_names = list(results.keys())

    means = [
        results[name][metric_key]["mean"] * scale
        for name in model_names
    ]

    deviations = [
        (
            results[name][metric_key]["standard_deviation"] * scale
            if results[name][metric_key]["standard_deviation"] is not None
            else 0
        )
        for name in model_names
    ]

    positions = np.arange(len(model_names))

    # Create the comparison figure.
    fig, ax = plt.subplots(figsize=(12, 7))

    bars = ax.bar(
        positions,
        means,
        yerr=deviations,
        capsize=5,
        alpha=0.85
    )

    # Use a logarithmic scale only when all values are positive.
    use_log_scale = (
        logarithmic
        and all(value > 0 for value in means)
        and all(
            mean - deviation > 0
            for mean, deviation in zip(means, deviations)
        )
    )

    if use_log_scale:
        ax.set_yscale("log")

    # Add numerical labels above each bar.
    for bar, mean, deviation in zip(
        bars,
        means,
        deviations
    ):
        ax.annotate(
            format(mean, value_format),
            xy=(
                bar.get_x() + bar.get_width() / 2,
                mean + deviation
            ),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9
        )

    # Add experiment information.
    mode = benchmark_results["mode"].capitalize()
    profile = benchmark_results["configuration"].capitalize()
    trials = benchmark_results["trial_count"]

    ax.set_title(
        f"{title}\n"
        f"{mode} Mode | {profile} Configuration | "
        f"{trials} Trials",
        fontsize=14
    )

    ax.set_xlabel("Classifier")
    ax.set_ylabel(ylabel)

    ax.set_xticks(positions)
    ax.set_xticklabels(
        model_names,
        rotation=25,
        ha="right"
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    if not use_log_scale:
        ax.set_ylim(bottom=0)

    ax.margins(y=0.20)

    fig.text(
        0.5,
        0.02,
        (
            "Bars represent trial means. "
            "Error bars represent one sample standard deviation."
            if trials > 1
            else "Bars represent single-trial measurements."
        ),
        ha="center",
        fontsize=9
    )

    fig.tight_layout(
        rect=(0, 0.05, 1, 1)
    )

    output_path = figures_directory / filename

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Figure saved:", output_path.name)

    return output_path


# Visualize the trade-off between accuracy and prediction latency.
def plot_accuracy_vs_latency(
    benchmark_results,
    figures_directory
):
    results = benchmark_results["results"]

    fig, ax = plt.subplots(figsize=(12, 8))

    latency_values = []
    latency_deviations = []

    for model_name, result in results.items():

        # Retrieve mean accuracy and latency.
        accuracy = result["accuracy"]["mean"] * 100

        latency = (
            result["mean_individual_latency_milliseconds"]["mean"]
        )

        # Retrieve variability across benchmark trials.
        accuracy_std = (
            result["accuracy"]["standard_deviation"]
        )

        latency_std = (
            result["mean_individual_latency_milliseconds"]
            ["standard_deviation"]
        )

        accuracy_std = (
            accuracy_std * 100
            if accuracy_std is not None
            else 0
        )

        latency_std = (
            latency_std
            if latency_std is not None
            else 0
        )

        latency_values.append(latency)
        latency_deviations.append(latency_std)

        # Plot each classifier with its error bars.
        ax.errorbar(
            latency,
            accuracy,
            xerr=latency_std,
            yerr=accuracy_std,
            fmt="o",
            markersize=9,
            capsize=5,
            alpha=0.85,
            label=model_name
        )

                # Assign separate annotation positions to nearby classifiers.
        annotation_offsets = {
            "KNN_k1": (18, 20),
            "KNN_k3": (18, 0),
            "KNN_k5": (18, -20)
        }

        offset = annotation_offsets.get(
            model_name,
            (8, 8)
        )

        # Label each classifier without overlapping KNN annotations.
        ax.annotate(
            model_name,
            xy=(latency, accuracy),
            xytext=offset,
            textcoords="offset points",
            fontsize=9,
            arrowprops=(
                {
                    "arrowstyle": "-",
                    "alpha": 0.5,
                    "linewidth": 0.8
                }
                if model_name in annotation_offsets
                else None
            )
        )

    # Use logarithmic scaling when all latency values
    # and their lower error bounds are positive.
    if all(
        mean - deviation > 0
        for mean, deviation in zip(
            latency_values,
            latency_deviations
        )
    ):
        ax.set_xscale("log")

    # Add experimental configuration information.
    mode = benchmark_results["mode"].capitalize()
    profile = benchmark_results["configuration"].capitalize()
    trials = benchmark_results["trial_count"]

    ax.set_title(
        "Classification Accuracy vs. Prediction Latency\n"
        f"{mode} Mode | {profile} Configuration | "
        f"{trials} Trials",
        fontsize=14
    )

    ax.set_xlabel(
        "Mean Individual Prediction Latency (ms)"
    )

    ax.set_ylabel(
        "Mean Classification Accuracy (%)"
    )

    ax.set_ylim(0, 105)

    ax.grid(
        True,
        which="both",
        linestyle="--",
        alpha=0.3
    )

    ax.legend(
        loc="best",
        title="Classifier"
    )

    ax.margins(x=0.25)

    fig.text(
        0.5,
        0.02,
        (
            "Higher accuracy and lower latency are preferable. "
            "Error bars represent one sample standard deviation."
            if trials > 1
            else
            "Higher accuracy and lower latency are preferable. "
            "Points represent single-trial measurements."
        ),
        ha="center",
        fontsize=9
    )

    fig.tight_layout(
        rect=(0, 0.05, 1, 1)
    )

    output_path = (
        figures_directory / "accuracy_vs_latency.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Figure saved:", output_path.name)

    return output_path


# Generate computational benchmark comparison figures.
def generate_benchmark_figures(
    benchmark_results,
    output_directory
):
    figures_directory = output_directory / "figures"

    figures_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    # Accuracy comparison.
    plot_benchmark_metric(
        benchmark_results,
        figures_directory,
        metric_key="accuracy",
        title="Classifier Accuracy Comparison",
        ylabel="Accuracy (%)",
        filename="accuracy_comparison.png",
        scale=100,
        value_format=".2f"
    )

    # Training time comparison.
    plot_benchmark_metric(
        benchmark_results,
        figures_directory,
        metric_key="training_time_seconds",
        title="Classifier Training Time Comparison",
        ylabel="Training Time (seconds)",
        filename="training_time_comparison.png",
        value_format=".6f"
    )

    # Batch prediction time comparison.
    plot_benchmark_metric(
        benchmark_results,
        figures_directory,
        metric_key="batch_prediction_time_seconds",
        title="Batch Prediction Time Comparison",
        ylabel="Prediction Time (seconds)",
        filename="batch_prediction_time_comparison.png",
        logarithmic=True,
        value_format=".6f"
    )

    # Throughput comparison.
    plot_benchmark_metric(
        benchmark_results,
        figures_directory,
        metric_key="throughput_images_per_second",
        title="Classifier Throughput Comparison",
        ylabel="Images per Second",
        filename="throughput_comparison.png",
        logarithmic=True,
        value_format=",.2f"
    )

    # Individual prediction latency comparison.
    plot_benchmark_metric(
        benchmark_results,
        figures_directory,
        metric_key="mean_individual_latency_milliseconds",
        title="Individual Prediction Latency Comparison",
        ylabel="Prediction Latency (milliseconds)",
        filename="individual_latency_comparison.png",
        logarithmic=True,
        value_format=".6f"
    )

    # Accuracy versus prediction latency.
    plot_accuracy_vs_latency(
        benchmark_results,
        figures_directory
    )

    return figures_directory


# Parse command-line benchmarking arguments.
def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark the computational performance "
            "of MNIST digit classifiers."
        )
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
        "--config",
        choices=["baseline", "optimized"],
        default="baseline",
        help="Classifier configuration (default: baseline)."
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
        help="Classifier selection (default: all)."
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=5,
        help="Number of repeated benchmark trials (default: 5)."
    )

    parser.add_argument(
        "--latency-samples",
        type=int,
        default=100,
        help="Individual latency samples per trial (default: 100)."
    )

    parser.add_argument(
        "--warmup-count",
        type=int,
        default=10,
        help="Number of prediction warmups (default: 10)."
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=6,
        help="Requested computational thread limit (default: 6)."
    )

    args = parser.parse_args()

    # Validate numerical arguments.
    if args.trials <= 0:
        parser.error("--trials must be positive.")

    if args.latency_samples <= 0:
        parser.error("--latency-samples must be positive.")

    if args.warmup_count < 0:
        parser.error("--warmup-count cannot be negative.")

    if args.threads <= 0:
        parser.error("--threads must be positive.")

    return args


# Main computational benchmarking entry point.
def main():
    args = parse_arguments()

    print("\nMNIST COMPUTATIONAL BENCHMARKING")
    print("=" * 50)
    print("Requested thread limit:", args.threads)

    # Apply computational thread settings.
    limiter = configure_threads(args.threads)

    try:
        benchmark_results = run_benchmarks(
            mode=args.mode,
            profile=args.config,
            model=args.model,
            trials=args.trials,
            latency_samples=args.latency_samples,
            warmup_count=args.warmup_count
        )

        # Preserve the requested computational thread limit.
        benchmark_results["requested_thread_limit"] = args.threads

        print("\nBENCHMARK SUMMARY")
        print("=" * 50)

        for name, result in benchmark_results["results"].items():
            accuracy = result["accuracy"]["mean"]

            training_time = (
                result["training_time_seconds"]["mean"]
            )

            prediction_time = (
                result["batch_prediction_time_seconds"]["mean"]
            )

            latency = (
                result["mean_individual_latency_milliseconds"]["mean"]
            )

            throughput = (
                result["throughput_images_per_second"]["mean"]
            )

            print(f"\n{name}")
            print("-" * 40)
            print(f"Mean accuracy: {accuracy * 100:.2f}%")
            print(f"Mean training time: {training_time:.6f}s")
            print(f"Mean batch prediction time: {prediction_time:.6f}s")
            print(f"Mean individual latency: {latency:.6f}ms")
            print(f"Mean throughput: {throughput:.2f} images/sec")

        # Create the benchmark report directory.
        output_directory = create_benchmark_output_directory(
            benchmark_results
        )

        # Save the complete benchmark results.
        print("\nGENERATING BENCHMARK REPORTS")
        print("=" * 50)

        save_benchmark_json(
            benchmark_results,
            output_directory
        )

        save_benchmark_csv(
            benchmark_results,
            output_directory
        )

        save_benchmark_text(
            benchmark_results,
            output_directory
        )

        # Generate computational benchmark visualizations.
        print("\nGENERATING BENCHMARK FIGURES")
        print("=" * 50)

        generate_benchmark_figures(
            benchmark_results,
            output_directory
        )

        print("\nBenchmark completed successfully!")

    finally:
        # Restore the previous BLAS threadpool limits.
        limiter.restore_original_limits()


if __name__ == "__main__":
    main()