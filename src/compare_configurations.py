import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


# ============================================================
# Project configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL_ORDER = [
    "KNN_k1",
    "KNN_k3",
    "KNN_k5",
    "Naive_Bayes",
    "Linear",
    "MLP",
    "CNN",
]

MODEL_LABELS = [
    "KNN (k=1)",
    "KNN (k=3)",
    "KNN (k=5)",
    "Naive Bayes",
    "Linear",
    "MLP",
    "CNN",
]

BASELINE_COLOR = "#4C78A8"
OPTIMIZED_COLOR = "#59A14F"


# ============================================================
# Load evaluation artifacts
# ============================================================

def load_evaluation(directory):
    report_path = directory / "evaluation_results.json"
    labels_path = directory / "actual_labels.npy"

    if not report_path.exists():
        raise FileNotFoundError(report_path)

    if not labels_path.exists():
        raise FileNotFoundError(labels_path)

    with open(report_path, "r", encoding="utf-8") as file:
        report = json.load(file)

    actual_labels = np.load(labels_path, allow_pickle=False)

    predictions = {}

    for model in MODEL_ORDER:
        prediction_path = directory / f"{model}_predictions.npy"

        if not prediction_path.exists():
            raise FileNotFoundError(prediction_path)

        predictions[model] = np.load(
            prediction_path,
            allow_pickle=False,
        )

        if predictions[model].shape != actual_labels.shape:
            raise ValueError(
                f"Prediction shape mismatch for {model}"
            )

    return report, actual_labels, predictions


# ============================================================
# Extract timing information
# ============================================================

def find_model_record(data, model_name):
    if isinstance(data, dict):
        if model_name in data:
            record = data[model_name]

            if isinstance(record, dict):
                return record

        for key in ("model", "model_name", "name"):
            if data.get(key) == model_name:
                return data

        for value in data.values():
            result = find_model_record(value, model_name)

            if result is not None:
                return result

    elif isinstance(data, list):
        for item in data:
            result = find_model_record(item, model_name)

            if result is not None:
                return result

    return None


def find_numeric_value(data, possible_keys):
    if not isinstance(data, dict):
        return None

    for key in possible_keys:
        if key in data:
            value = data[key]

            if isinstance(value, (int, float)):
                return float(value)

    for value in data.values():
        if isinstance(value, dict):
            result = find_numeric_value(value, possible_keys)

            if result is not None:
                return result

    return None


def extract_timing(report, model_name):
    record = find_model_record(report, model_name)

    if record is None:
        raise ValueError(
            f"Could not locate report entry for {model_name}"
        )

    training_time = find_numeric_value(
        record,
        (
            "training_time",
            "train_time",
            "training_seconds",
            "train_seconds",
            "training_time_seconds",
            "train_time_seconds",
            "fit_time",
            "fit_time_seconds",
        ),
    )

    prediction_time = find_numeric_value(
        record,
        (
            "prediction_time",
            "predict_time",
            "prediction_seconds",
            "predict_seconds",
            "prediction_time_seconds",
            "predict_time_seconds",
            "inference_time",
            "inference_time_seconds",
        ),
    )

    if training_time is None and model_name.startswith("KNN"):
        training_time = 0.0

    if training_time is None or prediction_time is None:
        raise ValueError(
            f"Could not extract timing information for "
            f"{model_name}. Available fields: {list(record.keys())}"
        )

    return training_time, prediction_time


# ============================================================
# Calculate classification metrics
# ============================================================

def calculate_metrics(actual, predicted):
    labels = list(range(10))

    return {
        "accuracy": accuracy_score(actual, predicted) * 100,
        "precision": precision_score(
            actual,
            predicted,
            labels=labels,
            average="macro",
            zero_division=0,
        ) * 100,
        "recall": recall_score(
            actual,
            predicted,
            labels=labels,
            average="macro",
            zero_division=0,
        ) * 100,
        "f1_score": f1_score(
            actual,
            predicted,
            labels=labels,
            average="macro",
            zero_division=0,
        ) * 100,
        "correct_predictions": int(
            np.sum(actual == predicted)
        ),
        "incorrect_predictions": int(
            np.sum(actual != predicted)
        ),
    }


# ============================================================
# Compare baseline and optimized configurations
# ============================================================

def compare_evaluations(
    baseline_report,
    optimized_report,
    actual_labels,
    baseline_predictions,
    optimized_predictions,
):
    comparison = []

    for model in MODEL_ORDER:
        baseline = calculate_metrics(
            actual_labels,
            baseline_predictions[model],
        )

        optimized = calculate_metrics(
            actual_labels,
            optimized_predictions[model],
        )

        baseline_train, baseline_predict = extract_timing(
            baseline_report,
            model,
        )

        optimized_train, optimized_predict = extract_timing(
            optimized_report,
            model,
        )

        baseline["training_time"] = baseline_train
        baseline["prediction_time"] = baseline_predict

        optimized["training_time"] = optimized_train
        optimized["prediction_time"] = optimized_predict

        accuracy_improvement = (
            optimized["accuracy"] - baseline["accuracy"]
        )

        errors_removed = (
            baseline["incorrect_predictions"]
            - optimized["incorrect_predictions"]
        )

        if baseline["incorrect_predictions"] > 0:
            error_reduction = (
                errors_removed
                / baseline["incorrect_predictions"]
            ) * 100
        else:
            error_reduction = None

        comparison.append({
            "model": model,
            "baseline": baseline,
            "optimized": optimized,
            "accuracy_improvement": accuracy_improvement,
            "errors_removed": errors_removed,
            "error_reduction": error_reduction,
        })

    return comparison


# ============================================================
# Grouped comparison charts
# ============================================================

def plot_metric_comparison(
    comparison,
    metric,
    title,
    ylabel,
    output_path,
    percentage=False,
):
    baseline_values = [
        item["baseline"][metric]
        for item in comparison
    ]

    optimized_values = [
        item["optimized"][metric]
        for item in comparison
    ]

    positions = np.arange(len(MODEL_ORDER))
    width = 0.36

    fig, ax = plt.subplots(figsize=(12, 6))

    baseline_bars = ax.bar(
        positions - width / 2,
        baseline_values,
        width,
        label="Baseline",
        color=BASELINE_COLOR,
    )

    optimized_bars = ax.bar(
        positions + width / 2,
        optimized_values,
        width,
        label="Optimized",
        color=OPTIMIZED_COLOR,
    )

    ax.set_title(title, fontsize=15)
    ax.set_ylabel(ylabel)
    ax.set_xticks(positions)
    ax.set_xticklabels(MODEL_LABELS, rotation=20)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    if percentage:
        ax.set_ylim(0, 110)
        label_format = "%.1f"
    else:
        maximum = max(baseline_values + optimized_values)
        ax.set_ylim(0, maximum * 1.2 if maximum > 0 else 1)
        label_format = "%.4f"

    ax.bar_label(
        baseline_bars,
        fmt=label_format,
        padding=3,
        fontsize=8,
    )

    ax.bar_label(
        optimized_bars,
        fmt=label_format,
        padding=3,
        fontsize=8,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Improvement charts
# ============================================================

def plot_improvement(
    comparison,
    metric,
    title,
    ylabel,
    output_path,
):
    values = [
        item[metric]
        if item[metric] is not None
        else np.nan
        for item in comparison
    ]

    colors = [
        "#59A14F" if value > 0
        else "#E15759" if value < 0
        else "#BAB0AC"
        for value in values
    ]

    fig, ax = plt.subplots(figsize=(12, 6))

    bars = ax.bar(
        MODEL_LABELS,
        values,
        color=colors,
    )

    ax.set_title(title, fontsize=15)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=20)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.margins(y=0.15)

    labels = [
        f"{value:+.2f}" if np.isfinite(value)
        else "N/A"
        for value in values
    ]

    ax.bar_label(
        bars,
        labels=labels,
        padding=4,
        fontsize=10,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Generate all comparison figures
# ============================================================

def generate_figures(comparison, figures_dir):
    figures_dir.mkdir(parents=True, exist_ok=True)

    metric_configurations = [
        (
            "accuracy",
            "Baseline vs. Optimized Accuracy",
            "Accuracy (%)",
            "accuracy_comparison.png",
            True,
        ),
        (
            "precision",
            "Baseline vs. Optimized Macro Precision",
            "Macro Precision (%)",
            "precision_comparison.png",
            True,
        ),
        (
            "recall",
            "Baseline vs. Optimized Macro Recall",
            "Macro Recall (%)",
            "recall_comparison.png",
            True,
        ),
        (
            "f1_score",
            "Baseline vs. Optimized Macro F1-score",
            "Macro F1-score (%)",
            "f1_score_comparison.png",
            True,
        ),
        (
            "training_time",
            "Baseline vs. Optimized Training Time",
            "Training Time (seconds)",
            "training_time_comparison.png",
            False,
        ),
        (
            "prediction_time",
            "Baseline vs. Optimized Prediction Time",
            "Prediction Time (seconds)",
            "prediction_time_comparison.png",
            False,
        ),
    ]

    for metric, title, ylabel, filename, percentage in (
        metric_configurations
    ):
        plot_metric_comparison(
            comparison,
            metric,
            title,
            ylabel,
            figures_dir / filename,
            percentage,
        )

    plot_improvement(
        comparison,
        "accuracy_improvement",
        "Accuracy Improvement After Optimization",
        "Accuracy Improvement (percentage points)",
        figures_dir / "accuracy_improvement.png",
    )

    plot_improvement(
        comparison,
        "error_reduction",
        "Classification Error Reduction",
        "Relative Error Reduction (%)",
        figures_dir / "error_reduction.png",
    )


# ============================================================
# Save JSON report
# ============================================================

def save_json_report(comparison, output_dir, mode, sample_count):
    report = {
        "mode": mode,
        "evaluation_samples": sample_count,
        "actual_labels_match": True,
        "notes": [
            "Classification metrics are expressed as percentages.",
            "Precision, recall, and F1-score use macro averaging.",
            "Accuracy improvement is measured in percentage points.",
            "Error reduction is relative to baseline errors.",
            "KNN prediction timings may represent shared computation.",
            "Timing measurements are preliminary single-run observations.",
            "Matching labels alone do not prove identical input images.",
        ],
        "comparison": comparison,
    }

    with open(
        output_dir / "comparison_results.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=4)


# ============================================================
# Save CSV report
# ============================================================

def save_csv_report(comparison, output_dir):
    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "training_time",
        "prediction_time",
        "correct_predictions",
        "incorrect_predictions",
    ]

    fieldnames = ["model"]

    for metric in metrics:
        fieldnames.append(f"baseline_{metric}")
        fieldnames.append(f"optimized_{metric}")

    fieldnames.extend([
        "accuracy_improvement",
        "errors_removed",
        "error_reduction",
    ])

    with open(
        output_dir / "comparison_results.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for item in comparison:
            row = {"model": item["model"]}

            for metric in metrics:
                row[f"baseline_{metric}"] = (
                    item["baseline"][metric]
                )

                row[f"optimized_{metric}"] = (
                    item["optimized"][metric]
                )

            row["accuracy_improvement"] = (
                item["accuracy_improvement"]
            )

            row["errors_removed"] = item["errors_removed"]
            row["error_reduction"] = item["error_reduction"]

            writer.writerow(row)


# ============================================================
# Generate human-readable report
# ============================================================

def create_text_report(comparison, mode, sample_count):
    lines = [
        "=" * 88,
        "BASELINE VS. OPTIMIZED CLASSIFIER COMPARISON",
        "=" * 88,
        "",
        f"Evaluation mode: {mode}",
        f"Evaluation samples: {sample_count}",
        "Actual labels match: Yes",
        "",
        "-" * 88,
        f"{'Model':<16}"
        f"{'Baseline':>12}"
        f"{'Optimized':>12}"
        f"{'Gain (pp)':>12}"
        f"{'Errors Removed':>18}"
        f"{'Error Red.':>18}",
        "-" * 88,
    ]

    for item in comparison:
        baseline_accuracy = item["baseline"]["accuracy"]
        optimized_accuracy = item["optimized"]["accuracy"]
        improvement = item["accuracy_improvement"]
        errors_removed = item["errors_removed"]
        reduction = item["error_reduction"]

        reduction_text = (
            f"{reduction:.2f}%"
            if reduction is not None
            else "N/A"
        )

        lines.append(
            f"{item['model']:<16}"
            f"{baseline_accuracy:>11.2f}%"
            f"{optimized_accuracy:>11.2f}%"
            f"{improvement:>+12.2f}"
            f"{errors_removed:>18}"
            f"{reduction_text:>18}"
        )

    best_baseline = max(
        comparison,
        key=lambda item: item["baseline"]["accuracy"],
    )

    best_optimized = max(
        comparison,
        key=lambda item: item["optimized"]["accuracy"],
    )

    largest_improvement = max(
        comparison,
        key=lambda item: item["accuracy_improvement"],
    )

    lines.extend([
        "-" * 88,
        "",
        "SUMMARY",
        "",
        f"Best baseline classifier: {best_baseline['model']}",
        f"Accuracy: {best_baseline['baseline']['accuracy']:.2f}%",
        "",
        f"Best optimized classifier: {best_optimized['model']}",
        f"Accuracy: {best_optimized['optimized']['accuracy']:.2f}%",
        "",
        f"Largest accuracy improvement: "
        f"{largest_improvement['model']}",
        f"Improvement: "
        f"{largest_improvement['accuracy_improvement']:+.2f} "
        f"percentage points",
        "",
        "NOTES",
        "",
        "Precision, recall, and F1-score use macro averaging.",
        "KNN prediction timings may represent shared computation.",
        "Timing results are preliminary single-run measurements.",
        "Matching labels alone do not prove identical input images.",
        "=" * 88,
    ])

    return "\n".join(lines)


# ============================================================
# Main execution
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Compare baseline and optimized evaluations."
    )

    parser.add_argument(
        "--mode",
        choices=["quick", "full"],
        default="quick",
        help="Evaluation mode to compare.",
    )

    args = parser.parse_args()

    baseline_dir = (
        RESULTS_DIR / args.mode / "baseline" / "all"
    )

    optimized_dir = (
        RESULTS_DIR / args.mode / "optimized" / "all"
    )

    output_dir = (
        RESULTS_DIR / args.mode / "comparison"
    )

    figures_dir = output_dir / "figures"

    print("Loading baseline evaluation...")

    baseline_report, baseline_labels, baseline_predictions = (
        load_evaluation(baseline_dir)
    )

    print("Loading optimized evaluation...")

    optimized_report, optimized_labels, optimized_predictions = (
        load_evaluation(optimized_dir)
    )

    print("Verifying evaluation labels...")

    if not np.array_equal(
        baseline_labels,
        optimized_labels,
    ):
        raise ValueError(
            "Baseline and optimized evaluation labels do not match."
        )

    print("Evaluation labels match successfully.")

    comparison = compare_evaluations(
        baseline_report,
        optimized_report,
        baseline_labels,
        baseline_predictions,
        optimized_predictions,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating comparison figures...")

    generate_figures(comparison, figures_dir)

    print("Saving comparison reports...")

    save_json_report(
        comparison,
        output_dir,
        args.mode,
        len(baseline_labels),
    )

    save_csv_report(comparison, output_dir)

    text_report = create_text_report(
        comparison,
        args.mode,
        len(baseline_labels),
    )

    with open(
        output_dir / "comparison_results.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(text_report)

    print()
    print(text_report)
    print()
    print(f"Comparison results saved to: {output_dir}")


if __name__ == "__main__":
    main()