import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_ROOT = PROJECT_ROOT / "results"

DIGITS = list(range(10))

MODELS = [
    "KNN_k1",
    "KNN_k3",
    "KNN_k5",
    "Naive_Bayes",
    "Linear",
    "MLP",
    "CNN",
]

MODEL_NAMES = {
    "KNN_k1": "KNN (k=1)",
    "KNN_k3": "KNN (k=3)",
    "KNN_k5": "KNN (k=5)",
    "Naive_Bayes": "Naive Bayes",
    "Linear": "Linear",
    "MLP": "MLP",
    "CNN": "CNN",
}


def load_array(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    array = np.load(path, allow_pickle=False)

    if array.ndim != 1:
        raise ValueError(
            f"Expected a one-dimensional array: {path}"
        )

    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(
            f"Expected integer labels: {path}"
        )

    if array.size == 0:
        raise ValueError(
            f"Empty array: {path}"
        )

    if not np.all(np.isin(array, DIGITS)):
        raise ValueError(
            f"Invalid digit values found: {path}"
        )

    return array


def load_evaluation(mode, config):
    directory = (
        RESULTS_ROOT / mode / config / "all"
    )

    actual = load_array(
        directory / "actual_labels.npy"
    )

    predictions = {}

    for model in MODELS:
        predicted = load_array(
            directory / f"{model}_predictions.npy"
        )

        if predicted.shape != actual.shape:
            raise ValueError(
                f"Prediction shape mismatch for {model}"
            )

        predictions[model] = predicted

    return actual, predictions


def calculate_digit_metrics(actual, predicted):
    precision, recall, f1, support = (
        precision_recall_fscore_support(
            actual,
            predicted,
            labels=DIGITS,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=DIGITS,
    )

    results = []

    for digit in DIGITS:
        correct = int(matrix[digit, digit])
        total = int(support[digit])
        incorrect = total - correct

        results.append({
            "digit": digit,
            "support": total,
            "correct": correct,
            "incorrect": incorrect,
            "precision": float(precision[digit]),
            "recall": float(recall[digit]),
            "f1_score": float(f1[digit]),
            "recognition_rate": (
                correct / total if total else 0.0
            ),
        })

    return results


def calculate_confusion_pairs(actual, predicted):
    matrix = confusion_matrix(
        actual,
        predicted,
        labels=DIGITS,
    )

    pairs = []

    for actual_digit in DIGITS:
        total = int(matrix[actual_digit].sum())

        for predicted_digit in DIGITS:
            if actual_digit == predicted_digit:
                continue

            count = int(
                matrix[actual_digit, predicted_digit]
            )

            if count == 0:
                continue

            pairs.append({
                "actual_digit": actual_digit,
                "predicted_digit": predicted_digit,
                "count": count,
                "percentage_of_actual_digit": (
                    100 * count / total
                    if total else 0.0
                ),
            })

    pairs.sort(
        key=lambda item: item["count"],
        reverse=True,
    )

    return pairs


def calculate_error_transitions(
    actual,
    baseline,
    optimized,
):
    baseline_correct = baseline == actual
    optimized_correct = optimized == actual

    both_correct = (
        baseline_correct & optimized_correct
    )

    corrected = (
        ~baseline_correct & optimized_correct
    )

    new_errors = (
        baseline_correct & ~optimized_correct
    )

    persistent = (
        ~baseline_correct & ~optimized_correct
    )

    baseline_errors = int(
        np.sum(~baseline_correct)
    )

    optimized_errors = int(
        np.sum(~optimized_correct)
    )

    corrected_count = int(np.sum(corrected))
    new_error_count = int(np.sum(new_errors))

    return {
        "total_samples": int(len(actual)),
        "baseline_errors": baseline_errors,
        "optimized_errors": optimized_errors,
        "both_correct": int(np.sum(both_correct)),
        "corrected": corrected_count,
        "new_errors": new_error_count,
        "persistent_errors": int(
            np.sum(persistent)
        ),
        "net_errors_removed": (
            baseline_errors - optimized_errors
        ),
        "relative_error_reduction": (
            100
            * (baseline_errors - optimized_errors)
            / baseline_errors
            if baseline_errors else None
        ),
        "corrected_indices": (
            np.flatnonzero(corrected).tolist()
        ),
        "new_error_indices": (
            np.flatnonzero(new_errors).tolist()
        ),
        "persistent_error_indices": (
            np.flatnonzero(persistent).tolist()
        ),
    }


def save_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def plot_digit_comparison(
    baseline_metrics,
    optimized_metrics,
    metric,
    metric_name,
    model,
    output_path,
):
    x = np.arange(len(DIGITS))
    width = 0.35

    baseline_values = [
        item[metric] * 100
        for item in baseline_metrics
    ]

    optimized_values = [
        item[metric] * 100
        for item in optimized_metrics
    ]

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(
        x - width / 2,
        baseline_values,
        width,
        label="Baseline",
        color="#4C78A8",
    )

    ax.bar(
        x + width / 2,
        optimized_values,
        width,
        label="Optimized",
        color="#59A14F",
    )

    ax.set_title(
        f"{MODEL_NAMES[model]}: "
        f"Per-Digit {metric_name}"
    )

    ax.set_xlabel("Digit")
    ax.set_ylabel(f"{metric_name} (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(DIGITS)
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_confusion_comparison(
    actual,
    baseline,
    optimized,
    model,
    output_path,
):
    matrices = [
        confusion_matrix(
            actual,
            baseline,
            labels=DIGITS,
        ),
        confusion_matrix(
            actual,
            optimized,
            labels=DIGITS,
        ),
    ]

    maximum = max(
        int(matrix.max())
        for matrix in matrices
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, 7),
        constrained_layout=True,
    )

    titles = ["Baseline", "Optimized"]

    for ax, matrix, title in zip(
        axes,
        matrices,
        titles,
    ):
        image = ax.imshow(
            matrix,
            cmap="Blues",
            vmin=0,
            vmax=maximum,
        )

        ax.set_title(title)
        ax.set_xlabel("Predicted Digit")
        ax.set_ylabel("Actual Digit")
        ax.set_xticks(DIGITS)
        ax.set_yticks(DIGITS)

        for row in DIGITS:
            for column in DIGITS:
                value = matrix[row, column]

                color = (
                    "white"
                    if value > maximum / 2
                    else "black"
                )

                ax.text(
                    column,
                    row,
                    str(value),
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=9,
                )

    fig.colorbar(
        image,
        ax=axes,
        shrink=0.8,
        label="Number of Predictions",
    )

    fig.suptitle(
        f"{MODEL_NAMES[model]}: "
        "Baseline vs. Optimized Confusion Matrices",
        fontsize=15,
    )

    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_error_transitions(
    transitions,
    model,
    output_path,
):
    labels = [
        "Both Correct",
        "Corrected",
        "New Errors",
        "Persistent Errors",
    ]

    values = [
        transitions["both_correct"],
        transitions["corrected"],
        transitions["new_errors"],
        transitions["persistent_errors"],
    ]

    colors = [
        "#4C78A8",
        "#59A14F",
        "#E15759",
        "#F28E2B",
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        labels,
        values,
        color=colors,
    )

    ax.bar_label(bars, padding=4)

    ax.set_title(
        f"{MODEL_NAMES[model]}: "
        "Prediction Outcome Transitions"
    )

    ax.set_ylabel("Number of Samples")
    ax.set_ylim(0, max(values) * 1.15)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_confusion_pairs(
    pairs,
    model,
    config,
    output_path,
):
    top_pairs = pairs[:10]

    if not top_pairs:
        return

    labels = [
        f"{item['actual_digit']} -> "
        f"{item['predicted_digit']}"
        for item in top_pairs
    ]

    counts = [
        item["count"]
        for item in top_pairs
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.barh(
        labels,
        counts,
        color="#E15759",
    )

    ax.bar_label(bars, padding=4)
    ax.invert_yaxis()

    ax.set_title(
        f"{MODEL_NAMES[model]}: "
        f"Top {config.title()} Confusion Pairs"
    )

    ax.set_xlabel("Number of Incorrect Predictions")
    ax.set_ylabel("Actual Digit -> Predicted Digit")
    ax.set_xlim(0, max(counts) * 1.2)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def analyze_model(
    actual,
    baseline,
    optimized,
    model,
    output_directory,
):
    model_directory = output_directory / model
    figures_directory = model_directory / "figures"

    figures_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    baseline_metrics = calculate_digit_metrics(
        actual,
        baseline,
    )

    optimized_metrics = calculate_digit_metrics(
        actual,
        optimized,
    )

    baseline_pairs = calculate_confusion_pairs(
        actual,
        baseline,
    )

    optimized_pairs = calculate_confusion_pairs(
        actual,
        optimized,
    )

    transitions = calculate_error_transitions(
        actual,
        baseline,
        optimized,
    )

    save_csv(
        model_directory / "baseline_digit_metrics.csv",
        baseline_metrics,
    )

    save_csv(
        model_directory / "optimized_digit_metrics.csv",
        optimized_metrics,
    )

    save_csv(
        model_directory / "baseline_confusion_pairs.csv",
        baseline_pairs,
    )

    save_csv(
        model_directory / "optimized_confusion_pairs.csv",
        optimized_pairs,
    )

    analysis = {
        "model": model,
        "baseline_digit_metrics": baseline_metrics,
        "optimized_digit_metrics": optimized_metrics,
        "baseline_confusion_pairs": baseline_pairs,
        "optimized_confusion_pairs": optimized_pairs,
        "error_transitions": transitions,
    }

    with (
        model_directory / "error_analysis.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(analysis, file, indent=4)

    metrics_to_plot = {
        "precision": "Precision",
        "recall": "Recall",
        "f1_score": "F1-score",
    }

    for metric, metric_name in metrics_to_plot.items():
        plot_digit_comparison(
            baseline_metrics,
            optimized_metrics,
            metric,
            metric_name,
            model,
            figures_directory / f"digit_{metric}.png",
        )

    plot_confusion_comparison(
        actual,
        baseline,
        optimized,
        model,
        figures_directory / "confusion_comparison.png",
    )

    plot_error_transitions(
        transitions,
        model,
        figures_directory / "error_transitions.png",
    )

    plot_confusion_pairs(
        baseline_pairs,
        model,
        "baseline",
        figures_directory / "baseline_confusion_pairs.png",
    )

    plot_confusion_pairs(
        optimized_pairs,
        model,
        "optimized",
        figures_directory / "optimized_confusion_pairs.png",
    )

    return analysis


def generate_summary(mode, analyses):
    lines = [
        "=" * 100,
        "CLASSIFICATION ERROR ANALYSIS",
        "=" * 100,
        "",
        f"Evaluation mode: {mode}",
        "",
        (
            f"{'Model':<16}"
            f"{'Baseline':>10}"
            f"{'Optimized':>11}"
            f"{'Corrected':>11}"
            f"{'New Errors':>12}"
            f"{'Persistent':>12}"
            f"{'Net Removed':>13}"
        ),
        "-" * 100,
    ]

    for model, analysis in analyses.items():
        result = analysis["error_transitions"]

        lines.append(
            f"{model:<16}"
            f"{result['baseline_errors']:>10}"
            f"{result['optimized_errors']:>11}"
            f"{result['corrected']:>11}"
            f"{result['new_errors']:>12}"
            f"{result['persistent_errors']:>12}"
            f"{result['net_errors_removed']:>13}"
        )

    lines.extend([
        "",
        "=" * 100,
        "MOST FREQUENT OPTIMIZED CONFUSION PAIRS",
        "=" * 100,
    ])

    for model, analysis in analyses.items():
        lines.append("")
        lines.append(MODEL_NAMES[model])

        pairs = analysis["optimized_confusion_pairs"]

        if not pairs:
            lines.append("No classification errors.")
            continue

        for pair in pairs[:5]:
            lines.append(
                f"  Actual {pair['actual_digit']} "
                f"-> Predicted {pair['predicted_digit']}: "
                f"{pair['count']} errors"
            )

    lines.extend([
        "",
        "NOTES",
        "",
        "Corrected: baseline incorrect, optimized correct.",
        "New errors: baseline correct, optimized incorrect.",
        "Persistent: incorrect under both configurations.",
        "Net removed: corrected minus new errors.",
        "Per-digit recognition rate is equivalent to recall.",
        "Matching labels do not prove identical image order.",
        "Image-level alignment has not been independently verified.",
        "=" * 100,
    ])

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Analyze baseline and optimized "
            "classification errors."
        )
    )

    parser.add_argument(
        "--mode",
        choices=["quick", "full"],
        default="quick",
        help="Evaluation mode to analyze.",
    )

    parser.add_argument(
        "--model",
        choices=["all"] + MODELS,
        default="all",
        help="Classifier to analyze.",
    )

    args = parser.parse_args()

    print("Loading baseline predictions...")

    baseline_actual, baseline_predictions = (
        load_evaluation(args.mode, "baseline")
    )

    print("Loading optimized predictions...")

    optimized_actual, optimized_predictions = (
        load_evaluation(args.mode, "optimized")
    )

    print("Verifying evaluation labels...")

    if not np.array_equal(
        baseline_actual,
        optimized_actual,
    ):
        raise ValueError(
            "Baseline and optimized labels do not match."
        )

    expected_samples = (
        1000 if args.mode == "quick" else 10000
    )

    if len(baseline_actual) != expected_samples:
        raise ValueError(
            f"Expected {expected_samples} samples, "
            f"found {len(baseline_actual)}."
        )

    print("Evaluation labels match successfully.")

    output_directory = (
        RESULTS_ROOT
        / args.mode
        / "error_analysis"
        / args.model
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected_models = (
        MODELS
        if args.model == "all"
        else [args.model]
    )

    analyses = {}

    for model in selected_models:
        print(f"Analyzing {MODEL_NAMES[model]}...")

        analyses[model] = analyze_model(
            baseline_actual,
            baseline_predictions[model],
            optimized_predictions[model],
            model,
            output_directory,
        )

    summary = generate_summary(
        args.mode,
        analyses,
    )

    with (
        output_directory / "error_analysis_summary.txt"
    ).open("w", encoding="utf-8") as file:
        file.write(summary)

    with (
        output_directory / "error_analysis_summary.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(analyses, file, indent=4)

    summary_rows = []

    for model, analysis in analyses.items():
        transitions = analysis["error_transitions"]

        summary_rows.append({
            "model": model,
            "baseline_errors": transitions[
                "baseline_errors"
            ],
            "optimized_errors": transitions[
                "optimized_errors"
            ],
            "both_correct": transitions[
                "both_correct"
            ],
            "corrected": transitions["corrected"],
            "new_errors": transitions["new_errors"],
            "persistent_errors": transitions[
                "persistent_errors"
            ],
            "net_errors_removed": transitions[
                "net_errors_removed"
            ],
            "relative_error_reduction": transitions[
                "relative_error_reduction"
            ],
        })

    save_csv(
        output_directory / "error_analysis_summary.csv",
        summary_rows,
    )

    print()
    print(summary)
    print()
    print(f"Results saved to: {output_directory}")


if __name__ == "__main__":
    main()