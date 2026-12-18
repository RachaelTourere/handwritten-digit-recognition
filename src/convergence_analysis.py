import argparse
import csv
import json
import math

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# Project directories.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


# Supported classifiers and configurations.
MODELS = ["Linear", "MLP", "CNN"]
CONFIGURATIONS = ["baseline", "optimized"]

REQUIRED_METRICS = [
    "train_loss",
    "train_accuracy",
    "val_loss",
    "val_accuracy"
]

COLORS = {
    "baseline": "tab:blue",
    "optimized": "tab:orange"
}


# Load and validate a saved training history.
def load_history(mode, configuration, model):
    history_path = (
        RESULTS_DIR
        / mode
        / configuration
        / "all"
        / f"{model}_history.json"
    )

    if not history_path.exists():
        raise FileNotFoundError(
            f"Training history not found: {history_path}"
        )

    with open(history_path, "r", encoding="utf-8") as file:
        history = json.load(file)

    for metric in REQUIRED_METRICS:
        if metric not in history:
            raise ValueError(
                f"Missing metric {metric} in {history_path}"
            )

        values = history[metric]

        if not isinstance(values, list) or not values:
            raise ValueError(
                f"Invalid or empty metric: {metric}"
            )

        if not all(
            isinstance(value, (int, float))
            and math.isfinite(value)
            for value in values
        ):
            raise ValueError(
                f"Non-finite or invalid values in {metric}"
            )

        if "accuracy" in metric:
            if not all(0 <= value <= 1 for value in values):
                raise ValueError(
                    f"Accuracy outside expected range: {metric}"
                )

        if "loss" in metric:
            if not all(value >= 0 for value in values):
                raise ValueError(
                    f"Negative loss detected: {metric}"
                )

    lengths = [
        len(history[metric])
        for metric in REQUIRED_METRICS
    ]

    if len(set(lengths)) != 1:
        raise ValueError(
            f"Inconsistent history lengths: {history_path}"
        )

    return {
        metric: np.array(history[metric], dtype=np.float64)
        for metric in REQUIRED_METRICS
    }


# Calculate numerical convergence statistics.
def calculate_statistics(history, model, configuration):
    train_accuracy = history["train_accuracy"]
    val_accuracy = history["val_accuracy"]

    train_loss = history["train_loss"]
    val_loss = history["val_loss"]

    gaps = train_accuracy - val_accuracy

    peak_index = int(np.argmax(val_accuracy))
    minimum_loss_index = int(np.argmin(val_loss))

    peak_accuracy = float(val_accuracy[peak_index])

    # Find the first epoch reaching 95% of peak accuracy.
    threshold = peak_accuracy * 0.95

    threshold_indices = np.flatnonzero(
        val_accuracy >= threshold
    )

    threshold_epoch = (
        int(threshold_indices[0] + 1)
        if len(threshold_indices) > 0
        else None
    )

    return {
        "model": model,
        "configuration": configuration,
        "total_epochs": len(val_accuracy),

        "initial_train_accuracy_pct":
            float(train_accuracy[0] * 100),

        "final_train_accuracy_pct":
            float(train_accuracy[-1] * 100),

        "initial_val_accuracy_pct":
            float(val_accuracy[0] * 100),

        "final_val_accuracy_pct":
            float(val_accuracy[-1] * 100),

        "peak_val_accuracy_pct":
            peak_accuracy * 100,

        "best_val_accuracy_epoch":
            peak_index + 1,

        "val_accuracy_improvement_pp":
            float(
                (val_accuracy[-1] - val_accuracy[0]) * 100
            ),

        "peak_to_final_accuracy_drop_pp":
            float(
                (peak_accuracy - val_accuracy[-1]) * 100
            ),

        "initial_train_loss":
            float(train_loss[0]),

        "final_train_loss":
            float(train_loss[-1]),

        "initial_val_loss":
            float(val_loss[0]),

        "final_val_loss":
            float(val_loss[-1]),

        "minimum_val_loss":
            float(val_loss[minimum_loss_index]),

        "minimum_val_loss_epoch":
            minimum_loss_index + 1,

        "final_generalization_gap_pp":
            float(gaps[-1] * 100),

        "mean_generalization_gap_pp":
            float(np.mean(gaps) * 100),

        "maximum_generalization_gap_pp":
            float(np.max(gaps) * 100),

        "epochs_to_95_pct_peak_accuracy":
            threshold_epoch
    }


# Save a figure using consistent formatting.
def save_figure(fig, output_path):
    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


# Compare one training metric across configurations.
def plot_metric_comparison(
    histories,
    model,
    metric,
    title,
    ylabel,
    output_path
):
    fig, ax = plt.subplots(figsize=(10, 6))

    for configuration in CONFIGURATIONS:
        values = histories[configuration][metric]

        if "accuracy" in metric:
            values = values * 100

        epochs = np.arange(1, len(values) + 1)

        ax.plot(
            epochs,
            values,
            label=configuration.capitalize(),
            color=COLORS[configuration],
            linewidth=2
        )

    ax.set_title(f"{model} - {title}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)

    if "accuracy" in metric:
        ax.set_ylim(0, 105)

    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(fig, output_path)


# Compare training and validation accuracy.
def plot_accuracy_curves(
    history,
    model,
    configuration,
    output_path
):
    epochs = np.arange(
        1,
        len(history["train_accuracy"]) + 1
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        epochs,
        history["train_accuracy"] * 100,
        label="Training accuracy",
        linewidth=2
    )

    ax.plot(
        epochs,
        history["val_accuracy"] * 100,
        label="Validation accuracy",
        linewidth=2
    )

    ax.set_title(
        f"{model} - {configuration.capitalize()} Accuracy"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)

    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(fig, output_path)


# Compare training and validation loss.
def plot_loss_curves(
    history,
    model,
    configuration,
    output_path
):
    epochs = np.arange(
        1,
        len(history["train_loss"]) + 1
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        epochs,
        history["train_loss"],
        label="Training loss",
        linewidth=2
    )

    ax.plot(
        epochs,
        history["val_loss"],
        label="Validation loss",
        linewidth=2
    )

    ax.set_title(
        f"{model} - {configuration.capitalize()} Loss"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")

    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(fig, output_path)


# Compare generalization gaps.
def plot_generalization_gap(
    histories,
    model,
    output_path
):
    fig, ax = plt.subplots(figsize=(10, 6))

    for configuration in CONFIGURATIONS:
        history = histories[configuration]

        gaps = (
            history["train_accuracy"]
            - history["val_accuracy"]
        ) * 100

        epochs = np.arange(1, len(gaps) + 1)

        ax.plot(
            epochs,
            gaps,
            label=configuration.capitalize(),
            color=COLORS[configuration],
            linewidth=2
        )

    ax.axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1
    )

    ax.set_title(f"{model} - Generalization Gap")
    ax.set_xlabel("Epoch")

    ax.set_ylabel(
        "Training - Validation Accuracy (pp)"
    )

    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(fig, output_path)


# Generate all convergence figures for one classifier.
def generate_figures(histories, model, figures_dir):
    figures_dir.mkdir(parents=True, exist_ok=True)

    metric_settings = [
        (
            "train_accuracy",
            "Training Accuracy Comparison",
            "Accuracy (%)"
        ),
        (
            "val_accuracy",
            "Validation Accuracy Comparison",
            "Accuracy (%)"
        ),
        (
            "train_loss",
            "Training Loss Comparison",
            "Loss"
        ),
        (
            "val_loss",
            "Validation Loss Comparison",
            "Loss"
        )
    ]

    for metric, title, ylabel in metric_settings:
        plot_metric_comparison(
            histories,
            model,
            metric,
            title,
            ylabel,
            figures_dir / f"{metric}_comparison.png"
        )

    for configuration in CONFIGURATIONS:
        history = histories[configuration]

        plot_accuracy_curves(
            history,
            model,
            configuration,
            figures_dir / f"{configuration}_accuracy.png"
        )

        plot_loss_curves(
            history,
            model,
            configuration,
            figures_dir / f"{configuration}_loss.png"
        )

    plot_generalization_gap(
        histories,
        model,
        figures_dir / "generalization_gap.png"
    )


# Save a JSON report.
def save_json(data, output_path):
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


# Save a CSV report.
def save_csv(rows, output_path):
    if not rows:
        return

    with open(
        output_path,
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


# Create a readable numerical summary.
def create_text_summary(mode, results):
    lines = [
        "TRAINING CONVERGENCE ANALYSIS",
        "=" * 90,
        f"Evaluation mode: {mode}",
        "",
        (
            f"{'Model':<10}"
            f"{'Configuration':<15}"
            f"{'Epochs':>8}"
            f"{'Final Val':>12}"
            f"{'Peak Val':>12}"
            f"{'Best Epoch':>12}"
            f"{'Gap (pp)':>12}"
        ),
        "-" * 90
    ]

    for result in results:
        lines.append(
            f"{result['model']:<10}"
            f"{result['configuration']:<15}"
            f"{result['total_epochs']:>8}"
            f"{result['final_val_accuracy_pct']:>11.2f}%"
            f"{result['peak_val_accuracy_pct']:>11.2f}%"
            f"{result['best_val_accuracy_epoch']:>12}"
            f"{result['final_generalization_gap_pp']:>12.2f}"
        )

    lines.extend([
        "",
        "ANALYSIS NOTES",
        "=" * 90,
        "Accuracy values are expressed as percentages.",
        "Generalization gaps are expressed in percentage points.",
        "Best epoch uses the first occurrence of peak validation accuracy.",
        "Minimum validation loss uses its first occurrence.",
        "The 95% threshold is relative to each run's own peak accuracy.",
        "Reaching the threshold does not guarantee stable convergence.",
        "Generalization gaps may indicate potential overfitting.",
        "Loss values are compared only within the same classifier.",
        "Different epoch counts represent different training budgets.",
        "Validation results are not independent test results."
    ])

    return "\n".join(lines)


# Run convergence analysis.
def main():
    parser = argparse.ArgumentParser(
        description="Analyze classifier training convergence."
    )

    parser.add_argument(
        "--mode",
        choices=["quick", "full"],
        default="quick"
    )

    parser.add_argument(
        "--model",
        choices=["all"] + MODELS,
        default="all"
    )

    args = parser.parse_args()

    output_dir = (
        RESULTS_DIR
        / args.mode
        / "convergence_analysis"
        / args.model
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    selected_models = (
        MODELS
        if args.model == "all"
        else [args.model]
    )

    all_results = []

    print("\nTRAINING CONVERGENCE ANALYSIS")
    print("=" * 60)
    print(f"Mode: {args.mode}")
    print(f"Selected model: {args.model}")

    for model in selected_models:
        print(f"\nAnalyzing {model}...")
        print("-" * 60)

        model_dir = (
            output_dir / model
            if args.model == "all"
            else output_dir
        )

        model_dir.mkdir(parents=True, exist_ok=True)

        histories = {}
        model_results = []

        for configuration in CONFIGURATIONS:
            history = load_history(
                args.mode,
                configuration,
                model
            )

            histories[configuration] = history

            statistics = calculate_statistics(
                history,
                model,
                configuration
            )

            model_results.append(statistics)
            all_results.append(statistics)

            print(
                f"{configuration.capitalize()}: "
                f"{statistics['total_epochs']} epochs | "
                f"Final validation accuracy: "
                f"{statistics['final_val_accuracy_pct']:.2f}% | "
                f"Peak validation accuracy: "
                f"{statistics['peak_val_accuracy_pct']:.2f}%"
            )

        generate_figures(
            histories,
            model,
            model_dir / "figures"
        )

        save_json(
            model_results,
            model_dir / "convergence_statistics.json"
        )

        save_csv(
            model_results,
            model_dir / "convergence_statistics.csv"
        )

    save_json(
        all_results,
        output_dir / "convergence_summary.json"
    )

    save_csv(
        all_results,
        output_dir / "convergence_summary.csv"
    )

    text_summary = create_text_summary(
        args.mode,
        all_results
    )

    with open(
        output_dir / "convergence_summary.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(text_summary)

    print()
    print(text_summary)

    print("\nCONVERGENCE ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"Results saved in: {output_dir}")


if __name__ == "__main__":
    main()