import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_METRICS = (
    "train_loss",
    "train_accuracy",
    "val_loss",
    "val_accuracy",
)


# --------------------------------------------------
# Load and validate training history
# --------------------------------------------------

def load_history(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        history = json.load(file)

    for metric in REQUIRED_METRICS:
        if metric not in history:
            raise ValueError(
                f"Missing metric '{metric}' in {file_path.name}"
            )

        values = np.asarray(history[metric], dtype=float)

        if values.ndim != 1 or values.size == 0:
            raise ValueError(
                f"Invalid metric '{metric}' in {file_path.name}"
            )

        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"Non-finite values in '{metric}'"
            )

        if "accuracy" in metric:
            if np.any(values < 0) or np.any(values > 1):
                raise ValueError(
                    f"Accuracy must be between 0 and 1: {metric}"
                )

    lengths = [
        len(history[metric])
        for metric in REQUIRED_METRICS
    ]

    if len(set(lengths)) != 1:
        raise ValueError(
            f"Inconsistent history lengths in {file_path.name}"
        )

    return history


# --------------------------------------------------
# Calculate convergence statistics
# --------------------------------------------------

def calculate_summary(history):
    train_loss = np.asarray(history["train_loss"])
    val_loss = np.asarray(history["val_loss"])

    train_accuracy = np.asarray(history["train_accuracy"])
    val_accuracy = np.asarray(history["val_accuracy"])

    best_accuracy_index = int(np.argmax(val_accuracy))
    best_loss_index = int(np.argmin(val_loss))

    summary = {
        "total_epochs": len(val_accuracy),

        "initial_train_accuracy": float(train_accuracy[0]),
        "final_train_accuracy": float(train_accuracy[-1]),

        "initial_val_accuracy": float(val_accuracy[0]),
        "final_val_accuracy": float(val_accuracy[-1]),

        "best_val_accuracy": float(
            val_accuracy[best_accuracy_index]
        ),

        "best_accuracy_epoch": best_accuracy_index + 1,

        "initial_train_loss": float(train_loss[0]),
        "final_train_loss": float(train_loss[-1]),

        "initial_val_loss": float(val_loss[0]),
        "final_val_loss": float(val_loss[-1]),

        "best_val_loss": float(val_loss[best_loss_index]),
        "best_loss_epoch": best_loss_index + 1,

        "accuracy_improvement_pp": float(
            (val_accuracy[-1] - val_accuracy[0]) * 100
        ),

        "peak_to_final_drop_pp": float(
            (val_accuracy[best_accuracy_index]
             - val_accuracy[-1]) * 100
        ),

        "final_generalization_gap_pp": float(
            (train_accuracy[-1] - val_accuracy[-1]) * 100
        ),

        "validation_loss_reduction": float(
            val_loss[0] - val_loss[-1]
        ),

        "validation_accuracy_decreases": int(
            np.sum(np.diff(val_accuracy) < 0)
        ),

        "validation_loss_increases": int(
            np.sum(np.diff(val_loss) > 0)
        ),
    }

    return summary


# --------------------------------------------------
# Generate loss curves
# --------------------------------------------------

def plot_loss_curves(model_name, history, output_dir):
    epochs = np.arange(
        1, len(history["train_loss"]) + 1
    )

    val_loss = np.asarray(history["val_loss"])

    best_index = int(np.argmin(val_loss))
    best_epoch = best_index + 1

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        history["train_loss"],
        label="Training Loss",
        linewidth=2,
    )

    plt.plot(
        epochs,
        val_loss,
        label="Validation Loss",
        linewidth=2,
    )

    plt.axvline(
        best_epoch,
        linestyle="--",
        alpha=0.7,
        label=f"Best Loss Epoch ({best_epoch})",
    )

    plt.scatter(
        best_epoch,
        val_loss[best_index],
        zorder=5,
    )

    plt.title(f"{model_name} - Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    if len(epochs) <= 20:
        plt.xticks(epochs)

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    file_path = (
        output_dir / f"{model_name.lower()}_loss_curves.png"
    )

    plt.savefig(file_path, dpi=300, bbox_inches="tight")
    plt.close()


# --------------------------------------------------
# Generate accuracy curves
# --------------------------------------------------

def plot_accuracy_curves(model_name, history, output_dir):
    epochs = np.arange(
        1, len(history["train_accuracy"]) + 1
    )

    train_accuracy = (
        np.asarray(history["train_accuracy"]) * 100
    )

    val_accuracy = (
        np.asarray(history["val_accuracy"]) * 100
    )

    best_index = int(np.argmax(val_accuracy))
    best_epoch = best_index + 1

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        train_accuracy,
        label="Training Accuracy",
        linewidth=2,
    )

    plt.plot(
        epochs,
        val_accuracy,
        label="Validation Accuracy",
        linewidth=2,
    )

    plt.axvline(
        best_epoch,
        linestyle="--",
        alpha=0.7,
        label=f"Best Accuracy Epoch ({best_epoch})",
    )

    plt.scatter(
        best_epoch,
        val_accuracy[best_index],
        zorder=5,
    )

    plt.title(
        f"{model_name} - Training and Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)

    if len(epochs) <= 20:
        plt.xticks(epochs)

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    file_path = (
        output_dir / f"{model_name.lower()}_accuracy_curves.png"
    )

    plt.savefig(file_path, dpi=300, bbox_inches="tight")
    plt.close()


# --------------------------------------------------
# Compare validation accuracy across classifiers
# --------------------------------------------------

def plot_validation_comparison(histories, output_dir):
    plt.figure(figsize=(10, 6))

    for model_name, history in histories.items():
        epochs = np.arange(
            1, len(history["val_accuracy"]) + 1
        )

        accuracy = (
            np.asarray(history["val_accuracy"]) * 100
        )

        plt.plot(
            epochs,
            accuracy,
            label=model_name,
            linewidth=2,
            marker="o",
            markersize=3,
        )

    plt.title("Validation Accuracy Comparison")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy (%)")
    plt.ylim(0, 100)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "validation_accuracy_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# --------------------------------------------------
# Compare best and final validation accuracy
# --------------------------------------------------

def plot_best_vs_final(summaries, output_dir):
    model_names = list(summaries.keys())

    best_accuracy = [
        summaries[name]["best_val_accuracy"] * 100
        for name in model_names
    ]

    final_accuracy = [
        summaries[name]["final_val_accuracy"] * 100
        for name in model_names
    ]

    positions = np.arange(len(model_names))
    width = 0.35

    plt.figure(figsize=(10, 6))

    best_bars = plt.bar(
        positions - width / 2,
        best_accuracy,
        width,
        label="Best Validation Accuracy",
    )

    final_bars = plt.bar(
        positions + width / 2,
        final_accuracy,
        width,
        label="Final Validation Accuracy",
    )

    plt.bar_label(best_bars, fmt="%.2f%%", padding=3)
    plt.bar_label(final_bars, fmt="%.2f%%", padding=3)

    plt.xticks(positions, model_names)
    plt.ylabel("Accuracy (%)")
    plt.title("Best vs. Final Validation Accuracy")
    plt.ylim(0, 105)
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "best_vs_final_accuracy.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# --------------------------------------------------
# Save convergence summaries
# --------------------------------------------------

def save_summaries(summaries, output_dir):
    json_path = output_dir / "convergence_summary.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(summaries, file, indent=4)

    lines = [
        "TRAINING CONVERGENCE ANALYSIS",
        "=" * 60,
        "",
    ]

    for model_name, summary in summaries.items():
        lines.extend([
            model_name,
            "-" * 60,

            f"Total epochs: {summary['total_epochs']}",

            f"Initial validation accuracy: "
            f"{summary['initial_val_accuracy'] * 100:.2f}%",

            f"Final validation accuracy: "
            f"{summary['final_val_accuracy'] * 100:.2f}%",

            f"Best validation accuracy: "
            f"{summary['best_val_accuracy'] * 100:.2f}%",

            f"Best accuracy epoch: "
            f"{summary['best_accuracy_epoch']}",

            f"Accuracy improvement: "
            f"{summary['accuracy_improvement_pp']:.2f} pp",

            f"Peak-to-final accuracy drop: "
            f"{summary['peak_to_final_drop_pp']:.2f} pp",

            f"Initial validation loss: "
            f"{summary['initial_val_loss']:.4f}",

            f"Final validation loss: "
            f"{summary['final_val_loss']:.4f}",

            f"Best validation loss: "
            f"{summary['best_val_loss']:.4f}",

            f"Best loss epoch: "
            f"{summary['best_loss_epoch']}",

            f"Final generalization gap: "
            f"{summary['final_generalization_gap_pp']:.2f} pp",

            f"Validation accuracy decreases: "
            f"{summary['validation_accuracy_decreases']}",

            f"Validation loss increases: "
            f"{summary['validation_loss_increases']}",

            "",
        ])

    text_path = output_dir / "convergence_summary.txt"

    text_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n".join(lines))


# --------------------------------------------------
# Main analysis pipeline
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Analyze classifier training histories."
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "baseline",
        help="Directory containing training history JSON files.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            PROJECT_ROOT
            / "experiments"
            / "baseline"
            / "training_analysis"
        ),
        help="Directory for generated analysis artifacts.",
    )

    args = parser.parse_args()

    if not args.input_dir.is_dir():
        raise FileNotFoundError(
            f"Input directory not found: {args.input_dir}"
        )

    history_files = sorted(
        args.input_dir.rglob("*_history.json")
    )

    if not history_files:
        raise FileNotFoundError(
            f"No training histories found in {args.input_dir}"
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    histories = {}
    summaries = {}

    for file_path in history_files:
        model_name = file_path.stem.removesuffix("_history")

        if model_name in histories:
            raise ValueError(
                f"Duplicate training history for {model_name}"
            )

        print(f"Analyzing {model_name}...")

        history = load_history(file_path)
        summary = calculate_summary(history)

        histories[model_name] = history
        summaries[model_name] = summary

        plot_loss_curves(
            model_name,
            history,
            args.output_dir,
        )

        plot_accuracy_curves(
            model_name,
            history,
            args.output_dir,
        )

    plot_validation_comparison(
        histories,
        args.output_dir,
    )

    plot_best_vs_final(
        summaries,
        args.output_dir,
    )

    save_summaries(
        summaries,
        args.output_dir,
    )

    print("\nTraining analysis completed successfully.")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()