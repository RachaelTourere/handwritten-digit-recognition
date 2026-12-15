import argparse
import hashlib
import json
import csv
import math

import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from data_loader import load_train_val_test


# Project directories.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


# Available classifier configurations.
MODELS = [
    "KNN_k1",
    "KNN_k3",
    "KNN_k5",
    "Naive_Bayes",
    "Linear",
    "MLP",
    "CNN"
]


# Generate a SHA-256 fingerprint for a NumPy array.
def calculate_array_hash(array):
    array = np.ascontiguousarray(array)

    return hashlib.sha256(array.tobytes()).hexdigest()


# Load a saved JSON file.
def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


# Reconstruct and verify the evaluation dataset.
def load_verified_dataset(mode):
    baseline_dir = RESULTS_DIR / mode / "baseline" / "all"
    optimized_dir = RESULTS_DIR / mode / "optimized" / "all"

    baseline_integrity = load_json(
        baseline_dir / "dataset_integrity.json"
    )

    optimized_integrity = load_json(
        optimized_dir / "dataset_integrity.json"
    )

    fields = [
        "dataset",
        "mode",
        "dataset_seed",
        "validation_ratio",
        "evaluation_split",
        "sample_count",
        "image_shape",
        "label_shape",
        "image_dtype",
        "label_dtype",
        "image_sha256",
        "label_sha256"
    ]

    for field in fields:
        if baseline_integrity[field] != optimized_integrity[field]:
            raise ValueError(
                f"Dataset integrity mismatch: {field}"
            )

    if baseline_integrity["mode"] != mode:
        raise ValueError("Evaluation mode mismatch.")

    if baseline_integrity["dataset"] != "MNIST":
        raise ValueError("Unexpected dataset.")

    print("\nReconstructing evaluation dataset...")

    X_train, X_val, X_test, y_train, y_val, y_test = (
        load_train_val_test(
            val_ratio=baseline_integrity["validation_ratio"],
            seed=baseline_integrity["dataset_seed"]
        )
    )

    sample_count = baseline_integrity["sample_count"]

    if mode == "quick":
        if baseline_integrity["evaluation_split"] != "validation":
            raise ValueError("Unexpected evaluation split.")

        X_eval = X_val[:sample_count]
        y_eval = y_val[:sample_count]

    else:
        if baseline_integrity["evaluation_split"] != "test":
            raise ValueError("Unexpected evaluation split.")

        X_eval = X_test[:sample_count]
        y_eval = y_test[:sample_count]

    reconstructed = {
        "sample_count": len(X_eval),
        "image_shape": list(X_eval.shape),
        "label_shape": list(y_eval.shape),
        "image_dtype": str(X_eval.dtype),
        "label_dtype": str(y_eval.dtype),
        "image_sha256": calculate_array_hash(X_eval),
        "label_sha256": calculate_array_hash(y_eval)
    }

    for field, value in reconstructed.items():
        if value != baseline_integrity[field]:
            raise ValueError(
                f"Reconstructed dataset mismatch: {field}"
            )

    baseline_labels = np.load(
        baseline_dir / "actual_labels.npy",
        allow_pickle=False
    )

    optimized_labels = np.load(
        optimized_dir / "actual_labels.npy",
        allow_pickle=False
    )

    if not np.array_equal(y_eval, baseline_labels):
        raise ValueError("Baseline labels do not match.")

    if not np.array_equal(y_eval, optimized_labels):
        raise ValueError("Optimized labels do not match.")

    print("\nDATASET INTEGRITY VERIFICATION")
    print("=" * 50)
    print("Image fingerprint: PASS")
    print("Label fingerprint: PASS")
    print("Dataset metadata: PASS")
    print("Baseline labels: PASS")
    print("Optimized labels: PASS")
    print("Evaluation samples:", len(y_eval))

    return X_eval, y_eval


# Load and validate saved predictions.
def load_predictions(mode, model, actual):
    predictions = {}

    for profile in ["baseline", "optimized"]:
        file_path = (
            RESULTS_DIR
            / mode
            / profile
            / "all"
            / f"{model}_predictions.npy"
        )

        values = np.load(
            file_path,
            allow_pickle=False
        )

        if values.shape != actual.shape:
            raise ValueError(
                f"Prediction shape mismatch: {model}, {profile}"
            )

        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError(
                f"Invalid prediction data type: {model}, {profile}"
            )

        if not np.all((values >= 0) & (values <= 9)):
            raise ValueError(
                f"Invalid predicted digit: {model}, {profile}"
            )

        predictions[profile] = values

    return predictions["baseline"], predictions["optimized"]


# Identify different classification outcomes.
def identify_error_categories(actual, baseline, optimized):
    baseline_correct = baseline == actual
    optimized_correct = optimized == actual

    return {
        "baseline_errors": np.flatnonzero(
            ~baseline_correct
        ),

        "optimized_errors": np.flatnonzero(
            ~optimized_correct
        ),

        "corrected_predictions": np.flatnonzero(
            ~baseline_correct & optimized_correct
        ),

        "persistent_errors": np.flatnonzero(
            ~baseline_correct & ~optimized_correct
        ),

        "new_errors": np.flatnonzero(
            baseline_correct & ~optimized_correct
        )
    }


# Select reproducible examples from an error category.
def select_examples(indices, max_examples, seed):
    indices = np.asarray(indices)

    if len(indices) <= max_examples:
        return indices

    rng = np.random.default_rng(seed)

    selected = rng.choice(
        indices,
        size=max_examples,
        replace=False
    )

    return np.sort(selected)


# Create a readable category title.
def format_category(category):
    return category.replace("_", " ").title()


# Generate a grid of handwritten digit examples.
def save_digit_grid(
    images,
    actual,
    baseline,
    optimized,
    indices,
    model,
    category,
    figures_dir,
    max_examples,
    seed
):
    selected = select_examples(
        indices,
        max_examples,
        seed
    )

    file_path = figures_dir / f"{category}.png"

    # Handle categories containing no examples.
    if len(selected) == 0:
        fig, ax = plt.subplots(figsize=(8, 3))

        ax.axis("off")

        ax.text(
            0.5,
            0.5,
            "No examples in this category.",
            ha="center",
            va="center",
            fontsize=14
        )

        fig.suptitle(
            f"{model} - {format_category(category)}",
            fontsize=16
        )

        fig.tight_layout()
        fig.savefig(file_path, dpi=150)
        plt.close(fig)

        return selected

    columns = min(5, len(selected))
    rows = math.ceil(len(selected) / columns)

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(columns * 2.5, rows * 3.0 + 1.2),
        squeeze=False
    )

    axes = axes.ravel()

    for ax, index in zip(axes, selected):
        true_label = int(actual[index])
        baseline_label = int(baseline[index])
        optimized_label = int(optimized[index])

        ax.imshow(
            images[index],
            cmap="gray",
            vmin=0,
            vmax=1,
            interpolation="nearest"
        )

        ax.set_xticks([])
        ax.set_yticks([])

        ax.set_title(
            f"Index: {index} | True: {true_label}",
            fontsize=10
        )

        baseline_color = (
            "green"
            if baseline_label == true_label
            else "red"
        )

        optimized_color = (
            "green"
            if optimized_label == true_label
            else "red"
        )

        ax.text(
            0.5,
            -0.08,
            f"Baseline: {baseline_label}",
            transform=ax.transAxes,
            ha="center",
            fontsize=10,
            color=baseline_color
        )

        ax.text(
            0.5,
            -0.19,
            f"Optimized: {optimized_label}",
            transform=ax.transAxes,
            ha="center",
            fontsize=10,
            color=optimized_color
        )

    # Hide unused subplot positions.
    for ax in axes[len(selected):]:
        ax.axis("off")

    fig.suptitle(
        f"{model} - {format_category(category)}\n"
        f"Showing {len(selected)} of {len(indices)} examples",
        fontsize=16
    )

    fig.subplots_adjust(
        left=0.03,
        right=0.97,
        top=1 - (1.25 / fig.get_figheight()),
        bottom=0.40 / fig.get_figheight(),
        wspace=0.20,
        hspace=0.40
    )   

    fig.savefig(
        file_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    return selected


# Save every image index belonging to each error category.
def save_error_details(
    actual,
    baseline,
    optimized,
    categories,
    selected_examples,
    output_dir
):
    file_path = output_dir / "visual_error_details.csv"

    with open(
        file_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "category",
            "evaluation_index",
            "actual_digit",
            "baseline_prediction",
            "optimized_prediction",
            "displayed_in_figure"
        ])

        for category, indices in categories.items():
            displayed = set(
                selected_examples[category].tolist()
            )

            for index in indices:
                writer.writerow([
                    category,
                    int(index),
                    int(actual[index]),
                    int(baseline[index]),
                    int(optimized[index]),
                    int(index) in displayed
                ])


# Perform visual analysis for one classifier.
def analyze_model(
    mode,
    model,
    images,
    actual,
    output_dir,
    max_examples,
    seed
):
    model_dir = (
        output_dir
        if output_dir.name == model
        else output_dir / model
    )
    
    figures_dir = model_dir / "figures"

    figures_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    baseline, optimized = load_predictions(
        mode,
        model,
        actual
    )

    categories = identify_error_categories(
        actual,
        baseline,
        optimized
    )

    print(f"\nAnalyzing {model}...")
    print("-" * 50)

    summary = {
        "model": model,
        "evaluation_samples": len(actual),
        "sampling_seed": seed,
        "max_examples_per_figure": max_examples,
        "categories": {}
    }

    selected_examples = {}

    for category, indices in categories.items():
        selected = save_digit_grid(
            images,
            actual,
            baseline,
            optimized,
            indices,
            model,
            category,
            figures_dir,
            max_examples,
            seed
        )

        selected_examples[category] = selected

        summary["categories"][category] = {
            "total_count": len(indices),
            "displayed_count": len(selected),
            "displayed_indices": selected.tolist()
        }

        print(
            f"{format_category(category):<25}"
            f"{len(indices):>5}"
        )

    save_error_details(
        actual,
        baseline,
        optimized,
        categories,
        selected_examples,
        model_dir
    )

    with open(
        model_dir / "visual_error_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    return summary


# Analyze images misclassified by multiple classifiers.
def analyze_shared_errors(
    mode,
    images,
    actual,
    output_dir,
    max_examples
):
    shared_dir = output_dir / "shared_errors"

    shared_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    baseline_predictions = []
    optimized_predictions = []

    for model in MODELS:
        baseline, optimized = load_predictions(
            mode,
            model,
            actual
        )

        baseline_predictions.append(baseline)
        optimized_predictions.append(optimized)

    baseline_predictions = np.stack(
        baseline_predictions
    )

    optimized_predictions = np.stack(
        optimized_predictions
    )

    baseline_errors = baseline_predictions != actual
    optimized_errors = optimized_predictions != actual

    baseline_counts = np.sum(
        baseline_errors,
        axis=0
    )

    optimized_counts = np.sum(
        optimized_errors,
        axis=0
    )

    # Rank images by the number of optimized
    # classifier configurations that misclassified them.
    shared_indices = np.flatnonzero(
        optimized_counts >= 2
    )

    ranked_indices = sorted(
        shared_indices.tolist(),
        key=lambda index: (
            -optimized_counts[index],
            -baseline_counts[index],
            index
        )
    )

    selected = ranked_indices[:max_examples]

    print("\nSHARED MISCLASSIFICATION ANALYSIS")
    print("=" * 50)

    summary = {
        "evaluation_samples": len(actual),
        "classifier_configurations": len(MODELS),
        "shared_error_images": len(shared_indices),
        "error_count_distribution": {},
        "displayed_indices": selected
    }

    for count in range(len(MODELS) + 1):
        baseline_total = int(
            np.count_nonzero(baseline_counts == count)
        )

        optimized_total = int(
            np.count_nonzero(optimized_counts == count)
        )

        summary["error_count_distribution"][str(count)] = {
            "baseline": baseline_total,
            "optimized": optimized_total
        }

        print(
            f"Misclassified by {count} configurations: "
            f"Baseline={baseline_total}, "
            f"Optimized={optimized_total}"
        )

    # Save detailed predictions for every evaluation image.
    with open(
        shared_dir / "shared_error_details.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "evaluation_index",
            "actual_digit",
            "baseline_error_count",
            "optimized_error_count"
        ] + [
            f"{model}_baseline" for model in MODELS
        ] + [
            f"{model}_optimized" for model in MODELS
        ])

        for index in range(len(actual)):
            writer.writerow([
                index,
                int(actual[index]),
                int(baseline_counts[index]),
                int(optimized_counts[index])
            ] + baseline_predictions[:, index].tolist()
              + optimized_predictions[:, index].tolist())

    # Visualize the distribution of shared errors.
    positions = np.arange(len(MODELS) + 1)

    baseline_distribution = [
        np.count_nonzero(baseline_counts == count)
        for count in positions
    ]

    optimized_distribution = [
        np.count_nonzero(optimized_counts == count)
        for count in positions
    ]

    fig, ax = plt.subplots(figsize=(11, 6))

    width = 0.35

    ax.bar(
        positions - width / 2,
        baseline_distribution,
        width,
        label="Baseline"
    )

    ax.bar(
        positions + width / 2,
        optimized_distribution,
        width,
        label="Optimized"
    )

    ax.set_xlabel(
        "Number of classifier configurations with errors"
    )

    ax.set_ylabel("Number of images")
    ax.set_title("Shared Classification Error Distribution")
    ax.set_xticks(positions)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        shared_dir / "shared_error_distribution.png",
        dpi=150
    )

    plt.close(fig)

    # Visualize the most frequently misclassified images.
    if selected:
        columns = min(4, len(selected))
        rows = math.ceil(len(selected) / columns)

        fig, axes = plt.subplots(
            rows,
            columns,
            figsize=(columns * 3.2, rows * 5.0 + 0.8),
            squeeze=False
        )

        axes = axes.ravel()

        for ax, index in zip(axes, selected):
            ax.imshow(
                images[index],
                cmap="gray",
                vmin=0,
                vmax=1,
                interpolation="nearest"
            )

            ax.set_xticks([])
            ax.set_yticks([])

            ax.set_title(
                f"Index: {index} | True: {actual[index]}\n"
                f"Baseline errors: {baseline_counts[index]}/7\n"
                f"Optimized errors: {optimized_counts[index]}/7",
                fontsize=10
            )

            incorrect_models = [
                f"{model}: {optimized_predictions[i, index]}"
                for i, model in enumerate(MODELS)
                if optimized_errors[i, index]
            ]

            ax.text(
                0.5,
                -0.06,
                "\n".join(incorrect_models),
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=9,
                color="red"
            )

        for ax in axes[len(selected):]:
            ax.axis("off")

        fig.suptitle(
            "Most Frequently Misclassified Images",
            fontsize=16,
            y=1 - (0.25 / fig.get_figheight())
        )

        fig.subplots_adjust(
            left=0.04,
            right=0.96,
            top=1 - (1.8 / fig.get_figheight()),
            bottom=1.3 / fig.get_figheight(),
            wspace=0.25,
            hspace=1.05
        )

        fig.savefig(
            shared_dir / "most_difficult_images.png",
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

    else:
        fig, ax = plt.subplots(figsize=(8, 3))

        ax.axis("off")

        ax.text(
            0.5,
            0.5,
            "No shared optimized errors found.",
            ha="center",
            va="center",
            fontsize=14
        )

        fig.savefig(
            shared_dir / "most_difficult_images.png",
            dpi=150
        )

        plt.close(fig)

    with open(
        shared_dir / "shared_error_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    return summary


# Main visual analysis pipeline.
def main():
    parser = argparse.ArgumentParser(
        description="Visualize MNIST classification errors."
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

    parser.add_argument(
        "--max-examples",
        type=int,
        default=20
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    if args.max_examples < 1:
        parser.error("--max-examples must be positive.")

    print("\nVISUAL MISCLASSIFICATION ANALYSIS")
    print("=" * 50)

    print("Mode:", args.mode)
    print("Selected model:", args.model)
    print("Maximum examples:", args.max_examples)
    print("Sampling seed:", args.seed)

    images, actual = load_verified_dataset(
        args.mode
    )

    output_dir = (
        RESULTS_DIR
        / args.mode
        / "visual_error_analysis"
        / args.model
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    selected_models = (
        MODELS
        if args.model == "all"
        else [args.model]
    )

    summaries = {}

    for model in selected_models:
        summaries[model] = analyze_model(
            args.mode,
            model,
            images,
            actual,
            output_dir,
            args.max_examples,
            args.seed
        )

    if args.model == "all":
        summaries["shared_errors"] = analyze_shared_errors(
            args.mode,
            images,
            actual,
            output_dir,
            args.max_examples
        )

    with open(
        output_dir / "visual_analysis_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summaries, file, indent=4)

    print("\nVISUAL ANALYSIS COMPLETE")
    print("=" * 50)
    print("Results saved in:", output_dir)


if __name__ == "__main__":
    main()