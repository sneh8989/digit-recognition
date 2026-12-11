"""Evaluate fitted digit classifiers and save reproducible evaluation reports."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
    precision_score, recall_score, f1_score,
)

LABELS = list(range(10))
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"


def calculate_metrics(y_true, y_pred):
    """Calculate accuracy and equally weighted per-class metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(
            y_true, y_pred, labels=LABELS, average="macro", zero_division=0
        )),
        "recall_macro": float(recall_score(
            y_true, y_pred, labels=LABELS, average="macro", zero_division=0
        )),
        "f1_macro": float(f1_score(
            y_true, y_pred, labels=LABELS, average="macro", zero_division=0
        )),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=LABELS
        ).tolist(),
        "incorrect_count": int(np.count_nonzero(
            np.asarray(y_true) != np.asarray(y_pred)
        )),
        "test_samples": int(len(y_true)),
    }


def save_confusion_matrix(matrix, model_name, output_dir):
    """Save a labelled confusion matrix for one model."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(
        confusion_matrix=np.asarray(matrix), display_labels=LABELS
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(model_name.replace("_", " ").title())
    fig.tight_layout()
    fig.savefig(output_dir / f"{model_name}_confusion_matrix.png", dpi=150)
    plt.close(fig)


def save_errors(X_test, y_true, y_pred, model_name, output_dir, max_images=20):
    """Save every incorrect prediction to CSV and up to 20 images to PNG."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    wrong = np.flatnonzero(y_true != y_pred)

    with (output_dir / f"{model_name}_errors.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["test_index", "actual", "predicted"])
        for i in wrong:
            writer.writerow([int(i), int(y_true[i]), int(y_pred[i])])

    selected = wrong[:max_images]
    if len(selected) == 0:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, "No incorrect predictions", ha="center", va="center")
        ax.axis("off")
    else:
        columns = min(5, len(selected))
        rows = (len(selected) + columns - 1) // columns
        fig, axes = plt.subplots(
            rows, columns, figsize=(2.2 * columns, 2.4 * rows), squeeze=False
        )
        for ax in axes.ravel():
            ax.axis("off")
        for ax, i in zip(axes.ravel(), selected):
            ax.imshow(X_test[i].reshape(8, 8), cmap="gray", vmin=0, vmax=16)
            ax.set_title(f"Actual: {y_true[i]} | Pred: {y_pred[i]}")
    fig.suptitle(f"{model_name.replace('_', ' ').title()}: {len(wrong)} errors")
    fig.tight_layout()
    fig.savefig(output_dir / f"{model_name}_incorrect_predictions.png", dpi=150)
    plt.close(fig)


def evaluate_models(models, X_test, y_test, output_dir=OUTPUT_DIR):
    """Predict on held-out data, compare metrics and export evidence."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    for name, model in models.items():
        predictions = model.predict(X_test)
        metrics = calculate_metrics(y_test, predictions)
        results[name] = metrics
        save_confusion_matrix(metrics["confusion_matrix"], name, output_dir)
        save_errors(X_test, y_test, predictions, name, output_dir)

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print("\n--- Model Evaluation (Held-out Test Set) ---")
    print(f"{'Model':<24} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'Macro F1':>10}")
    for name, m in results.items():
        print(f"{name:<24} {m['accuracy']:>10.4f} "
              f"{m['precision_macro']:>10.4f} {m['recall_macro']:>10.4f} "
              f"{m['f1_macro']:>10.4f}")
        print(f"  Incorrect predictions: {m['incorrect_count']}/{m['test_samples']}")
        print("  Confusion matrix (rows=actual, columns=predicted):")
        print(np.asarray(m["confusion_matrix"]))

    if "baseline" in results and "logistic_regression" in results:
        gain = results["logistic_regression"]["accuracy"] - results["baseline"]["accuracy"]
        print(f"\nAccuracy improvement: {gain * 100:.2f} percentage points")
    print("Reports saved to:", output_dir)
    return results
