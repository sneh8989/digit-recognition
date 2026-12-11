
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits


# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def load_data():
    """Load and return the handwritten digits dataset."""
    return load_digits()


def explore_data(digits):
    """Inspect dataset structure, features and data quality."""

    X = digits.data
    y = digits.target

    # Dataset dimensions
    print("\n--- Dataset Dimensions ---")

    print("Input data shape:", X.shape)
    print("Target shape:", y.shape)
    print("Images shape:", digits.images.shape)
    print("Total samples:", X.shape[0])
    print("Total features:", X.shape[1])

    # Feature and target exploration
    print("\n--- Feature and Target Analysis ---")

    print("\nFirst sample features:")
    print(X[0])

    print("\nFirst sample target:")
    print(y[0])

    print("\nFirst sample image:")
    print(digits.images[0])

    print("\nFeature data type:", X.dtype)
    print("Target data type:", y.dtype)
    print("Minimum pixel value:", X.min())
    print("Maximum pixel value:", X.max())

    # Missing value detection
    print("\n--- Missing Value Analysis ---")

    print("Missing values in features:", np.isnan(X).sum())
    print("Missing values in targets:", np.isnan(y).sum())

    # Class distribution
    print("\n--- Class Distribution ---")

    classes, counts = np.unique(y, return_counts=True)

    print("Target classes:", classes)
    print("Total classes:", len(classes))

    for digit, count in zip(classes, counts):
        percentage = (count / len(y)) * 100

        print(
            f"Digit {digit}: {count} samples "
            f"({percentage:.2f}%)"
        )


def visualize_data(digits, show=True):
    """Visualize and save the first ten handwritten digits."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 5, figsize=(10, 5))

    for i, ax in enumerate(axes.ravel()):
        ax.imshow(
            digits.images[i],
            cmap="gray",
            vmin=0,
            vmax=16
        )

        ax.set_title(f"Digit: {digits.target[i]}")
        ax.axis("off")

    fig.tight_layout()

    output_path = OUTPUT_DIR / "sample_digits.png"

    fig.savefig(output_path, dpi=150)

    print("\nVisualization saved to:", output_path)

    if show:
        plt.show()

    plt.close(fig)


# Execute only when running this file directly
if __name__ == "__main__":
    digits = load_data()
    explore_data(digits)
    visualize_data(digits)
