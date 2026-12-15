"""Run Day 2 Task 2 without modifying the original Day 1 entry point."""

import csv
from pathlib import Path

from src.data_loader import load_data
from src.models import compare_models
from src.training import split_data

OUTPUT_PATH = Path(__file__).resolve().parents[1] / "outputs" / "day2_task2_comparison.csv"


def main():
    digits = load_data()
    X_train, X_test, y_train, y_test = split_data(digits.data, digits.target)
    results = compare_models(X_train, y_train)

    print("--- Day 2: Preliminary Model Comparison ---")
    print("Outer training samples:", len(y_train))
    print("Reserved test samples (not scored):", len(y_test))
    print("Inner fit samples:", results[0]["fit_samples"])
    print("Inner validation samples:", results[0]["validation_samples"])
    print(f"{'Model':24} {'Accuracy':>10} {'Macro F1':>10}")
    for row in sorted(results, key=lambda r: r["macro_f1"], reverse=True):
        print(f"{row['model']:24} {row['accuracy']:10.4f} {row['macro_f1']:10.4f}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    print("\nPreliminary results saved to:", OUTPUT_PATH)
    print("Final model selection is deferred to cross-validation and tuning.")


if __name__ == "__main__":
    main()
