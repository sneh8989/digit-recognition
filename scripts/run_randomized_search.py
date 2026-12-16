
"""AIML-004 randomized hyperparameter search experiment."""

import json

from src.config import PROJECT_ROOT
from src.data_loader import load_data
from src.training import split_data
from src.randomized_search import compare_searches
from src.reporting import save_csv
from scripts.run_experiment import fingerprint


def main():
    digits = load_data()

    X_train, _, y_train, _ = split_data(
        digits.data,
        digits.target,
    )

    metadata_path = (
        PROJECT_ROOT / "experiments/best_model_info.json"
    )

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    if fingerprint(X_train, y_train) != metadata["train_sha256"]:
        raise ValueError("Training dataset fingerprint mismatch")

    print("--- AIML-004: Randomized Search Experiment ---")
    print("Training samples:", len(y_train))

    _, summary, candidates = compare_searches(
        X_train,
        y_train,
        n_iter=8,
    )

    output = PROJECT_ROOT / "experiments"

    save_csv(
        output / "randomized_search_summary.csv",
        summary,
    )

    save_csv(
        output / "randomized_search_candidates.csv",
        candidates,
    )

    for row in summary:
        print("\nMethod:", row["method"])
        print("Configurations:", row["configurations"])
        print("CV fits:", row["cv_fits"])
        print("Best parameters:", row["best_params"])
        print(f"CV Macro F1: {row['best_macro_f1']:.6f}")
        print(f"CV Accuracy: {row['best_accuracy']:.6f}")
        print(f"Search time: {row['search_seconds']:.3f}s")

    grid, random = summary

    reduction = (
        1 - random["cv_fits"] / grid["cv_fits"]
    ) * 100

    difference = (
        random["best_macro_f1"] - grid["best_macro_f1"]
    ) * 100

    print("\n--- Comparison ---")
    print(f"CV fit reduction: {reduction:.2f}%")
    print(f"Macro F1 difference: {difference:+.4f} pp")
    print("Original trained model was not modified.")
    print("Experiment reports saved successfully.")


if __name__ == "__main__":
    main()
