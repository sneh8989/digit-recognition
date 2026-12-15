"""Run Day 2 five-fold cross-validation and save both result tables."""
from src.reporting import save_csv
from pathlib import Path
from src.cross_validation import compare_cv
from src.data_loader import load_data
from src.training import split_data

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"



def main():
    digits = load_data()
    X_train, _, y_train, y_test = split_data(digits.data, digits.target)
    summaries, details = compare_cv(X_train, y_train)
    print("--- Day 2: Five-fold Stratified Cross-Validation ---")
    print("Outer training samples:", len(y_train))
    print("Reserved test samples (not scored):", len(y_test))
    print("Validation fold sizes:", [r["validation_samples"] for r in details[:5]])
    print(f"{'Model':24} {'Acc mean':>9} {'Acc SD':>8} {'F1 mean':>9} "
          f"{'F1 SD':>8} {'Train F1':>9} {'F1 gap':>8}")
    for r in summaries:
        print(f"{r['model']:24} {r['mean_accuracy']:9.4f} "
              f"{r['std_accuracy']:8.4f} {r['mean_macro_f1']:9.4f} "
              f"{r['std_macro_f1']:8.4f} {r['mean_train_macro_f1']:9.4f} "
              f"{r['macro_f1_gap']:8.4f}")
    print("\n--- Validation macro F1 by fold ---")
    for r in summaries:
        values = [d["validation_macro_f1"] for d in details if d["model"] == r["model"]]
        print(f"{r['model']:24}", " ".join(f"{v:.4f}" for v in values))
    save_csv(OUTPUT_DIR / "day2_task3_cv_summary.csv", summaries)
    save_csv(OUTPUT_DIR / "day2_task3_cv_folds.csv", details)
    print("\nReports saved to:", OUTPUT_DIR)
    print("Final model selection is deferred to hyperparameter tuning.")


if __name__ == "__main__":
    main()
