"""Execute hyperparameter tuning and export results without test scoring."""
from pathlib import Path
from src.reporting import save_csv
from src.data_loader import load_data
from src.training import split_data
from src.hyperparameter_tuning import tune_models

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"


def format_optional(value, digits, scale=1):
    """A missing baseline is unavailable, never zero."""
    return "N/A" if value is None else f"{scale * value:.{digits}f}"


def main():
    digits = load_data()
    X_train, _, y_train, y_test = split_data(digits.data, digits.target)
    print("--- Day 2: Hyperparameter Tuning ---", flush=True)
    print("Outer training samples:", len(y_train), flush=True)
    print("Reserved test samples (not scored):", len(y_test), flush=True)
    searches, summaries, candidates = tune_models(X_train, y_train)
    save_csv(OUTPUT_DIR / "day2_task4_tuning_summary.csv", summaries)
    save_csv(OUTPUT_DIR / "day2_task4_tuning_candidates.csv", candidates)
    print("Configurations:", len(candidates))
    print("Cross-validation fits:", sum(s.n_splits_ * len(s.cv_results_["params"])
                                        for s in searches.values()))
    print("Best-estimator refits:", len(searches))
    print(f"{'Model':24} {'Default F1':>10} {'Best F1':>9} {'F1 SD':>8} {'Accuracy':>9} {'Gain pp':>8}")
    for r in summaries:
        default = format_optional(r["default_macro_f1"], 4)
        gain = format_optional(r["improvement_macro_f1"], 3, scale=100)
        print(f"{r['model']:24} {default:>10} "
              f"{r['best_macro_f1']:9.4f} {r['std_macro_f1']:8.4f} "
              f"{r['best_accuracy']:9.4f} {gain:>8}")
        print("  Best params:", r["best_params"])
    print("\nSelected model by mean CV macro F1:", summaries[0]["model"])
    print("Reports saved to:", OUTPUT_DIR)
    print("Final test evaluation and model persistence deferred to Task 5.")


if __name__ == "__main__":
    main()
