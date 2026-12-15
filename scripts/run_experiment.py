"""Reproduce training-side experiments, persist the winner, evaluate once."""
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

from src.reporting import save_csv
from src.cross_validation import compare_cv, N_SPLITS
from src.data_loader import load_data
from src.models import compare_models
from src.model_persistence import (evaluate_predictions, load_model, save_model,
                             verify_predictions, write_json)
from src.training import RANDOM_STATE, TEST_SIZE, split_data
from src.hyperparameter_tuning import tune_models, build_param_grids

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(*arrays):
    """Hash ordered numerical arrays using canonical dtype and byte order."""
    digest = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array, dtype="<f8")
        digest.update(str(a.shape).encode("ascii") + b"\0")
        digest.update(a.tobytes())
    return digest.hexdigest()


def run_experiment(root=ROOT, grids=None):
    """Run full workflow; reduced grids are available for automated tests."""
    root = Path(root)
    reports = root / "experiments"
    model_path = root / "models" / "best_model.joblib"
    digits = load_data()
    X_train, X_test, y_train, y_test = split_data(digits.data, digits.target)
    grids = build_param_grids() if grids is None else grids

    print("Reproducing training-side experiments...", flush=True)
    comparison = compare_models(X_train, y_train)
    cv_summary, cv_folds = compare_cv(X_train, y_train)
    searches, tuning_summary, candidates = tune_models(X_train, y_train, grids)

    # All selection decisions precede held-out predictions.
    winner = tuning_summary[0]
    selected = winner["model"]
    model = searches[selected].best_estimator_
    for filename, rows in [
        ("model_comparison.csv", comparison), ("cv_summary.csv", cv_summary),
        ("cv_folds.csv", cv_folds), ("tuning_summary.csv", tuning_summary),
        ("tuning_candidates.csv", candidates),
    ]:
        save_csv(reports / filename, rows)

    print("Selected using CV:", selected, flush=True)
    print("Saving and reloading fitted pipeline...", flush=True)
    digest = save_model(model, model_path)
    restored = load_model(model_path, digest)
    identical = verify_predictions(model, restored, X_test)
    predictions = restored.predict(X_test)
    metrics = evaluate_predictions(y_test, predictions)
    write_json(reports / "final_test_metrics.json", metrics)
    save_csv(reports / "test_predictions.csv", [
        {"test_position": i, "actual": int(actual), "predicted": int(pred)}
        for i, (actual, pred) in enumerate(zip(y_test, predictions))
    ])

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "sklearn.datasets.load_digits",
        "dataset_sha256": fingerprint(digits.data, digits.target),
        "train_sha256": fingerprint(X_train, y_train),
        "test_sha256": fingerprint(X_test, y_test),
        "features": X_train.shape[1], "classes": list(range(10)),
        "train_samples": len(y_train), "test_samples": len(y_test),
        "test_size": TEST_SIZE, "random_state": RANDOM_STATE,
        "stratified": True, "cv_folds": N_SPLITS, "cv_shuffle": True,
        "selection_metric": "mean CV macro F1",
        "tie_break": "lower CV F1 SD, then model name; within grid first candidate",
        "selected_model": selected,
        "best_params": json.loads(winner["best_params"]),
        "cv_macro_f1": winner["best_macro_f1"],
        "cv_accuracy": winner["best_accuracy"],
        "cv_macro_f1_sd": winner["std_macro_f1"],
        "parameter_grids": grids, "candidate_count": len(candidates),
        "cv_search_fits": len(candidates) * N_SPLITS,
        "search_refits": len(searches),
        "artifact": "models/best_model.joblib", "artifact_sha256": digest,
        "artifact_bytes": model_path.stat().st_size,
        "reload_predictions_identical": identical,
        "python": platform.python_version(), "platform": platform.platform(),
        "dependencies": {name: version(name) for name in
                         ("scikit-learn", "numpy", "scipy", "joblib", "threadpoolctl")},
        "evaluation_limitations": [
            "The same held-out split was evaluated on Day 1; it is not a fresh project-wide benchmark.",
            "CV winner scores may be optimistic because candidates share validation folds.",
            "Digits are 8x8 dataset samples; external handwriting performance is unverified."
        ],
    }
    write_json(reports / "best_model_info.json", metadata)
    return metadata, metrics


def main():
    print("--- Day 2: Model Persistence and Final Evaluation ---", flush=True)
    info, metrics = run_experiment()
    print("Selected model:", info["selected_model"])
    print("Best parameters:", info["best_params"])
    print(f"CV macro F1: {info['cv_macro_f1']:.4f}")
    print("Training samples:", info["train_samples"])
    print("Test samples:", metrics["samples"])
    for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        print(f"Test {metric}: {metrics[metric]:.4f}")
    print("Correct:", metrics["correct"], "Incorrect:", metrics["incorrect"])
    print("Confusion matrix (rows=actual, columns=predicted):")
    print(np.asarray(metrics["confusion_matrix"]))
    print("Reload predictions identical:", info["reload_predictions_identical"])
    print("Artifact SHA-256:", info["artifact_sha256"])
    print("Artifact bytes:", info["artifact_bytes"])
    print("Reports:", ROOT / "experiments")
    print("Model:", ROOT / info["artifact"])


if __name__ == "__main__":
    main()
