"""Read-only submission check. Run only with your own trusted model artifact."""
import csv
import json
import math
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from scripts.run_experiment import fingerprint
from src.cross_validation import make_cv
from src.data_loader import load_data
from src.model_persistence import evaluate_predictions, load_model, sha256_file
from src.training import split_data

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"logistic_regression", "knn", "svm", "random_forest"}
ALL_MODELS = MODELS | {"baseline"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-9)


def read_csv(root, filename, count):
    with (root / "experiments" / filename).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == count, f"{filename}: expected {count} rows")
    return rows


def verify(root=ROOT, *, reports_only=False):
    root = Path(root)
    reports = root / "experiments"
    info = json.loads((reports / "best_model_info.json").read_text(encoding="utf-8"))
    metrics = json.loads((reports / "final_test_metrics.json").read_text(encoding="utf-8"))
    expected = {"model_comparison.csv": 5, "cv_summary.csv": 5,
                "cv_folds.csv": 25, "tuning_summary.csv": 4,
                "tuning_candidates.csv": 49, "test_predictions.csv": 360}
    tables = {name: read_csv(root, name, count) for name, count in expected.items()}
    print("PASS: all eight reports exist; CSV row counts match")

    if not reports_only:
        require(info["python"] == platform.python_version(), "Python version differs from metadata; use the training environment")
        for name, expected_version in info["dependencies"].items():
            require(version(name) == expected_version, f"{name} version differs from metadata; use the training environment")
    require(info["artifact"] == "models/best_model.joblib", "Unexpected artifact path")
    path = root / info["artifact"]
    require(path.stat().st_size == info["artifact_bytes"], "Artifact size mismatch")
    require(sha256_file(path) == info["artifact_sha256"], "Artifact checksum mismatch")
    print("PASS: model size and SHA-256 match metadata" if reports_only else
          "PASS: training versions, model size and SHA-256 match metadata")

    digits = load_data()
    X_train, X_test, y_train, y_test = split_data(digits.data, digits.target)
    require((len(y_train), len(y_test)) == (1437, 360), "Unexpected dataset split")
    for key, actual in {"dataset_sha256": fingerprint(digits.data, digits.target),
                        "train_sha256": fingerprint(X_train, y_train),
                        "test_sha256": fingerprint(X_test, y_test)}.items():
        require(info[key] == actual, f"{key} mismatch")
    require(info["features"] == 64 and info["classes"] == list(range(10)), "Unexpected input/output contract")
    require(info["random_state"] == 42 and info["test_size"] == 0.2 and info["stratified"] is True, "Split settings mismatch")
    require(info["train_samples"] == 1437 and info["test_samples"] == 360, "Metadata split size mismatch")
    print("PASS: dataset and split fingerprints match")

    comparison = tables["model_comparison.csv"]
    require({r["model"] for r in comparison} == ALL_MODELS, "Missing comparison models")
    require(all((int(r["fit_samples"]), int(r["validation_samples"])) == (1149, 288) for r in comparison), "Holdout sizes mismatch")
    cv_summary = tables["cv_summary.csv"]
    folds = tables["cv_folds.csv"]
    require({r["model"] for r in cv_summary} == ALL_MODELS, "Missing CV models")
    sizes = {i: (len(fit), len(val)) for i, (fit, val) in enumerate(make_cv().split(X_train, y_train), 1)}
    for row in cv_summary:
        model_rows = [r for r in folds if r["model"] == row["model"]]
        require(sorted(int(r["fold"]) for r in model_rows) == list(range(1, 6)), "Missing or duplicate folds")
        require(all((int(r["fit_samples"]), int(r["validation_samples"])) == sizes[int(r["fold"])] for r in model_rows), "CV fold sizes mismatch")
        for metric, source in [("accuracy", "validation_accuracy"), ("macro_f1", "validation_macro_f1")]:
            vals = [float(r[source]) for r in model_rows]
            require(close(row[f"mean_{metric}"], np.mean(vals)) and close(row[f"std_{metric}"], np.std(vals)), "CV summary inconsistent with fold scores")
    print("PASS: shared fold sizes and CV summary statistics")

    candidates = tables["tuning_candidates.csv"]
    summary = tables["tuning_summary.csv"]
    counts = {"logistic_regression": 5, "knn": 10, "svm": 16, "random_forest": 18}
    require(Counter(r["model"] for r in candidates) == counts, "Candidate counts mismatch")
    require({r["model"] for r in summary} == MODELS, "Tuning models mismatch")
    require((info["candidate_count"], info["cv_search_fits"], info["search_refits"], info["cv_folds"]) == (49, 245, 4, 5), "Search metadata mismatch")
    require(set(info["parameter_grids"]) == MODELS, "Grid metadata mismatch")
    for row in summary:
        name = row["model"]
        rows = [r for r in candidates if r["model"] == name]
        canonical = lambda x: json.dumps(x, sort_keys=True)
        require(Counter(canonical(json.loads(r["params"])) for r in rows) == Counter(canonical(p) for p in ParameterGrid(info["parameter_grids"][name])), "Grid candidates inconsistent with metadata")
        for r in rows:
            vals = [float(r[f"fold_{i}_macro_f1"]) for i in range(1, 6)]
            require(close(r["mean_macro_f1"], np.mean(vals)) and close(r["std_macro_f1"], np.std(vals)), "Tuning statistics mismatch")
        best = max(rows, key=lambda r: float(r["mean_macro_f1"]))
        default = [r for r in rows if r["is_default"].lower() == "true"]
        require(len(default) == 1, "Expected exactly one default configuration")
        require(int(row["configurations"]) == len(rows), "Summary configuration count mismatch")
        require(json.loads(row["best_params"]) == json.loads(best["params"]) and close(row["best_macro_f1"], best["mean_macro_f1"]), "Best candidate mismatch")
        require(close(row["default_macro_f1"], default[0]["mean_macro_f1"]), "Default score mismatch")
        require(close(row["default_macro_f1"], next(r["mean_macro_f1"] for r in cv_summary if r["model"] == name)), "Default tuning score differs from Task 3")
        require(close(row["improvement_macro_f1"], float(row["best_macro_f1"]) - float(row["default_macro_f1"])), "Gain mismatch")
        require(close(row["std_macro_f1"], best["std_macro_f1"]) and close(row["best_accuracy"], best["mean_accuracy"]), "Best candidate statistics mismatch")
    winner = min(summary, key=lambda r: (-float(r["best_macro_f1"]), float(r["std_macro_f1"]), r["model"]))
    require(info["selected_model"] == winner["model"] == "svm", "Selected model does not match recorded Day 2 winner")
    require(info["best_params"] == json.loads(winner["best_params"]), "Winning parameters mismatch")
    require(close(info["cv_macro_f1"], winner["best_macro_f1"]) and close(info["cv_accuracy"], winner["best_accuracy"]) and close(info["cv_macro_f1_sd"], winner["std_macro_f1"]), "Winner metrics mismatch")
    print("PASS: 49 configurations, tuning statistics and CV-based selection")

    if reports_only:
        rows = tables["test_predictions.csv"]
        require([int(r["test_position"]) for r in rows] == list(range(360)), "Prediction positions mismatch")
        require(np.array_equal(y_test, [int(r["actual"]) for r in rows]), "Actual labels mismatch")
        saved_predictions = [int(r["predicted"]) for r in rows]
        require(all(p in range(10) for p in saved_predictions), "Invalid saved digit")
        actual = evaluate_predictions(y_test, saved_predictions)
        for key, val in actual.items():
            require(close(val, metrics[key]) if isinstance(val, float) else val == metrics[key], f"Final metric mismatch: {key}")
        print("PASS: saved prediction labels and reported metrics are consistent")
        print("REPORT-ONLY CHECK PASSED (model not loaded; full verification still required)")
        return

    # A checksum is not proof of trust. Load only the artifact you generated.
    model = load_model(path, info["artifact_sha256"])
    require(isinstance(model, Pipeline), "Expected fitted pipeline")
    scaler, classifier = model.named_steps["scaler"], model.named_steps["classifier"]
    require(isinstance(scaler, StandardScaler) and isinstance(classifier, SVC), "Unexpected pipeline components")
    require(classifier.kernel == "rbf" and all(model.get_params()[k] == v for k, v in info["best_params"].items()), "Fitted model parameters mismatch")
    require(np.all(np.asarray(scaler.n_samples_seen_) == len(y_train)) and np.allclose(scaler.mean_, X_train.mean(axis=0)), "Scaler training statistics mismatch")
    preds = model.predict(X_test)
    rows = tables["test_predictions.csv"]
    require([int(r["test_position"]) for r in rows] == list(range(360)), "Prediction positions mismatch")
    require(np.array_equal(y_test, [int(r["actual"]) for r in rows]), "Actual labels mismatch")
    require(np.array_equal(preds, [int(r["predicted"]) for r in rows]), "Reloaded predictions differ from saved predictions")
    actual = evaluate_predictions(y_test, preds)
    for key, val in actual.items():
        require(close(val, metrics[key]) if isinstance(val, float) else val == metrics[key], f"Final metric mismatch: {key}")
    require(info["reload_predictions_identical"] is True, "Prior reload verification not recorded")
    print("PASS: saved pipeline, all 360 predictions and final metrics match")
    print(f"Accuracy: {actual['accuracy']:.4f} | Macro F1: {actual['macro_f1']:.4f}")
    print(f"Correct: {actual['correct']} | Incorrect: {actual['incorrect']}")
    print("SUBMISSION CHECK PASSED (no retraining; no files changed)")


if __name__ == "__main__":
    verify()
