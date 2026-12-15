"""Verify artifact integrity, metrics and end-to-end experiment exports."""
import csv
import json

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from scripts import run_experiment as experiment_runner
from src.data_loader import load_data
from src.models import build_models
from src.model_persistence import (evaluate_predictions, load_model, save_model,
                             sha256_file, verify_predictions)
from src.training import split_data
from src.hyperparameter_tuning import build_param_grids, default_candidate_params


@pytest.fixture(scope="module")
def fitted():
    digits = load_data()
    X_train, X_test, y_train, _ = split_data(digits.data, digits.target)
    return build_models()["svm"].fit(X_train, y_train), X_test


def test_model_round_trip(tmp_path, fitted):
    model, X_test = fitted
    path = tmp_path / "model.joblib"
    digest = save_model(model, path)
    restored = load_model(path, digest)
    assert digest == sha256_file(path)
    assert verify_predictions(model, restored, X_test)
    assert np.array_equal(model.named_steps["scaler"].mean_,
                          restored.named_steps["scaler"].mean_)


def test_tampered_model_rejected(tmp_path, fitted):
    path = tmp_path / "model.joblib"
    digest = save_model(fitted[0], path)
    with path.open("ab") as file:
        file.write(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        load_model(path, digest)


def test_unfitted_model_rejected(tmp_path):
    with pytest.raises(NotFittedError):
        save_model(build_models()["svm"], tmp_path / "model.joblib")


def test_prediction_mismatch_rejected(fitted):
    class WrongModel:
        def predict(self, X):
            return (fitted[0].predict(X) + 1) % 10
    with pytest.raises(ValueError, match="predictions differ"):
        verify_predictions(fitted[0], WrongModel(), fitted[1])


def test_final_metrics():
    result = evaluate_predictions([0, 1, 2, 3], [0, 1, 0, 3])
    assert result["accuracy"] == 0.75
    assert result["correct"] == 3 and result["incorrect"] == 1
    assert result["confusion_matrix"][2][0] == 1
    assert len(result["confusion_matrix"]) == 10


def test_experiment_exports_and_training_only_selection(tmp_path, monkeypatch):
    grids = {name: {key: [default_candidate_params(name, model)[key]]
                    for key in build_param_grids()[name]}
             for name, model in build_models().items()}
    digits = load_data()
    X_train, X_test, y_train, y_test = split_data(digits.data, digits.target)
    original_tune = experiment_runner.tune_models
    def spy(X, y, grids):
        assert np.array_equal(X, X_train)
        assert np.array_equal(y, y_train)
        return original_tune(X, y, grids)
    monkeypatch.setattr(experiment_runner, "tune_models", spy)
    info, metrics = experiment_runner.run_experiment(tmp_path, grids)
    reports = tmp_path / "experiments"
    for filename, count in [("model_comparison.csv", 5), ("cv_summary.csv", 5),
                            ("cv_folds.csv", 25), ("tuning_summary.csv", 4),
                            ("tuning_candidates.csv", 4), ("test_predictions.csv", 360)]:
        with (reports / filename).open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == count
        if filename == "tuning_summary.csv":
            assert info["selected_model"] == rows[0]["model"]
    assert json.loads((reports / "best_model_info.json").read_text()) == info
    assert json.loads((reports / "final_test_metrics.json").read_text()) == metrics
    model = load_model(tmp_path / info["artifact"], info["artifact_sha256"])
    assert metrics == evaluate_predictions(y_test, model.predict(X_test))
    assert info["reload_predictions_identical"] is True
    assert info["train_samples"] == 1437 and info["test_samples"] == 360
