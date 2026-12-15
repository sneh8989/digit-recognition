"""Tests for evaluation calculations, error analysis and report generation."""

import csv
import json

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from src.data_loader import load_data
from src.evaluation import calculate_metrics, evaluate_models, save_errors
from src.training import split_data, train_models


def test_known_metrics():
    # Ten classes, each occurring once; class 1 is mistaken for 0.
    actual = np.arange(10)
    predicted = np.array([0, 0, 2, 3, 4, 5, 6, 7, 8, 9])
    m = calculate_metrics(actual, predicted)
    assert m["accuracy"] == pytest.approx(0.9)
    assert m["precision_macro"] == pytest.approx(0.85)
    assert m["recall_macro"] == pytest.approx(0.9)
    assert m["f1_macro"] == pytest.approx((8 + 2 / 3) / 10)
    assert m["incorrect_count"] == 1


def test_confusion_matrix_orientation():
    m = calculate_metrics([1, 1, 2], [2, 1, 2])
    matrix = np.asarray(m["confusion_matrix"])
    assert matrix.shape == (10, 10)
    assert matrix[1, 2] == 1
    assert matrix[2, 1] == 0
    assert matrix.sum() == 3
    assert np.trace(matrix) == 2


def test_zero_division_for_majority_baseline():
    m = calculate_metrics(np.arange(10), np.zeros(10, dtype=int))
    assert m["accuracy"] == pytest.approx(0.1)
    assert m["precision_macro"] == pytest.approx(0.01)
    assert m["recall_macro"] == pytest.approx(0.1)
    assert m["f1_macro"] == pytest.approx(2 / 110)


def test_error_csv_matches_predictions(tmp_path):
    X = np.zeros((3, 64))
    save_errors(X, [0, 1, 2], [0, 3, 4], "demo", tmp_path)
    with (tmp_path / "demo_errors.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows == [
        {"test_index": "1", "actual": "1", "predicted": "3"},
        {"test_index": "2", "actual": "2", "predicted": "4"},
    ]
    assert (tmp_path / "demo_incorrect_predictions.png").stat().st_size > 0


def test_no_errors_case(tmp_path):
    save_errors(np.zeros((2, 64)), [0, 1], [0, 1], "perfect", tmp_path)
    with (tmp_path / "perfect_errors.csv").open(newline="") as file:
        assert list(csv.DictReader(file)) == []
    assert (tmp_path / "perfect_incorrect_predictions.png").stat().st_size > 0


def test_full_evaluation_exports(tmp_path):
    digits = load_data()
    X_train, X_test, y_train, y_test = split_data(digits.data, digits.target)
    models = train_models(X_train, y_train)
    results = evaluate_models(models, X_test, y_test, tmp_path)
    assert set(results) == {"baseline", "logistic_regression"}
    assert results["logistic_regression"]["accuracy"] > results["baseline"]["accuracy"]
    with (tmp_path / "metrics.json").open() as file:
        assert json.load(file) == results
    for name, m in results.items():
        matrix = np.asarray(m["confusion_matrix"])
        assert matrix.sum() == len(y_test)
        assert m["accuracy"] == pytest.approx(np.trace(matrix) / len(y_test))
        assert m["incorrect_count"] == len(y_test) - np.trace(matrix)
        with (tmp_path / f"{name}_errors.csv").open(newline="") as file:
            assert len(list(csv.DictReader(file))) == m["incorrect_count"]
        for suffix in ("confusion_matrix.png", "incorrect_predictions.png"):
            assert (tmp_path / f"{name}_{suffix}").stat().st_size > 0
