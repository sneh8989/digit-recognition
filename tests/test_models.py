"""Verify model factory, validation protocol and comparison results."""

import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from sklearn.exceptions import NotFittedError

from src.data_loader import load_data
from src.models import build_models, compare_models, split_validation
from src.training import split_data


@pytest.fixture(scope="module")
def training_data():
    digits = load_data()
    X_train, _, y_train, _ = split_data(digits.data, digits.target)
    return X_train, y_train


@pytest.fixture(scope="module")
def comparison(training_data):
    return compare_models(*training_data)


def test_four_fresh_models():
    models = build_models()
    assert set(models) == {"logistic_regression", "knn", "svm", "random_forest"}
    fresh = build_models()
    for name, model in models.items():
        assert model is not fresh[name]
        with pytest.raises(NotFittedError):
            check_is_fitted(model)


def test_preprocessing_pipelines():
    models = build_models()
    for name in ("logistic_regression", "knn", "svm"):
        assert isinstance(models[name], Pipeline)
        assert list(models[name].named_steps) == ["scaler", "classifier"]


def test_validation_sizes_and_disjoint_indices(training_data):
    _, y = training_data
    indices = np.arange(len(y))
    fit, val, _, _ = split_validation(indices, y)
    assert len(fit) == 1149 and len(val) == 288
    assert not set(fit).intersection(val)
    assert set(fit).union(val) == set(indices)


def test_validation_reproducible_and_stratified(training_data):
    X, y = training_data
    first = split_validation(X, y)
    second = split_validation(X, y)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    for subset in (first[2], first[3]):
        assert set(subset) == set(range(10))
        np.testing.assert_allclose(
            np.bincount(subset) / len(subset),
            np.bincount(y) / len(y), atol=0.01, rtol=0,
        )


def test_comparison_metrics_and_equal_sample_counts(comparison):
    assert len(comparison) == 5
    assert {r["model"] for r in comparison} == set(build_models()) | {"baseline"}
    for row in comparison:
        assert 0 <= row["accuracy"] <= 1
        assert 0 <= row["macro_f1"] <= 1
        assert row["fit_samples"] == 1149
        assert row["validation_samples"] == 288


def test_comparison_reproducibility(training_data, comparison):
    assert compare_models(*training_data) == comparison
