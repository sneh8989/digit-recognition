"""Automated checks for the training workflow."""

import numpy as np
import pytest

from src.data_loader import load_data
from src.training import split_data, train_models


@pytest.fixture(scope="module")
def split():
    digits = load_data()
    return split_data(digits.data, digits.target)


@pytest.fixture(scope="module")
def models(split):
    X_train, _, y_train, _ = split
    return train_models(X_train, y_train)


def test_split_dimensions(split):
    X_train, X_test, y_train, y_test = split
    assert X_train.shape == (1437, 64)
    assert X_test.shape == (360, 64)
    assert y_train.shape == (1437,)
    assert y_test.shape == (360,)


def test_split_reproducible(split):
    digits = load_data()
    repeated = split_data(digits.data, digits.target)
    for original, new in zip(split, repeated):
        np.testing.assert_array_equal(original, new)


def test_stratification(split):
    _, _, y_train, y_test = split
    np.testing.assert_array_equal(np.unique(y_train), np.arange(10))
    np.testing.assert_array_equal(np.unique(y_test), np.arange(10))
    train_proportions = np.bincount(y_train, minlength=10) / len(y_train)
    test_proportions = np.bincount(y_test, minlength=10) / len(y_test)
    np.testing.assert_allclose(train_proportions, test_proportions, atol=0.01, rtol=0)


def test_baseline_predicts_majority_class(split, models):
    X_train, _, y_train, _ = split
    majority = np.argmax(np.bincount(y_train))
    np.testing.assert_array_equal(
        models["baseline"].predict(X_train[:10]), np.full(10, majority)
    )


def test_pipeline_scaler_uses_training_data(split, models):
    X_train, _, _, _ = split
    scaler = models["logistic_regression"].named_steps["scaler"]
    np.testing.assert_allclose(scaler.mean_, X_train.mean(axis=0))
    np.testing.assert_array_equal(scaler.n_samples_seen_, len(X_train))


def test_pipeline_prediction_shape(split, models):
    X_train, _, _, _ = split
    predictions = models["logistic_regression"].predict(X_train[:10])
    assert predictions.shape == (10,)
    assert np.isin(predictions, np.arange(10)).all()
