
"""Tests for randomized hyperparameter search."""

import pytest
import numpy as np

from src.data_loader import load_data
from src.training import split_data
from src.randomized_search import compare_searches


@pytest.fixture(scope="module")
def training():
    digits = load_data()

    X, _, y, _ = split_data(
        digits.data,
        digits.target,
    )

    return X, y


@pytest.fixture(scope="module")
def experiment(training):
    return compare_searches(*training, n_iter=8)


def test_candidate_counts(experiment):
    _, summary, candidates = experiment

    assert len(summary) == 2
    assert summary[0]["configurations"] == 16
    assert summary[1]["configurations"] == 8
    assert summary[0]["cv_fits"] == 80
    assert summary[1]["cv_fits"] == 40
    assert len(candidates) == 24


def test_shared_cv_folds(experiment):
    searches, _, _ = experiment

    grid = searches["GridSearchCV"]
    random = searches["RandomizedSearchCV"]

    assert grid.refit == random.refit == "macro_f1"
    assert grid.n_splits_ == random.n_splits_ == 5

    for (a, b), (c, d) in zip(grid.cv, random.cv):
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)


def test_random_candidates_match_grid_scores(experiment):
    _, summary, candidates = experiment

    grid_scores = {
        row["params"]: row["mean_macro_f1"]
        for row in candidates
        if row["method"] == "GridSearchCV"
    }

    random_rows = [
        row for row in candidates
        if row["method"] == "RandomizedSearchCV"
    ]

    assert len({row["params"] for row in random_rows}) == 8

    for row in random_rows:
        assert row["params"] in grid_scores
        assert row["mean_macro_f1"] == pytest.approx(
            grid_scores[row["params"]]
        )

    assert summary[1]["best_macro_f1"] <= (
        summary[0]["best_macro_f1"] + 1e-12
    )


def test_reproducible_sampling(training, experiment):
    _, _, first = experiment

    _, _, second = compare_searches(
        *training,
        n_iter=8,
    )

    first_params = [
        row["params"] for row in first
        if row["method"] == "RandomizedSearchCV"
    ]

    second_params = [
        row["params"] for row in second
        if row["method"] == "RandomizedSearchCV"
    ]

    assert first_params == second_params


@pytest.mark.parametrize("n_iter", [0, 17])
def test_invalid_iterations(training, n_iter):
    with pytest.raises(ValueError):
        compare_searches(*training, n_iter=n_iter)
