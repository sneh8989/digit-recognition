"""Check tuning mechanics cheaply using smaller grids on training data."""
import csv
import json
import numpy as np
import pytest
from sklearn.model_selection import ParameterGrid, cross_validate
from sklearn.metrics import f1_score
from src.reporting import save_csv
from src.cross_validation import make_cv, SCORING
from src.data_loader import load_data
from src.models import build_models
from src.training import split_data
from src.hyperparameter_tuning import build_param_grids, tune_models, default_candidate_params
from scripts.tune_models import format_optional


@pytest.fixture(scope="module")
def training():
    digits = load_data()
    X, _, y, _ = split_data(digits.data, digits.target)
    return X, y


@pytest.fixture(scope="module")
def tuned(training):
    key = next(iter(build_param_grids()["logistic_regression"]))
    grids = {
        "logistic_regression": {key: [10, 1] if key.endswith("__alpha") else [0.1, 1]},
        "knn": {"classifier__n_neighbors": [3, 5]},
        "svm": {"classifier__C": [1, 10]},
        "random_forest": {"n_estimators": [5, 10]},
    }
    return tune_models(*training, grids=grids)


def test_full_grids_valid_and_include_defaults():
    grids = build_param_grids()
    assert {k: len(list(ParameterGrid(v))) for k, v in grids.items()} == {
        "logistic_regression": 5, "knn": 10, "svm": 16, "random_forest": 18}
    for name, model in build_models().items():
        defaults = default_candidate_params(name, model)
        assert any(all(defaults[k] == v for k, v in p.items())
                   for p in ParameterGrid(grids[name]))
        for p in ParameterGrid(grids[name]):
            model.set_params(**p)


def test_searches_share_training_folds_and_scoring(tuned, training):
    searches, _, _ = tuned
    expected = list(make_cv().split(*training))
    assert set(searches) == set(build_models())
    for s in searches.values():
        assert s.n_splits_ == 5 and s.refit == "macro_f1"
        for (a, b), (c, d) in zip(s.cv, expected):
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(b, d)


def test_candidate_scores_and_selection(tuned):
    searches, summaries, candidates = tuned
    assert len(candidates) == 8 and len(summaries) == 4
    assert [r["best_macro_f1"] for r in summaries] == sorted(
        [r["best_macro_f1"] for r in summaries], reverse=True)
    for row in candidates:
        values = [row[f"fold_{j}_macro_f1"] for j in range(1, 6)]
        assert row["mean_macro_f1"] == pytest.approx(np.mean(values))
        assert row["std_macro_f1"] == pytest.approx(np.std(values))
    for row in summaries:
        s = searches[row["model"]]
        assert row["best_macro_f1"] == pytest.approx(s.best_score_)
        assert json.loads(row["best_params"]) == s.best_params_
        assert s.best_score_ == max(s.cv_results_["mean_test_macro_f1"])
        if row["default_macro_f1"] is not None:
            assert row["improvement_macro_f1"] >= -1e-12


def test_refitted_models_use_full_training_data(tuned, training):
    X, y = training
    for name, s in tuned[0].items():
        model = s.best_estimator_
        assert model.predict(X[:10]).shape == (10,)
        if name != "random_forest":
            np.testing.assert_allclose(model.named_steps["scaler"].mean_, X.mean(axis=0))
        else:
            assert model.n_features_in_ == X.shape[1]


def test_manual_fold_matches_search(tuned, training):
    X, y = training
    s = tuned[0]["svm"]
    fit, val = s.cv[0]
    model = build_models()["svm"].set_params(**s.best_params_)
    model.fit(X[fit], y[fit])
    score = f1_score(y[val], model.predict(X[val]), labels=list(range(10)),
                     average="macro", zero_division=0)
    assert score == pytest.approx(s.cv_results_["split0_test_macro_f1"][s.best_index_])


def test_csv_exports(tuned, tmp_path):
    for filename, rows in zip(("summary.csv", "candidates.csv"), tuned[1:]):
        path = tmp_path / filename
        save_csv(path, rows)
        with path.open(newline="", encoding="utf-8") as f:
            saved = list(csv.DictReader(f))
        assert len(saved) == len(rows)
        assert saved[0]["model"] == rows[0]["model"]


def test_logistic_default_matches_original_cv(tuned, training):
    X, y = training
    row = next(r for r in tuned[1] if r["model"] == "logistic_regression")
    original = cross_validate(build_models()["logistic_regression"], X, y,
                              cv=make_cv(), scoring=SCORING, error_score="raise")
    assert row["default_macro_f1"] is not None
    assert row["default_macro_f1"] == pytest.approx(np.mean(original["test_macro_f1"]), abs=1e-12)
    assert row["improvement_macro_f1"] >= -1e-12


def test_deprecated_default_sentinel_and_missing_format():
    class NewAPI:
        def get_params(self, deep=True):
            return {"classifier__C": "deprecated", "classifier__alpha": 1.0}
    defaults = default_candidate_params("logistic_regression", NewAPI())
    assert defaults["classifier__C"] == defaults["classifier__alpha"] == 1.0
    assert format_optional(None, 4) == "N/A"
    assert format_optional(None, 3, scale=100) == "N/A"
    assert format_optional(0.0125, 3, scale=100) == "1.250"
