"""Verify folds, stratification, fold metrics and report exports."""
import csv
import numpy as np
import pytest
from sklearn.metrics import f1_score
from src.reporting import save_csv
from src.cross_validation import compare_cv, make_cv
from src.data_loader import load_data
from src.models import build_models
from src.training import split_data


@pytest.fixture(scope="module")
def training_data():
    digits = load_data()
    X, _, y, _ = split_data(digits.data, digits.target)
    return X, y


@pytest.fixture(scope="module")
def results(training_data):
    return compare_cv(*training_data)


def test_folds_disjoint_and_complete(training_data):
    X, y = training_data
    folds = list(make_cv().split(X, y))
    assert len(folds) == 5
    validation = []
    for fit, val in folds:
        assert not set(fit).intersection(val)
        assert set(fit).union(val) == set(range(len(y)))
        validation.extend(val)
    np.testing.assert_array_equal(np.sort(validation), np.arange(len(y)))


def test_folds_reproducible_and_stratified(training_data):
    X, y = training_data
    first, second = list(make_cv().split(X, y)), list(make_cv().split(X, y))
    for (fit, val), (fit2, val2) in zip(first, second):
        np.testing.assert_array_equal(fit, fit2)
        np.testing.assert_array_equal(val, val2)
        for idx in (fit, val):
            assert set(y[idx]) == set(range(10))
            np.testing.assert_allclose(np.bincount(y[idx]) / len(idx),
                                       np.bincount(y) / len(y), atol=0.01, rtol=0)


def test_all_models_and_shared_fold_sizes(results, training_data):
    summaries, details = results
    X, y = training_data
    assert len(summaries) == 5 and len(details) == 25
    assert {r["model"] for r in summaries} == set(build_models()) | {"baseline"}
    expected = [(len(a), len(b)) for a, b in make_cv().split(X, y)]
    for r in summaries:
        rows = [d for d in details if d["model"] == r["model"]]
        assert [d["fold"] for d in rows] == list(range(1, 6))
        assert [(d["fit_samples"], d["validation_samples"]) for d in rows] == expected
        for d in rows:
            for metric in ("train_accuracy", "validation_accuracy", "train_macro_f1", "validation_macro_f1"):
                assert 0 <= d[metric] <= 1


def test_summary_statistics_and_ranking(results):
    summaries, details = results
    means = [r["mean_macro_f1"] for r in summaries]
    assert means == sorted(means, reverse=True)
    for r in summaries:
        rows = [d for d in details if d["model"] == r["model"]]
        f1 = [d["validation_macro_f1"] for d in rows]
        acc = [d["validation_accuracy"] for d in rows]
        train = [d["train_macro_f1"] for d in rows]
        assert r["mean_macro_f1"] == pytest.approx(np.mean(f1))
        assert r["std_macro_f1"] == pytest.approx(np.std(f1, ddof=0))
        assert r["mean_accuracy"] == pytest.approx(np.mean(acc))
        assert r["std_accuracy"] == pytest.approx(np.std(acc, ddof=0))
        assert r["mean_train_macro_f1"] == pytest.approx(np.mean(train))
        assert r["macro_f1_gap"] == pytest.approx(np.mean(train) - np.mean(f1))


def test_manual_fold_matches_pipeline_score(results, training_data):
    X, y = training_data
    fit, val = next(make_cv().split(X, y))
    model = build_models()["svm"].fit(X[fit], y[fit])
    np.testing.assert_allclose(model.named_steps["scaler"].mean_, X[fit].mean(axis=0))
    score = f1_score(y[val], model.predict(X[val]), labels=list(range(10)),
                     average="macro", zero_division=0)
    row = next(d for d in results[1] if d["model"] == "svm" and d["fold"] == 1)
    assert row["validation_macro_f1"] == pytest.approx(score)


def test_csv_exports(results, tmp_path):
    for name, rows in zip(("summary.csv", "folds.csv"), results):
        path = tmp_path / "reports" / name
        save_csv(path, rows)
        with path.open(newline="", encoding="utf-8") as file:
            actual = list(csv.DictReader(file))
        assert actual == [{key: str(value) for key, value in row.items()} for row in rows]
