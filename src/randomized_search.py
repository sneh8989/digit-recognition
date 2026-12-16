
"""Compare exhaustive and randomized SVM tuning."""

import json
from time import perf_counter

from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    ParameterGrid,
)

from src.config import RANDOM_STATE
from src.cross_validation import make_cv, SCORING
from src.models import build_models
from src.hyperparameter_tuning import build_param_grids


def compare_searches(X_train, y_train, n_iter=8):
    """Compare both search methods on identical training folds."""

    grid = build_param_grids()["svm"]
    total_candidates = len(list(ParameterGrid(grid)))

    if not 1 <= n_iter <= total_candidates:
        raise ValueError("Invalid number of search iterations")

    folds = list(make_cv().split(X_train, y_train))

    common = {
        "cv": folds,
        "scoring": SCORING,
        "refit": "macro_f1",
        "n_jobs": 1,
        "error_score": "raise",
        "return_train_score": True,
    }

    searches = {
        "GridSearchCV": GridSearchCV(
            estimator=build_models()["svm"],
            param_grid=grid,
            **common,
        ),
        "RandomizedSearchCV": RandomizedSearchCV(
            estimator=build_models()["svm"],
            param_distributions=grid,
            n_iter=n_iter,
            random_state=RANDOM_STATE,
            **common,
        ),
    }

    summary = []
    candidates = []

    for name, search in searches.items():

        start = perf_counter()
        search.fit(X_train, y_train)
        elapsed = perf_counter() - start

        results = search.cv_results_
        best_index = search.best_index_
        count = len(results["params"])

        summary.append({
            "method": name,
            "model": "svm",
            "configurations": count,
            "cv_folds": len(folds),
            "cv_fits": count * len(folds),
            "best_params": json.dumps(
                search.best_params_, sort_keys=True
            ),
            "best_macro_f1": float(search.best_score_),
            "best_accuracy": float(
                results["mean_test_accuracy"][best_index]
            ),
            "std_macro_f1": float(
                results["std_test_macro_f1"][best_index]
            ),
            "search_seconds": elapsed,
        })

        for i, params in enumerate(results["params"]):
            candidates.append({
                "method": name,
                "params": json.dumps(
                    params, sort_keys=True
                ),
                "mean_macro_f1": float(
                    results["mean_test_macro_f1"][i]
                ),
                "std_macro_f1": float(
                    results["std_test_macro_f1"][i]
                ),
                "mean_accuracy": float(
                    results["mean_test_accuracy"][i]
                ),
                "rank": int(
                    results["rank_test_macro_f1"][i]
                ),
            })

    return searches, summary, candidates
