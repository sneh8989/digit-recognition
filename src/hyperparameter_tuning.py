"""Tune four classifiers using only the outer training dataset."""
import json
from sklearn.model_selection import GridSearchCV, ParameterGrid
from src.cross_validation import make_cv, SCORING
from src.models import build_models


def default_candidate_params(name, model):
    """Resolve the project's effective default for the regularization API."""
    defaults = model.get_params(deep=True)
    if name == "logistic_regression" and "classifier__alpha" in defaults:
        # Task 3 default C=1 corresponds to alpha=1. A deprecated C
        # may be represented by a sentinel instead of a number.
        defaults["classifier__alpha"] = 1.0
        defaults["classifier__C"] = 1.0
    return defaults


def build_param_grids():
    """Return grids containing each model's Task 3 configuration."""
    params = build_models()["logistic_regression"].get_params(deep=True)
    logistic_grid = (
        {"classifier__alpha": [100, 10, 1, 0.1, 0.01]}
        if "classifier__alpha" in params
        else {"classifier__C": [0.01, 0.1, 1, 10, 100]}
    )
    return {
        "logistic_regression": logistic_grid,
        "knn": {"classifier__n_neighbors": [3, 5, 7, 9, 11],
                "classifier__weights": ["uniform", "distance"]},
        "svm": {"classifier__C": [0.1, 1, 10, 100],
                "classifier__gamma": ["scale", 0.001, 0.01, 0.1]},
        "random_forest": {"n_estimators": [100, 200],
                          "max_depth": [None, 10, 20],
                          "min_samples_leaf": [1, 2, 4]},
    }


def tune_models(X_train, y_train, grids=None):
    """Return fitted searches, ranked summaries and all candidate scores.

    Optional grids permit fast unit tests. Production uses full grids.
    No test-set inputs are accepted.
    """
    models = build_models()
    grids = build_param_grids() if grids is None else grids
    if set(grids) != set(models):
        raise ValueError("A parameter grid is required for each classifier")
    folds = list(make_cv().split(X_train, y_train))
    searches, summaries, candidates = {}, [], []
    for name, model in models.items():
        defaults = default_candidate_params(name, model)
        search = GridSearchCV(
            estimator=model, param_grid=grids[name], cv=folds,
            scoring=SCORING, refit="macro_f1", return_train_score=True,
            n_jobs=1, error_score="raise",
        )
        search.fit(X_train, y_train)
        searches[name] = search
        r = search.cv_results_
        default_score = None
        for i, params in enumerate(r["params"]):
            is_default = all(defaults[k] == v for k, v in params.items())
            row = {
                "model": name,
                "params": json.dumps(params, sort_keys=True),
                "is_default": is_default,
                "mean_accuracy": float(r["mean_test_accuracy"][i]),
                "std_accuracy": float(r["std_test_accuracy"][i]),
                "mean_macro_f1": float(r["mean_test_macro_f1"][i]),
                "std_macro_f1": float(r["std_test_macro_f1"][i]),
                "mean_train_macro_f1": float(r["mean_train_macro_f1"][i]),
                "rank_macro_f1": int(r["rank_test_macro_f1"][i]),
                "mean_fit_seconds": float(r["mean_fit_time"][i]),
                "mean_score_seconds": float(r["mean_score_time"][i]),
            }
            for j in range(len(folds)):
                row[f"fold_{j+1}_macro_f1"] = float(r[f"split{j}_test_macro_f1"][i])
            candidates.append(row)
            if is_default:
                default_score = row["mean_macro_f1"]
        i = search.best_index_
        best_f1 = float(search.best_score_)
        summaries.append({
            "model": name,
            "configurations": len(list(ParameterGrid(grids[name]))),
            "best_params": json.dumps(search.best_params_, sort_keys=True),
            "default_macro_f1": default_score,
            "best_macro_f1": best_f1,
            "improvement_macro_f1": (best_f1 - default_score
                                      if default_score is not None else None),
            "best_accuracy": float(r["mean_test_accuracy"][i]),
            "std_macro_f1": float(r["std_test_macro_f1"][i]),
            "train_macro_f1": float(r["mean_train_macro_f1"][i]),
            "macro_f1_gap": float(r["mean_train_macro_f1"][i]) - best_f1,
            "mean_fit_seconds": float(r["mean_fit_time"][i]),
        })
    # Mean F1 first; exact cross-model ties prefer lower SD, then name.
    # GridSearchCV chooses first candidate on exact within-grid ties.
    summaries.sort(key=lambda row: (-row["best_macro_f1"],
                                    row["std_macro_f1"], row["model"]))
    return searches, summaries, candidates
