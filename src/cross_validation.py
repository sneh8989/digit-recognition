"""Compare models on shared stratified folds of the training set."""
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import make_scorer, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from src.models import build_models
from src.training import RANDOM_STATE

N_SPLITS = 5
SCORING = {
    "accuracy": "accuracy",
    "macro_f1": make_scorer(f1_score, labels=list(range(10)),
                           average="macro", zero_division=0),
}


def make_cv():
    """Return a reproducible splitter for experiments and later tuning."""
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                           random_state=RANDOM_STATE)


def compare_cv(X_train, y_train):
    """Return summaries and per-fold records using outer training data only."""
    folds = list(make_cv().split(X_train, y_train))
    models = {"baseline": DummyClassifier(strategy="most_frequent")}
    models.update(build_models())
    summaries, details = [], []

    for name, model in models.items():
        scores = cross_validate(
            model, X_train, y_train, cv=folds, scoring=SCORING,
            return_train_score=True, n_jobs=1, error_score="raise",
        )
        for i, (fit_idx, val_idx) in enumerate(folds):
            details.append({
                "model": name, "fold": i + 1,
                "fit_samples": len(fit_idx), "validation_samples": len(val_idx),
                "train_accuracy": float(scores["train_accuracy"][i]),
                "validation_accuracy": float(scores["test_accuracy"][i]),
                "train_macro_f1": float(scores["train_macro_f1"][i]),
                "validation_macro_f1": float(scores["test_macro_f1"][i]),
                "fit_seconds": float(scores["fit_time"][i]),
                "validation_score_seconds": float(scores["score_time"][i]),
            })
        val_f1 = scores["test_macro_f1"]
        train_f1 = scores["train_macro_f1"]
        summaries.append({
            "model": name,
            "mean_accuracy": float(np.mean(scores["test_accuracy"])),
            "std_accuracy": float(np.std(scores["test_accuracy"], ddof=0)),
            "mean_macro_f1": float(np.mean(val_f1)),
            "std_macro_f1": float(np.std(val_f1, ddof=0)),
            "mean_train_macro_f1": float(np.mean(train_f1)),
            "macro_f1_gap": float(np.mean(train_f1) - np.mean(val_f1)),
            "mean_fit_seconds": float(np.mean(scores["fit_time"])),
            "mean_validation_score_seconds": float(np.mean(scores["score_time"])),
        })
    summaries.sort(key=lambda row: row["mean_macro_f1"], reverse=True)
    return summaries, details
