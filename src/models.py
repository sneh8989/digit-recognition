"""Create unfitted classifiers and compare them on training-side validation."""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.training import RANDOM_STATE


def build_models():
    """Return four fresh estimators with fixed initial configurations."""
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(solver="lbfgs", max_iter=2000)),
        ]),
        "knn": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "svm": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="rbf", C=1.0, gamma="scale")),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=1
        ),
    }


def split_validation(X_train, y_train):
    """Split only the outer training set; leave its test set untouched."""
    return train_test_split(
        X_train, y_train, test_size=0.2,
        random_state=RANDOM_STATE, stratify=y_train,
    )


def compare_models(X_train, y_train):
    """Return preliminary metrics from a common inner validation split."""
    X_fit, X_val, y_fit, y_val = split_validation(X_train, y_train)
    models = {"baseline": DummyClassifier(strategy="most_frequent")}
    models.update(build_models())
    results = []

    for name, model in models.items():
        model.fit(X_fit, y_fit)
        predictions = model.predict(X_val)
        results.append({
            "model": name,
            "accuracy": float(accuracy_score(y_val, predictions)),
            "macro_f1": float(f1_score(
                y_val, predictions, labels=list(range(10)),
                average="macro", zero_division=0,
            )),
            "fit_samples": len(y_fit),
            "validation_samples": len(y_val),
        })

    return results
