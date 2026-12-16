
"""Split the digits dataset and train two classification models."""

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


from src.config import RANDOM_STATE, TEST_SIZE


def split_data(X, y):
    """Return a reproducible, stratified train-test split."""

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def train_models(X_train, y_train):
    """Fit both models on training data only."""

    baseline = DummyClassifier(
        strategy="most_frequent"
    )

    logistic_model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            solver="lbfgs",
            max_iter=2000
        )),
    ])

    baseline.fit(X_train, y_train)
    logistic_model.fit(X_train, y_train)

    return {
        "baseline": baseline,
        "logistic_regression": logistic_model,
    }
