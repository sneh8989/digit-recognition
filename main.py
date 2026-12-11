
"""Run the digit recognition training workflow."""

import numpy as np

from src.data_loader import load_data
from src.train import split_data, train_models


def main():
    digits = load_data()

    X_train, X_test, y_train, y_test = split_data(
        digits.data,
        digits.target
    )

    print("--- Train-Test Split ---")
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)
    print("y_train shape:", y_train.shape)
    print("y_test shape:", y_test.shape)

    print("\n--- Stratified Class Distribution ---")
    print("Digit  Train  Test")

    for digit in np.unique(digits.target):
        train_count = np.sum(y_train == digit)
        test_count = np.sum(y_test == digit)

        print(f"{digit:5}  {train_count:5}  {test_count:4}")

    print("\n--- Model Training ---")

    models = train_models(X_train, y_train)

    print("DummyClassifier trained successfully.")
    print("Logistic Regression pipeline trained successfully.")

    print(
        "Pipeline steps:",
        list(models["logistic_regression"].named_steps)
    )

    print("Model evaluation is reserved for Task 4.")


if __name__ == "__main__":
    main()
