# Handwritten Digit Recognition System

**Ticket:** AIML-001 | **Project type:** Machine learning proof of concept

## Overview

This project recognizes handwritten digits (0–9) using supervised multiclass classification. It establishes a simple majority-class baseline and compares it with a Logistic Regression model on the same held-out test set. The goal is a reproducible, modular and tested baseline, not a production-ready OCR service.

## Dataset

The project uses `sklearn.datasets.load_digits()`, bundled with scikit-learn. No external dataset download is required.

| Property | Value |
| --- | --- |
| Samples | 1,797 |
| Image dimensions | 8 × 8 grayscale pixels |
| Features per sample | 64 |
| Input shape | (1797, 64) |
| Target shape | (1797,) |
| Pixel intensity range | 0–16 |
| Classes | 10 (digits 0–9) |
| Missing feature / target values (NaN) | 0 / 0 |
| Class counts | 174–183 per class; approximately balanced |

## Project structure

```text
digit-recognition/
├── data/                         # Optional; no external data needed
├── src/
│   ├── __init__.py
│   ├── data_loader.py            # Loading, exploration, visualization
│   ├── train.py                  # Data split and model fitting
│   └── evaluate.py               # Metrics and report exports
├── tests/
│   ├── test_train.py
│   └── test_evaluate.py
├── outputs/                      # Generated at runtime; ignored by Git
├── main.py                       # Training and evaluation entry point
├── requirements.txt
├── .gitignore
└── README.md
```

Empty directories may be absent after cloning because Git does not track them. The code creates the output directory as needed.

## Setup and execution

The recorded development environment is Windows, Python 3.14.4, scikit-learn 1.10.0, and pytest 9.2.0. Use the existing pinned `requirements.txt` and a compatible Python interpreter. From the repository root (PowerShell):

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

If activation is blocked, use the environment interpreter directly (for example, `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`), or follow your organization's PowerShell policy. Activation is not required when explicitly selecting that interpreter.

Run dataset exploration (close the plot window after inspecting it):

```powershell
python src/data_loader.py
```

Run model training and evaluation:

```powershell
python main.py
```

Run the automated tests:

```powershell
python -m pytest tests -v
```

For headless execution, set `MPLBACKEND=Agg` in the shell environment; the main training/evaluation workflow saves figures rather than showing them interactively.

## Methodology

1. Load the digits dataset and inspect dimensions, feature ranges, missing values, target classes and class counts. Visualize representative samples (the first ten in the exploration script).
2. Split the raw features and labels using `train_test_split(test_size=0.2, random_state=42, stratify=y)`. This yields 1,437 training samples and 360 test samples with approximately preserved class proportions.
3. Fit `DummyClassifier(strategy="most_frequent")` using only the training subset. It predicts digit 1 in this run (digits 1 and 3 tie for the largest training class, and the first sorted class is chosen).
4. Fit a scikit-learn `Pipeline` consisting of `StandardScaler()` and `LogisticRegression(solver="lbfgs", max_iter=2000)` using only the training subset. Other model settings use the installed library's defaults.
5. Predict using the same held-out test features for both models. Compare predictions with actual labels using accuracy, macro precision, macro recall, macro F1 and confusion matrices. Macro averaging gives each of the ten classes equal weight; undefined metrics are set to zero (`zero_division=0`).
6. Export evaluation metrics, confusion matrices and incorrect predictions for inspection.

### Reproducibility and leakage prevention

- The split uses a fixed seed and stratification. Both models use identical splits.
- The scaler learns means and variances only from training data via the pipeline. Test features are transformed using those learned statistics, without refitting.
- Test labels are used for stratification and evaluation, not for fitting the models. The initial descriptive dataset exploration covered the full dataset; avoid using test-set patterns or results to select future model changes.
- Exact numerical reproducibility can depend on Python, dependency versions, platform and numerical libraries. The pinned requirements document the recorded environment.

## Actual results

The following metrics were reported by a successful Windows run using the held-out 360-sample test set. Percentages are rounded to two decimal places.

| Metric | DummyClassifier | Logistic Regression |
| --- | ---: | ---: |
| Accuracy | 10.00% | 97.22% |
| Macro precision | 1.00% | 97.21% |
| Macro recall | 10.00% | 97.19% |
| Macro F1 | 1.82% | 97.19% |
| Correct predictions | 36 | 350 |
| Incorrect predictions | 324 | 10 |
| Error rate | 90.00% | 2.78% |

The trained model improved accuracy by **87.22 percentage points** (314 additional correct predictions).

### Error analysis

| Actual digit | Predicted digit | Count |
| ---: | ---: | ---: |
| 8 | 1 | 4 |
| 1 | 8 | 2 |
| 1 | 3 | 1 |
| 1 | 4 | 1 |
| 6 | 8 | 1 |
| 9 | 8 | 1 |

Digits 1 and 8 account for 8 of the 10 errors. Digit 8 has the lowest recall (31/35 = 88.57%). Ambiguous handwriting, low resolution and the linear decision boundary are possible explanations, not confirmed causes.

## Generated outputs

| File in `outputs/` | Description |
| --- | --- |
| `sample_digits.png` | First ten images from the exploration script |
| `metrics.json` | Metrics and confusion matrices for both classifiers |
| `baseline_confusion_matrix.png` | Baseline confusion matrix |
| `logistic_regression_confusion_matrix.png` | Trained model confusion matrix |
| `baseline_errors.csv` | All baseline errors (test index, actual, predicted) |
| `logistic_regression_errors.csv` | All trained model errors |
| `baseline_incorrect_predictions.png` | Up to 20 incorrect baseline predictions |
| `logistic_regression_incorrect_predictions.png` | Up to 20 incorrect trained model predictions |

The outputs are generated artifacts and are excluded from version control by the project's `.gitignore`. Run the scripts to regenerate them.

## Automated testing

Recorded Windows result: **12 passed, 0 failed in 3.28 seconds**.

Training tests cover split dimensions, reproducibility, stratification, majority-class predictions, training-only scaling statistics and prediction shape. Evaluation tests cover known metrics, confusion matrix orientation, zero-division handling, CSV correctness, no-error cases and full evaluation exports.

Passing tests establish the tested software behavior; they do not establish production reliability or perfect model accuracy.

## Limitations and next steps

- Small, low-resolution benchmark dataset; results may not generalize to photos, scanned documents or handwriting from different sources.
- One stratified holdout split, without cross-validation or an external dataset; no writer-independent generalization claim is made.
- Logistic Regression uses linear decision boundaries and may struggle with more complex patterns.
- The current program trains models in memory on each run. It does not persist a model, accept arbitrary uploaded images, or provide an API or user interface.
- Future work could compare SVMs or CNNs using cross-validation on training data, validate on independent real-world samples, add model persistence and develop an inference interface. Do not use the held-out test set for hyperparameter tuning.

## Development practices

Use the isolated virtual environment and pinned dependencies. Keep secrets, caches, `.venv/` and generated outputs out of Git. Use meaningful commits, run the tests before submission and retain actual results. AI assistance was used for guidance, implementation/refactoring and test development; local execution and reported verification were performed by the intern.
