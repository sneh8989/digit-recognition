# Daily internship report — Day 2 (AIML-002)

**Project:** Handwritten Digit Recognition | **Work date:** 15 December 2026

## Objective

Extend the Day 1 baseline with controlled model comparison, cross-validation, tuning, artifact persistence and a reviewable submission. No mandatory accuracy target.

## Activities and evidence

| Task | Evidence | Status before final submission |
| --- | --- | --- |
| 1. Development branch | `feature/aiml-002-model-experimentation`, base `7669745`, 12 tests | Completed |
| 2. Compare four models | `e6199a7`, 18 tests | Completed |
| 3. Five-fold CV | `2dc5c71`, 24 tests | Completed |
| 4. Hyperparameter tuning | `c8ebab5`, 49 candidates, 32 tests | Completed |
| 5. Save reports/model | `97826a5`, 38 tests, SHA-256 matched, reload predictions identical | Completed |
| 6. Final audit and submission | Documentation and verification script prepared; final local checks and remote push require confirmation | In progress |

## Technical results

SVM selected by mean CV macro F1 (98.12%); final test accuracy 97.50%, 351 correct out of 360, macro F1 97.48%. Day 1 Logistic Regression achieved 97.22% accuracy. The difference is one prediction, not proof of superiority. Eight experiment reports and a fitted model artifact were generated. Windows tests: 38 passed in 11.95 seconds at Task 5.

## Issue resolved

Logistic Regression regularization API differed between the Linux reference environment and Windows. A deprecated C parameter caused missing default-score detection and a formatting exception. Updated the grid to use alpha when supported, fixed default detection, moved CSV export before printing and added defensive formatting plus two regression tests. Windows tuning and all 32 tests then passed.

## Learning outcomes

Git feature branches, classifier families, stratified validation, leakage-safe pipelines, macro F1, generalization gaps, GridSearchCV, dependency compatibility, serialization, inference, checksums, reproducibility, experiment documentation and review preparation.

## Limitations and next steps

The existing holdout was inspected on Day 1. The model is educational and not a validated production OCR system. Final verification script and Git push must be executed locally; pull request approval is not yet established. Actual total time spent and final submission commit were not provided. Do not invent them.
