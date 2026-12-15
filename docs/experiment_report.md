# AIML-002 — Experiment report

**Project:** Handwritten Digit Recognition | **Date of observed Windows results:** 15 December 2026

## Goal and evaluation protocol

Compare four classifiers fairly, implement stratified five-fold CV, tune without the final test set, select a model by mean CV macro F1, and save a reloadable fitted pipeline. There is no mandatory accuracy target. Dataset: scikit-learn `load_digits`, 1,797 samples, 64 features, labels 0–9. Outer split: 1,437 training and 360 test, stratified, random state 42. Preprocessing is fitted inside each fold. The dummy baseline predicts the most frequent class. All figures below are from the user's Windows terminal, rounded as displayed.

## Preliminary validation (Task 2)

Inner training/validation sizes: 1,149/288. The outer test set was excluded.

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| SVM | 98.61% | 98.59% |
| Random Forest | 98.26% | 98.24% |
| Logistic Regression | 97.57% | 97.59% |
| KNN | 96.53% | 96.53% |
| Dummy | 10.07% | 1.83% |

## Cross-validation (Task 3)

Shared shuffled stratified folds (seed 42); validation sizes 288, 288, 287, 287, 287; 25 fits including baseline. SD and gap below are percentage points; SD uses `ddof=0`.

| Model | Accuracy mean | F1 mean | F1 SD | Train F1 | F1 gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| SVM | 98.12% | 98.12% | 0.59 | 99.76% | 1.64 |
| KNN | 97.56% | 97.56% | 0.98 | 98.43% | 0.87 |
| Random Forest | 97.29% | 97.27% | 0.81 | 100.00% | 2.73 |
| Logistic Regression | 96.80% | 96.79% | 0.73 | 99.97% | 3.18 |
| Dummy | 10.09% | 1.83% | 0.00 (rounded) | 1.85% | 0.01 (reported rounded) |

KNN moves from fourth to second. Single-split results alone are insufficient. Training-validation gaps suggest where to investigate, not proof of severe overfitting. Fold SD is not a confidence interval.

## Hyperparameter tuning (Task 4)

| Model | Search grid | Candidates |
| --- | --- | ---: |
| Logistic Regression | alpha: 100, 10, 1, 0.1, 0.01 (equivalent C values in older API) | 5 |
| KNN | neighbors: 3, 5, 7, 9, 11; weights: uniform, distance | 10 |
| SVM | C: 0.1, 1, 10, 100; gamma: scale, 0.001, 0.01, 0.1 | 16 |
| Random Forest | trees: 100, 200; depth: None, 10, 20; min leaf: 1, 2, 4 | 18 |

49 candidates × 5 folds = 245 fits, plus four refits. All selection happens before held-out predictions.

| Model | Default F1 | Best F1 | F1 SD (pp) | Accuracy | Gain (pp) | Best parameters |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| SVM | 98.12% | 98.12% | 0.59 | 98.12% | 0.000 | C=1, gamma=scale |
| Random Forest | 97.27% | 97.69% | 0.76 | 97.70% | 0.417 | trees=200, depth=10, min leaf=1 |
| KNN | 97.56% | 97.62% | 0.76 | 97.63% | 0.058 | neighbors=3, uniform weights |
| Logistic Regression | 96.79% | 96.79% | 0.73 | 96.80% | 0.000 | alpha=1 |

SVM is the selected configuration because its mean validation macro F1 is highest, and its observed variability is lowest among the four tuned classifiers. Tuning did not improve SVM within this grid; Random Forest gained the most. No test-based reselection was performed. The search is exhaustive only within the specified grid.

### Compatibility incident

Windows scikit-learn 1.10.0 reported Logistic Regression `C` deprecation and a `NoneType.__format__` failure during output formatting because default detection missed the newer API. The corrected implementation uses `alpha` when supported (`alpha=1/C` per the observed warning), resolves default regularization, exports CSVs before printing, and formats absent values defensively. Two regression tests were added; all 32 tests passed after the fix. SVM's own `C` remains unchanged.

## Final evaluation and persistence (Task 5)

| Metric | Day 1 Logistic Regression | Day 2 SVM |
| --- | ---: | ---: |
| Accuracy | 97.22% | 97.50% |
| Macro precision | 97.21% | 97.60% |
| Macro recall | 97.19% | 97.48% |
| Macro F1 | 97.19% | 97.48% |
| Correct / total | 350/360 | 351/360 |

Confusion matrix (rows actual, columns predicted, label order 0–9):

```
36  0  0  0  0  0  0  0  0  0
 0 35  0  0  1  0  0  0  0  0
 0  0 35  0  0  0  0  0  0  0
 0  0  0 37  0  0  0  0  0  0
 0  0  0  0 35  0  0  1  0  0
 0  0  0  0  0 37  0  0  0  0
 0  0  0  0  0  0 36  0  0  0
 0  0  0  0  0  1  0 35  0  0
 0  2  0  0  1  0  0  0 32  0
 0  0  0  0  0  0  1  2  0 33
```

Nine errors: 1→4 (1), 4→7 (1), 7→5 (1), 8→1 (2), 8→4 (1), 9→6 (1), 9→7 (2). Digits 8 and 9 account for six errors. Reloaded predictions matched all 360 original labels predicted by the fitted model. Windows artifact: 123,300 bytes; SHA-256 `ee422d6145134360ecaaf476a970d3db91d1a6757e186d929598e7168bc50f89` matched independent PowerShell hashing. Eight experiment reports were generated. See their actual contents for unrounded values, timing and environment information.

## Reproduction and limitations

Use `python main.py --train --overwrite` in a compatible pinned environment to regenerate the full bundle; this overwrites the existing bundle. Use `python main.py --verify` to inspect the existing model and reports without retraining. The verifier validates consistency, not proof of how a report was originally produced. Automated tests cover split, preprocessing, fold metrics, tuning, compatibility and persistence; 38 passed on Windows in 11.95 seconds at Task 5. Exact model bytes and timing can vary. The holdout was inspected on Day 1, and the selected CV score may be optimistic due to candidate selection. One additional correct test prediction is not evidence of statistical superiority. A fresh external dataset or nested CV would strengthen evaluation; external input preparation, latency, monitoring and robustness require further work. No production deployment claim is made.
