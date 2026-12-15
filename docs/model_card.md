# Model card — Day 2 SVM

## Model identity

A fitted scikit-learn `Pipeline(StandardScaler, SVC)` for ten-class handwritten digit recognition. RBF kernel, C=1, gamma=scale. File: `models/best_model.joblib`. Training: 1,437 samples from `load_digits`, stratified seed 42. Selection: highest mean five-fold CV macro F1 across the four classifiers and 49 tested configurations. Full training and artifact metadata: `experiments/best_model_info.json`.

## Intended use

Educational ML experiments on appropriately represented 8 × 8 grayscale digits; proof of concept and offline inference. Not a production OCR system, not intended for financial document decisions or other high-stakes automation without external validation and human review.

## Input and output contract

Input is a two-dimensional numeric array of shape `(n_samples, 64)`, flattened in the dataset's pixel order, with intensities 0–16. Supply raw pixel features; the pipeline applies its own fitted scaling. Output is one integer digit label 0–9 per sample. Arbitrary uploaded images are not directly supported. The model is not a calibrated probability service (`SVC` was fitted without probability calibration).

## Evaluation

Observed Windows test accuracy 97.50%, macro precision 97.60%, macro recall 97.48%, macro F1 97.48%, correct 351/360. Mean CV macro F1 98.12%, fold SD 0.59 percentage points. Digits 8 and 9 accounted for six of nine errors; external handwriting performance is unverified. The same holdout was inspected on Day 1, and CV-based selection may introduce optimism. See `experiment_report.md` and `experiments/final_test_metrics.json`.

## Storage and safe loading

Use the exact training Python and dependency versions recorded in metadata. Use `python main.py --verify` to check the existing locally generated artifact and all 360 predictions. No retraining is needed for inference. Only deserialize trusted Joblib files: deserialization can execute code. SHA-256 checks consistency against a trusted expected digest, not authenticity by itself. The Windows artifact measured 123,300 bytes and hash `ee422d6145134360ecaaf476a970d3db91d1a6757e186d929598e7168bc50f89`; regenerated artifacts may differ. Always use the metadata corresponding to the artifact being loaded.

## Limitations and improvement opportunities

Small dataset, fixed input dimensions, limited representation of real handwriting, no independent new benchmark, no calibrated probabilities or rejection mechanism, no production latency/robustness monitoring. Consider external validation, explicit input preprocessing, versioned artifact registry and drift monitoring before real-world deployment. Do not tune on the existing test set.
