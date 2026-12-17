# Handwritten Digit Recognition System

> **Current release: v0.5.0 — AIML-005**
>
> Complete handwritten digit recognition application with
> browser-based drawing, image upload, preprocessing,
> FastAPI inference, Docker deployment and automated testing.
>
> Start with the Day 5 section for current usage instructions.
> Earlier sections describe historical internship milestones.

## Overview

This project recognizes handwritten digits (0–9) using supervised multiclass classification. Day 1 establishes a majority-class baseline and Logistic Regression; Day 2 compares four classifiers, runs stratified cross-validation and tuning, and saves a selected SVM pipeline. The unified CLI exposes both workflows. This is a reproducible educational system, not a production-ready OCR service.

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
├── main.py                       # Unified interactive menu and CLI
├── src/                          # Reusable ML and reporting modules
│   ├── data_loader.py
│   ├── training.py
│   ├── evaluation.py
│   ├── models.py
│   ├── cross_validation.py
│   ├── hyperparameter_tuning.py
│   ├── model_persistence.py
│   └── reporting.py
├── scripts/                      # Individual workflow entry points
│   ├── run_baseline.py
│   ├── compare_models.py
│   ├── run_cross_validation.py
│   ├── tune_models.py
│   ├── run_experiment.py
│   └── verify_artifacts.py
├── tests/                        # ML regression and CLI tests
├── docs/                         # Experiment report, model card, internship reports
├── experiments/                  # Recorded eight CSV/JSON reports
├── models/best_model.joblib      # Trained pipeline (trusted artifact only)
├── outputs/                      # Generated intermediate outputs (Git ignored)
├── data/                         # Optional; no external data needed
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

### Unified entry point

```powershell
python main.py                  # interactive menu
python main.py --help           # all options
python main.py --results        # read saved results
python main.py --verify         # strict verification (matching environment)
python main.py --predict --sample-index 0
```

`--predict` uses the trusted saved model without fitting. Use `--pixels` followed by exactly 64 row-major values in the range 0–16 for prepared digit inputs; this is not an arbitrary-image OCR interface. `--reports-only` validates the reports, dataset fingerprints and checksum without deserializing the model; it is not a substitute for `--verify`. Only load artifacts you generated or otherwise trust. The original Windows model and reports remain unchanged by the refactor.

Use `--train --overwrite` only if you intentionally want to regenerate and replace the recorded model and reports. The interactive menu also asks before replacement. Individual developer runners remain available as modules, e.g. `python -m scripts.compare_models`. The low-level experiment runner `python -m scripts.run_experiment` directly regenerates artifacts; prefer the CLI overwrite guard.

### Day 1 baseline

Run dataset exploration (close the plot window after inspecting it):

```powershell
python main.py --explore
```

Run model training and evaluation:

```powershell
python main.py --baseline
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

## Day 1 actual results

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

## Day 1 automated testing

Recorded Windows result: **12 passed, 0 failed in 3.28 seconds**.

Training tests cover split dimensions, reproducibility, stratification, majority-class predictions, training-only scaling statistics and prediction shape. Evaluation tests cover known metrics, confusion matrix orientation, zero-division handling, CSV correctness, no-error cases and full evaluation exports.

Passing tests establish the tested software behavior; they do not establish production reliability or perfect model accuracy.

## Day 1 limitations and next steps

- Small, low-resolution benchmark dataset; results may not generalize to photos, scanned documents or handwriting from different sources.
- Day 1 used one stratified holdout split without cross-validation. Day 2 adds cross-validation but no external dataset; no writer-independent generalization claim is made.
- Logistic Regression uses linear decision boundaries and may struggle with more complex patterns.
- The Day 1 baseline trained models in memory. Day 2 adds persistence and this refactor adds a CLI; arbitrary uploaded images and a production API remain unsupported.
- Future work could compare SVMs or CNNs using cross-validation on training data, validate on independent real-world samples, add model persistence and develop an inference interface. Do not use the held-out test set for hyperparameter tuning.

## Development practices

Use the isolated virtual environment and pinned dependencies. Keep secrets, caches, `.venv/` and generated outputs out of Git. Use meaningful commits, run the tests before submission and retain actual results. AI assistance was used for guidance, implementation/refactoring and test development; local execution and reported verification were performed by the intern.


<!-- AIML-002: DAY 2 -->
## Day 2 — Model experimentation and persistence (AIML-002)

Day 2 extends the Day 1 handwritten digit recognition proof of concept. The unified `main.py` dispatches Day 1 and Day 2 workflows; the original Day 1 runner lives in `scripts/run_baseline.py`. The development branch is `feature/aiml-002-model-experimentation`.

### Run the Day 2 workflow

From the repository root in the same activated environment used for training:

```powershell
python -m pip check
python main.py --compare       # preliminary training-side holdout
python main.py --cv       # 5-fold stratified CV
python main.py --tune       # full grid search, no final test evaluation
python main.py --train --overwrite # OPTIONAL: replaces the recorded model and reports
python main.py --verify  # verify existing saved artifacts without fitting
python -m pytest tests -v
```

If the submitted artifacts already exist, run only the verifier and tests for a read-only check of the saved experiment (pytest may write caches). Task 5 overwrites the experiment reports and model if rerun; regenerate them together, not individually. Use the pinned dependencies in `requirements.txt` and the training versions in `experiments/best_model_info.json` when loading the submitted model. The recorded Windows environment is Python 3.14.4, scikit-learn 1.10.0 and pytest 9.2.0.

### Methodology

- `load_digits`: 1,797 images of 8 × 8 pixels, 64 features per sample, ten classes (0–9).
- Stratified 80:20 outer split, seed 42: 1,437 training and 360 test samples. Task 2 further splits the training data into 1,149 fit and 288 validation samples.
- Compare Logistic Regression, KNN, RBF SVM and Random Forest, with a separate majority-class dummy baseline. StandardScaler is inside the pipelines for the first three models; Random Forest uses raw features.
- Use identical five-fold stratified shuffled CV splits for each classifier, seed 42. Tune 49 configurations (245 CV fits plus four refits) on the outer training set only. Rank models by mean CV macro F1; break exact cross-model ties by lower F1 standard deviation then model name. Within-grid exact ties choose the first candidate.
- Select SVM (`C=1`, `gamma="scale"`, RBF kernel) before final testing. Save the complete fitted pipeline, check its SHA-256 and verify predictions after reloading.

### Actual Windows results (15 December 2026)

| Model | Default CV macro F1 | Best CV macro F1 | Tuned CV accuracy |
| --- | ---: | ---: | ---: |
| SVM | 98.12% | 98.12% | 98.12% |
| Random Forest | 97.27% | 97.69% | 97.70% |
| KNN | 97.56% | 97.62% | 97.63% |
| Logistic Regression | 96.79% | 96.79% | 96.80% |

Final test accuracy: **97.50%** (351/360); macro precision 97.60%, recall 97.48%, F1 97.48%. Day 1 Logistic Regression accuracy was 97.22% (350/360). This difference of one correct prediction is not proof of statistical superiority. All 38 tests passed on Windows in 11.95 s at the end of Task 5. The Task 6 submission verification and remote push are separate checks.

### Day 2 files

| Location | Purpose |
| --- | --- |
| `src/models.py` | Classifier factory and holdout comparison |
| `src/cross_validation.py` | Shared folds and CV statistics |
| `src/hyperparameter_tuning.py` | Parameter grids, search and model selection |
| `src/model_persistence.py` | Save/load, SHA-256 and metrics |
| `scripts/` (compare, cross-validation, tuning, experiment) | Experiment entry points |
| `scripts/verify_artifacts.py` | Read-only audit of generated reports and saved predictions |
| `tests/test_models.py`, `test_cross_validation.py`, `test_tuning.py`, `test_persistence.py` | Day 2 tests |
| `experiments/` | Eight CSV/JSON evidence files |
| `models/best_model.joblib` | Complete fitted pipeline |
| [docs/experiment_report.md](docs/experiment_report.md) | Experimental results and decision |
| [docs/model_card.md](docs/model_card.md) | Model usage, limitations and safety |
| [docs/day2_report.md](docs/day2_report.md) | Internship activity report |

### Inference without training

Run from the repository root. Only load the locally generated, trusted artifact with matching dependency versions. A matching checksum does not establish trust.

```python
import json
from pathlib import Path
from src.data_loader import load_data
from src.model_persistence import load_model

info = json.loads(Path("experiments/best_model_info.json").read_text(encoding="utf-8"))
model = load_model(info["artifact"], info["artifact_sha256"])
X = load_data().data[0:1]  # shape (1, 64)
print(model.predict(X))
```

This sample demonstrates inference, not independent evaluation. The project does not support arbitrary image uploads. The same outer test split was inspected on Day 1; CV winner scores may be optimistic because configurations share folds. External handwriting performance and production readiness are unverified.

### Artifact policy

For this small educational submission, track the eight experiment reports and the locally generated small model artifact (123,300 bytes in the recorded Windows run), subject to repository policy. Do not commit `.venv`, caches or temporary `outputs/` files. In larger projects use approved artifact storage and a model registry. Treat the model and metadata as a matched pair; never load an untrusted serialized file. Timing, timestamps and artifact bytes may differ across platforms and reruns.

## Refactoring validation

The unified CLI refactor retains the original Windows model and all recorded experiment/output files byte-for-byte. The updated suite passed 48 tests (38 existing, 10 added) in the Linux reference environment. The Windows artifact requires its original matching dependency environment for strict loading; run `python main.py --verify` before submitting. See [the refactoring and validation report](docs/refactoring_report.md) for details.


<!-- AIML-003: DAY 3 -->
## Day 3 — Local REST API deployment (AIML-003)

The fitted digit recognition pipeline is served through a separate FastAPI package. The original `main.py` CLI remains unchanged. Neither the server nor the submission verifier trains the model.

### Setup and execution

Use the Python and ML dependency versions recorded in `experiments/best_model_info.json`. Only load the trusted local artifact. From the repository root in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-api.txt
python -m pip check
python main.py --verify
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs. The service is loopback-only. Use `--reload` for development, not benchmarking. Stop with Ctrl+C. If loading fails, inspect server logs and fix the artifact/environment before restarting; do not bypass compatibility checks.

| Method | Route | Purpose |
|---|---|---|
| GET | `/health` | Liveness, not model readiness |
| GET | `/model-info` | Recorded metrics and `model_loaded` readiness |
| POST | `/predict` | Classify 64 finite numeric pixels in [0,16] |

API version `0.4.0`; Swagger `/docs`, ReDoc `/redoc`, OpenAPI `/openapi.json`. In a second activated terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/model-info
$body = python -c "import json; from sklearn.datasets import load_digits; print(json.dumps({'pixels': load_digits().data[0].tolist()}))"
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body $body
python -m scripts.benchmark_api
```

The first sample is digit 0; a successful response for the recorded model is `{"predicted_digit":0}`. This is a demonstration, not independent evaluation. Invalid requests use a structured error envelope (400/422); unavailable model or metadata returns 503; internal failures return 500.

### Actual Windows Task 5 results (15 December 2026)

| Metric | Sequential | Concurrent (4 threads) |
|---|---:|---:|
| Valid responses / attempts | 360/360 | 40/40 |
| Prediction agreement | 100% | 100% |
| Mean latency (ms) | 1.770 | 5.117 |
| Median latency (ms) | 1.735 | 5.084 |
| P95 latency (ms) | 2.085 | 6.873 |
| P99 latency (ms) | 2.526 | 7.619 |
| Throughput (attempts/s) | 560.97 | 744.69 |
| Unexpected failures | 0 | 0 |

Classification accuracy 97.50% (351/360); 15/15 negative checks passed and recovery succeeded. Task 5: 128 tests passed in 14.31 s (one non-blocking Starlette–AnyIO deprecation warning). These are historical terminal measurements; current generated reports are the evidence for the latest run.

### Final verification

After stopping the server:

```powershell
python -m scripts.verify_api_submission
python -m pytest tests -q
```

The offline verifier checks the trusted local artifact, dataset fingerprints, 360 sequential API outputs, 400 latency records, recorded concurrent agreement flags, 15 negative checks, recovery and Markdown consistency. It requires the default benchmark configuration. It does not repeat HTTP requests or independently reconstruct concurrent predictions from the latency CSV. Rerunning the benchmark replaces the four API reports but not Day 2 artifacts.

- [API documentation](docs/API_DOCUMENTATION.md)
- [Testing guide](docs/API_TESTING.md)
- [Generated test report](docs/API_TEST_REPORT.md)
- [Day 3 internship report](docs/DAY_3_REPORT.md)
- [Benchmark JSON](experiments/api/api_test_results.json)
- [Prediction CSV](experiments/api/api_predictions.csv)
- [Latency CSV](experiments/api/api_latency.csv)

Local warmed-up latency is not production capacity or an SLA. Output parity is not proof of server byte identity. The test split was inspected on earlier days. External handwriting validation, authentication, cloud hosting, Docker, request/rate limits and monitoring are deferred. Do not edit installed packages or suppress the known dependency warning to claim a clean run.


<!-- AIML-004: DAY 4 -->

## Day 4 — Production Engineering and MLOps

Day 4 adds production-oriented engineering capabilities
while preserving the original trained SVM pipeline.

### Features

- GitHub Actions continuous integration
- Centralized environment-based configuration
- Structured JSON request logging
- Model readiness endpoint
- Docker containerization
- Randomized hyperparameter search comparison
- 159 locally verified automated tests

### API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /health | Application liveness |
| GET | /ready | Model readiness |
| GET | /model-info | Recorded model metadata |
| POST | /predict | Digit classification |

### Environment Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| DIGIT_ARTIFACT_ROOT | Project root | Model and metadata directory |
| DIGIT_LOG_LEVEL | INFO | Application logging severity |

### Run Locally

```powershell
python -m pip install -r requirements.txt -r requirements-api.txt
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000 --no-access-log
```

Swagger documentation: http://127.0.0.1:8000/docs

### Run with Docker

```powershell
docker build -t digit-recognition:aiml-004 .
docker run -d --name digit-recognition-api -p 127.0.0.1:8001:8000 digit-recognition:aiml-004
docker ps
docker logs digit-recognition-api
```

Docker API documentation: http://127.0.0.1:8001/docs

Stop and remove the container:

```powershell
docker stop digit-recognition-api
docker rm digit-recognition-api
```

### Hyperparameter Experiment

```powershell
python -m scripts.run_randomized_search
```

RandomizedSearchCV reduced the number of cross-validation
fits from 80 to 40. The original fitted model is preserved.
Rerunning this experiment replaces only its two CSV reports.

### Final Verification

```powershell
python -m pip check
python main.py --verify
python -m scripts.verify_api_submission
python -m pytest tests -q
```

### Day 4 Reports

- [Day 4 internship report](docs/DAY_4_REPORT.md)
- [Randomized search summary](experiments/randomized_search_summary.csv)
- [Search candidate results](experiments/randomized_search_candidates.csv)

Verified Docker prediction parity: 360/360.

Recorded model accuracy: 97.50%.

This is an educational, locally verified inference service,
not a fully production-certified deployment.


<!-- AIML-005: DAY 5 -->

## Day 5 — Frontend Integration and Application Release

Day 5 completes the handwritten digit recognition
application by integrating a responsive browser interface
with the verified SVM inference service.

Application version: **0.5.0**

### Application Features

- Interactive drawing canvas with pointer event support.
- PNG, JPEG and WebP image uploads.
- Client-side grayscale conversion and polarity detection.
- Foreground extraction, cropping and centering.
- 8 × 8 image normalization and 64-feature extraction.
- Pixel intensity normalization between 0 and 16.
- Live preprocessing preview.
- Real-time FastAPI model inference.
- Dynamic model evaluation metrics.
- API readiness monitoring and request timeout handling.
- Invalid image rejection and previous input recovery.
- Responsive browser interface.
- Structured application logging.
- Non-root Docker deployment.

### Technology Stack

| Component | Technology |
| --- | --- |
| Frontend | HTML5, CSS3, JavaScript |
| Backend | FastAPI, Uvicorn |
| Machine Learning | scikit-learn, NumPy |
| Selected Model | RBF Support Vector Machine |
| Model Persistence | Joblib |
| Python Testing | Pytest |
| JavaScript Testing | Node.js test runner |
| Browser Testing | Playwright, Chromium |
| CI | GitHub Actions |
| Deployment | Docker |

### Application Architecture

```text
Browser drawing / image upload
             |
             v
Client-side image preprocessing
             |
             v
8 x 8 grayscale representation
             |
             v
64 normalized pixel values
             |
             v
FastAPI POST /predict
             |
             v
Saved StandardScaler + SVM pipeline
             |
             v
Predicted digit (0-9)
```

The model is loaded once per application process.
Inference does not retrain the model.

### Run Locally

Use Python 3.14.4 and the pinned project dependencies.

```powershell
git clone https://github.com/sneh8989/digit-recognition.git
cd digit-recognition

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt -r requirements-api.txt
python -m pip check
python main.py --verify

python -m uvicorn api.app:app --host 127.0.0.1 --port 8000 --no-access-log
```

Open the application:

http://127.0.0.1:8000/ui/

### Application Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /ui/ | Browser application |
| GET | /health | Application liveness |
| GET | /ready | Model readiness |
| GET | /model-info | Model metadata |
| POST | /predict | Digit classification |
| GET | /docs | Swagger documentation |
| GET | /redoc | ReDoc documentation |
| GET | /openapi.json | API specification |

### Using the Application

1. Open the browser interface.
2. Confirm that the API status is ready.
3. Draw one digit or upload an image.
4. Inspect the 8 × 8 preprocessing preview.
5. Click Predict digit.
6. View the model prediction.
7. Clear the canvas before entering another digit.

Supported upload formats are PNG, JPEG and WebP.
Maximum file size is 5 MB and maximum image
dimensions are 4096 × 4096 pixels.

### Run with Docker

```powershell
docker build -t digit-recognition:0.5.0 .
docker run -d --name digit-recognition-app -p 127.0.0.1:8000:8000 digit-recognition:0.5.0

docker ps
docker logs digit-recognition-app
docker inspect --format '{{.State.Health.Status}}' digit-recognition-app
```

Open http://127.0.0.1:8000/ui/.

Stop and remove the container:

```powershell
docker stop digit-recognition-app
docker rm digit-recognition-app
```

The container runs as a non-root user with UID 10001.
Node.js and Playwright are development tools and are
not required inside the inference container.

### Automated Testing

Install JavaScript development dependencies using
Node.js 24 and the committed npm lock file.

```powershell
npm ci
npx playwright install chromium

python -m pytest tests -q
npm test
npm run test:e2e
```

Stop other applications using port 8000 before
running the Playwright tests.

| Test layer | Passed |
| --- | ---: |
| Python regression and integration | 180 |
| JavaScript unit tests | 13 |
| Browser end-to-end tests | 14 |
| Total | 207 |

GitHub Actions executes all three testing layers.

### Model Evaluation Results

| Metric | Value |
| --- | ---: |
| Dataset samples | 1797 |
| Training samples | 1437 |
| Test samples | 360 |
| Selected model | SVM |
| Test accuracy | 97.50% |
| Macro F1 score | 97.48% |
| Cross-validation macro F1 | 98.12% |
| Correct test predictions | 351 |
| Incorrect test predictions | 9 |

The original trained model was preserved during Day 5.

### API Benchmark — 17 December 2026

| Metric | Sequential | Concurrent |
| --- | ---: | ---: |
| Requests | 360 | 40 |
| Valid responses | 360 | 40 |
| Prediction agreement | 100% | 100% |
| Mean latency (ms) | 2.342 | 6.687 |
| Median latency (ms) | 2.192 | 6.752 |
| P95 latency (ms) | 3.880 | 9.016 |
| P99 latency (ms) | 4.239 | 9.208 |
| Throughput (requests/s) | 424.23 | 569.90 |
| Failed requests | 0 | 0 |

All 15 negative/protocol checks passed.
Recovery after invalid requests was successful.

These are local benchmark results, not production
capacity or service-level guarantees.

### Docker Verification

- Successful Linux container startup.
- Healthy readiness status.
- Non-root execution verified.
- Model SHA-256 matched the local artifact.
- All five frontend resource requests returned HTTP 200.
- Docker-local prediction agreement: 10/10.
- Correct smoke-test classifications: 9/10.
- Invalid request rejection: 5/5.
- Successful restart and readiness recovery.

### Final Verification

```powershell
python -m pip check
python main.py --verify
python -m scripts.verify_api_submission
python -m pytest tests -q
npm test
npm run test:e2e
```

When the API version changes, regenerate the API
benchmark against the running updated service before
executing the API submission verifier.

### Known Limitations

- The model was trained on low-resolution sklearn digits.
- External handwriting accuracy has not been established.
- Complex backgrounds and multiple digits are unsupported.
- The model can misclassify otherwise valid inputs.
- No calibrated prediction confidence is provided.
- Authentication, rate limiting and public cloud
  deployment are not implemented.
- A non-blocking Starlette/AnyIO deprecation warning
  remains in the current test environment.
- Local benchmark results do not establish scalability.

This is an educational, production-oriented application,
not a certified production OCR service.

### Day 5 Documentation

- [Day 5 internship report](docs/DAY_5_REPORT.md)
- [Frontend architecture](docs/FRONTEND_ARCHITECTURE.md)
- [API documentation](docs/API_DOCUMENTATION.md)
- [API testing guide](docs/API_TESTING.md)
- [API benchmark report](docs/API_TEST_REPORT.md)
- [Benchmark evidence](experiments/api/api_test_results.json)
