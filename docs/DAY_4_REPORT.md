
# AIML-004 — Production Engineering and MLOps

**Project:** Handwritten Digit Recognition
**Date:** 16 December 2026
**Branch:** feature/aiml-004-production-engineering

## 1. Objective

Extend the existing machine learning application with
continuous integration, centralized configuration,
structured logging, API readiness verification,
Docker containerization and randomized hyperparameter
optimization.

## 2. Tasks Implemented

### Task 1 — Git Workflow and Baseline Verification

- Verified Day 3 integration into main.
- Created a dedicated Day 4 feature branch.
- Verified Python 3.14.4 and project dependencies.
- Passed all 138 existing automated tests.

### Task 2 — GitHub Actions CI

- Created .github/workflows/ci.yml.
- Configured push and pull request triggers.
- Installed both dependency requirement files.
- Enabled dependency caching and automated pytest.
- Verified 138 tests on a GitHub-hosted Windows runner.

### Task 3 — Configuration Management

- Created src/config.py.
- Centralized training constants and runtime settings.
- Implemented environment variable overrides.
- Preserved the original training split and random seed.
- Added seven configuration tests.

### Task 4 — Structured Logging

- Implemented JSON-formatted console logging.
- Added UTC timestamps, severity and logger information.
- Implemented request middleware.
- Recorded HTTP methods, routes, status codes and durations.
- Implemented configurable logging levels.
- Added five automated logging tests.

### Task 5 — API Improvements

- Implemented GET /ready.
- Distinguished liveness from model readiness.
- Added readiness response validation.
- Updated OpenAPI contract assertions.
- Synchronized benchmark and submission verifier scripts.
- Added three readiness tests.

### Task 6 — Docker Containerization

- Created Dockerfile and .dockerignore.
- Used Python 3.14.4 slim Linux base image.
- Installed recorded ML and API dependencies.
- Configured a non-root application user.
- Added readiness-based Docker health checks.
- Verified Windows-to-Linux prediction parity.

### Task 7 — RandomizedSearchCV

- Compared GridSearchCV and RandomizedSearchCV for SVM.
- Used identical training data, folds and scoring.
- Evaluated eight randomized configurations.
- Generated separate experiment reports.
- Preserved the original trained model.
- Added six automated experiment tests.

## 3. Automated Testing Results

| Stage | Passing Tests |
| --- | ---: |
| Day 4 baseline | 138 |
| Continuous integration | 138 |
| Configuration management | 145 |
| Structured logging | 150 |
| API improvements | 153 |
| Docker containerization | 153 |
| Randomized search | 159 |

Total new automated tests: 21.

Latest verified local result:
159 passed, 1 warning in 46.41 seconds.

## 4. Docker Verification Results

| Metric | Result |
| --- | --- |
| Python version | 3.14.4 |
| Docker image | digit-recognition:aiml-004 |
| Build duration | 75.7 seconds |
| Image content size | 194 MB |
| Reported disk usage | 846 MB |
| Runtime user | appuser |
| Container health | Healthy |
| Observed memory usage | 102.9 MiB |
| Prediction agreement | 360/360 |
| Prediction parity | 100% |

The original model successfully loaded inside Linux
without bypassing compatibility or integrity checks.

## 5. Hyperparameter Search Comparison

| Metric | GridSearchCV | RandomizedSearchCV |
| --- | ---: | ---: |
| Configurations | 16 | 8 |
| CV folds | 5 | 5 |
| CV fits | 80 | 40 |
| Best C | 1 | 10 |
| Best gamma | scale | scale |
| CV Macro F1 | 98.1211% | 97.9824% |
| CV accuracy | 98.1211% | 97.9822% |
| Search duration | 8.238 s | 3.937 s |

Randomized search reduced CV fits by 50% and observed
execution time by approximately 52.21%, with a
0.1386 percentage-point reduction in CV Macro F1.

The original GridSearchCV-trained model was retained.

## 6. Original Model Performance

- Model: RBF Support Vector Machine
- Test accuracy: 97.50%
- Test Macro F1: 97.4847%
- Test samples: 360
- Correct predictions: 351
- Incorrect predictions: 9

The model artifact SHA-256 remained unchanged:

ee422d6145134360ecaaf476a970d3db91d1a6757e186d929598e7168bc50f89

## 7. Challenges and Solutions

- Docker engine unavailable: Started Docker Desktop
  and verified the Linux engine.
- ReadinessResponse NameError: Corrected the schema import.
- OpenAPI routes mismatch: Updated the existing benchmark,
  submission verifier and contract assertions.
- Dependency deprecation warning: Documented the existing
  Starlette/AnyIO warning without modifying installed code.

## 8. Limitations

- External handwriting generalization remains unverified.
- Docker prediction parity is not 100% classification accuracy.
- Search execution times are single-environment observations.
- CV scores are not independent external test results.
- Logging measures application processing duration, not
  complete network transmission.
- Authentication, rate limiting and production load testing
  remain outside the current implementation.
- CI currently performs Windows-based Python testing;
  Docker verification was performed locally.

## 9. Conclusion

Day 4 extends the application toward production-oriented
machine learning engineering through automated testing,
configuration management, observability, containerization
and reproducible experimentation.

AI assistance was used for implementation guidance,
debugging and test development. Local execution and
reported verification were performed by the intern.

Final submission status: Pending final CI verification
and mentor review.
