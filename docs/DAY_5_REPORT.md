
# Day 5 Internship Report — AIML-005

## Project Information

- Project: Handwritten Digit Recognition System
- Date: 17 December 2026
- Module: Frontend Integration and Application Release
- Application Version: 0.5.0
- Development Branch: feature/aiml-005-frontend-integration
- Planned Duration: 180 minutes

## 1. Objective

The objective of Day 5 was to transform the existing
machine learning inference API into a complete
browser-accessible application and verify its
integration, reliability and containerized deployment.

The original trained SVM pipeline and model evaluation
artifacts were preserved.

## 2. Task 1 — Git Workflow and Baseline Verification

The main branch was synchronized with GitHub after
merging the Day 4 implementation.

A dedicated feature branch was created for Day 5.

Baseline verification included dependency checks,
159 Python tests, model artifact verification and
API submission verification.

All baseline checks passed.

## 3. Task 2 — Frontend Interface Development

A responsive frontend was implemented using HTML,
CSS and vanilla JavaScript.

The interface contains:

- Interactive drawing canvas.
- Image upload control.
- Clear canvas and prediction controls.
- API readiness indicator.
- Prediction result display.
- 8 x 8 preprocessing preview.
- Dynamic model evaluation metrics.

Commit: f229c61

## 4. Task 3 — Image Preprocessing

A reusable browser-side preprocessing module was
implemented in frontend/preprocessing.js.

The preprocessing pipeline performs:

1. Grayscale conversion.
2. Background estimation using border intensities.
3. Foreground polarity detection.
4. Contrast and foreground extraction.
5. Foreground bounding-box detection.
6. Aspect-ratio-preserving resizing and centering.
7. Conversion to an 8 x 8 representation.
8. Pixel normalization to the range 0-16.
9. Row-major extraction of 64 numerical features.

Ten initial browser-console preprocessing checks
passed. These were subsequently expanded into
13 persistent JavaScript unit tests.

Commit: af1ace7

## 5. Task 4 — Frontend and Backend Integration

The frontend was mounted in FastAPI at /ui/.

The JavaScript application communicates with:

- GET /ready
- GET /model-info
- POST /predict

The implementation uses same-origin communication,
a 10-second request timeout, periodic readiness
checks and prediction version tracking to avoid
displaying outdated prediction responses.

The original model is used without retraining.

Ten live sample prediction requests completed
successfully. Nine classifications were correct.
The sample representing digit 5 was predicted as 9.

Commit: c5a0a09

## 6. Task 5 — Production Improvements

The frontend was improved with:

- Application favicon.
- Input guidance and model limitations.
- Image size and dimension validation.
- Dark-background drawing support.
- Upload concurrency safeguards.
- Previous input recovery after invalid uploads.
- Improved prediction button state management.

Structured middleware logging was extended to
recognize known frontend and documentation routes
without logging arbitrary user-supplied paths or
query values.

Three additional logging tests were added.

Total Python tests after this task: 162 passed.

Commit: ec8a527

## 7. Task 6 — End-to-End Testing

Three permanent automated testing layers were used.

| Test layer | Passed |
| --- | ---: |
| Python regression and integration tests | 180 |
| JavaScript preprocessing tests | 13 |
| Playwright browser tests | 14 |
| Total | 207 |

Browser tests covered drawing, preprocessing,
prediction requests, image uploads, invalid input,
recovery, responsive layout and API failure handling.

Both headed and headless Chromium runs passed.

The GitHub Actions workflow was updated to install
Node.js, validate JavaScript, execute unit tests,
install Chromium and run browser tests.

The CI run for commit e294cd8 completed successfully.

Commit: e294cd8

## 8. Task 7 — Docker and Release Verification

The complete application was packaged as:

digit-recognition:0.5.0

The container includes the frontend, inference API,
model artifact and required model metadata.

| Docker verification | Result |
| --- | --- |
| Container startup | PASS |
| Health monitoring | Healthy |
| Non-root UID | 10001 |
| Python version | 3.14.4 |
| Model SHA-256 comparison | MATCHED |
| Frontend resource delivery | 5/5 |
| Docker-local prediction agreement | 10/10 |
| Invalid request rejection | 5/5 |
| API recovery | PASS |
| Restart recovery | PASS |
| Container cleanup | PASS |

The containerized model reproduced the original
local predictions for all ten smoke-test samples.

A sample representing digit 5 was incorrectly
classified as 9 by both environments.

### Docker Resource Snapshot

- Image disk usage: 846 MB.
- Image content size: 194 MB.
- Memory usage: 133.9 MiB.
- Memory percentage: 2.32%.
- CPU utilization: 0.39%.

These are observed resource measurements from a
single local snapshot, not a load-testing result.

### Release Version Verification

The API was upgraded from version 0.4.0 to 0.5.0.

The existing API submission verifier initially
detected outdated benchmark metadata. A fresh
benchmark was executed against version 0.5.0.

Both submission verifiers subsequently passed.

Commit: d053d26

## 9. Model Evaluation

| Metric | Result |
| --- | ---: |
| Dataset samples | 1797 |
| Training samples | 1437 |
| Test samples | 360 |
| Input features | 64 |
| Output classes | 10 |
| Test accuracy | 97.50% |
| Macro F1 | 97.48% |
| Cross-validation macro F1 | 98.12% |
| Correct predictions | 351 |
| Incorrect predictions | 9 |

No model fitting or retraining was performed
during Day 5.

## 10. API Performance Benchmark

Recorded on 17 December 2026.

| Metric | Sequential | Concurrent |
| --- | ---: | ---: |
| Requests | 360 | 40 |
| Successful responses | 360 | 40 |
| Agreement | 100% | 100% |
| Mean latency (ms) | 2.342 | 6.687 |
| Median latency (ms) | 2.192 | 6.752 |
| P95 latency (ms) | 3.880 | 9.016 |
| P99 latency (ms) | 4.239 | 9.208 |
| Throughput (req/s) | 424.23 | 569.90 |
| Failed requests | 0 | 0 |

Negative request checks: 15/15 passed.
Recovery after invalid requests: PASS.
API submission verification: PASS.

The API benchmark reuses the recorded test split.
Concurrent requests reuse a subset of that split.
These results do not establish production capacity.

## 11. Problems Encountered and Resolutions

### Docker engine unavailable

The Docker CLI initially could not connect to the
Docker Desktop Linux engine.

Starting Docker Desktop restored connectivity,
after which the image built successfully.

### Benchmark API version mismatch

The recorded benchmark referenced API version 0.4.0
while the updated application used version 0.5.0.

The benchmark was regenerated against the updated
application, restoring verification consistency.

### Static routes marked as unmatched

The middleware was extended with bounded labels
for known frontend and documentation paths.

### Dependency warning

Starlette TestClient uses a deprecated AnyIO alias.

The current dependencies were retained because
the tests and dependency verification passed.
This warning remains a maintenance issue.

### Docker pip cache warning

The restricted non-root user does not have a
writable default pip cache directory.
Dependency verification and inference passed.

## 12. Task 8 — Documentation and Handover

Handover documentation includes:

- Updated README with current release instructions.
- Day 5 technical internship report.
- Frontend architecture and preprocessing guide.
- API usage and testing documentation.
- Recorded model and benchmark evidence.
- Docker deployment instructions.

Final GitHub review, CI checks, merge and release
tagging are required before release sign-off.

## 13. Limitations and Future Scope

The trained model is based on low-resolution
sklearn digits and has not been independently
validated on arbitrary real-world handwriting.

Future improvements may include:

- External handwriting evaluation.
- Improved preprocessing for complex backgrounds.
- Multi-digit recognition.
- Authentication and request rate limiting.
- Monitoring and deployment infrastructure.
- Broader browser and concurrency testing.

## 14. Conclusion

Day 5 integrated the verified machine learning model
with a functional frontend, strengthened application
reliability, introduced automated browser testing
and validated the complete Docker deployment.

The application passed 207 automated tests while
preserving the original 97.50% test accuracy.

The implementation represents a reproducible,
production-oriented educational ML application,
not a fully production-certified OCR system.

AI assistance was used for development guidance,
implementation and test development. Local execution
and recorded verification were performed by the intern.
