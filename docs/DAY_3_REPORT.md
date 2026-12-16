# Day 3 internship report — AIML-003

15 December 2026 | Handwritten digit recognition | Local FastAPI deployment

## Objective

Serve the existing saved ML pipeline through three REST endpoints; provide real inference, robust validation, API documentation and reproducible test evidence. Preserve Day 1/2 ML logic.

## Activities and recorded Windows evidence

| Task | Implementation | Evidence |
|---|---|---|
| 1 | FastAPI setup, health and docs | 51 passed (12.01 s); `2dcf52b` |
| 2 | Routes, schemas, dependencies | 68 passed (12.49 s); `1220b59` |
| 3 | Lifespan, trusted model loading, real inference | 84 passed (14.55 s); `8f3c1a6` |
| 4 | Central error handlers, non-finite serialization fix | 117 passed (15.14 s); `be0e430` |
| 5 | Live benchmark, integration tests, reports | 128 passed (14.31 s), benchmark PASS; `a63c3d0` |
| 6 | Final docs, offline verifier, README updater and tests | Prepared; final Windows checks, commit, push and PR pending at writing |

Day 3 builds on `ea9a49d` on branch `feature/aiml-003-fastapi-deployment`. Day 2 PR approval/merge status has not been independently established.

## Implementation decisions

Separate web serving from training and CLI. Load the fitted pipeline once using FastAPI lifespan. Verify recorded versions, artifact path, size, checksum, input features and labels. Keep liveness available on load failure. Validate 64 finite pixels in [0,16]; never retrain or scale twice. Centralize safe error messages and preserve the 405 Allow header. Fix the earlier non-finite input error serialization failure by emitting only safe error fields. Compare every API prediction against direct inference; measure latency separately from classification accuracy.

## Actual Task 5 Windows benchmark (terminal evidence)

Python 3.14.4; 360 sequential reserved test samples, 40 concurrent requests using the default four client threads, five untimed warm-up requests. Zero failed timed requests, 100% agreement in both phases. 15/15 negative checks passed; recovery succeeded. Accuracy 0.975 (351 correct, 9 incorrect).

| Metric | Sequential | Concurrent |
|---|---:|---:|
| Mean ms | 1.770354 | 5.117445 |
| Median ms | 1.734650 | 5.083550 |
| P95 ms | 2.085080 | 6.872665 |
| P99 ms | 2.526425 | 7.618762 |
| Min ms | 1.522900 | 3.298900 |
| Max ms | 3.091300 | 8.022100 |
| Attempts/s | 560.97 | 744.69 |

Throughput rose about 32.75%, while mean per-request latency rose about 2.89×. Different workload sizes make this exploratory, not a controlled scalability comparison. Round-trip latency is not isolated model computation. See generated `API_TEST_REPORT.md` for provenance and subsequent runs.

## Acceptance review

Backend startup, genuine saved-model prediction, invalid-input rejection, interactive docs and 128 automated tests passed based on supplied Windows logs and Task 5 benchmark. Task 6 checks persisted reports locally without new HTTP requests or fitting. The concurrent CSV records only status/agreement flags, not actual predicted labels, so independent concurrent label reconstruction is impossible. The API does not expose server artifact hash; output parity is not proof of byte identity. Final review and GitHub synchronization are separate checks.

## Limitations and learning

Starlette–AnyIO deprecation warning remains non-blocking; do not edit installed packages or suppress it as a substitute for maintenance. The test set was inspected earlier; external handwriting validation is absent. Authentication, cloud hosting, Docker, request/rate limits and monitoring are deferred. Local performance does not establish an SLA. Learning: REST contracts, validation, lifecycle resources, trusted model loading, integration testing, performance measurements and Git-based review.

## Handoff

Run `python -m scripts.update_api_readme`, `python -m pip check`, `python main.py --verify`, `python -m scripts.verify_api_submission` and `python -m pytest tests -q`. Review staged changes, commit and push. If Day 2 remains unmerged, use its feature branch as Day 3 PR base for focused stacked review; otherwise use main after confirming it contains Day 2. Do not merge without approval. This report does not claim unperformed submission checks.
