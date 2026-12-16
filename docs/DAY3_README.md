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
