# AIML-003 — API testing and benchmarking

Run from the repository root in the original model training environment. No new dependencies are needed.

Terminal A (leave running; no reload for benchmarking):

```powershell
python main.py --verify
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Terminal B (activate the same virtual environment):

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/model-info | ConvertTo-Json -Depth 5
$body = python -c "import json; from sklearn.datasets import load_digits; print(json.dumps({'pixels': load_digits().data[0].tolist()}))"
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body $body
python -m scripts.benchmark_api
if ($LASTEXITCODE -ne 0) { throw 'Benchmark failed; inspect output before committing' }
python -m pytest tests/test_api_integration.py -v
python -m pytest tests -q
```

Swagger: http://127.0.0.1:8000/docs. Verify all three endpoints. For an invalid prediction request use `{"pixels":[0]}` and confirm HTTP 422.

## Method

The client checks local artifact integrity and training versions, reconstructs the original stratified split, checks dataset fingerprints and verifies direct predictions against saved labels and metrics. It checks server health, readiness, metadata and docs. After five warm-up requests, all 360 test samples are sent sequentially. A separate concurrent phase sends 40 of the same samples through four threads with a shared HTTPX client. There are no retries. Fifteen negative/protocol checks and a final recovery check run separately. A completed failing benchmark writes FAIL results and exits nonzero. A preflight failure can prevent a new report; do not submit stale results.

## Generated files

- `experiments/api/api_test_results.json`: status, environment, checksum, split fingerprint, metrics and negative checks.
- `experiments/api/api_predictions.csv`: 360 sequential prediction rows.
- `experiments/api/api_latency.csv`: 400 timed attempts by default.
- `docs/API_TEST_REPORT.md`: generated readable summary.

Running the benchmark again replaces these four API reports. Existing Day 2 artifacts are read-only. Only load trusted local artifacts; checksums are not proof of trust.

## Metric definitions and limitations

Agreement = matching valid predictions / all attempts. Error rate = failed requests / attempts; invalid success schemas count as failures, while valid but mismatched digits count as disagreement. Classification accuracy is reported only when all 360 sequential requests have valid prediction labels. Latency is client-observed round-trip time; the mean, median, P95 and P99 use valid responses only, with NumPy's default linear interpolation. Throughput = attempted requests / phase wall seconds, including client work. Warm-up, readiness, negative and recovery requests are excluded from performance measurements.

These are local warmed-up measurements, not isolated inference time, production capacity or an SLA. Concurrent results reuse a subset of the sequential test set. The split was already evaluated on Day 1 and Day 2; it is not a fresh external benchmark. The API does not expose its artifact hash; observed parity is not proof of server byte identity. The known Starlette–AnyIO deprecation warning may remain in Windows. Stop the server with Ctrl+C after testing.
