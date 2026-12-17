# API test report — AIML-003

Status: **PASS**

Executed UTC: 2026-12-17T08:03:53.589941+00:00
Client environment: Windows-11-10.0.26300-SP0; Python 3.14.4
Local reference artifact SHA-256: `ee422d6145134360ecaaf476a970d3db91d1a6757e186d929598e7168bc50f89`

| Metric | Sequential | Concurrent |
|---|---:|---:|
| attempted | 360 | 40 |
| http_200 | 360 | 40 |
| valid_responses | 360 | 40 |
| failed_requests | 0 | 0 |
| matching_predictions | 360 | 40 |
| agreement_rate | 1 | 1 |
| error_rate | 0 | 0 |
| wall_seconds | 0.848587 | 0.0701873 |
| requests_per_second | 424.235 | 569.904 |
| mean_ms (successful requests) | 2.342 | 6.687 |
| median_ms (successful requests) | 2.192 | 6.752 |
| p95_ms (successful requests) | 3.880 | 9.016 |
| p99_ms (successful requests) | 4.239 | 9.208 |
| min_ms (successful requests) | 1.816 | 4.999 |
| max_ms (successful requests) | 5.058 | 9.309 |

Negative/protocol checks: 15/15
Recovery: True
API accuracy: 0.9750
Direct accuracy: 0.9750

## Limitations

- Local HTTP client-observed round-trip latency, not isolated model compute time.
- Warm-up, readiness, negative and recovery requests excluded from performance metrics.
- Sequential and concurrent wall time includes client work; concurrency uses a subset of the same test set.
- Server artifact hash is not exposed by the API; agreement establishes observed output parity, not server byte identity.
- Previously used held-out split; no new external data or production load claims.
