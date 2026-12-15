# API test report — AIML-003

Status: **PASS**

Executed UTC: 2026-12-15T15:58:07.748333+00:00
Client environment: Windows-11-10.0.26300-SP0; Python 3.14.4
Local reference artifact SHA-256: `ee422d6145134360ecaaf476a970d3db91d1a6757e186d929598e7168bc50f89`

| Metric | Sequential | Concurrent |
|---|---:|---:|
| attempted | 360 | 100 |
| http_200 | 360 | 100 |
| valid_responses | 360 | 100 |
| failed_requests | 0 | 0 |
| matching_predictions | 360 | 100 |
| agreement_rate | 1 | 1 |
| error_rate | 0 | 0 |
| wall_seconds | 0.935699 | 0.128588 |
| requests_per_second | 384.739 | 777.678 |
| mean_ms (successful requests) | 2.580 | 9.802 |
| median_ms (successful requests) | 2.138 | 9.556 |
| p95_ms (successful requests) | 4.469 | 13.115 |
| p99_ms (successful requests) | 6.199 | 13.895 |
| min_ms (successful requests) | 1.543 | 5.458 |
| max_ms (successful requests) | 7.766 | 14.603 |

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
