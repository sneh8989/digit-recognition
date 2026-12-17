# Handwritten Digit Recognition API

AIML-005 | Local deployment | API version 0.5.0

## Quick start

From the repository root in the environment recorded in the trusted model metadata:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-api.txt
python -m pip check
python main.py --verify
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Base URL: `http://127.0.0.1:8000`. Swagger UI: `/docs`; ReDoc: `/redoc`; OpenAPI: `/openapi.json`. Root `/` is intentionally undefined. No public exposure or authentication is configured.

## GET /health

Checks application liveness, not readiness. No request body. HTTP 200:

```json
{"status":"ok","service":"digit-recognition"}
```


## GET /ready

Checks whether the verified model is available
for inference.

HTTP 200:

```json
{
    "status": "ready",
    "model_loaded": true
}
```

HTTP 503 is returned if the model is unavailable.

## Browser Application

The frontend is available at:

http://127.0.0.1:8000/ui/

PNG, JPEG and WebP images are processed locally
in the browser into 64 numerical pixel values.

The /predict endpoint accepts numerical features,
not raw image files.

See [Frontend Architecture](FRONTEND_ARCHITECTURE.md)
for implementation details.

## GET /model-info

No request body. Example HTTP 200 for the recorded model:

```json
{"model":"svm","features":64,"classes":10,"class_labels":[0,1,2,3,4,5,6,7,8,9],"accuracy":0.975,"macro_f1":0.9748467821381158,"cv_macro_f1":0.9812108421021921,"test_samples":360,"model_loaded":true}
```

`model_loaded` must be true for inference. Metrics are recorded evaluation results, not live accuracy estimates. Loaded metadata is retained with the model until restart. If loading fails, valid metadata may still be returned with `model_loaded: false`; missing/invalid reports return 503 `METADATA_UNAVAILABLE`.

## POST /predict

Send `Content-Type: application/json`. Body: one object with `pixels`, exactly 64 finite numeric values in the inclusive range 0–16, row-major order from an 8×8 grayscale image. Integers and finite fractions in range are accepted; numeric strings, booleans, nested arrays and extra fields are rejected. No batch/image upload endpoint. The service reshapes the array into `(1,64)` and invokes the fitted pipeline. Do not scale manually; the fitted StandardScaler is already inside the SVM pipeline.

```powershell
$body = python -c "import json; from sklearn.datasets import load_digits; print(json.dumps({'pixels': load_digits().data[0].tolist()}))"
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body $body
```

HTTP 200 for the recorded model and first sample:

```json
{"predicted_digit":0}
```

The digit is an integer 0–9. No calibrated confidence is provided. The model can misclassify valid inputs and images outside its training distribution.

## Error contract

Example: `POST /predict` with `{"pixels":[0]}` returns HTTP 422:

```json
{"error":{"code":"VALIDATION_ERROR","message":"Invalid prediction request","details":[{"field":"pixels","message":"Exactly 64 pixel values are required"}]}}
```

| HTTP | Error code | Trigger |
|---:|---|---|
| 400 | BAD_REQUEST | Body cannot be parsed (e.g. invalid encoding) |
| 404 | NOT_FOUND | Undefined route |
| 405 | METHOD_NOT_ALLOWED | Unsupported method; Allow header preserved |
| 422 | VALIDATION_ERROR | Schema, range, non-finite number or malformed JSON validation |
| 500 | INFERENCE_ERROR | Failure inside prediction |
| 500 | INTERNAL_ERROR | Unexpected application failure |
| 503 | MODEL_UNAVAILABLE | Fitted model not ready |
| 503 | METADATA_UNAVAILABLE | Required reports unavailable or invalid |
| 503 | SERVICE_UNAVAILABLE | Generic framework 503, if raised |
| Other | HTTP_ERROR | Unmapped HTTP exception |

The envelope contains `code`, `message` and `details` (list of field/message objects, empty for non-validation errors). At most 64 validation details are returned; raw values and tracebacks are not echoed. Non-finite numbers and overflowing exponents are rejected. This is not a request-body size limit.

## Architecture and lifecycle

- `api/app.py`: application factory, lifespan and router registration; model loads once per process and its reference is released on shutdown.
- `api/model_service.py`: metadata, trusted loading, compatibility checks, fitted model contract and inference.
- `api/dependencies.py`: dependency injection for model and metadata.
- `api/schemas.py`: request, response and error schemas.
- `api/routes.py`: Four application endpoints.
- `api/exceptions.py`: centralized safe JSON errors and protocol headers.
- `src/model_persistence.py`: existing artifact loader and metrics.

Joblib uses pickle-based serialization: load only trusted artifacts. SHA-256 verifies consistency with the expected digest, not authenticity. The service requires the recorded Python and ML package versions. Regenerate model and related reports together if intentionally retraining; restart to load a new model. Never fit inside prediction routes.

## Testing and limitations

Run `python -m scripts.benchmark_api` while Uvicorn is running. See [testing methodology](API_TESTING.md) and [generated report](API_TEST_REPORT.md). Stop Uvicorn; run `python -m scripts.verify_api_submission` and `python -m pytest tests -q`. The offline audit is not a repeat of the benchmark. It requires the default 360+40 workload.

This is a local proof of concept, not a hardened production deployment. Authentication, Single-digit browser image preprocessing supported, request/rate limits, monitoring, cloud hosting and Docker deployment locally verified. Liveness is not readiness. Local round-trip timings are not production guarantees; output parity is not proof of server byte identity. The test split is not freshly independent.
