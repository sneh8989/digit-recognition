"""Measure the trusted local API without fitting or changing Day 2 artifacts."""
import argparse
import csv
import json
import math
import platform
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import httpx
import numpy as np

from scripts.run_experiment import fingerprint
from src.data_loader import load_data
from src.model_persistence import evaluate_predictions, load_recorded_model, write_json
from src.training import split_data

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def local_url(value):
    parsed = urlsplit(value)
    require(parsed.scheme == 'http' and parsed.hostname in ('localhost', '127.0.0.1', '::1')
            and not parsed.username and not parsed.password and parsed.path in ('', '/')
            and not parsed.query and not parsed.fragment, 'Use a local HTTP base URL only')
    return value.rstrip('/')


def load_reference(root):
    root = Path(root)
    directory = root / 'experiments'
    info = json.loads((directory / 'best_model_info.json').read_text(encoding='utf-8'))
    recorded = json.loads((directory / 'final_test_metrics.json').read_text(encoding='utf-8'))
    digits = load_data()
    X_train, X, y_train, y = split_data(digits.data, digits.target)
    require(X.shape == (360, 64), 'Unexpected reserved test dimensions')
    for key, digest in {'dataset_sha256': fingerprint(digits.data, digits.target),
                        'train_sha256': fingerprint(X_train, y_train),
                        'test_sha256': fingerprint(X, y)}.items():
        require(info[key] == digest, f'{key} mismatch')
    require(info['features'] == 64 and info['classes'] == list(range(10))
            and info['test_samples'] == 360, 'Metadata contract mismatch')
    model = load_recorded_model(root)
    direct = model.predict(X)
    with (directory / 'test_predictions.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    require([int(r['test_position']) for r in rows] == list(range(360)), 'Saved positions mismatch')
    require(np.array_equal(y, [int(r['actual']) for r in rows]), 'Saved labels mismatch')
    require(np.array_equal(direct, [int(r['predicted']) for r in rows]), 'Direct predictions differ from saved predictions')
    metrics = evaluate_predictions(y, direct)
    for k, v in metrics.items():
        require(math.isclose(v, recorded[k], abs_tol=1e-9, rel_tol=0) if isinstance(v, float)
                else v == recorded[k], f'Recorded metric mismatch: {k}')
    return info, X, y, direct, metrics


def latency_stats(values):
    if not values:
        return None
    a = np.asarray(values, dtype=float)
    return {'mean_ms': float(a.mean()), 'median_ms': float(np.median(a)),
            'p95_ms': float(np.percentile(a, 95)), 'p99_ms': float(np.percentile(a, 99)),
            'min_ms': float(a.min()), 'max_ms': float(a.max())}


def prediction(client, phase, position, X, y, direct):
    start = perf_counter()
    status = None
    digit = None
    error = ''
    try:
        response = client.post('/predict', json={'pixels': X[position].tolist()})
        elapsed = (perf_counter() - start) * 1000
        status = response.status_code
        if status == 200:
            data = response.json()
            value = data.get('predicted_digit') if isinstance(data, dict) else None
            if isinstance(data, dict) and set(data) == {'predicted_digit'} and type(value) is int and 0 <= value <= 9:
                digit = value
            else:
                error = 'invalid_success_schema'
        else:
            error = f'http_{status}'
    except (httpx.HTTPError, ValueError, TypeError):
        elapsed = (perf_counter() - start) * 1000
        error = 'transport_or_response_error'
    return {'phase': phase, 'test_position': position, 'actual': int(y[position]),
            'direct_prediction': int(direct[position]), 'api_prediction': digit,
            'http_status': status, 'latency_ms': elapsed, 'agreement': digit == int(direct[position]),
            'error': error}


def summarize(rows, wall_seconds):
    n = len(rows)
    ok = [r for r in rows if r['http_status'] == 200 and not r['error'] and r['api_prediction'] is not None]
    matched = sum(r['agreement'] for r in ok)
    return {'attempted': n, 'http_200': sum(r['http_status'] == 200 for r in rows),
            'valid_responses': len(ok), 'failed_requests': n-len(ok), 'matching_predictions': matched,
            'agreement_rate': matched/n, 'error_rate': (n-len(ok))/n,
            'wall_seconds': wall_seconds, 'requests_per_second': n/wall_seconds,
            'successful_latency': latency_stats([r['latency_ms'] for r in ok])}


def contract_checks(client):
    valid = '0,' * 63
    cases = [('short', 'POST', '/predict', json.dumps({'pixels': [0]*63}), 422, 'VALIDATION_ERROR'),
             ('long', 'POST', '/predict', json.dumps({'pixels': [0]*65}), 422, 'VALIDATION_ERROR'),
             ('negative', 'POST', '/predict', '{"pixels":['+valid+'-1]}', 422, 'VALIDATION_ERROR'),
             ('above_range', 'POST', '/predict', '{"pixels":['+valid+'17]}', 422, 'VALIDATION_ERROR'),
             ('string', 'POST', '/predict', '{"pixels":['+valid+'"5"]}', 422, 'VALIDATION_ERROR'),
             ('boolean', 'POST', '/predict', '{"pixels":['+valid+'true]}', 422, 'VALIDATION_ERROR'),
             ('missing', 'POST', '/predict', '{}', 422, 'VALIDATION_ERROR'),
             ('extra', 'POST', '/predict', json.dumps({'pixels': [0]*64, 'extra': 1}), 422, 'VALIDATION_ERROR'),
             ('malformed', 'POST', '/predict', '{"pixels":[0,]}', 422, 'VALIDATION_ERROR'),
             ('unknown_route', 'GET', '/unknown', None, 404, 'NOT_FOUND'),
             ('wrong_method', 'GET', '/predict', None, 405, 'METHOD_NOT_ALLOWED')]
    cases += [(v, 'POST', '/predict', '{"pixels":['+valid+v+']}', 422, 'VALIDATION_ERROR')
              for v in ('NaN', 'Infinity', '-Infinity', '1e309')]
    results = []
    for name, method, path, body, status, code in cases:
        actual_status = actual_code = None
        passed = False
        try:
            r = client.request(method, path, content=body, headers={'Content-Type': 'application/json'})
            actual_status = r.status_code
            data = r.json()
            error = data.get('error', {})
            actual_code = error.get('code')
            passed = (actual_status == status and actual_code == code and set(data) == {'error'}
                      and set(error) == {'code', 'message', 'details'}
                      and isinstance(error['message'], str) and isinstance(error['details'], list)
                      and all(isinstance(d, dict) and set(d) == {'field', 'message'} and
                              all(isinstance(v, str) for v in d.values()) for d in error['details'])
                      and (status != 405 or 'POST' in r.headers.get('allow', '').split(', ')))
        except (httpx.HTTPError, ValueError, TypeError, AttributeError):
            pass
        results.append({'case': name, 'expected_status': status, 'actual_status': actual_status,
                        'expected_code': code, 'actual_code': actual_code, 'passed': passed})
    return results


def run_benchmark(client, root=ROOT, *, workers=4, concurrent_count=40):
    require(1 <= workers <= 16 and 1 <= concurrent_count <= 360, 'Invalid concurrency settings')
    info, X, y, direct, direct_metrics = load_reference(root)
    health = client.get('/health')
    require(health.status_code == 200 and health.json() == {'status': 'ok', 'service': 'digit-recognition'}, 'Health check failed')
    r = client.get('/model-info')
    require(r.status_code == 200, 'Model metadata unavailable')
    model_info = r.json()
    require(model_info.get('model_loaded') is True and model_info.get('model') == info['selected_model']
            and model_info.get('features') == 64 and model_info.get('classes') == 10
            and model_info.get('class_labels') == list(range(10)) and model_info.get('test_samples') == 360,
            'Server model contract or readiness mismatch')
    for key, value in {'accuracy': direct_metrics['accuracy'], 'macro_f1': direct_metrics['macro_f1'],
                       'cv_macro_f1': info['cv_macro_f1']}.items():
        require(math.isclose(model_info[key], value, abs_tol=1e-9, rel_tol=0), f'Server metadata mismatch: {key}')
    schema = client.get('/openapi.json')
    
    require(
        schema.status_code == 200
        and set(schema.json()["paths"]) == {
            "/health",
            "/model-info",
            "/predict",
            "/ready",
        },
        "OpenAPI routes mismatch",
    )

    readiness = client.get("/ready")
    require(
        readiness.status_code == 200
        and readiness.json() == {
            "status": "ready",
            "model_loaded": True,
        },
        "Model readiness check failed",
    )

    require(client.get('/docs').status_code == 200 and client.get('/redoc').status_code == 200, 'Documentation unavailable')
    for i in range(5):
        row = prediction(client, 'warmup', i, X, y, direct)
        require(row['agreement'] and not row['error'], 'Warm-up prediction failed')
    start = perf_counter()
    seq = [prediction(client, 'sequential', i, X, y, direct) for i in range(len(y))]
    sequential = summarize(seq, perf_counter()-start)
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        concurrent = list(pool.map(lambda i: prediction(client, 'concurrent', i, X, y, direct), range(concurrent_count)))
    parallel = summarize(concurrent, perf_counter()-start)
    invalid = contract_checks(client)
    health = client.get('/health')
    after = prediction(client, 'recovery', 0, X, y, direct)
    recovered = health.status_code == 200 and after['agreement'] and not after['error']
    complete = sequential['valid_responses'] == len(y)
    api_metrics = evaluate_predictions(y, [r['api_prediction'] for r in seq]) if complete else None
    passed = (sequential['matching_predictions'] == len(y) and parallel['matching_predictions'] == concurrent_count
              and all(r['passed'] for r in invalid) and recovered)
    result = {'status': 'PASS' if passed else 'FAIL', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'base_url': str(client.base_url), 'python': platform.python_version(), 'platform': platform.platform(),
              'client_dependencies': {n: version(n) for n in ('httpx', 'fastapi', 'uvicorn', 'scikit-learn', 'numpy')},
              'server_api_version': schema.json()['info']['version'], 'local_artifact_sha256': info['artifact_sha256'],
              'test_sha256': info['test_sha256'], 'warmup_requests': 5, 'workers': workers,
              'sequential': sequential, 'concurrent': parallel, 'negative_checks': invalid,
              'recovered_after_invalid_requests': bool(recovered), 'direct_metrics': direct_metrics, 'api_metrics': api_metrics,
              'limitations': ['Local HTTP client-observed round-trip latency, not isolated model compute time.',
                              'Warm-up, readiness, negative and recovery requests excluded from performance metrics.',
                              'Sequential and concurrent wall time includes client work; concurrency uses a subset of the same test set.',
                              'Server artifact hash is not exposed by the API; agreement establishes observed output parity, not server byte identity.',
                              'Previously used held-out split; no new external data or production load claims.']}
    return result, seq + concurrent


def export_results(root, result, rows):
    root = Path(root)
    folder = root / 'experiments/api'
    folder.mkdir(parents=True, exist_ok=True)
    for name, records, fields in [('api_predictions.csv', [r for r in rows if r['phase']=='sequential'],
                                  ['test_position','actual','direct_prediction','api_prediction','http_status','agreement','error']),
                                 ('api_latency.csv', rows, ['phase','test_position','http_status','latency_ms','agreement','error'])]:
        with (folder / name).open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            writer.writeheader(); writer.writerows(records)
    write_json(folder / 'api_test_results.json', result)
    s, c = result['sequential'], result['concurrent']
    lines = ['# API test report — AIML-003', '', f"Status: **{result['status']}**", '',
             f"Executed UTC: {result['created_utc']}", f"Client environment: {result['platform']}; Python {result['python']}",
             f"Local reference artifact SHA-256: `{result['local_artifact_sha256']}`", '',
             '| Metric | Sequential | Concurrent |', '|---|---:|---:|']
    for key in ('attempted','http_200','valid_responses','failed_requests','matching_predictions','agreement_rate','error_rate','wall_seconds','requests_per_second'):
        lines.append(f'| {key} | {s[key]:.6g} | {c[key]:.6g} |')
    for key in ('mean_ms','median_ms','p95_ms','p99_ms','min_ms','max_ms'):
        values = [(f'{d["successful_latency"][key]:.3f}' if d['successful_latency'] else 'N/A') for d in (s,c)]
        lines.append(f'| {key} (successful requests) | {values[0]} | {values[1]} |')
    lines += ['', f"Negative/protocol checks: {sum(r['passed'] for r in result['negative_checks'])}/{len(result['negative_checks'])}",
              f"Recovery: {result['recovered_after_invalid_requests']}",
              f"API accuracy: {result['api_metrics']['accuracy']:.4f}" if result['api_metrics'] else 'API accuracy: unavailable (incomplete predictions)',
              f"Direct accuracy: {result['direct_metrics']['accuracy']:.4f}", '', '## Limitations', '']
    lines += ['- '+v for v in result['limitations']]
    (root / 'docs').mkdir(exist_ok=True)
    (root / 'docs/API_TEST_REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--concurrent-count', type=int, default=40)
    args = parser.parse_args()
    try:
        with httpx.Client(base_url=local_url(args.base_url), timeout=10.0, trust_env=False) as client:
            result, rows = run_benchmark(client, ROOT, workers=args.workers, concurrent_count=args.concurrent_count)
        export_results(ROOT, result, rows)
    except (OSError, ValueError, KeyError, TypeError, httpx.HTTPError) as exc:
        print(f'BENCHMARK ABORTED: {exc}\nNo new report completed; existing reports may be from an earlier run.')
        return 1
    for label in ('sequential','concurrent'):
        s = result[label]
        print(f"{label}: {s['valid_responses']}/{s['attempted']} valid responses; {s['matching_predictions']} matched; {s['failed_requests']} failures")
        print(f"  Throughput: {s['requests_per_second']:.2f} requests/s; latency: {s['successful_latency']}")
    print(f"Negative checks: {sum(r['passed'] for r in result['negative_checks'])}/{len(result['negative_checks'])}")
    print('API accuracy:', result['api_metrics']['accuracy'] if result['api_metrics'] else 'N/A')
    print('Recovery:', result['recovered_after_invalid_requests'])
    print('BENCHMARK', result['status'])
    print('Reports:', ROOT / 'experiments/api', 'and docs/API_TEST_REPORT.md')
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
