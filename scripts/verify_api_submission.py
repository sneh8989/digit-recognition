"""Read-only audit of the default AIML-003 benchmark evidence; no HTTP or fitting."""
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from api.app import create_app
from scripts.benchmark_api import load_reference, local_url
from src.model_persistence import evaluate_predictions

ROOT = Path(__file__).resolve().parents[1]
NEGATIVE_CASES = {name: (422, 'VALIDATION_ERROR') for name in (
    'short', 'long', 'negative', 'above_range', 'string', 'boolean', 'missing',
    'extra', 'malformed', 'NaN', 'Infinity', '-Infinity', '1e309')}
NEGATIVE_CASES.update(unknown_route=(404, 'NOT_FOUND'), wrong_method=(405, 'METHOD_NOT_ALLOWED'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, message):
    require(type(actual) in (int, float) and math.isfinite(actual)
            and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-9), message)


def read_csv(path, fields):
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == fields, f'{path.name}: unexpected CSV columns')
        rows = list(reader)
    require(all(None not in r and None not in r.values() for r in rows), f'{path.name}: malformed CSV row')
    return rows


def check_metrics(recorded, calculated, label):
    require(set(recorded) == set(calculated), f'{label}: metric keys differ')
    for k, v in calculated.items():
        if isinstance(v, float):
            close(recorded[k], v, f'{label}: {k} mismatch')
        else:
            require(recorded[k] == v, f'{label}: {k} mismatch')


def check_phase(summary, rows, n, label):
    require(len(rows) == n, f'{label}: latency row count mismatch')
    require([int(r['test_position']) for r in rows] == list(range(n)), f'{label}: positions mismatch')
    require(all(r['http_status'] == '200' and r['agreement'] == 'True' and not r['error'] for r in rows),
            f'{label}: unsuccessful or mismatched request')
    values = np.array([float(r['latency_ms']) for r in rows], dtype=float)
    require(np.isfinite(values).all() and (values >= 0).all(), f'{label}: invalid latency')
    for key, expected in {'attempted': n, 'http_200': n, 'valid_responses': n,
                          'failed_requests': 0, 'matching_predictions': n,
                          'agreement_rate': 1, 'error_rate': 0}.items():
        close(summary[key], expected, f'{label}: {key} mismatch')
    wall = summary['wall_seconds']
    require(type(wall) in (float, int) and math.isfinite(wall) and wall > 0, f'{label}: invalid wall time')
    require(wall * 1000 + 1e-6 >= float(values.max()), f'{label}: wall time shorter than a request')
    if label == 'sequential':
        require(wall * 1000 + 1e-6 >= float(values.sum()), 'sequential: wall time shorter than summed latency')
    close(summary['requests_per_second'], n / wall, f'{label}: throughput mismatch')
    stats = {'mean_ms': float(values.mean()), 'median_ms': float(np.median(values)),
             'p95_ms': float(np.percentile(values, 95)), 'p99_ms': float(np.percentile(values, 99)),
             'min_ms': float(values.min()), 'max_ms': float(values.max())}
    require(set(summary['successful_latency']) == set(stats), f'{label}: latency keys mismatch')
    for key, expected in stats.items():
        close(summary['successful_latency'][key], expected, f'{label}: {key} mismatch')


def check_markdown(path, report):
    # Check the generated summary against the JSON, using its documented rounding.
    s, c = report['sequential'], report['concurrent']
    lines = ['# API test report — AIML-003', '', f"Status: **{report['status']}**", '',
             f"Executed UTC: {report['created_utc']}",
             f"Client environment: {report['platform']}; Python {report['python']}",
             f"Local reference artifact SHA-256: `{report['local_artifact_sha256']}`", '',
             '| Metric | Sequential | Concurrent |', '|---|---:|---:|']
    for key in ('attempted','http_200','valid_responses','failed_requests','matching_predictions',
                'agreement_rate','error_rate','wall_seconds','requests_per_second'):
        lines.append(f'| {key} | {s[key]:.6g} | {c[key]:.6g} |')
    for key in ('mean_ms','median_ms','p95_ms','p99_ms','min_ms','max_ms'):
        lines.append(f'| {key} (successful requests) | {s["successful_latency"][key]:.3f} | {c["successful_latency"][key]:.3f} |')
    lines += ['', 'Negative/protocol checks: 15/15', 'Recovery: True',
              f"API accuracy: {report['api_metrics']['accuracy']:.4f}",
              f"Direct accuracy: {report['direct_metrics']['accuracy']:.4f}", '', '## Limitations', '']
    lines += ['- '+v for v in report['limitations']]
    require(path.read_text(encoding='utf-8').splitlines() == lines, 'Markdown report differs from benchmark JSON')


def verify(root=ROOT):
    root = Path(root)
    folder = root / 'experiments/api'
    report = json.loads((folder/'api_test_results.json').read_text(encoding='utf-8'))
    require(report['status'] == 'PASS', 'Benchmark status is not PASS')
    require(report['workers'] == 4 and report['warmup_requests'] == 5, 'Use default benchmark configuration')
    local_url(report['base_url'])
    timestamp = datetime.fromisoformat(report['created_utc'])
    require(timestamp.utcoffset() is not None and timestamp.utcoffset().total_seconds() == 0, 'Invalid benchmark UTC timestamp')
    info, _, labels, direct, metrics = load_reference(root)
    require(report['local_artifact_sha256'] == info['artifact_sha256'], 'Benchmark artifact hash mismatch')
    require(report['test_sha256'] == info['test_sha256'], 'Benchmark split fingerprint mismatch')
    require(report['python'] == info['python'], 'Benchmark Python version differs from model metadata')
    for name in ('scikit-learn','numpy'):
        require(report['client_dependencies'][name] == info['dependencies'][name], f'Benchmark {name} version mismatch')
    schema = create_app(root).openapi()  # no lifespan, no network requests
    require(report['server_api_version'] == schema['info']['version'], 'Benchmark API version mismatch')
    
    require(
        set(schema["paths"]) == {
            "/health",
            "/model-info",
            "/predict",
            "/ready",
        },
        "Unexpected API paths",
    )

    print('PASS: trusted local artifact, dataset fingerprints, recorded predictions and API contract')
    rows = read_csv(folder/'api_predictions.csv', ['test_position','actual','direct_prediction',
                                                   'api_prediction','http_status','agreement','error'])
    require(len(rows) == 360 and [int(r['test_position']) for r in rows] == list(range(360)), 'Prediction positions mismatch')
    require(np.array_equal(labels, [int(r['actual']) for r in rows]), 'Prediction actual labels mismatch')
    require(np.array_equal(direct, [int(r['direct_prediction']) for r in rows]), 'Recorded direct predictions mismatch')
    api = [int(r['api_prediction']) for r in rows]
    require(np.array_equal(direct, api), 'API predictions differ from direct model')
    require(all(r['http_status'] == '200' and r['agreement'] == 'True' and not r['error'] for r in rows), 'Invalid sequential response record')
    check_metrics(report['direct_metrics'], metrics, 'direct metrics')
    check_metrics(report['api_metrics'], evaluate_predictions(labels, api), 'API metrics')
    print('PASS: 360/360 sequential labels, agreement, classification metrics and confusion matrix')
    latency = read_csv(folder/'api_latency.csv', ['phase','test_position','http_status','latency_ms','agreement','error'])
    require(len(latency) == 400 and [r['phase'] for r in latency] == ['sequential']*360 + ['concurrent']*40,
            'Expected 360 sequential and 40 concurrent latency rows')
    check_phase(report['sequential'], latency[:360], 360, 'sequential')
    check_phase(report['concurrent'], latency[360:], 40, 'concurrent')
    print('PASS: 400 timed records; agreement flags, counts, latency percentiles and throughput')
    checks = report['negative_checks']
    require(len(checks) == 15 and {r['case'] for r in checks} == set(NEGATIVE_CASES), 'Negative check cases mismatch')
    for row in checks:
        status, code = NEGATIVE_CASES[row['case']]
        require(row['expected_status'] == row['actual_status'] == status and row['expected_code'] == row['actual_code'] == code
                and row['passed'] is True, f"Negative check failed: {row['case']}")
    require(report['recovered_after_invalid_requests'] is True, 'Recovery check failed')
    check_markdown(root/'docs/API_TEST_REPORT.md', report)
    print('PASS: 15/15 recorded negative checks, recovery and Markdown report consistency')
    print(f"Accuracy: {metrics['accuracy']:.4f} | Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Sequential throughput: {report['sequential']['requests_per_second']:.2f} req/s")
    print(f"Concurrent throughput: {report['concurrent']['requests_per_second']:.2f} req/s")
    print('API SUBMISSION CHECK PASSED (offline; no fitting or report writes)')
    return report


def main():
    try:
        verify()
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, IndexError) as exc:
        print(f'API SUBMISSION CHECK FAILED: {exc}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
