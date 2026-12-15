"""End-to-end ASGI tests of the same benchmark used against the live server."""
import csv
import json
import shutil

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from scripts.benchmark_api import (contract_checks, export_results, latency_stats,
                                  load_reference, local_url, prediction, run_benchmark, summarize)
from scripts.run_experiment import fingerprint
from src.data_loader import load_data
from src.model_persistence import write_json
from src.training import split_data
from test_api_inference import fitted_artifact


@pytest.fixture
def benchmark_root(fitted_artifact, tmp_path):
    source, X, predictions = fitted_artifact
    shutil.copytree(source, tmp_path, dirs_exist_ok=True)
    digits = load_data()
    train, test, yt, y = split_data(digits.data, digits.target)
    p = tmp_path / 'experiments/best_model_info.json'
    info = json.loads(p.read_text())
    info.update(dataset_sha256=fingerprint(digits.data, digits.target),
                train_sha256=fingerprint(train, yt), test_sha256=fingerprint(test, y))
    write_json(p, info)
    with (tmp_path / 'experiments/test_predictions.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['test_position','actual','predicted'])
        w.writerows((i,int(a),int(b)) for i,(a,b) in enumerate(zip(y,predictions)))
    return tmp_path


def test_full_api_benchmark_and_exports(benchmark_root):
    with TestClient(create_app(benchmark_root)) as client:
        result, rows = run_benchmark(client, benchmark_root)
    assert result['status'] == 'PASS'
    assert result['sequential']['matching_predictions'] == 360
    assert result['concurrent']['matching_predictions'] == 40
    assert result['api_metrics'] == result['direct_metrics']
    assert len(result['negative_checks']) == 15 and all(r['passed'] for r in result['negative_checks'])
    assert result['recovered_after_invalid_requests']
    export_results(benchmark_root, result, rows)
    folder = benchmark_root / 'experiments/api'
    assert json.loads((folder/'api_test_results.json').read_text()) == result
    for name,n in [('api_predictions.csv',360),('api_latency.csv',400)]:
        with (folder/name).open(newline='') as f:
            assert len(list(csv.DictReader(f))) == n
    assert 'PASS' in (benchmark_root/'docs/API_TEST_REPORT.md').read_text()


def test_rejects_saved_prediction_mismatch(benchmark_root):
    p = benchmark_root/'experiments/test_predictions.csv'
    rows = p.read_text().splitlines()
    cols = rows[1].split(','); cols[-1] = str((int(cols[-1])+1)%10); rows[1] = ','.join(cols)
    p.write_text('\n'.join(rows)+'\n')
    with pytest.raises(ValueError, match='Direct predictions differ'):
        load_reference(benchmark_root)


def test_rejects_split_fingerprint_mismatch(benchmark_root):
    p = benchmark_root/'experiments/best_model_info.json'
    data = json.loads(p.read_text()); data['test_sha256']='bad'; write_json(p,data)
    with pytest.raises(ValueError, match='test_sha256 mismatch'):
        load_reference(benchmark_root)


def test_latency_statistics():
    s = latency_stats([1,2,3,4,5]); assert s['mean_ms']==3 and s['median_ms']==3
    assert s['p95_ms']==pytest.approx(4.8) and s['p99_ms']==pytest.approx(4.96)
    assert latency_stats([]) is None


@pytest.mark.parametrize('payload,status,expected', [({'predicted_digit':True},200,'invalid_success_schema'),
    ({'predicted_digit':10},200,'invalid_success_schema'), (None,200,'invalid_success_schema'),
    ({'error':{}},503,'http_503'), ({'predicted_digit':1},200,'')])
def test_response_contract_and_agreement(payload,status,expected):
    class Client:
        def post(self,*a,**k): return httpx.Response(status,content=json.dumps(payload))
    row = prediction(Client(),'sequential',0,np.zeros((1,64)),np.array([1]),np.array([0]))
    assert row['error']==expected and not row['agreement']
    s=summarize([row],1); assert s['matching_predictions']==0
    assert s['failed_requests']==int(bool(expected))


def test_transport_failure_counted():
    class Client:
        def post(self,*a,**k): raise httpx.ConnectError('offline')
    row=prediction(Client(),'sequential',0,np.zeros((1,64)),np.array([0]),np.array([0]))
    s=summarize([row],1); assert s['failed_requests']==1 and s['successful_latency'] is None


def test_local_url_only():
    assert local_url('http://127.0.0.1:8000/')=='http://127.0.0.1:8000'
    for u in ('https://example.com','http://127.0.0.1.evil:8000','http://localhost:8000/path','http://user@localhost'):
        with pytest.raises(ValueError): local_url(u)
