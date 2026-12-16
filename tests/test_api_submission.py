"""Check offline submission audit and lossless README updates."""
import csv
import json
import shutil

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from scripts.benchmark_api import export_results, run_benchmark
from scripts.run_experiment import fingerprint
from scripts.update_api_readme import MARKER, update
from scripts.verify_api_submission import verify
from src.data_loader import load_data
from src.model_persistence import write_json
from src.training import split_data
from test_api_inference import fitted_artifact


@pytest.fixture(scope='module')
def evidence(fitted_artifact, tmp_path_factory):
    source, _, predictions = fitted_artifact
    root = tmp_path_factory.mktemp('submission-evidence')
    shutil.copytree(source, root, dirs_exist_ok=True)
    digits = load_data()
    train, test, yt, y = split_data(digits.data, digits.target)
    p = root/'experiments/best_model_info.json'
    info = json.loads(p.read_text())
    info.update(dataset_sha256=fingerprint(digits.data, digits.target),
                train_sha256=fingerprint(train, yt), test_sha256=fingerprint(test, y))
    write_json(p, info)
    with (root/'experiments/test_predictions.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['test_position','actual','predicted'])
        w.writerows((i,int(a),int(b)) for i,(a,b) in enumerate(zip(y,predictions)))
    with TestClient(create_app(root), base_url='http://127.0.0.1:8000') as client:
        result, rows = run_benchmark(client, root)
    assert result['status'] == 'PASS'
    export_results(root, result, rows)
    return root


@pytest.fixture
def submission(evidence, tmp_path):
    shutil.copytree(evidence, tmp_path, dirs_exist_ok=True)
    return tmp_path


def test_verifier_is_read_only(submission):
    before = {p: p.read_bytes() for p in submission.rglob('*') if p.is_file()}
    assert verify(submission)['status'] == 'PASS'
    assert {p: p.read_bytes() for p in submission.rglob('*') if p.is_file()} == before


@pytest.mark.parametrize('field,match', [('hash','artifact hash'), ('prediction','API predictions differ'),
    ('latency','mean_ms mismatch'), ('throughput','throughput mismatch'), ('negative','Negative check failed'),
    ('markdown','Markdown report differs'), ('concurrent','unsuccessful or mismatched request')])
def test_rejects_inconsistent_evidence(submission, field, match):
    folder = submission/'experiments/api'
    path = folder/'api_test_results.json'
    report = json.loads(path.read_text())
    if field == 'hash':
        report['local_artifact_sha256'] = '0'*64
    elif field == 'prediction':
        p = folder/'api_predictions.csv'; lines = p.read_text().splitlines()
        cols = lines[1].split(','); cols[3] = str((int(cols[3])+1)%10); lines[1] = ','.join(cols)
        p.write_text('\n'.join(lines)+'\n')
    elif field == 'latency':
        report['sequential']['successful_latency']['mean_ms'] += 1
    elif field == 'throughput':
        report['concurrent']['requests_per_second'] += 1
    elif field == 'negative':
        report['negative_checks'][0]['passed'] = False
    elif field == 'markdown':
        p = submission/'docs/API_TEST_REPORT.md'; p.write_text(p.read_text(encoding='utf-8').replace('PASS','FAIL'), encoding='utf-8')
    else:
        p = folder/'api_latency.csv'; lines = p.read_text().splitlines()
        cols = lines[-1].split(','); cols[4] = 'False'; lines[-1] = ','.join(cols)
        p.write_text('\n'.join(lines)+'\n')
    write_json(path, report)
    with pytest.raises(ValueError, match=match):
        verify(submission)


def test_readme_append_preserves_original(tmp_path):
    original = b'# Original\r\nExisting text\r\n'
    (tmp_path/'README.md').write_bytes(original)
    (tmp_path/'docs').mkdir()
    (tmp_path/'docs/DAY3_README.md').write_bytes(MARKER+b'\n## Day 3\n')
    assert update(tmp_path) is True
    after = (tmp_path/'README.md').read_bytes()
    assert after.startswith(original) and after.count(MARKER) == 1
    assert update(tmp_path) is False
    assert (tmp_path/'README.md').read_bytes() == after


def test_readme_refuses_conflicting_section(tmp_path):
    original = MARKER+b'\nOld section\n'
    (tmp_path/'README.md').write_bytes(original)
    (tmp_path/'docs').mkdir()
    (tmp_path/'docs/DAY3_README.md').write_bytes(MARKER+b'\nNew section\n')
    with pytest.raises(ValueError, match='differs'):
        update(tmp_path)
    assert (tmp_path/'README.md').read_bytes() == original
