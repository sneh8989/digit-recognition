"""Task 4 negative, boundary and error-contract regression tests."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.dependencies import get_model_service
from api.schemas import ErrorResponse


class RecordingService:
    """Test double only: real fitted model coverage stays in test_api_inference.py."""
    def __init__(self):
        self.calls = []

    def predict(self, pixels):
        self.calls.append(pixels)
        return 7


@pytest.fixture
def endpoint(tmp_path):
    application = create_app(tmp_path)
    service = RecordingService()
    application.dependency_overrides[get_model_service] = lambda: service
    with TestClient(application) as client:
        yield client, service


def assert_error(response, status, code):
    assert response.status_code == status
    assert response.headers['content-type'].startswith('application/json')
    payload = response.json()
    assert set(payload) == {'error'}
    assert set(payload['error']) == {'code', 'message', 'details'}
    assert payload['error']['code'] == code
    assert ErrorResponse.model_validate(payload).model_dump() == payload
    return payload['error']


@pytest.mark.parametrize('raw', ['NaN', 'Infinity', '-Infinity', '1e309', '-1e309', '9'*400])
def test_nonfinite_and_overflow(endpoint, raw):
    client, service = endpoint
    response = client.post('/predict', content='{"pixels":[' + '0,'*63 + raw + ']}',
                           headers={'Content-Type': 'application/json'})
    error = assert_error(response, 422, 'VALIDATION_ERROR')
    assert error['details'][0]['field'] == 'pixels[63]'
    assert raw not in response.text
    assert not service.calls


@pytest.mark.parametrize('payload', [None, [], 'hello', {}, {'pixels': None}, {'pixels': 'secret'},
    {'pixels': [0]*63}, {'pixels': [0]*65}, {'pixels': [0]*63+[-0.001]},
    {'pixels': [0]*63+[16.001]}, {'pixels': [0]*63+['private-token']},
    {'pixels': [0]*63+[True]}, {'pixels': [0]*63+[None]},
    {'pixels': [0]*63+[[1]]}, {'pixels': [0]*64, 'private-token': 'private-value'}])
def test_invalid_input_contract(endpoint, payload):
    client, service = endpoint
    response = client.post('/predict', content=json.dumps(payload), headers={'Content-Type': 'application/json'})
    error = assert_error(response, 422, 'VALIDATION_ERROR')
    assert error['details']
    assert 'private-token' not in response.text and 'private-value' not in response.text
    assert not service.calls


@pytest.mark.parametrize('raw', ['{', '{"pixels": [0,]}', '{"pixels": [0]} trailing'])
def test_malformed_json(endpoint, raw):
    client, service = endpoint
    response = client.post('/predict', content=raw, headers={'Content-Type': 'application/json'})
    error = assert_error(response, 422, 'VALIDATION_ERROR')
    assert error['details'] == [{'field': 'body', 'message': 'Malformed JSON request body'}]
    assert not service.calls


def test_invalid_encoding(endpoint):
    client, service = endpoint
    response = client.post('/predict', content=b'{"pixels":\xff}', headers={'Content-Type': 'application/json'})
    assert_error(response, 400, 'BAD_REQUEST')
    assert not service.calls


def test_empty_body(endpoint):
    client, service = endpoint
    assert_error(client.post('/predict', content=b'', headers={'Content-Type':'application/json'}), 422, 'VALIDATION_ERROR')
    assert not service.calls


def test_valid_boundaries(endpoint):
    client, service = endpoint
    pixels = [0, 16, 0.001, 15.999]*16
    response = client.post('/predict', json={'pixels': pixels})
    assert response.status_code == 200
    assert response.json() == {'predicted_digit': 7}
    assert service.calls == [pixels]


def test_error_details_bounded(endpoint):
    client, service = endpoint
    response = client.post('/predict', json={'pixels': ['private']*64, **{f'extra{i}': 1 for i in range(10)}})
    error = assert_error(response, 422, 'VALIDATION_ERROR')
    assert 1 <= len(error['details']) <= 64
    assert 'private' not in response.text
    assert not service.calls


def test_404_and_405_preserve_allow(endpoint):
    client, _ = endpoint
    assert_error(client.get('/unknown'), 404, 'NOT_FOUND')
    response = client.get('/predict')
    assert_error(response, 405, 'METHOD_NOT_ALLOWED')
    assert 'POST' in response.headers['allow']


def test_unexpected_dependency_failure_is_safe(tmp_path):
    application = create_app(tmp_path)
    def fail():
        raise RuntimeError('private path /secret/artifact')
    application.dependency_overrides[get_model_service] = fail
    with TestClient(application, raise_server_exceptions=False) as client:
        response = client.post('/predict', json={'pixels': [0]*64})
        assert_error(response, 500, 'INTERNAL_ERROR')
        assert 'secret' not in response.text and 'RuntimeError' not in response.text
        assert client.get('/health').status_code == 200


def test_inference_failure_keeps_server_alive(endpoint, monkeypatch):
    client, service = endpoint
    def fail(pixels):
        raise RuntimeError('private inference failure')
    monkeypatch.setattr(service, 'predict', fail)
    response = client.post('/predict', json={'pixels': [0]*64})
    assert_error(response, 500, 'INFERENCE_ERROR')
    assert 'private' not in response.text
    assert client.get('/health').status_code == 200


def test_unavailable_model_and_metadata(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        assert_error(client.post('/predict', json={'pixels': [0]*64}), 503, 'MODEL_UNAVAILABLE')
        assert_error(client.get('/model-info'), 503, 'METADATA_UNAVAILABLE')
        assert client.get('/health').status_code == 200


def test_openapi_matches_error_contract(endpoint):
    client, _ = endpoint
    schema = client.get('/openapi.json').json()
    assert set(schema["paths"]) == {
            "/health",
            "/model-info",
            "/predict",
            "/ready",
    }
    assert (
    schema["paths"]["/ready"]["get"]["responses"]
        ["503"]["content"]["application/json"]
        ["schema"]["$ref"]
        == "#/components/schemas/ErrorResponse"
    )
    for code in ('400', '422', '500', '503'):
        response = schema['paths']['/predict']['post']['responses'][code]
        assert response['content']['application/json']['schema']['$ref'] == '#/components/schemas/ErrorResponse'
    assert schema['paths']['/model-info']['get']['responses']['503']['content']['application/json']['schema']['$ref'] == '#/components/schemas/ErrorResponse'
