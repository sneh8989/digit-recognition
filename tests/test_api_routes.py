"""Task 2 endpoint contract and metadata tests."""
import json

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.dependencies import get_experiments_dir


@pytest.fixture
def app(tmp_path):
    return create_app(tmp_path)


@pytest.fixture
def metadata_client(tmp_path, app):
    info = {"selected_model": "svm", "features": 64, "classes": list(range(10)),
            "cv_macro_f1": 0.98, "test_samples": 360}
    metrics = {"accuracy": 0.96, "macro_f1": 0.95, "samples": 360, "labels": list(range(10))}
    (tmp_path / "best_model_info.json").write_text(json.dumps(info), encoding="utf-8")
    (tmp_path / "final_test_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    app.dependency_overrides[get_experiments_dir] = lambda: tmp_path
    try:
        with TestClient(app) as client:
            yield client, tmp_path
    finally:
        app.dependency_overrides.pop(get_experiments_dir, None)


def test_four_documented_routes(app):
    with TestClient(app) as client:
        paths = client.get("/openapi.json").json()["paths"]
        assert set(paths) == {
            "/health",
            "/model-info",
            "/predict",
            "/ready",
        }
        assert "get" in paths["/ready"]
        assert "503" in paths["/ready"]["get"]["responses"]
        assert "get" in paths["/health"] and "get" in paths["/model-info"]
        assert "post" in paths["/predict"]
        assert "503" in paths["/predict"]["post"]["responses"]


def test_model_info_reads_actual_values(metadata_client):
    client, _ = metadata_client
    response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json() == {
        "model": "svm", "features": 64, "classes": 10,
        "class_labels": list(range(10)), "accuracy": 0.96,
        "macro_f1": 0.95, "cv_macro_f1": 0.98,
        "test_samples": 360, "model_loaded": False,
    }


def test_model_info_reflects_changed_metadata(metadata_client):
    client, directory = metadata_client
    path = directory / "final_test_metrics.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["accuracy"] = 0.87
    path.write_text(json.dumps(data), encoding="utf-8")
    assert client.get("/model-info").json()["accuracy"] == 0.87


@pytest.mark.parametrize("problem", ["missing", "bad_json", "invalid_score", "mismatched_samples"])
def test_unavailable_metadata(metadata_client, problem):
    client, directory = metadata_client
    path = directory / "final_test_metrics.json"
    if problem == "missing":
        path.unlink()
    elif problem == "bad_json":
        path.write_text("{invalid", encoding="utf-8")
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        if problem == "invalid_score":
            data["accuracy"] = 1.5
        else:
            data["samples"] = 1
        path.write_text(json.dumps(data), encoding="utf-8")
    response = client.get("/model-info")
    assert response.status_code == 503
    assert response.json() == {"error": {"code": "METADATA_UNAVAILABLE", "message": "Model metadata unavailable or invalid", "details": []}}
    assert client.get("/health").status_code == 200


def test_valid_prediction_explicitly_unavailable(app):
    with TestClient(app) as client:
        response = client.post("/predict", json={"pixels": [0, 16, 2.5, 0] * 16})
        assert response.status_code == 503
        assert response.json() == {"error": {"code": "MODEL_UNAVAILABLE", "message": "Inference service not ready", "details": []}}


@pytest.mark.parametrize("payload", [{}, {"pixels": [0]*63}, {"pixels": [0]*65},
    {"pixels": [0]*63 + [-1]}, {"pixels": [0]*63 + [17]},
    {"pixels": [0]*63 + ["5"]}, {"pixels": [0]*63 + [True]},
    {"pixels": [0]*64, "extra": 1}])
def test_prediction_contract_rejects_invalid_input(payload, app):
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
        assert response.status_code == 422


def test_wrong_method_and_unknown_route(app):
    with TestClient(app) as client:
        assert client.get("/predict").status_code == 405
        assert client.get("/unknown").status_code == 404
