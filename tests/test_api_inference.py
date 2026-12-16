"""Real fitted-artifact tests; never modify the submitted model or reports."""
import json
import platform
import shutil
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.model_service import ModelService
from src import model_persistence
from src.data_loader import load_data
from src.models import build_models
from src.training import split_data

def test_real_model_readiness(artifact):
    root, _, _ = artifact

    with TestClient(create_app(root)) as client:
        response = client.get("/ready")

        assert response.status_code == 200
        assert response.json() == {
            "status": "ready",
            "model_loaded": True,
        }

@pytest.fixture(scope="session")
def fitted_artifact(tmp_path_factory):
    root = tmp_path_factory.mktemp("api-model")
    digits = load_data()
    X_train, X_test, y_train, y_test = split_data(digits.data, digits.target)
    model = build_models()["svm"].fit(X_train, y_train)
    path = root / "models/best_model.joblib"
    digest = model_persistence.save_model(model, path)
    metrics = model_persistence.evaluate_predictions(y_test, model.predict(X_test))
    info = {"selected_model": "svm", "features": 64, "classes": list(range(10)),
            "test_samples": len(y_test), "cv_macro_f1": 0.98,  # fixture metadata only
            "artifact": "models/best_model.joblib", "artifact_bytes": path.stat().st_size,
            "artifact_sha256": digest, "python": platform.python_version(),
            "dependencies": {name: version(name) for name in
                             ("scikit-learn", "numpy", "scipy", "joblib", "threadpoolctl")}}
    model_persistence.write_json(root / "experiments/best_model_info.json", info)
    model_persistence.write_json(root / "experiments/final_test_metrics.json", metrics)
    return root, X_test, model.predict(X_test)


@pytest.fixture
def artifact(fitted_artifact, tmp_path):
    root, X, predictions = fitted_artifact
    shutil.copytree(root, tmp_path, dirs_exist_ok=True)
    return tmp_path, X, predictions


def test_real_predictions_match_direct_model(artifact):
    root, X, predictions = artifact
    with TestClient(create_app(root)) as client:
        assert client.get("/model-info").json()["model_loaded"] is True
        # Multiple distinct outputs, including all 10 classes, not a fixed response.
        for label in range(10):
            i = int(np.flatnonzero(predictions == label)[0])
            response = client.post("/predict", json={"pixels": X[i].tolist()})
            assert response.status_code == 200
            assert response.json() == {"predicted_digit": int(predictions[i])}


def test_load_once_and_release_on_shutdown(artifact, monkeypatch):
    root, X, _ = artifact
    application = create_app(root)
    original = ModelService.load
    calls = []
    def load(path):
        calls.append(path)
        return original(path)
    monkeypatch.setattr(ModelService, "load", staticmethod(load))
    with TestClient(application) as client:
        assert len(calls) == 1
        for x in X[:3]:
            assert client.post("/predict", json={"pixels": x.tolist()}).status_code == 200
        assert client.get("/model-info").status_code == 200
        assert len(calls) == 1
    assert application.state.model_service is None


def test_metadata_snapshot_matches_loaded_artifact(artifact):
    root, _, _ = artifact
    with TestClient(create_app(root)) as client:
        before = client.get("/model-info").json()
        assert before["model_loaded"] is True
        path = root / "experiments/final_test_metrics.json"
        data = json.loads(path.read_text())
        data["accuracy"] = 0.1
        path.write_text(json.dumps(data))
        assert client.get("/model-info").json() == before


@pytest.mark.parametrize("problem", ["missing_model", "same_size_tamper", "python_version", "dependency_version", "missing_version", "wrong_path", "wrong_size", "missing_report"])
def test_startup_failure_is_safe(artifact, monkeypatch, problem):
    root, X, _ = artifact
    meta = root / "experiments/best_model_info.json"
    info = json.loads(meta.read_text())
    path = root / "models/best_model.joblib"
    if problem == "missing_model":
        path.unlink()
    elif problem == "same_size_tamper":
        data = bytearray(path.read_bytes()); data[-1] ^= 1; path.write_bytes(data)
    elif problem == "python_version":
        info["python"] = "0.0.0"
    elif problem == "dependency_version":
        info["dependencies"]["scikit-learn"] = "0.0.0"
    elif problem == "missing_version":
        del info["dependencies"]["numpy"]
    elif problem == "wrong_path":
        info["artifact"] = "elsewhere.joblib"
    elif problem == "wrong_size":
        info["artifact_bytes"] += 1
    else:
        (root / "experiments/final_test_metrics.json").unlink()
    meta.write_text(json.dumps(info))
    monkeypatch.setattr(model_persistence.joblib, "load", lambda *a, **k: pytest.fail("unsafe deserialization"))
    with TestClient(create_app(root)) as client:
        assert client.get("/health").status_code == 200
        response = client.post("/predict", json={"pixels": X[0].tolist()})
        assert response.status_code == 503
        assert response.json() == {"error": {"code": "MODEL_UNAVAILABLE", "message": "Inference service not ready", "details": []}}
        info_response = client.get("/model-info")
        if problem == "missing_report":
            assert info_response.status_code == 503
        else:
            assert info_response.json()["model_loaded"] is False


def test_invalid_request_never_calls_model(artifact, monkeypatch):
    root, _, _ = artifact
    with TestClient(create_app(root)) as client:
        monkeypatch.setattr(ModelService, "predict", lambda *a: pytest.fail("invalid input reached model"))
        assert client.post("/predict", json={"pixels": [0]*63}).status_code == 422


@pytest.mark.parametrize("problem", ["exception", "wrong_label", "wrong_shape", "wrong_type"])
def test_inference_failure_returns_safe_500(artifact, monkeypatch, problem):
    root, X, _ = artifact
    application = create_app(root)
    with TestClient(application) as client:
        def fail(_):
            if problem == "exception":
                raise RuntimeError("private details")
            return {"wrong_label": np.array([10]), "wrong_shape": np.array([[1]]),
                    "wrong_type": np.array([1.5])}[problem]
        monkeypatch.setattr(application.state.model_service.model, "predict", fail)
        response = client.post("/predict", json={"pixels": X[0].tolist()})
        assert response.status_code == 500
        assert response.json() == {"error": {"code": "INFERENCE_ERROR", "message": "Model inference failed", "details": []}}
        assert client.get("/health").status_code == 200
