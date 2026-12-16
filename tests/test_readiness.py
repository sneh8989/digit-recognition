
"""Tests for the model readiness endpoint."""

from fastapi.testclient import TestClient

from api.app import create_app
from api.model_service import ModelService


def test_model_ready(monkeypatch, tmp_path):
    service = object()

    monkeypatch.setattr(
        ModelService,
        "load",
        staticmethod(lambda root: service),
    )

    with TestClient(create_app(tmp_path)) as client:
        response = client.get("/ready")

        assert response.status_code == 200
        assert response.json() == {
            "status": "ready",
            "model_loaded": True,
        }


def test_model_not_ready(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        response = client.get("/ready")

        assert response.status_code == 503
        assert response.json()["error"]["code"] == (
            "MODEL_UNAVAILABLE"
        )

        assert client.get("/health").status_code == 200
