"""Smoke tests for the local FastAPI backend."""
from fastapi.testclient import TestClient
from api.app import app


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok", "service": "digit-recognition"}


def test_openapi_schema():
    with TestClient(app) as client:
        response = client.get("/openapi.json")
        assert response.status_code == 200
        schema = response.json()
        assert schema["info"]["title"] == "Handwritten Digit Recognition API"
        assert "get" in schema["paths"]["/health"]


def test_documentation_available():
    with TestClient(app) as client:
        assert client.get("/docs").status_code == 200
        assert client.get("/redoc").status_code == 200
