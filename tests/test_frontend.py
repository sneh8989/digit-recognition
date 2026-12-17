
"""Integration tests for the frontend and inference service."""

import pytest

from fastapi.testclient import TestClient
from sklearn.datasets import load_digits

from api.app import create_app


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as test_client:
        yield test_client


def test_frontend_page(client):
    response = client.get("/ui/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Digit Recognition" in response.text


def test_frontend_redirect(client):
    response = client.get(
        "/ui",
        follow_redirects=False
    )

    assert response.status_code in (307, 308)
    assert response.headers["location"].endswith("/ui/")


@pytest.mark.parametrize(
    "filename",
    [
        "styles.css",
        "app.js",
        "preprocessing.js",
        "favicon.svg",
    ],
)
def test_frontend_static_assets(client, filename):
    response = client.get(f"/ui/{filename}")

    assert response.status_code == 200
    assert len(response.content) > 0


def test_frontend_missing_asset(client):
    response = client.get("/ui/missing-file.js")

    assert response.status_code == 404


def test_frontend_required_elements(client):
    response = client.get("/ui/")

    required_ids = [
        "drawing-canvas",
        "preview-canvas",
        "predict-btn",
        "clear-btn",
        "upload-btn",
        "image-input",
        "prediction-result",
        "api-status",
        "model-accuracy",
    ]

    for element_id in required_ids:
        assert f'id="{element_id}"' in response.text


def test_frontend_script_loading_order(client):
    response = client.get("/ui/")

    assert response.text.index("preprocessing.js") < (
        response.text.index("app.js")
    )


def test_frontend_model_readiness(client):
    response = client.get("/ready")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ready",
        "model_loaded": True,
    }


def test_frontend_model_metadata(client):
    response = client.get("/model-info")

    assert response.status_code == 200

    data = response.json()

    assert data["features"] == 64
    assert data["classes"] == 10
    assert data["model_loaded"] is True
    assert 0 <= data["accuracy"] <= 1
    assert 0 <= data["macro_f1"] <= 1


def test_prediction_agrees_with_saved_model(client):
    digits = load_digits()

    service = client.app.state.model_service

    assert service is not None

    for digit in range(10):
        index = next(
            i for i, label in enumerate(digits.target)
            if label == digit
        )

        pixels = digits.data[index].tolist()

        expected = int(
            service.model.predict(
                digits.data[index].reshape(1, 64)
            )[0]
        )

        response = client.post(
            "/predict",
            json={"pixels": pixels},
        )

        assert response.status_code == 200
        assert response.json() == {
            "predicted_digit": expected
        }


@pytest.mark.parametrize(
    "pixels",
    [
        [0] * 63,
        [0] * 65,
        [-1] * 64,
        [17] * 64,
        ["invalid"] * 64,
    ],
)
def test_frontend_invalid_prediction_requests(
    client, pixels
):
    response = client.post(
        "/predict",
        json={"pixels": pixels},
    )

    assert response.status_code == 422


def test_api_recovers_after_invalid_request(client):
    invalid = client.post(
        "/predict",
        json={"pixels": []},
    )

    assert invalid.status_code == 422

    sample = load_digits().data[0].tolist()

    valid = client.post(
        "/predict",
        json={"pixels": sample},
    )

    assert valid.status_code == 200
    assert 0 <= valid.json()["predicted_digit"] <= 9
