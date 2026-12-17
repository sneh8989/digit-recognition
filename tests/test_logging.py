
"""Tests for structured API logging."""

import json
import logging

from fastapi.testclient import TestClient

from api.app import create_app
from src.logging_config import JSONFormatter


def parse_logs(output):
    return [
        json.loads(line)
        for line in output.splitlines()
        if line.startswith("{")
    ]


def test_json_formatter():
    record = logging.LogRecord(
        name="api.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="test_event",
        args=(),
        exc_info=None,
    )

    payload = json.loads(JSONFormatter().format(record))

    assert payload["level"] == "INFO"
    assert payload["message"] == "test_event"
    assert payload["logger"] == "api.test"
    assert "timestamp" in payload


def test_request_logging(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("DIGIT_LOG_LEVEL", "INFO")

    with TestClient(create_app(tmp_path)) as client:
        response = client.get("/health")
        assert response.status_code == 200

    logs = parse_logs(capsys.readouterr().err)

    request_log = next(
        log for log in logs
        if log.get("path") == "/health"
    )

    assert request_log["method"] == "GET"
    assert request_log["status_code"] == 200
    assert request_log["duration_ms"] >= 0
    assert request_log["level"] == "INFO"


def test_error_request_logging(
    monkeypatch, capsys, tmp_path
):
    monkeypatch.setenv("DIGIT_LOG_LEVEL", "INFO")

    with TestClient(create_app(tmp_path)) as client:
        response = client.get("/unknown")
        assert response.status_code == 404

    logs = parse_logs(capsys.readouterr().err)

    assert any(
        log.get("status_code") == 404
        and log["level"] == "WARNING"
        for log in logs
    )


def test_log_level_filtering(
    monkeypatch, capsys, tmp_path
):
    monkeypatch.setenv("DIGIT_LOG_LEVEL", "WARNING")

    with TestClient(create_app(tmp_path)) as client:
        client.get("/health")
        client.get("/unknown")

    logs = parse_logs(capsys.readouterr().err)

    assert not any(
        log.get("level") == "INFO"
        for log in logs
    )

    assert any(
        log.get("status_code") == 404
        for log in logs
    )


def test_sensitive_query_not_logged(
    monkeypatch, capsys, tmp_path
):
    monkeypatch.setenv("DIGIT_LOG_LEVEL", "INFO")

    with TestClient(create_app(tmp_path)) as client:
        client.get("/health?token=secret-test-value")

    output = capsys.readouterr().err

    assert "secret-test-value" not in output


def test_frontend_request_logging(
    monkeypatch, capsys, tmp_path
):
    monkeypatch.setenv("DIGIT_LOG_LEVEL", "INFO")

    paths = [
        "/ui/",
        "/ui/styles.css",
        "/ui/app.js",
        "/ui/preprocessing.js",
        "/ui/favicon.svg",
    ]

    with TestClient(create_app(tmp_path)) as client:
        for path in paths:
            response = client.get(path)
            assert response.status_code == 200

    logs = parse_logs(capsys.readouterr().err)

    for path in paths:
        assert any(
            log.get("path") == path
            and log.get("status_code") == 200
            and log.get("level") == "INFO"
            for log in logs
        )


def test_frontend_sensitive_query_not_logged(
    monkeypatch, capsys, tmp_path
):
    monkeypatch.setenv("DIGIT_LOG_LEVEL", "INFO")

    with TestClient(create_app(tmp_path)) as client:
        response = client.get(
            "/ui/?token=frontend-secret-value"
        )

        assert response.status_code == 200

    output = capsys.readouterr().err

    assert "frontend-secret-value" not in output

    logs = parse_logs(output)

    assert any(
        log.get("path") == "/ui/"
        for log in logs
    )


def test_unknown_path_not_logged(
    monkeypatch, capsys, tmp_path
):
    monkeypatch.setenv("DIGIT_LOG_LEVEL", "INFO")

    with TestClient(create_app(tmp_path)) as client:
        response = client.get(
            "/unknown/private-test-value"
        )

        assert response.status_code == 404

    output = capsys.readouterr().err

    assert "private-test-value" not in output

    logs = parse_logs(output)

    assert any(
        log.get("path") == "<unmatched>"
        and log.get("status_code") == 404
        and log.get("level") == "WARNING"
        for log in logs
    )
