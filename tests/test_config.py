
"""Tests for centralized application configuration."""

import pytest

from src.config import (
    PROJECT_ROOT,
    RANDOM_STATE,
    TEST_SIZE,
    load_settings,
)
from api.app import create_app


def test_default_settings(monkeypatch):
    monkeypatch.delenv("DIGIT_ARTIFACT_ROOT", raising=False)
    monkeypatch.delenv("DIGIT_LOG_LEVEL", raising=False)

    settings = load_settings()

    assert settings.artifact_root == PROJECT_ROOT
    assert settings.log_level == "INFO"


def test_training_defaults():
    assert RANDOM_STATE == 42
    assert TEST_SIZE == 0.2


def test_environment_log_level(monkeypatch):
    monkeypatch.setenv("DIGIT_LOG_LEVEL", "debug")

    assert load_settings().log_level == "DEBUG"


def test_invalid_log_level(monkeypatch):
    monkeypatch.setenv("DIGIT_LOG_LEVEL", "INVALID")

    with pytest.raises(ValueError):
        load_settings()


def test_environment_artifact_root(monkeypatch, tmp_path):
    monkeypatch.setenv("DIGIT_ARTIFACT_ROOT", str(tmp_path))

    assert load_settings().artifact_root == tmp_path.resolve()


def test_explicit_root_has_priority(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "DIGIT_ARTIFACT_ROOT", str(tmp_path / "other")
    )

    assert load_settings(tmp_path).artifact_root == tmp_path.resolve()


def test_api_uses_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("DIGIT_LOG_LEVEL", "WARNING")

    app = create_app(tmp_path)

    assert app.state.root == tmp_path.resolve()
    assert app.state.settings.log_level == "WARNING"
