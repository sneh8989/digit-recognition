
"""Centralized configuration for the digit recognition project."""

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RANDOM_STATE = 42
TEST_SIZE = 0.2

VALID_LOG_LEVELS = {
    "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
}


@dataclass(frozen=True)
class Settings:
    """Immutable runtime application settings."""

    artifact_root: Path
    log_level: str


def load_settings(root: Path | None = None) -> Settings:
    """Load runtime settings from environment variables."""

    if root is None:
        root = Path(
            os.getenv("DIGIT_ARTIFACT_ROOT", str(PROJECT_ROOT))
        )

    root = Path(root).expanduser()

    if not root.is_absolute():
        root = PROJECT_ROOT / root

    log_level = os.getenv(
        "DIGIT_LOG_LEVEL", "INFO"
    ).strip().upper()

    if log_level not in VALID_LOG_LEVELS:
        raise ValueError(
            f"Invalid log level: {log_level}"
        )

    return Settings(
        artifact_root=root.resolve(),
        log_level=log_level,
    )
