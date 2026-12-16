
"""Structured JSON logging for the digit recognition API."""

import json
import logging
from contextlib import contextmanager
from datetime import datetime, timezone


class JSONFormatter(logging.Formatter):
    """Convert Python log records into structured JSON."""

    def format(self, record):
        payload = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        for field in (
            "method",
            "path",
            "status_code",
            "duration_ms",
        ):
            if hasattr(record, field):
                payload[field] = getattr(record, field)

        if record.exc_info and record.exc_info[0]:
            payload["exception_type"] = (
                record.exc_info[0].__name__
            )

        return json.dumps(payload, ensure_ascii=True)


@contextmanager
def configure_logging(level: str = "INFO"):
    """Configure API logging for the application lifecycle."""

    logger = logging.getLogger("api")

    previous_level = logger.level
    previous_propagate = logger.propagate

    handler = logging.StreamHandler()
    handler.setFormatter(JSONFormatter())

    logger.setLevel(level)
    logger.propagate = False
    logger.addHandler(handler)

    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate
