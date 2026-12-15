"""Shared dependencies for recorded metadata and model readiness."""
import logging
from pathlib import Path
from typing import Annotated

from fastapi import Depends, Request

from api.exceptions import APIError
from api.model_service import ModelService, read_model_info
from api.schemas import ModelInfoResponse

logger = logging.getLogger(__name__)


def get_experiments_dir(request: Request) -> Path:
    return request.app.state.root / "experiments"


def get_model_info(
    request: Request,
    directory: Annotated[Path, Depends(get_experiments_dir)],
) -> ModelInfoResponse:
    """Return the loaded model's metadata snapshot, or recorded metadata if offline."""
    service = request.app.state.model_service
    if service is not None:
        return service.info
    try:
        return read_model_info(directory)
    except (OSError, ValueError, TypeError, KeyError):
        logger.warning("Recorded model metadata unavailable or invalid")
        raise APIError(503, "METADATA_UNAVAILABLE", "Model metadata unavailable or invalid") from None


def get_model_service(request: Request) -> ModelService | None:
    """Return the per-process service, if startup loading succeeded."""
    return request.app.state.model_service
