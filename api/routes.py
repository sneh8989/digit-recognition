"""REST endpoints for liveness, recorded metadata and real inference."""
import logging
from typing import Annotated

from fastapi import APIRouter, Depends

from api.dependencies import get_model_info, get_model_service
from api.exceptions import APIError
from api.model_service import ModelService

from api.schemas import (
    ErrorResponse,
    HealthResponse,
    ReadinessResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
)


router = APIRouter(responses={500: {"model": ErrorResponse, "description": "Internal server error"}})
logger = logging.getLogger(__name__)


@router.get("/health", response_model=HealthResponse, tags=["Health"])
def health() -> HealthResponse:
    """Check service liveness; this does not check model readiness."""
    return HealthResponse(status="ok", service="digit-recognition")


@router.get(
    "/model-info", response_model=ModelInfoResponse, tags=["Model"],
    responses={503: {"model": ErrorResponse, "description": "Recorded metadata unavailable or invalid"}},
)
def model_info(info: Annotated[ModelInfoResponse, Depends(get_model_info)]) -> ModelInfoResponse:
    """Return recorded evaluation metrics, not live model performance."""
    return info


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    tags=["Health"],
    responses={
        503: {
            "model": ErrorResponse,
            "description": "Inference service not ready",
        }
    },
)
def ready(
    service: Annotated[
        ModelService | None,
        Depends(get_model_service)
    ],
) -> ReadinessResponse:
    """Check whether the model is ready for inference."""

    if service is None:
        raise APIError(
            503,
            "MODEL_UNAVAILABLE",
            "Inference service not ready",
        )

    return ReadinessResponse(
        status="ready",
        model_loaded=True,
    )
    

@router.post(
    "/predict", response_model=PredictionResponse, tags=["Prediction"],
    responses={
        400: {"model": ErrorResponse, "description": "Unparseable request body"},
        422: {"model": ErrorResponse, "description": "Invalid prediction request"},
        503: {"model": ErrorResponse, "description": "Inference service not ready"},
        500: {"model": ErrorResponse, "description": "Model inference failed or internal error"},
    },
)
def predict(
    request: PredictionRequest,
    service: Annotated[ModelService | None, Depends(get_model_service)],
) -> PredictionResponse:
    """Validate the request and run the already fitted model."""
    if service is None:
        raise APIError(503, "MODEL_UNAVAILABLE", "Inference service not ready")
    try:
        return PredictionResponse(predicted_digit=service.predict(request.pixels))
    except Exception:
        logger.exception("Model inference failed")
        raise APIError(500, "INFERENCE_ERROR", "Model inference failed") from None
