"""REST endpoints for liveness, recorded metadata and real inference."""
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from api.dependencies import get_model_info, get_model_service
from api.model_service import ModelService
from api.schemas import (
    HealthResponse, ModelInfoResponse, PredictionRequest, PredictionResponse,
)

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/health", response_model=HealthResponse, tags=["Health"])
def health() -> HealthResponse:
    """Check service liveness; this does not check model readiness."""
    return HealthResponse(status="ok", service="digit-recognition")


@router.get(
    "/model-info", response_model=ModelInfoResponse, tags=["Model"],
    responses={503: {"description": "Recorded metadata unavailable or invalid"}},
)
def model_info(info: Annotated[ModelInfoResponse, Depends(get_model_info)]) -> ModelInfoResponse:
    """Return recorded evaluation metrics, not live model performance."""
    return info


@router.post(
    "/predict", response_model=PredictionResponse, tags=["Prediction"],
    responses={503: {"description": "Inference service not ready"},
               500: {"description": "Model inference failed"}},
)
def predict(
    request: PredictionRequest,
    service: Annotated[ModelService | None, Depends(get_model_service)],
) -> PredictionResponse:
    """Validate the request and run the already fitted model."""
    if service is None:
        raise HTTPException(status_code=503, detail="Inference service not ready")
    try:
        return PredictionResponse(predicted_digit=service.predict(request.pixels))
    except Exception:
        logger.exception("Model inference failed")
        raise HTTPException(status_code=500, detail="Model inference failed") from None
