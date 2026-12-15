"""REST endpoints. Genuine inference will be connected in Task 3."""
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from api.dependencies import get_model_info
from api.schemas import (
    HealthResponse, ModelInfoResponse, PredictionRequest, PredictionResponse,
)

router = APIRouter()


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
    responses={503: {"description": "Inference service not ready"}},
)
def predict(request: PredictionRequest) -> PredictionResponse:
    """Validate the input contract; inference is not available in Task 2."""
    raise HTTPException(status_code=503, detail="Inference service not ready")
