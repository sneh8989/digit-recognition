"""Request and response contracts for the digit recognition API."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Pixel = Annotated[float, Field(strict=True, ge=0, le=16, allow_inf_nan=False)]
Digit = Annotated[int, Field(strict=True, ge=0, le=9)]
Score = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: Literal["digit-recognition"]
    
class ReadinessResponse(BaseModel):
    status: Literal["ready"]
    model_loaded: Literal[True]

class ModelInfoResponse(BaseModel):
    model: str = Field(min_length=1, strict=True)
    features: Literal[64]
    classes: Literal[10]
    class_labels: list[Digit] = Field(min_length=10, max_length=10)
    accuracy: Score
    macro_f1: Score
    cv_macro_f1: Score
    test_samples: int = Field(strict=True, gt=0)
    model_loaded: bool


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pixels: list[Pixel] = Field(
        min_length=64,
        max_length=64,
        description="64 row-major pixel intensities from an 8x8 image, each 0–16.",
    )


class PredictionResponse(BaseModel):
    predicted_digit: Digit


class ErrorDetail(BaseModel):
    field: str
    message: str


class ErrorInfo(BaseModel):
    code: str
    message: str
    details: list[ErrorDetail] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    error: ErrorInfo
