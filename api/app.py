"""Local FastAPI application. Model inference is added in a later task."""
from fastapi import FastAPI
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    service: str


app = FastAPI(
    title="Handwritten Digit Recognition API",
    version="0.1.0",
    description="Local REST API for the AIML-003 digit recognition project.",
)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health() -> HealthResponse:
    """Check service liveness; this does not check model readiness."""
    return HealthResponse(status="ok", service="digit-recognition")
