"""FastAPI application entry point."""
from fastapi import FastAPI
from api.routes import router

app = FastAPI(
    title="Handwritten Digit Recognition API",
    version="0.2.0",
    description="Local REST API for AIML-003. Recorded metadata is available; inference is not yet enabled.",
)
app.include_router(router)
