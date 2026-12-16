"""FastAPI entry point and model lifecycle."""
from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI

from api.exceptions import register_exception_handlers
from api.model_service import ModelService
from api.routes import router

from src.config import PROJECT_ROOT, load_settings

ROOT = PROJECT_ROOT
logger = logging.getLogger(__name__)


def create_app(root: Path | None = None) -> FastAPI:
    """Build an independent application; tests can use isolated artifacts."""
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.model_service = None
        try:
            application.state.model_service = ModelService.load(application.state.root)
            logger.info("Verified model loaded for inference")
        except Exception:
            # Keep liveness and docs accessible; prediction returns 503.
            logger.exception("Model startup failed; inference unavailable")
        try:
            yield
        finally:
            application.state.model_service = None

    application = FastAPI(
        title="Handwritten Digit Recognition API",
        version="0.4.0",
        description="Local REST API for AIML-003. Inference uses the verified saved pipeline.",
        lifespan=lifespan,
    )
    settings = load_settings(root)
    
    application.state.settings = settings
    application.state.root = settings.artifact_root
    
    application.state.model_service = None
    register_exception_handlers(application)
    application.include_router(router)
    return application


app = create_app()
