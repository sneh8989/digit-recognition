
"""FastAPI entry point and model lifecycle."""

from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from api.exceptions import register_exception_handlers
from api.model_service import ModelService
from api.routes import router
from api.middleware import log_requests

from src.config import PROJECT_ROOT, load_settings
from src.logging_config import configure_logging


ROOT = PROJECT_ROOT
logger = logging.getLogger(__name__)


def create_app(root: Path | None = None) -> FastAPI:
    """Build an independent application."""

    settings = load_settings(root)

    @asynccontextmanager
    async def lifespan(application: FastAPI):

        with configure_logging(settings.log_level):

            logger.info("API startup")

            application.state.model_service = None

            try:
                application.state.model_service = (
                    ModelService.load(application.state.root)
                )

                logger.info(
                    "Verified model loaded for inference"
                )

            except Exception:
                logger.exception(
                    "Model startup failed; inference unavailable"
                )

            try:
                yield

            finally:
                application.state.model_service = None
                logger.info("API shutdown")

    application = FastAPI(
        title="Handwritten Digit Recognition API",
        version="0.5.0",
        description=(
            "Handwritten digit recognition application "
            "with browser-based image preprocessing and "
            "verified SVM inference. "
            "Developed for AIML-005."
        ),
        lifespan=lifespan,
    )

    application.state.settings = settings
    application.state.root = settings.artifact_root
    application.state.model_service = None

    application.middleware("http")(log_requests)

    register_exception_handlers(application)
    application.include_router(router)

    application.mount(
        "/ui",
        StaticFiles(
            directory=PROJECT_ROOT / "frontend",
            html=True
        ),
        name="frontend"
    )

    return application


app = create_app()
