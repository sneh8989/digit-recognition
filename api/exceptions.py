"""Central, JSON-safe API errors; never echo raw request values."""
import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.schemas import ErrorDetail, ErrorInfo, ErrorResponse

logger = logging.getLogger(__name__)


class APIError(HTTPException):
    """Explicit application error with a public, developer-defined message."""
    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(status_code=status_code, detail=message)
        self.code = code


def error_response(status: int, code: str, message: str,
                   details: list[ErrorDetail] | None = None, headers=None):
    payload = ErrorResponse(error=ErrorInfo(
        code=code, message=message, details=details or []))
    return JSONResponse(status_code=status, content=payload.model_dump(), headers=headers)


def validation_detail(error: dict) -> ErrorDetail:
    """Use only known field names, integer indices and fixed public messages."""
    loc = error.get("loc", ())
    kind = error.get("type", "")
    field = "body"
    if len(loc) >= 2 and loc[:2] == ("body", "pixels"):
        field = "pixels"
        if len(loc) >= 3 and isinstance(loc[2], int):
            field = f"pixels[{loc[2]}]"
    messages = {
        "json_invalid": "Malformed JSON request body",
        "missing": "Required field is missing",
        "list_type": "Pixels must be a list",
        "too_short": "Exactly 64 pixel values are required",
        "too_long": "Exactly 64 pixel values are required",
        "float_type": "Pixel must be a finite numeric value",
        "float_parsing": "Pixel must be a number",
        "finite_number": "Pixel must be finite",
        "greater_than_equal": "Pixel must be between 0 and 16",
        "less_than_equal": "Pixel must be between 0 and 16",
        "extra_forbidden": "Unexpected request field",
        "model_attributes_type": "Request body must be a JSON object",
        "model_type": "Request body must be a JSON object",
    }
    return ErrorDetail(field=field, message=messages.get(kind, "Invalid input value"))


async def handle_validation(request: Request, exc: RequestValidationError):
    # Never serialize exc.errors() directly: input/ctx can contain NaN, infinity,
    # untrusted values or non-JSON-safe exception objects.
    details = [validation_detail(e) for e in exc.errors()[:64]]
    return error_response(422, "VALIDATION_ERROR", "Invalid prediction request", details)


async def handle_http(request: Request, exc: StarletteHTTPException):
    if isinstance(exc, APIError):
        return error_response(exc.status_code, exc.code, exc.detail, headers=exc.headers)
    # Preserve protocol headers (especially Allow for 405). Do not echo arbitrary detail.
    code, message = {
        400: ("BAD_REQUEST", "Request body could not be parsed"),
        404: ("NOT_FOUND", "Endpoint not found"),
        405: ("METHOD_NOT_ALLOWED", "HTTP method not allowed"),
        500: ("INTERNAL_ERROR", "Internal server error"),
        503: ("SERVICE_UNAVAILABLE", "Service unavailable"),
    }.get(exc.status_code, ("HTTP_ERROR", "Request failed"))
    return error_response(exc.status_code, code, message, headers=exc.headers)


async def handle_unexpected(request: Request, exc: Exception):
    logger.error("Unexpected API failure", exc_info=(type(exc), exc, exc.__traceback__))
    return error_response(500, "INTERNAL_ERROR", "Internal server error")


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(RequestValidationError, handle_validation)
    app.add_exception_handler(StarletteHTTPException, handle_http)
    app.add_exception_handler(Exception, handle_unexpected)
