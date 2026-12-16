
"""HTTP request logging middleware."""

import logging
from time import perf_counter

from fastapi import Request


logger = logging.getLogger(__name__)


async def log_requests(request: Request, call_next):
    """Record request status and processing duration."""

    start = perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response

    finally:
        duration_ms = (perf_counter() - start) * 1000

        route = request.scope.get("route")
        path = getattr(route, "path", "<unmatched>")

        if status_code >= 500:
            level = logging.ERROR
        elif status_code >= 400:
            level = logging.WARNING
        else:
            level = logging.INFO

        logger.log(
            level,
            "request_completed",
            extra={
                "method": request.method,
                "path": path,
                "status_code": status_code,
                "duration_ms": round(duration_ms, 3),
            },
        )
