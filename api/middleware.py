
"""HTTP request logging middleware."""

import logging
from time import perf_counter

from fastapi import Request


logger = logging.getLogger(__name__)


KNOWN_STATIC_PATHS = frozenset({
    "/ui",
    "/ui/",
    "/ui/index.html",
    "/ui/styles.css",
    "/ui/app.js",
    "/ui/preprocessing.js",
    "/ui/favicon.svg",
    "/docs",
    "/docs/oauth2-redirect",
    "/redoc",
    "/openapi.json",
})


def resolve_log_path(request: Request) -> str:
    """Resolve a safe, bounded route label."""

    path = request.url.path

    if path in KNOWN_STATIC_PATHS:
        return path

    route = request.scope.get("route")
    route_path = getattr(route, "path", None)

    if isinstance(route_path, str) and route_path:
        return route_path

    return "<unmatched>"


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

        path = resolve_log_path(request)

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
