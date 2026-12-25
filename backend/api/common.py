"""Cross-cutting API pieces: auth, rate limiting, error format, container access."""

from __future__ import annotations

import hmac
import logging
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.api.container import Container
from backend.core.config import get_settings

log = logging.getLogger(__name__)

# In-memory counters are per process, which is correct for the single API process we run.
# Point `storage_uri` at Redis to share limits across several API workers.
limiter = Limiter(key_func=get_remote_address, default_limits=[get_settings().rate_limit_default])
RUN_LIMIT = get_settings().rate_limit_runs


def get_container(request: Request) -> Container:
    container: Container | None = getattr(request.app.state, "container", None)
    if container is None:
        raise HTTPException(503, "service is starting")
    return container


ContainerDep = Annotated[Container, Depends(get_container)]


def require_api_key(request: Request, x_api_key: Annotated[str | None, Header()] = None) -> None:
    """Shared-secret auth. ``hmac.compare_digest`` avoids leaking the key through timing."""
    container: Container | None = getattr(request.app.state, "container", None)
    settings = container.settings if container else get_settings()
    expected = settings.api_key.get_secret_value()
    if x_api_key is None or not hmac.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(401, "missing or invalid API key (send it in the X-API-Key header)")


def error_body(code: str, message: str, details: Any = None) -> dict[str, Any]:
    """Every error response has this shape, so clients need one error handler."""
    return {"error": {"code": code, "message": message, "details": details}}


_CODES = {
    400: "bad_request",
    401: "unauthorized",
    404: "not_found",
    409: "conflict",
    422: "validation_error",
    429: "rate_limited",
    503: "unavailable",
}


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _CODES.get(exc.status_code, "error")
        return JSONResponse(error_body(code, str(exc.detail)), status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            {"field": ".".join(str(p) for p in e["loc"]), "problem": e["msg"]} for e in exc.errors()
        ]
        return JSONResponse(
            error_body("validation_error", "request validation failed", details), status_code=422
        )

    @app.exception_handler(RateLimitExceeded)
    async def rate_limited(_: Request, exc: RateLimitExceeded) -> JSONResponse:
        return JSONResponse(
            error_body("rate_limited", f"rate limit exceeded: {exc.detail}"), status_code=429
        )

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error")
        return JSONResponse(
            error_body("internal_error", "an unexpected error occurred"), status_code=500
        )
