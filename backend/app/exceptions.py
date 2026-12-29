"""Custom exceptions and centralized FastAPI error handlers for AeroTwin."""

from datetime import datetime, timezone
import logging
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("aerotwin.errors")


class AeroTwinError(Exception):
    """Base domain exception for AeroTwin backend services."""

    def __init__(self, message: str, status_code: int = status.HTTP_400_BAD_REQUEST):
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class InvalidMeshDataError(AeroTwinError):
    """Raised when spatial coordinates or mesh inputs fail domain validation."""

    def __init__(self, message: str = "Invalid spatial mesh or coordinate payload."):
        super().__init__(message=message, status_code=status.HTTP_422_UNPROCESSABLE_ENTITY)


class ModelNotReadyError(AeroTwinError):
    """Raised when the PINN model checkpoint is not loaded or unavailable."""

    def __init__(self, message: str = "PINN solver checkpoint is not ready."):
        super().__init__(message=message, status_code=status.HTTP_503_SERVICE_UNAVAILABLE)


def _error_payload(error: str, detail: Any, path: str) -> dict:
    return {
        "error": error,
        "detail": detail,
        "path": path,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def register_exception_handlers(app: FastAPI) -> None:
    """Attach centralized JSON exception handlers to the FastAPI app."""

    @app.exception_handler(AeroTwinError)
    async def aerotwin_error_handler(request: Request, exc: AeroTwinError) -> JSONResponse:
        logger.warning("Domain error on %s: %s", request.url.path, exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(type(exc).__name__, exc.message, request.url.path),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        logger.warning("Validation error on %s: %s", request.url.path, exc.errors())
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=_error_payload(
                "ValidationError",
                jsonable_encoder(exc.errors()),
                request.url.path,
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        logger.warning("HTTP %s on %s: %s", exc.status_code, request.url.path, exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload("HTTPException", exc.detail, request.url.path),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s: %s", request.url.path, exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_payload(
                "InternalServerError",
                "An unexpected internal error occurred.",
                request.url.path,
            ),
        )
