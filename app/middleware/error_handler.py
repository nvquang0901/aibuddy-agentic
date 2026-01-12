"""
Error Handling Middleware and Decorators

Provides consistent error handling across all API endpoints.
"""

import functools
import traceback
from typing import Any, Callable, Optional, Type, TypeVar

import structlog
from fastapi import HTTPException, Request, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

logger = structlog.get_logger(__name__)

T = TypeVar("T")


class APIError(Exception):
    """Base exception for API errors."""

    def __init__(
        self,
        message: str,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code: Optional[str] = None,
        details: Optional[dict] = None,
    ):
        self.message = message
        self.status_code = status_code
        self.error_code = error_code or "INTERNAL_ERROR"
        self.details = details or {}
        super().__init__(message)


class ValidationError(APIError):
    """Validation error."""

    def __init__(self, message: str, details: Optional[dict] = None):
        super().__init__(
            message=message,
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="VALIDATION_ERROR",
            details=details,
        )


class NotFoundError(APIError):
    """Resource not found error."""

    def __init__(self, message: str, resource: Optional[str] = None):
        super().__init__(
            message=message,
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="NOT_FOUND",
            details={"resource": resource} if resource else {},
        )


class ServiceUnavailableError(APIError):
    """Service unavailable error."""

    def __init__(self, message: str, service: Optional[str] = None):
        super().__init__(
            message=message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="SERVICE_UNAVAILABLE",
            details={"service": service} if service else {},
        )


def handle_exceptions(
    *,
    log_traceback: bool = True,
    default_message: str = "An unexpected error occurred",
    reraise_http_exceptions: bool = True,
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """
    Decorator for consistent exception handling in API endpoints.

    Usage:
        @router.post("/endpoint")
        @handle_exceptions()
        async def my_endpoint(request: Request):
            ...

    Args:
        log_traceback: Whether to log full traceback
        default_message: Default error message for unexpected errors
        reraise_http_exceptions: Whether to re-raise HTTPException as-is
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> T:
            try:
                return await func(*args, **kwargs)
            except HTTPException:
                if reraise_http_exceptions:
                    raise
                raise
            except APIError as e:
                logger.warning(
                    f"{func.__name__}_api_error",
                    error_code=e.error_code,
                    message=e.message,
                    details=e.details,
                )
                raise HTTPException(
                    status_code=e.status_code,
                    detail={
                        "error": e.error_code,
                        "message": e.message,
                        "details": e.details,
                    },
                )
            except Exception as e:
                if log_traceback:
                    logger.error(
                        f"{func.__name__}_error",
                        error=str(e),
                        error_type=type(e).__name__,
                        traceback=traceback.format_exc(),
                    )
                else:
                    logger.error(
                        f"{func.__name__}_error",
                        error=str(e),
                        error_type=type(e).__name__,
                    )
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail={
                        "error": "INTERNAL_ERROR",
                        "message": default_message,
                    },
                )

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> T:
            try:
                return func(*args, **kwargs)
            except HTTPException:
                if reraise_http_exceptions:
                    raise
                raise
            except APIError as e:
                logger.warning(
                    f"{func.__name__}_api_error",
                    error_code=e.error_code,
                    message=e.message,
                )
                raise HTTPException(
                    status_code=e.status_code,
                    detail={
                        "error": e.error_code,
                        "message": e.message,
                        "details": e.details,
                    },
                )
            except Exception as e:
                logger.error(f"{func.__name__}_error", error=str(e))
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail={
                        "error": "INTERNAL_ERROR",
                        "message": default_message,
                    },
                )

        # Return appropriate wrapper based on function type
        if asyncio.iscoroutinefunction(func):
            return async_wrapper  # type: ignore
        return sync_wrapper  # type: ignore

    return decorator


class ErrorHandlerMiddleware(BaseHTTPMiddleware):
    """
    Global error handler middleware.

    Catches unhandled exceptions and returns consistent JSON error responses.
    """

    async def dispatch(self, request: Request, call_next: Callable) -> JSONResponse:
        try:
            return await call_next(request)
        except HTTPException:
            raise
        except APIError as e:
            logger.warning(
                "api_error",
                path=request.url.path,
                error_code=e.error_code,
                message=e.message,
            )
            return JSONResponse(
                status_code=e.status_code,
                content={
                    "error": e.error_code,
                    "message": e.message,
                    "details": e.details,
                },
            )
        except Exception as e:
            logger.error(
                "unhandled_error",
                path=request.url.path,
                error=str(e),
                error_type=type(e).__name__,
                traceback=traceback.format_exc(),
            )
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={
                    "error": "INTERNAL_ERROR",
                    "message": "An unexpected error occurred",
                },
            )


# Import asyncio for type checking
import asyncio
