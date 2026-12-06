"""FastAPI application factory, lifecycle management, and centralized error handling."""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from slowapi.errors import RateLimitExceeded
from sqlalchemy.exc import SQLAlchemyError

from healthtrack.api import (
    limiter,
    routes_health,
    routes_predict,
    routes_results,
    routes_symptoms,
    set_predict_rate_limit,
)
from healthtrack.config import Settings
from healthtrack.db.session import create_db_engine, create_session_factory, init_db
from healthtrack.exceptions import (
    EMPTY_SYMPTOMS_MESSAGE,
    PREDICTION_UNAVAILABLE_MESSAGE,
    EmptySymptomsError,
    InputTooLongError,
    ModelNotLoadedError,
    ModelVersionMismatchError,
    NoPredictionError,
    PredictionFailedError,
)
from healthtrack.schemas import ErrorResponse
from healthtrack.services.predictor import SymptomPredictor

logger = logging.getLogger(__name__)


class JsonLogFormatter(logging.Formatter):
    """Format log records as single-line JSON objects without user PII."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging(level_name: str) -> None:
    """Configure root logging with JSON formatting."""
    root = logging.getLogger()
    level = getattr(logging, level_name.upper(), logging.INFO)
    root.setLevel(level)
    if not root.handlers:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(JsonLogFormatter())
        root.addHandler(stream_handler)
    else:
        for existing_handler in root.handlers:
            existing_handler.setFormatter(JsonLogFormatter())


def _register_exception_handlers(app: FastAPI) -> None:
    """Register centralized exception handlers so routes stay thin and errors uniform."""

    @app.exception_handler(EmptySymptomsError)
    async def handle_empty_symptoms(_request: Request, exc: EmptySymptomsError) -> JSONResponse:
        body = ErrorResponse(detail=str(exc), error_code="empty_symptoms")
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=body.model_dump(exclude_none=True),
        )

    @app.exception_handler(InputTooLongError)
    async def handle_input_too_long(_request: Request, exc: InputTooLongError) -> JSONResponse:
        body = ErrorResponse(detail=str(exc), error_code="input_too_long")
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=body.model_dump(exclude_none=True),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        first_err = errors[0] if errors else {}
        err_type = str(first_err.get("type", ""))
        err_loc = tuple(first_err.get("loc", ()))

        if err_type == "json_invalid":
            body = ErrorResponse(detail="Invalid JSON request body", error_code="invalid_json")
        elif err_type == "missing" and err_loc == ("body",):
            body = ErrorResponse(detail="Request body is required", error_code="missing_body")
        elif request.url.path == "/api/predict":
            if err_type == "missing" and err_loc == ("body", "symptoms"):
                body = ErrorResponse(detail=EMPTY_SYMPTOMS_MESSAGE, error_code="empty_symptoms")
            elif "type" in err_type:
                body = ErrorResponse(
                    detail="Symptoms must be a string or list of symptom strings",
                    error_code="invalid_symptom_type",
                )
            else:
                body = ErrorResponse(
                    detail="Invalid symptom request payload",
                    error_code="validation_error",
                )
        elif err_loc == ("body", "symptoms_input") and err_type == "string_too_short":
            body = ErrorResponse(detail=EMPTY_SYMPTOMS_MESSAGE, error_code="empty_symptoms")
        elif err_loc == ("body", "symptoms_input") and err_type == "string_too_long":
            body = ErrorResponse(
                detail="Input must be at most 500 characters",
                error_code="input_too_long",
            )
        else:
            body = ErrorResponse(detail="Invalid request payload", error_code="validation_error")

        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=body.model_dump(exclude_none=True),
        )

    @app.exception_handler(NoPredictionError)
    async def handle_no_prediction(_request: Request, exc: NoPredictionError) -> JSONResponse:
        logger.warning("Prediction rejected: no positive recognised symptoms")
        body = ErrorResponse(
            detail=str(exc),
            error_code="prediction_unavailable",
            hint=exc.hint,
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=body.model_dump(exclude_none=True),
        )

    @app.exception_handler(ModelNotLoadedError)
    async def handle_model_not_loaded(_request: Request, exc: ModelNotLoadedError) -> JSONResponse:
        logger.error("Prediction unavailable: model is not loaded")
        body = ErrorResponse(detail=str(exc), error_code="prediction_unavailable")
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=body.model_dump(exclude_none=True),
        )

    @app.exception_handler(PredictionFailedError)
    async def handle_prediction_failed(
        _request: Request, exc: PredictionFailedError
    ) -> JSONResponse:
        logger.error("Prediction failed unexpectedly during inference")
        body = ErrorResponse(detail=str(exc), error_code="prediction_unavailable")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=body.model_dump(exclude_none=True),
        )

    @app.exception_handler(ModelVersionMismatchError)
    async def handle_version_mismatch(
        _request: Request, exc: ModelVersionMismatchError
    ) -> JSONResponse:
        body = ErrorResponse(detail=str(exc), error_code="model_version_mismatch")
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content=body.model_dump(exclude_none=True),
        )

    @app.exception_handler(SQLAlchemyError)
    async def handle_database_error(_request: Request, _exc: SQLAlchemyError) -> JSONResponse:
        logger.exception("Database operation failed")
        body = ErrorResponse(detail="Database request failed", error_code="database_error")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=body.model_dump(exclude_none=True),
        )

    @app.exception_handler(RateLimitExceeded)
    async def handle_rate_limit(_request: Request, exc: RateLimitExceeded) -> JSONResponse:
        retry_after = 60
        if exc.limit is not None:
            granularity = getattr(exc.limit.limit, "GRANULARITY", None)
            if granularity is not None:
                retry_after = max(1, int(granularity.seconds))
        body = ErrorResponse(
            detail="Too many requests. Please try again in a moment.",
            error_code="rate_limited",
        )
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content=body.model_dump(exclude_none=True),
            headers={"Retry-After": str(retry_after)},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, _exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error on path %s", request.url.path)
        if request.url.path == "/api/predict":
            body = ErrorResponse(
                detail=PREDICTION_UNAVAILABLE_MESSAGE,
                error_code="prediction_unavailable",
            )
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content=body.model_dump(exclude_none=True),
            )
        body = ErrorResponse(
            detail="An unexpected error occurred",
            error_code="internal_error",
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=body.model_dump(exclude_none=True),
        )


def _mount_frontend_spa(app: FastAPI, dist_dir: Path) -> None:
    """Serve built Vite frontend assets and SPA fallback when frontend/dist exists."""
    index_file = dist_dir / "index.html"
    if not index_file.is_file():
        return

    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    dist_resolved = dist_dir.resolve()

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str) -> Response:
        if full_path.startswith("api/") or full_path == "api":
            return JSONResponse(
                status_code=status.HTTP_404_NOT_FOUND,
                content={"detail": "Not found", "error_code": "not_found"},
            )
        candidate = (dist_resolved / full_path).resolve()
        if candidate.is_relative_to(dist_resolved) and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(index_file)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construct and configure the FastAPI application."""
    cfg = settings or Settings()
    configure_logging(cfg.log_level)

    engine = create_db_engine(cfg.database_url)
    session_factory = create_session_factory(engine)
    predictor = SymptomPredictor()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        init_db(engine)
        predictor.load(
            model_path=cfg.resolve_path(cfg.model_path),
            symptoms_path=cfg.resolve_path(cfg.symptoms_path),
        )
        application.state.settings = cfg
        application.state.predictor = predictor
        application.state.session_factory = session_factory
        yield
        engine.dispose()

    app = FastAPI(
        title=cfg.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.predictor = predictor
    app.state.session_factory = session_factory
    app.state.limiter = limiter
    set_predict_rate_limit(cfg.rate_limit_predict)

    if cfg.session_secret.strip():
        app.state.session_secret_bytes = hashlib.sha256(
            cfg.session_secret.strip().encode("utf-8")
        ).digest()
    else:
        app.state.session_secret_bytes = secrets.token_bytes(32)
        logger.warning("SESSION_SECRET not configured; using ephemeral signing key")

    allowed_origins = {origin.rstrip("/") for origin in cfg.cors_origins_list if origin != "*"}

    def _is_trusted_origin(origin_value: str, request_host: str) -> bool:
        normalized = origin_value.rstrip("/")
        if normalized in allowed_origins:
            return True
        parsed = urlparse(normalized)
        return bool(
            parsed.scheme in {"http", "https"}
            and parsed.netloc
            and request_host
            and parsed.netloc == request_host
        )

    @app.middleware("http")
    async def enforce_csrf_origin(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if request.method in {"POST", "PUT", "PATCH", "DELETE"} and request.url.path.startswith(
            "/api/"
        ):
            request_host = request.headers.get("host", "")
            origin = request.headers.get("origin")
            referer = request.headers.get("referer")
            sec_fetch_site = request.headers.get("sec-fetch-site", "").lower()

            if origin is not None:
                if not _is_trusted_origin(origin, request_host):
                    return JSONResponse(
                        status_code=status.HTTP_403_FORBIDDEN,
                        content={"detail": "Origin not allowed", "error_code": "csrf_rejected"},
                    )
            elif referer is not None:
                ref_parsed = urlparse(referer)
                ref_origin = f"{ref_parsed.scheme}://{ref_parsed.netloc}"
                if not _is_trusted_origin(ref_origin, request_host):
                    return JSONResponse(
                        status_code=status.HTTP_403_FORBIDDEN,
                        content={"detail": "Referer not allowed", "error_code": "csrf_rejected"},
                    )
            elif sec_fetch_site == "cross-site":
                return JSONResponse(
                    status_code=status.HTTP_403_FORBIDDEN,
                    content={"detail": "Cross-site request blocked", "error_code": "csrf_rejected"},
                )

        return await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(allowed_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def add_security_headers(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; "
            "font-src 'self' data:; "
            "connect-src 'self'; "
            "frame-ancestors 'none'; "
            "base-uri 'self'"
        )
        return response

    _register_exception_handlers(app)

    app.include_router(routes_health.router)
    app.include_router(routes_symptoms.router)
    app.include_router(routes_predict.router)
    app.include_router(routes_results.router)

    _mount_frontend_spa(app, cfg.resolve_path(cfg.frontend_dist_dir))
    return app


app = create_app()
