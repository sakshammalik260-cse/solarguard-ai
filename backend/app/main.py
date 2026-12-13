"""FastAPI application entrypoint for SolarGuard AI."""

import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.router import api_router
from app.core.config import get_settings
from app.core.errors import ApiError
from app.frontend import FrontendFiles
from app.repositories.artifacts import ArtifactFailure, ArtifactRepository


class BodyLimitMiddleware:
    """Bound streaming bodies even without Content-Length."""

    def __init__(self, application, limit: int) -> None:
        self.application = application
        self.limit = limit

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope.get("method") not in ("POST", "PUT", "PATCH"):
            await self.application(scope, receive, send)
            return
        headers = dict(scope.get("headers", []))
        try:
            declared = int(headers.get(b"content-length", b"0"))
        except ValueError:
            declared = 0
        if declared > self.limit:
            await self._reject(scope, receive, send)
            return
        total = 0
        parts = []
        while True:
            message = await receive()
            if message["type"] == "http.request":
                total += len(message.get("body", b""))
                if total > self.limit:
                    await self._reject(scope, receive, send)
                    return
                parts.append(message.get("body", b""))
                if not message.get("more_body", False):
                    break
            else:
                break
        delivered = False

        async def replay_receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": b"".join(parts), "more_body": False}
            return await receive()

        await self.application(scope, replay_receive, send)

    async def _reject(self, scope, receive, send) -> None:
        request_id = str(uuid.uuid4())
        response = JSONResponse(
            {
                "error": {
                    "code": "REQUEST_TOO_LARGE",
                    "message": "Request body exceeds the configured limit",
                    "details": {},
                },
                "request_id": request_id,
            },
            status_code=413,
            headers={"X-Request-ID": request_id},
        )
        await response(scope, receive, send)


def create_app(artifact_root=None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        repository = application.state.artifacts
        repository.validate()
        yield

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )
    application.state.artifacts = ArtifactRepository(
        artifact_root or settings.artifact_root, profile=settings.artifact_profile
    )

    @application.middleware("http")
    async def request_ids(request: Request, call_next):
        request.state.request_id = str(uuid.uuid4())
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @application.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError):
        return JSONResponse(
            {
                "error": {"code": exc.code, "message": exc.message, "details": exc.details or {}},
                "request_id": getattr(request.state, "request_id", ""),
            },
            status_code=exc.status,
        )

    @application.exception_handler(ArtifactFailure)
    async def artifact_error(request: Request, exc: ArtifactFailure):
        return JSONResponse(
            {
                "error": {
                    "code": request.app.state.artifacts.error_code or "ARTIFACT_UNAVAILABLE",
                    "message": "Analytical artifacts are unavailable",
                    "details": {},
                },
                "request_id": getattr(request.state, "request_id", ""),
            },
            status_code=503,
        )

    @application.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        details = [
            {"location": [str(item) for item in error["loc"]], "type": error["type"]}
            for error in exc.errors()
        ]
        return JSONResponse(
            {
                "error": {
                    "code": "INVALID_REQUEST",
                    "message": "Request validation failed",
                    "details": {"fields": details},
                },
                "request_id": getattr(request.state, "request_id", ""),
            },
            status_code=422,
        )

    @application.exception_handler(Exception)
    async def internal_error(request: Request, exc: Exception):
        return JSONResponse(
            {
                "error": {
                    "code": "INTERNAL_ERROR",
                    "message": "Unexpected server error",
                    "details": {},
                },
                "request_id": getattr(request.state, "request_id", ""),
            },
            status_code=500,
        )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )
    application.add_middleware(BodyLimitMiddleware, limit=settings.max_request_body_bytes)

    application.include_router(api_router)
    if settings.app_env == "production" and settings.frontend_dist is not None:
        application.mount("/", FrontendFiles(settings.frontend_dist), name="frontend")
    return application


app = create_app()
