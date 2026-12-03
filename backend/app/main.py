"""FastAPI entrypoint for the askTube backend."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .api import chat, health, videos
from .config import APP_VERSION, get_settings
from .exceptions import AskTubeError

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Application factory (used by uvicorn and by tests)."""
    settings = get_settings()

    app = FastAPI(
        title="askTube API",
        version=APP_VERSION,
        description=(
            "Context-aware YouTube video understanding and question answering (RAG). "
            "Module 1: timestamped transcript extraction. Module 2: chunking + "
            "vector indexing. Module 3: chat with timestamp citations. "
            "Module 4: one-shot ask, index admin + Gemini resilience."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        # Any extension page may call this localhost API (web pages still can't:
        # they cannot claim a chrome-extension:// origin), so the side panel
        # works before its ID is added to ALLOWED_ORIGIN.
        allow_origin_regex=r"^chrome-extension://[a-z0-9]{32}$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(videos.router)
    app.include_router(chat.router)

    @app.exception_handler(AskTubeError)
    async def handle_asktube_error(request: Request, exc: AskTubeError) -> JSONResponse:
        logger.info(
            "Request %s %s failed: %s", request.method, request.url.path, exc.message
        )
        body: dict[str, str] = {"code": exc.code, "message": exc.message}
        if exc.detail:
            body["detail"] = exc.detail
        return JSONResponse(status_code=exc.status_code, content={"error": body})

    return app


app = create_app()
