"""FastAPI application entry point: `uvicorn backend.api.main:app`."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi.middleware import SlowAPIMiddleware

from backend import __version__
from backend.api.common import install_error_handlers, limiter
from backend.api.container import Container, build_container
from backend.api.routes import health, hypotheses, stocks, strategies
from backend.core.config import get_settings
from backend.core.logging import configure_logging

log = logging.getLogger(__name__)


def create_app(container: Container | None = None) -> FastAPI:
    """Build the app. Pass a container to inject test doubles; otherwise the production
    container is built at startup (so importing this module never opens connections)."""
    settings = container.settings if container else get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned = container is None
        app.state.container = container if container is not None else build_container(settings)
        try:
            yield
        finally:
            if owned:
                app.state.container.close()

    app = FastAPI(
        title="H₀ — The Null Hypothesis Engine",
        description=(
            "The LLM proposes. Statistics disposes.\n\n"
            "**Disclaimer:** H₀ reports whether a claim is statistically supported by "
            "historical data. It does not give buy, sell or hold advice.\n\n"
            "All endpoints except `/health` require the `X-API-Key` header."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    app.state.limiter = limiter
    app.add_middleware(SlowAPIMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["X-API-Key", "Content-Type"],
    )
    install_error_handlers(app)
    app.include_router(health.router)
    app.include_router(hypotheses.router)
    app.include_router(stocks.router)
    app.include_router(strategies.router)
    return app


app = create_app()
