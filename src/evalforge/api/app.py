from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from sqlalchemy import Engine, text

from evalforge.api.routes.benchmarks import router as benchmarks_router
from evalforge.config import get_settings
from evalforge.providers.base import BaseLLMProvider
from evalforge.providers.ollama import OllamaProvider
from evalforge.storage import models as _models  # noqa: F401
from evalforge.storage.database import (
    create_database_engine,
    create_session_factory,
    initialize_database,
)


def create_app(
    database_url: str | None = None,
    provider_factory: Callable[[], BaseLLMProvider] | None = None,
) -> FastAPI:
    """Create the EvalForge API application."""

    settings = get_settings()
    resolved_database_url = database_url or settings.database_url
    resolved_provider_factory = provider_factory or OllamaProvider

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        engine = create_database_engine(resolved_database_url)
        provider: BaseLLMProvider | None = None

        try:
            initialize_database(engine)

            provider = resolved_provider_factory()

            application.state.database_engine = engine
            application.state.session_factory = create_session_factory(engine)
            application.state.provider = provider

            yield
        finally:
            try:
                if provider is not None:
                    await provider.close()
            finally:
                engine.dispose()

    application = FastAPI(
        title=settings.app_name,
        lifespan=lifespan,
    )

    application.include_router(benchmarks_router)

    @application.get("/health")
    def health(request: Request) -> dict[str, str]:
        engine: Engine = request.app.state.database_engine

        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        return {
            "status": "ok",
            "database": "connected",
        }

    return application


app = create_app()
