from collections.abc import Generator
from pathlib import Path

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    """Base class for all EvalForge database models."""


def create_database_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine with SQLite-specific configuration."""

    connect_args: dict[str, object] = {}

    if database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False

        if database_url.startswith("sqlite:///"):
            database_path = database_url.removeprefix("sqlite:///")

            if database_path != ":memory:":
                Path(database_path).parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

    return create_engine(
        database_url,
        connect_args=connect_args,
        pool_pre_ping=True,
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a session factory bound to the supplied engine."""

    return sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )


def initialize_database(engine: Engine) -> None:
    """Create all registered database tables."""

    Base.metadata.create_all(bind=engine)


def get_session(
    session_factory: sessionmaker[Session],
) -> Generator[Session]:
    """Yield a database session and guarantee it is closed."""

    session = session_factory()

    try:
        yield session
    finally:
        session.close()
