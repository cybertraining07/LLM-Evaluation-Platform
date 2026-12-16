from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from evalforge.storage.database import Base


class BenchmarkRun(Base):
    """Database record representing one complete benchmark run."""

    __tablename__ = "benchmark_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(36),
        unique=True,
        index=True,
        default=lambda: str(uuid4()),
    )
    model: Mapped[str] = mapped_column(String(255), index=True)
    dataset_path: Mapped[str] = mapped_column(Text)
    dataset_hash: Mapped[str] = mapped_column(String(64))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    duration_seconds: Mapped[float] = mapped_column(Float)
    total_examples: Mapped[int] = mapped_column(Integer)
    summary: Mapped[dict[str, Any]] = mapped_column(JSON)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
    )

    examples: Mapped[list["ExampleResultRecord"]] = relationship(
        back_populates="benchmark_run",
        cascade="all, delete-orphan",
        order_by="ExampleResultRecord.id",
    )


class ExampleResultRecord(Base):
    """Database record representing one evaluated dataset example."""

    __tablename__ = "example_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    benchmark_run_id: Mapped[int] = mapped_column(
        ForeignKey("benchmark_runs.id", ondelete="CASCADE"),
        index=True,
    )

    example_id: Mapped[str] = mapped_column(String(255), index=True)
    prompt: Mapped[str | None] = mapped_column(Text, nullable=True)
    expected_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    responses: Mapped[list[str]] = mapped_column(JSON)

    exact_match: Mapped[float | None] = mapped_column(Float, nullable=True)
    token_f1: Mapped[float | None] = mapped_column(Float, nullable=True)
    fact_coverage: Mapped[float | None] = mapped_column(Float, nullable=True)

    average_wall_time_seconds: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )
    average_generation_time_seconds: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )
    average_prompt_tokens: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )
    average_completion_tokens: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )
    average_tokens_per_second: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSON,
        default=dict,
    )

    benchmark_run: Mapped[BenchmarkRun] = relationship(
        back_populates="examples",
    )
