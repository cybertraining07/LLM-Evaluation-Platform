from pathlib import Path

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from evalforge.engine.aggregation import BenchmarkSummary
from evalforge.engine.executor import ExampleResult
from evalforge.engine.runner import BenchmarkResult
from evalforge.storage.database import Base
from evalforge.storage.models import ExampleResultRecord
from evalforge.storage.repository import BenchmarkRepository


@pytest.fixture
def session_factory(tmp_path: Path):
    """Create an isolated SQLite database for each test."""
    database_path = tmp_path / "test_evalforge.db"
    engine = create_engine(
        f"sqlite:///{database_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)

    factory = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    yield factory

    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture
def benchmark_result() -> BenchmarkResult:
    """Build a representative benchmark result without model inference."""

    example_result = ExampleResult(
        example_id="example-001",
        model="qwen3:4b-instruct",
        responses=("Python is a programming language.",),
        exact_match_score=1.0,
        token_f1_score=1.0,
        fact_coverage_score=1.0,
        avg_wall_time_seconds=1.5,
        avg_generation_time_seconds=1.2,
        avg_prompt_tokens=12.0,
        avg_completion_tokens=8.0,
        avg_tokens_per_second=6.67,
    )

    summary = BenchmarkSummary(
        total_examples=1,
        exact_match=1.0,
        token_f1=1.0,
        fact_coverage=1.0,
        average_wall_time_seconds=1.5,
        median_wall_time_seconds=1.5,
        p95_wall_time_seconds=1.5,
        average_generation_time_seconds=1.2,
        average_prompt_tokens=12.0,
        average_completion_tokens=8.0,
        average_tokens_per_second=6.67,
    )

    return BenchmarkResult(
        run_id="test-run-001",
        model="qwen3:4b-instruct",
        dataset_path="data/datasets/test.jsonl",
        dataset_sha256="a" * 64,
        started_at="2026-12-15T16:00:00+00:00",
        completed_at="2026-12-15T16:00:02+00:00",
        duration_seconds=2.0,
        summary=summary,
        examples=(example_result,),
    )


def test_save_and_retrieve_run(
    session_factory: sessionmaker[Session],
    benchmark_result: BenchmarkResult,
) -> None:
    with session_factory() as session:
        repository = BenchmarkRepository(session)
        saved = repository.save_run(benchmark_result)

        assert saved.id is not None
        assert saved.run_id == "test-run-001"
        assert saved.dataset_hash == "a" * 64
        assert len(saved.examples) == 1

        retrieved = repository.get_run("test-run-001")

        assert retrieved is not None
        assert retrieved.model == "qwen3:4b-instruct"
        assert retrieved.examples[0].example_id == "example-001"
        assert retrieved.examples[0].exact_match == 1.0
        assert retrieved.examples[0].token_f1 == 1.0
        assert retrieved.examples[0].responses == ["Python is a programming language."]
        assert retrieved.examples[0].prompt is None


def test_get_missing_run_returns_none(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        repository = BenchmarkRepository(session)

        assert repository.get_run("missing-run") is None


def test_list_runs(
    session_factory: sessionmaker[Session],
    benchmark_result: BenchmarkResult,
) -> None:
    with session_factory() as session:
        repository = BenchmarkRepository(session)
        repository.save_run(benchmark_result)

        runs = repository.list_runs(limit=10)

        assert len(runs) == 1
        assert runs[0].run_id == "test-run-001"


def test_list_runs_rejects_invalid_limit(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        repository = BenchmarkRepository(session)

        with pytest.raises(ValueError, match="at least 1"):
            repository.list_runs(limit=0)


def test_delete_run_cascades_to_examples(
    session_factory: sessionmaker[Session],
    benchmark_result: BenchmarkResult,
) -> None:
    with session_factory() as session:
        repository = BenchmarkRepository(session)
        repository.save_run(benchmark_result)

        assert repository.delete_run("test-run-001") is True
        assert repository.get_run("test-run-001") is None

        remaining_examples = session.scalar(select(func.count()).select_from(ExampleResultRecord))

        assert remaining_examples == 0


def test_delete_missing_run_returns_false(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        repository = BenchmarkRepository(session)

        assert repository.delete_run("missing-run") is False
