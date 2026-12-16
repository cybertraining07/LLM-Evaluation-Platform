from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from evalforge.engine.runner import BenchmarkResult
from evalforge.storage.models import BenchmarkRun, ExampleResultRecord


def _serialize(value: Any) -> Any:
    """Convert Python objects into JSON-compatible values."""

    if is_dataclass(value) and not isinstance(value, type):
        return _serialize(asdict(value))

    if isinstance(value, dict):
        return {str(key): _serialize(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_serialize(item) for item in value]

    if isinstance(value, datetime):
        return value.isoformat()

    return value


def _parse_datetime(value: str | datetime) -> datetime:
    """Convert an ISO timestamp into a datetime."""

    if isinstance(value, datetime):
        parsed = value
    else:
        parsed = datetime.fromisoformat(value)

    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)

    return parsed


class BenchmarkRepository:
    """Database operations for benchmark runs."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def save_run(self, result: BenchmarkResult) -> BenchmarkRun:
        """Persist a benchmark run and its individual example results."""

        run = BenchmarkRun(
            run_id=result.run_id,
            model=result.model,
            dataset_path=result.dataset_path,
            dataset_hash=result.dataset_sha256,
            started_at=_parse_datetime(result.started_at),
            completed_at=_parse_datetime(result.completed_at),
            duration_seconds=result.duration_seconds,
            total_examples=result.summary.total_examples,
            summary=_serialize(result.summary),
        )

        for item in result.examples:
            example_record = ExampleResultRecord(
                example_id=item.example_id,
                prompt=item.prompt,
                expected_answer=item.expected_answer,
                responses=list(item.responses),
                exact_match=item.exact_match_score,
                token_f1=item.token_f1_score,
                fact_coverage=item.fact_coverage_score,
                average_wall_time_seconds=item.avg_wall_time_seconds,
                average_generation_time_seconds=(item.avg_generation_time_seconds),
                average_prompt_tokens=item.avg_prompt_tokens,
                average_completion_tokens=item.avg_completion_tokens,
                average_tokens_per_second=item.avg_tokens_per_second,
                metadata_json={
                    **item.metadata,
                    "expected_facts": list(item.expected_facts),
                },
            )

            run.examples.append(example_record)

        self.session.add(run)
        self.session.commit()
        self.session.refresh(run)

        return run

    def get_run(self, run_id: str) -> BenchmarkRun | None:
        """Retrieve one benchmark run, including its examples."""

        statement = (
            select(BenchmarkRun)
            .options(selectinload(BenchmarkRun.examples))
            .where(BenchmarkRun.run_id == run_id)
        )

        return self.session.scalar(statement)

    def list_runs(self, limit: int = 20) -> list[BenchmarkRun]:
        """Return the most recent benchmark runs."""

        if limit < 1:
            raise ValueError("limit must be at least 1.")

        statement = select(BenchmarkRun).order_by(BenchmarkRun.created_at.desc()).limit(limit)

        return list(self.session.scalars(statement).all())

    def delete_run(self, run_id: str) -> bool:
        """Delete a benchmark run and its associated examples."""

        run = self.session.scalar(select(BenchmarkRun).where(BenchmarkRun.run_id == run_id))

        if run is None:
            return False

        self.session.delete(run)
        self.session.commit()

        return True
