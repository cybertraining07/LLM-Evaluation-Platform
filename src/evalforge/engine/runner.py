from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from evalforge.datasets.hashing import calculate_sha256
from evalforge.datasets.loader import load_jsonl
from evalforge.engine.aggregation import (
    BenchmarkSummary,
    aggregate_results,
)
from evalforge.engine.executor import EvaluationExecutor, ExampleResult
from evalforge.providers.base import BaseLLMProvider


@dataclass(frozen=True)
class BenchmarkResult:
    """Complete result and reproducibility metadata for a benchmark run."""

    run_id: str
    model: str
    dataset_path: str
    dataset_sha256: str
    started_at: str
    completed_at: str
    duration_seconds: float
    summary: BenchmarkSummary
    examples: tuple[ExampleResult, ...]


class BenchmarkRunner:
    """Run a complete dataset evaluation against a language model."""

    def __init__(
        self,
        provider: BaseLLMProvider,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        repeat_count: int = 3,
        warmup_count: int = 1,
    ) -> None:
        self.executor = EvaluationExecutor(
            provider=provider,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            repeat_count=repeat_count,
            warmup_count=warmup_count,
        )

    async def run_dataset(
        self,
        dataset_path: str | Path,
    ) -> BenchmarkResult:
        """Evaluate every example in a JSONL dataset sequentially."""

        path = Path(dataset_path)

        examples = load_jsonl(path)
        dataset_hash = calculate_sha256(path)

        run_id = str(uuid4())
        started_at = datetime.now(UTC).isoformat()
        timer_started = perf_counter()

        results: list[ExampleResult] = []

        for example in examples:
            result = await self.executor.evaluate_example(example)
            results.append(result)

        duration = perf_counter() - timer_started
        completed_at = datetime.now(UTC).isoformat()

        return BenchmarkResult(
            run_id=run_id,
            model=self.executor.model,
            dataset_path=str(path.resolve()),
            dataset_sha256=dataset_hash,
            started_at=started_at,
            completed_at=completed_at,
            duration_seconds=duration,
            summary=aggregate_results(results),
            examples=tuple(results),
        )
