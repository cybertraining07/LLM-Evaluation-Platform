from dataclasses import dataclass
from math import ceil
from statistics import mean

from evalforge.engine.executor import ExampleResult


@dataclass(frozen=True)
class BenchmarkSummary:
    """Aggregate performance and quality metrics for a benchmark."""

    total_examples: int
    exact_match: float | None
    token_f1: float | None
    fact_coverage: float | None
    average_wall_time_seconds: float
    median_wall_time_seconds: float
    p95_wall_time_seconds: float
    average_generation_time_seconds: float | None
    average_prompt_tokens: float | None
    average_completion_tokens: float | None
    average_tokens_per_second: float | None


def _mean_available(values: list[float | None]) -> float | None:
    """Calculate a mean while excluding unavailable values."""

    available = [value for value in values if value is not None]

    return mean(available) if available else None


def aggregate_results(
    results: list[ExampleResult],
) -> BenchmarkSummary:
    """Aggregate individual example results into benchmark statistics."""

    if not results:
        raise ValueError("Cannot aggregate an empty benchmark.")

    wall_times = sorted(result.avg_wall_time_seconds for result in results)

    p95_index = max(0, ceil(0.95 * len(wall_times)) - 1)

    return BenchmarkSummary(
        total_examples=len(results),
        exact_match=_mean_available([result.exact_match_score for result in results]),
        token_f1=_mean_available([result.token_f1_score for result in results]),
        fact_coverage=_mean_available([result.fact_coverage_score for result in results]),
        average_wall_time_seconds=mean(wall_times),
        median_wall_time_seconds=(
            wall_times[len(wall_times) // 2]
            if len(wall_times) % 2
            else (wall_times[len(wall_times) // 2 - 1] + wall_times[len(wall_times) // 2]) / 2
        ),
        p95_wall_time_seconds=wall_times[p95_index],
        average_generation_time_seconds=_mean_available(
            [result.avg_generation_time_seconds for result in results]
        ),
        average_prompt_tokens=_mean_available([result.avg_prompt_tokens for result in results]),
        average_completion_tokens=_mean_available(
            [result.avg_completion_tokens for result in results]
        ),
        average_tokens_per_second=_mean_available(
            [result.avg_tokens_per_second for result in results]
        ),
    )
