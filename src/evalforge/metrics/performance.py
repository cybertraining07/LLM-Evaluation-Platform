from dataclasses import dataclass


@dataclass(frozen=True)
class PerformanceMetrics:
    """Normalized performance measurements for one generation."""

    wall_time_seconds: float
    generation_time_seconds: float | None
    prompt_tokens: int | None
    completion_tokens: int | None
    tokens_per_second: float | None


def calculate_performance(
    wall_time_seconds: float,
    generation_time_seconds: float | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
) -> PerformanceMetrics:
    """Calculate inference performance metrics."""

    if wall_time_seconds < 0:
        raise ValueError("wall_time_seconds cannot be negative.")

    if generation_time_seconds is not None and generation_time_seconds < 0:
        raise ValueError("generation_time_seconds cannot be negative.")

    if prompt_tokens is not None and prompt_tokens < 0:
        raise ValueError("prompt_tokens cannot be negative.")

    if completion_tokens is not None and completion_tokens < 0:
        raise ValueError("completion_tokens cannot be negative.")

    tokens_per_second = None

    if (
        completion_tokens is not None
        and generation_time_seconds is not None
        and generation_time_seconds > 0
    ):
        tokens_per_second = completion_tokens / generation_time_seconds

    return PerformanceMetrics(
        wall_time_seconds=wall_time_seconds,
        generation_time_seconds=generation_time_seconds,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        tokens_per_second=tokens_per_second,
    )
