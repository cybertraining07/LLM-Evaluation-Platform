import pytest

from evalforge.engine.aggregation import aggregate_results
from evalforge.engine.executor import ExampleResult


def make_result(
    example_id: str,
    wall_time: float,
    exact_match: float | None = 1.0,
) -> ExampleResult:
    return ExampleResult(
        example_id=example_id,
        model="test-model",
        responses=("test response",),
        exact_match_score=exact_match,
        token_f1_score=0.8 if exact_match is not None else None,
        fact_coverage_score=0.9 if exact_match is not None else None,
        avg_wall_time_seconds=wall_time,
        avg_generation_time_seconds=wall_time - 0.1,
        avg_prompt_tokens=10.0,
        avg_completion_tokens=20.0,
        avg_tokens_per_second=20.0,
    )


def test_aggregate_results():
    results = [
        make_result("one", 1.0),
        make_result("two", 2.0),
        make_result("three", 3.0),
    ]

    summary = aggregate_results(results)

    assert summary.total_examples == 3
    assert summary.exact_match == 1.0
    assert summary.token_f1 == 0.8
    assert summary.fact_coverage == 0.9
    assert summary.average_wall_time_seconds == 2.0
    assert summary.median_wall_time_seconds == 2.0
    assert summary.p95_wall_time_seconds == 3.0


def test_aggregate_ignores_missing_quality_scores():
    results = [
        make_result("one", 1.0, exact_match=1.0),
        make_result("two", 2.0, exact_match=None),
    ]

    summary = aggregate_results(results)

    assert summary.exact_match == 1.0
    assert summary.total_examples == 2


def test_aggregate_rejects_empty_results():
    with pytest.raises(ValueError, match="empty benchmark"):
        aggregate_results([])
