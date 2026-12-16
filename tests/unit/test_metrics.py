import pytest

from evalforge.metrics.exact_match import exact_match, normalize_answer
from evalforge.metrics.fact_coverage import fact_coverage
from evalforge.metrics.performance import calculate_performance
from evalforge.metrics.token_f1 import token_f1, tokenize


def test_normalize_answer():
    assert normalize_answer("  OTTAWA, Canada! ") == "ottawa canada"


def test_exact_match():
    assert exact_match("Ottawa, Canada!", "ottawa canada") == 1.0
    assert exact_match("Toronto", "Ottawa") == 0.0


def test_tokenize():
    assert tokenize("Hello, WORLD!") == ["hello", "world"]


def test_token_f1_perfect_match():
    assert token_f1("the capital is Ottawa", "the capital is Ottawa") == 1.0


def test_token_f1_partial_match():
    score = token_f1("Ottawa is the capital", "Ottawa is Canada's capital")

    assert 0.0 < score < 1.0


def test_token_f1_no_overlap():
    assert token_f1("apple orange", "car train") == 0.0


def test_token_f1_empty_inputs():
    assert token_f1("", "") == 1.0
    assert token_f1("hello", "") == 0.0


def test_fact_coverage():
    facts = [
        "Ottawa is the capital of Canada",
        "Canada is in North America",
    ]

    score = fact_coverage(
        "Ottawa is the capital of Canada. Canada is in North America.",
        facts,
    )

    assert score == 1.0


def test_fact_coverage_partial():
    facts = [
        "Ottawa is the capital of Canada",
        "Canada is in Europe",
    ]

    score = fact_coverage(
        "Ottawa is the capital of Canada.",
        facts,
    )

    assert score == 0.5


def test_fact_coverage_empty_facts():
    assert fact_coverage("Any response", []) == 1.0


def test_fact_coverage_invalid_threshold():
    with pytest.raises(ValueError):
        fact_coverage("response", ["fact"], minimum_recall=1.5)


def test_performance_metrics():
    result = calculate_performance(
        wall_time_seconds=2.5,
        generation_time_seconds=2.0,
        prompt_tokens=50,
        completion_tokens=100,
    )

    assert result.wall_time_seconds == 2.5
    assert result.generation_time_seconds == 2.0
    assert result.prompt_tokens == 50
    assert result.completion_tokens == 100
    assert result.tokens_per_second == 50.0


def test_performance_without_generation_time():
    result = calculate_performance(
        wall_time_seconds=1.5,
        completion_tokens=20,
    )

    assert result.tokens_per_second is None


def test_performance_rejects_negative_values():
    with pytest.raises(ValueError):
        calculate_performance(wall_time_seconds=-1.0)

    with pytest.raises(ValueError):
        calculate_performance(
            wall_time_seconds=1.0,
            completion_tokens=-2,
        )
