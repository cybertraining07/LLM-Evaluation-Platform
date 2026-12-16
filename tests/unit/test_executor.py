import pytest

from evalforge.datasets.loader import DatasetExample
from evalforge.engine.executor import EvaluationExecutor
from evalforge.providers.base import (
    BaseLLMProvider,
    GenerationRequest,
    GenerationResult,
)


class FakeProvider(BaseLLMProvider):
    """Predictable provider for testing without running a real model."""

    def __init__(self, response="Ottawa is the capital of Canada."):
        self.response = response
        self.calls = 0

    async def list_models(self):
        return []

    async def generate(self, request: GenerationRequest):
        self.calls += 1

        return GenerationResult(
            model=request.model,
            response=self.response,
            total_duration_seconds=2.0,
            generation_duration_seconds=1.0,
            prompt_tokens=12,
            completion_tokens=20,
            tokens_per_second=20.0,
            wall_time_seconds=1.2,
        )

    async def close(self):
        pass


@pytest.mark.asyncio
async def test_executor_runs_warmups_and_repetitions():
    provider = FakeProvider()

    executor = EvaluationExecutor(
        provider=provider,
        model="test-model",
        repeat_count=3,
        warmup_count=1,
    )

    example = DatasetExample(
        id="qa-001",
        prompt="What is the capital of Canada?",
        expected_answer="Ottawa is the capital of Canada.",
        expected_facts=("Ottawa is the capital of Canada.",),
    )

    result = await executor.evaluate_example(example)

    assert provider.calls == 4
    assert len(result.responses) == 3
    assert result.exact_match_score == 1.0
    assert result.token_f1_score == 1.0
    assert result.fact_coverage_score == 1.0
    assert result.avg_wall_time_seconds == pytest.approx(1.2)
    assert result.avg_generation_time_seconds == 1.0
    assert result.avg_prompt_tokens == 12.0
    assert result.avg_completion_tokens == 20.0
    assert result.avg_tokens_per_second == 20.0


@pytest.mark.asyncio
async def test_executor_without_warmup():
    provider = FakeProvider()

    executor = EvaluationExecutor(
        provider=provider,
        model="test-model",
        repeat_count=2,
        warmup_count=0,
    )

    example = DatasetExample(
        id="qa-002",
        prompt="What is the capital of Canada?",
    )

    result = await executor.evaluate_example(example)

    assert provider.calls == 2
    assert result.exact_match_score is None
    assert result.token_f1_score is None
    assert result.fact_coverage_score is None


def test_executor_rejects_invalid_repeat_count():
    with pytest.raises(ValueError, match="repeat_count"):
        EvaluationExecutor(
            provider=FakeProvider(),
            model="test-model",
            repeat_count=0,
        )


def test_executor_rejects_negative_warmup_count():
    with pytest.raises(ValueError, match="warmup_count"):
        EvaluationExecutor(
            provider=FakeProvider(),
            model="test-model",
            warmup_count=-1,
        )


def test_executor_rejects_empty_model():
    with pytest.raises(ValueError, match="Model name"):
        EvaluationExecutor(
            provider=FakeProvider(),
            model=" ",
        )


def test_executor_rejects_invalid_temperature():
    with pytest.raises(ValueError, match="temperature"):
        EvaluationExecutor(
            provider=FakeProvider(),
            model="test-model",
            temperature=3.0,
        )
