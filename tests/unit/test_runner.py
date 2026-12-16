import hashlib

import pytest

from evalforge.engine.runner import BenchmarkRunner
from evalforge.providers.base import (
    BaseLLMProvider,
    GenerationRequest,
    GenerationResult,
)


class FakeProvider(BaseLLMProvider):
    def __init__(self):
        self.calls = 0

    async def list_models(self):
        return []

    async def generate(self, request: GenerationRequest):
        self.calls += 1

        answer = (
            "Ottawa is the capital of Canada." if "capital" in request.prompt.lower() else "Four"
        )

        return GenerationResult(
            model=request.model,
            response=answer,
            total_duration_seconds=1.0,
            generation_duration_seconds=0.5,
            prompt_tokens=10,
            completion_tokens=8,
            tokens_per_second=16.0,
            wall_time_seconds=0.6,
        )

    async def close(self):
        pass


@pytest.mark.asyncio
async def test_runner_evaluates_complete_dataset(tmp_path):
    dataset = tmp_path / "sample.jsonl"

    dataset.write_text(
        '{"id":"qa-001","prompt":"What is the capital of Canada?",'
        '"expected_answer":"Ottawa is the capital of Canada."}\n'
        '{"id":"qa-002","prompt":"What is 2 + 2?",'
        '"expected_answer":"Four"}\n',
        encoding="utf-8",
    )

    provider = FakeProvider()

    runner = BenchmarkRunner(
        provider=provider,
        model="test-model",
        repeat_count=2,
        warmup_count=1,
    )

    result = await runner.run_dataset(dataset)

    expected_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()

    assert result.model == "test-model"
    assert len(result.run_id) == 36
    assert result.dataset_sha256 == expected_hash
    assert result.summary.total_examples == 2
    assert result.summary.exact_match == 1.0
    assert len(result.examples) == 2
    assert provider.calls == 6
    assert result.duration_seconds >= 0
    assert result.started_at
    assert result.completed_at


@pytest.mark.asyncio
async def test_runner_rejects_missing_dataset(tmp_path):
    provider = FakeProvider()

    runner = BenchmarkRunner(
        provider=provider,
        model="test-model",
    )

    with pytest.raises(FileNotFoundError):
        await runner.run_dataset(tmp_path / "missing.jsonl")
