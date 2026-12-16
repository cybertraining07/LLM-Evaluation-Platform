from dataclasses import dataclass, field
from typing import Any

from evalforge.datasets.loader import DatasetExample
from evalforge.metrics.exact_match import exact_match
from evalforge.metrics.fact_coverage import fact_coverage
from evalforge.metrics.token_f1 import token_f1
from evalforge.providers.base import BaseLLMProvider, GenerationRequest


@dataclass(frozen=True)
class ExampleResult:
    """Evaluation results for one dataset example."""

    example_id: str
    model: str
    responses: tuple[str, ...]
    exact_match_score: float | None
    token_f1_score: float | None
    fact_coverage_score: float | None
    avg_wall_time_seconds: float
    avg_generation_time_seconds: float | None
    avg_prompt_tokens: float | None
    avg_completion_tokens: float | None
    avg_tokens_per_second: float | None
    prompt: str | None = None
    expected_answer: str | None = None
    expected_facts: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


class EvaluationExecutor:
    """Execute model evaluations sequentially."""

    def __init__(
        self,
        provider: BaseLLMProvider,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        repeat_count: int = 3,
        warmup_count: int = 1,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("Model name must not be empty.")

        if not 0.0 <= temperature <= 2.0:
            raise ValueError("temperature must be between 0.0 and 2.0.")

        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1.")

        if repeat_count < 1:
            raise ValueError("repeat_count must be at least 1.")

        if warmup_count < 0:
            raise ValueError("warmup_count cannot be negative.")

        self.provider = provider
        self.model = model.strip()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.repeat_count = repeat_count
        self.warmup_count = warmup_count

    async def evaluate_example(
        self,
        example: DatasetExample,
    ) -> ExampleResult:
        """Evaluate one example using warmups and measured generations."""

        request = GenerationRequest(
            model=self.model,
            prompt=example.prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        # Warmup generations are excluded from measured results.
        for _ in range(self.warmup_count):
            await self.provider.generate(request)

        # Run measured generations sequentially.
        results = []

        for _ in range(self.repeat_count):
            result = await self.provider.generate(request)
            results.append(result)

        responses = tuple(result.response for result in results)
        primary_response = responses[0]

        exact_match_score = (
            exact_match(primary_response, example.expected_answer)
            if example.expected_answer is not None
            else None
        )

        token_f1_score = (
            token_f1(primary_response, example.expected_answer)
            if example.expected_answer is not None
            else None
        )

        fact_coverage_score = (
            fact_coverage(primary_response, example.expected_facts)
            if example.expected_facts
            else None
        )

        def average(values: list[float | int | None]) -> float | None:
            available = [float(value) for value in values if value is not None]

            if not available:
                return None

            return sum(available) / len(available)

        return ExampleResult(
            example_id=example.id,
            model=self.model,
            responses=responses,
            exact_match_score=exact_match_score,
            token_f1_score=token_f1_score,
            fact_coverage_score=fact_coverage_score,
            avg_wall_time_seconds=average([item.wall_time_seconds for item in results]) or 0.0,
            avg_generation_time_seconds=average(
                [item.generation_duration_seconds for item in results]
            ),
            avg_prompt_tokens=average([item.prompt_tokens for item in results]),
            avg_completion_tokens=average([item.completion_tokens for item in results]),
            avg_tokens_per_second=average([item.tokens_per_second for item in results]),
            prompt=example.prompt,
            expected_answer=example.expected_answer,
            expected_facts=example.expected_facts,
            metadata=example.metadata,
        )
