from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class BenchmarkRunCreate(BaseModel):
    """Request body for starting a benchmark run."""

    dataset_path: str = Field(min_length=1)
    model: str = Field(min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1)
    repeat_count: int = Field(default=3, ge=1, le=20)
    warmup_count: int = Field(default=1, ge=0, le=10)


class ExampleResultRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    example_id: str
    prompt: str | None
    expected_answer: str | None
    responses: list[str]
    exact_match: float | None
    token_f1: float | None
    fact_coverage: float | None
    average_wall_time_seconds: float | None
    average_generation_time_seconds: float | None
    average_prompt_tokens: float | None
    average_completion_tokens: float | None
    average_tokens_per_second: float | None
    metadata_json: dict[str, Any]


class BenchmarkRunRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    run_id: str
    model: str
    dataset_path: str
    dataset_hash: str
    started_at: datetime
    completed_at: datetime
    duration_seconds: float
    total_examples: int
    summary: dict[str, Any]
    created_at: datetime


class BenchmarkRunDetailRead(BenchmarkRunRead):
    examples: list[ExampleResultRead]
