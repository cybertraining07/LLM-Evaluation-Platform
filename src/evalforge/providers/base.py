from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ModelInfo:
    """Information about an available language model."""

    name: str
    model_id: str
    digest: str | None = None
    size: int | None = None


@dataclass(frozen=True)
class GenerationRequest:
    """Configuration for a single model generation request."""

    model: str
    prompt: str
    temperature: float = 0.0
    max_tokens: int = 512
    seed: int | None = None


@dataclass
class GenerationResult:
    """Result and performance metadata from model inference."""

    model: str
    response: str
    total_duration_seconds: float | None = None
    generation_duration_seconds: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    tokens_per_second: float | None = None
    wall_time_seconds: float = 0.0
    raw_metadata: dict[str, Any] = field(default_factory=dict)


class BaseLLMProvider(ABC):
    """Common interface for all LLM providers."""

    @abstractmethod
    async def list_models(self) -> list[ModelInfo]:
        """Return available models."""

    @abstractmethod
    async def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResult:
        """Generate a response from a language model."""

    @abstractmethod
    async def close(self) -> None:
        """Release provider resources."""
