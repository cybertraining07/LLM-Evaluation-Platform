from time import perf_counter
from typing import Any

import httpx

from evalforge.config import get_settings
from evalforge.providers.base import (
    BaseLLMProvider,
    GenerationRequest,
    GenerationResult,
    ModelInfo,
)


class OllamaProvider(BaseLLMProvider):
    """Asynchronous integration with the local Ollama API."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        settings = get_settings()

        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")

        self.timeout = timeout or settings.ollama_timeout

        self._owns_client = client is None

        self.client = client or httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout,
        )

    async def list_models(self) -> list[ModelInfo]:
        """Retrieve installed models from Ollama."""

        response = await self.client.get(f"{self.base_url}/api/tags")
        response.raise_for_status()

        payload = response.json()

        models = []

        for item in payload.get("models", []):
            models.append(
                ModelInfo(
                    name=item["name"],
                    model_id=item.get("model", item["name"]),
                    digest=item.get("digest"),
                    size=item.get("size"),
                )
            )

        return models

    async def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResult:
        """Generate text and capture performance metadata."""

        options: dict[str, Any] = {
            "temperature": request.temperature,
            "num_predict": request.max_tokens,
        }

        if request.seed is not None:
            options["seed"] = request.seed

        payload = {
            "model": request.model,
            "prompt": request.prompt,
            "stream": False,
            "options": options,
        }

        started_at = perf_counter()

        response = await self.client.post(
            f"{self.base_url}/api/generate",
            json=payload,
        )

        wall_time = perf_counter() - started_at

        response.raise_for_status()

        data = response.json()

        generation_duration_ns = data.get("eval_duration")
        total_duration_ns = data.get("total_duration")

        generation_seconds = (
            generation_duration_ns / 1_000_000_000 if generation_duration_ns is not None else None
        )

        total_seconds = total_duration_ns / 1_000_000_000 if total_duration_ns is not None else None

        completion_tokens = data.get("eval_count")
        prompt_tokens = data.get("prompt_eval_count")

        tokens_per_second = None

        if (
            completion_tokens is not None
            and generation_seconds is not None
            and generation_seconds > 0
        ):
            tokens_per_second = completion_tokens / generation_seconds

        return GenerationResult(
            model=data.get("model", request.model),
            response=data.get("response", ""),
            total_duration_seconds=total_seconds,
            generation_duration_seconds=generation_seconds,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            tokens_per_second=tokens_per_second,
            wall_time_seconds=wall_time,
            raw_metadata={
                "done": data.get("done"),
                "done_reason": data.get("done_reason"),
                "load_duration": data.get("load_duration"),
            },
        )

    async def close(self) -> None:
        """Close only clients owned by this provider."""

        if self._owns_client:
            await self.client.aclose()

    async def __aenter__(self) -> "OllamaProvider":
        return self

    async def __aexit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        await self.close()
