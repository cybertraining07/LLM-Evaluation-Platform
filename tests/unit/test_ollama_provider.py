import httpx
import pytest

from evalforge.providers.base import GenerationRequest
from evalforge.providers.ollama import OllamaProvider


@pytest.mark.asyncio
async def test_list_models() -> None:
    """Test parsing the Ollama model list."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"

        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "qwen3:4b-instruct",
                        "model": "qwen3:4b-instruct",
                        "digest": "abc123",
                        "size": 2500000000,
                    }
                ]
            },
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://ollama",
    )

    provider = OllamaProvider(
        base_url="http://ollama",
        client=client,
    )

    models = await provider.list_models()

    assert len(models) == 1
    assert models[0].name == "qwen3:4b-instruct"
    assert models[0].digest == "abc123"

    await provider.close()
    assert not client.is_closed

    await client.aclose()


@pytest.mark.asyncio
async def test_generate_response() -> None:
    """Test generation and performance metadata parsing."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/generate"

        return httpx.Response(
            200,
            json={
                "model": "qwen3:4b-instruct",
                "response": "Ottawa is the capital of Canada.",
                "done": True,
                "done_reason": "stop",
                "total_duration": 2000000000,
                "eval_duration": 1000000000,
                "prompt_eval_count": 12,
                "eval_count": 20,
                "load_duration": 100000000,
            },
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://ollama",
    )

    provider = OllamaProvider(
        base_url="http://ollama",
        client=client,
    )

    request = GenerationRequest(
        model="qwen3:4b-instruct",
        prompt="What is the capital of Canada?",
        temperature=0.0,
        max_tokens=128,
    )

    result = await provider.generate(request)

    assert result.model == "qwen3:4b-instruct"
    assert result.response == "Ottawa is the capital of Canada."
    assert result.prompt_tokens == 12
    assert result.completion_tokens == 20
    assert result.generation_duration_seconds == 1.0
    assert result.total_duration_seconds == 2.0
    assert result.tokens_per_second == 20.0
    assert result.wall_time_seconds >= 0

    await provider.close()
    await client.aclose()


@pytest.mark.asyncio
async def test_generate_handles_http_error() -> None:
    """Test that unsuccessful Ollama responses raise an HTTP error."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500,
            json={"error": "Internal server error"},
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://ollama",
    )

    provider = OllamaProvider(
        base_url="http://ollama",
        client=client,
    )

    request = GenerationRequest(
        model="qwen3:4b-instruct",
        prompt="Test prompt",
    )

    with pytest.raises(httpx.HTTPStatusError):
        await provider.generate(request)

    await provider.close()
    await client.aclose()
