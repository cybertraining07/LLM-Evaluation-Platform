from evalforge.providers.base import BaseLLMProvider
from evalforge.providers.ollama import OllamaProvider


class ProviderRegistry:
    """Register and retrieve LLM providers."""

    def __init__(self) -> None:
        self._providers: dict[str, BaseLLMProvider] = {}

    def register(
        self,
        name: str,
        provider: BaseLLMProvider,
    ) -> None:
        """Register a provider under a unique name."""

        if name in self._providers:
            raise ValueError(f"Provider '{name}' is already registered.")

        self._providers[name] = provider

    def get(self, name: str) -> BaseLLMProvider:
        """Retrieve a registered provider."""

        try:
            return self._providers[name]
        except KeyError:
            raise KeyError(f"Provider '{name}' is not registered.") from None

    def names(self) -> list[str]:
        """Return registered provider names."""

        return list(self._providers.keys())

    async def close_all(self) -> None:
        """Close all registered providers."""

        for provider in self._providers.values():
            await provider.close()


def create_default_registry() -> ProviderRegistry:
    """Create the default provider registry."""

    registry = ProviderRegistry()
    registry.register("ollama", OllamaProvider())

    return registry
