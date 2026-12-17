"""Build a provider from a name, a model, and settings."""

from dataclasses import dataclass

from core.config import Settings, get_settings
from core.errors import InvalidInputError
from core.llm.base import BaseLLMProvider
from core.llm.providers import GeminiProvider, GroqProvider, OllamaProvider, OpenRouterProvider


@dataclass(frozen=True)
class ProviderSpec:
    cls: type[BaseLLMProvider]
    models: tuple[str, ...]  # suggestions; the first is the default


PROVIDERS = {
    "gemini": ProviderSpec(GeminiProvider, ("gemini-3.8-flash", "gemini-3.5-flash-lite")),
    "groq": ProviderSpec(GroqProvider, ("openai/gpt-oss-120b", "openai/gpt-oss-20b")),
    "openrouter": ProviderSpec(OpenRouterProvider, ("openrouter/free",)),
    "ollama": ProviderSpec(OllamaProvider, ("qwen3.5:4b", "llama3.2:3b", "qwen3.5:0.8b")),
}


def default_model(provider: str, settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    return settings.models.get(provider) or PROVIDERS[provider].models[0]


class LLMFactory:
    @staticmethod
    def create(
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        settings: Settings | None = None,
    ) -> BaseLLMProvider:
        """Create exactly the requested provider; there is no fallback to another one."""
        settings = settings or get_settings()
        provider = (provider or settings.llm_provider).lower()
        if provider not in PROVIDERS:
            raise InvalidInputError(f"Unknown provider '{provider}'. Choose from: {', '.join(PROVIDERS)}.")
        model = model or default_model(provider, settings)
        options = {"chunk_chars": settings.llm_chunk_chars, "timeout": settings.llm_timeout}
        if provider == "ollama":
            return OllamaProvider(
                model, base_url or settings.ollama_base_url, settings.ollama_num_ctx, **options
            )
        return PROVIDERS[provider].cls(model, api_key or settings.api_keys.get(provider), **options)
