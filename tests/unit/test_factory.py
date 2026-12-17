import pytest

from core.config import get_settings
from core.errors import ConfigurationError, InvalidInputError
from core.llm.factory import PROVIDERS, LLMFactory


@pytest.mark.parametrize("name", ["gemini", "groq", "openrouter"])
def test_cloud_provider_is_built_with_its_key(monkeypatch, name):
    monkeypatch.setenv(f"{name.upper()}_API_KEY", "secret-value")
    llm = LLMFactory.create(name)
    assert llm.name == name and llm.model == PROVIDERS[name].models[0]
    assert "secret-value" not in repr(get_settings())


@pytest.mark.parametrize("name", ["gemini", "groq", "openrouter"])
def test_missing_key_is_reported(name):
    with pytest.raises(ConfigurationError, match=f"{name.upper()}_API_KEY"):
        LLMFactory.create(name)


def test_ollama_needs_no_key_and_respects_overrides(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://box:1234/")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:3b")
    llm = LLMFactory.create("ollama")
    assert (llm.base_url, llm.model) == ("http://box:1234", "llama3.2:3b")


def test_default_provider_setting(monkeypatch):
    monkeypatch.setenv("DEFAULT_LLM_PROVIDER", "ollama")
    assert LLMFactory.create().name == "ollama"


def test_unknown_provider():
    with pytest.raises(InvalidInputError):
        LLMFactory.create("mistral")
