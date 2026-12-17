from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests

from core.errors import (
    LLMAuthError, LLMBillingError, LLMMemoryError, LLMRateLimitError, ModelNotFoundError,
    ProviderUnavailableError,
)
from core.llm.providers import GeminiProvider, GroqProvider, OllamaProvider, OpenRouterProvider


class ApiError(Exception):
    def __init__(self, status, message="boom sk-secret", headers=None):
        super().__init__(message)
        self.status_code = status
        self.response = SimpleNamespace(headers=headers or {}, status_code=status)


def chat_reply(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def groq(side_effect):
    llm = GroqProvider("openai/gpt-oss-20b", "key")
    llm._client = MagicMock()
    llm._client.chat.completions.create.side_effect = side_effect
    llm.sleep = lambda seconds: None
    return llm


@pytest.mark.parametrize("status,error,calls", [
    (401, LLMAuthError, 1), (403, LLMAuthError, 1), (402, LLMBillingError, 1),
    (404, ModelNotFoundError, 1), (429, LLMRateLimitError, 3), (503, ProviderUnavailableError, 3),
])
def test_status_mapping_and_retry_policy(status, error, calls):
    llm = groq(ApiError(status))
    with pytest.raises(error) as caught:
        llm.complete("s", "u")
    assert llm._client.chat.completions.create.call_count == calls
    assert "sk-secret" not in str(caught.value)


def test_transient_error_recovers_and_json_mode_is_requested():
    llm = groq([ApiError(429), chat_reply("{}")])
    assert llm.complete("s", "u", json_mode=True) == "{}"
    assert llm._client.chat.completions.create.call_args.kwargs["response_format"] == {"type": "json_object"}


def test_long_quota_wait_is_not_retried():
    llm = groq(ApiError(429, headers={"retry-after": "3600"}))
    with pytest.raises(LLMRateLimitError):
        llm.complete("s", "u")
    assert llm._client.chat.completions.create.call_count == 1


def test_openrouter_empty_choices_is_unavailable():
    llm = OpenRouterProvider("openrouter/free", "key")
    llm._client = MagicMock()
    llm._client.chat.completions.create.return_value = SimpleNamespace(choices=None)
    llm.sleep = lambda seconds: None
    with pytest.raises(ProviderUnavailableError):
        llm.complete("s", "u")


def test_gemini_call():
    llm = GeminiProvider("gemini-3.8-flash", "key")
    llm._client = MagicMock()
    llm._client.models.generate_content.return_value = SimpleNamespace(text="hi")
    assert llm.complete("system", "user") == "hi"
    assert llm._client.models.generate_content.call_args.kwargs["model"] == "gemini-3.8-flash"


def test_invalid_model_fails_connection_check():
    llm = GroqProvider("nope", "key")
    llm.list_models = lambda: ["openai/gpt-oss-20b"]
    with pytest.raises(ModelNotFoundError):
        llm.check_connection()


def fake_response(status, data=None, text=""):
    return SimpleNamespace(status_code=status, ok=status < 400, json=lambda: data, text=text)


def test_ollama_connection(monkeypatch):
    tags = {"models": [{"name": "llama3.2:3b"}]}
    monkeypatch.setattr(requests, "request", lambda *a, **k: fake_response(200, tags))
    assert "downloaded" in OllamaProvider("llama3.2:3b").check_connection()
    with pytest.raises(ModelNotFoundError, match="ollama pull qwen3.5:4b"):
        OllamaProvider("qwen3.5:4b").check_connection()


def test_ollama_server_down(monkeypatch):
    def refuse(*args, **kwargs):
        raise requests.ConnectionError

    monkeypatch.setattr(requests, "request", refuse)
    llm = OllamaProvider("llama3.2:3b")
    llm.sleep = lambda seconds: None
    with pytest.raises(ProviderUnavailableError, match="Ollama"):
        llm.check_connection()


def test_ollama_out_of_memory(monkeypatch):
    reply = fake_response(500, text="model requires more system memory")
    monkeypatch.setattr(requests, "request", lambda *a, **k: reply)
    with pytest.raises(LLMMemoryError):
        OllamaProvider("qwen3.5:4b").complete("s", "u")
