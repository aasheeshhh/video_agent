"""Gemini, Groq, OpenRouter, and Ollama adapters. SDKs are imported lazily."""

import shutil

import requests

from core.errors import ConfigurationError, ModelNotFoundError, ProviderUnavailableError
from core.llm.base import BaseLLMProvider

OPENROUTER_URL = "https://openrouter.ai/api/v1"


class _CloudProvider(BaseLLMProvider):
    key_name = ""

    def __init__(self, model: str, api_key: str | None, **options):
        super().__init__(model, **options)
        if not api_key:
            raise ConfigurationError(
                f"{self.key_name} is not set. Add it to .env, Streamlit secrets, or the sidebar."
            )
        self._api_key = api_key
        self._client = None

    @property
    def client(self):
        if self._client is None:
            self._client = self._make_client()
        return self._client


class GeminiProvider(_CloudProvider):
    name, label, key_name = "gemini", "Google Gemini", "GEMINI_API_KEY"

    def _make_client(self):
        from google import genai
        from google.genai import types

        return genai.Client(
            api_key=self._api_key, http_options=types.HttpOptions(timeout=int(self.timeout * 1000))
        )

    def _complete(self, system, user, json_mode):
        config = {"system_instruction": system}
        if json_mode:
            config["response_mime_type"] = "application/json"
        return self.client.models.generate_content(model=self.model, contents=user, config=config).text

    def list_models(self):
        return [
            m.name.removeprefix("models/")
            for m in self.client.models.list()
            if "generateContent" in (m.supported_actions or [])
        ]


class _ChatCompletionsProvider(_CloudProvider):
    """Shared by the OpenAI-style SDKs (Groq and OpenRouter)."""

    def _extra(self, json_mode: bool) -> dict:
        return {}

    def _complete(self, system, user, json_mode):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **self._extra(json_mode),
        )
        if not getattr(response, "choices", None):
            raise ProviderUnavailableError(f"{self.label}'s upstream provider returned no answer.")
        return response.choices[0].message.content


class GroqProvider(_ChatCompletionsProvider):
    name, label, key_name = "groq", "Groq", "GROQ_API_KEY"

    def _make_client(self):
        from groq import Groq

        return Groq(api_key=self._api_key, timeout=self.timeout, max_retries=0)

    def _extra(self, json_mode):
        extra = {}
        if json_mode:
            extra["response_format"] = {"type": "json_object"}
        if self.model.startswith("openai/gpt-oss"):
            extra["reasoning_effort"] = "low"
        return extra

    def list_models(self):
        hidden = ("whisper", "guard", "orpheus")
        return sorted(m.id for m in self.client.models.list().data if not any(h in m.id for h in hidden))


class OpenRouterProvider(_ChatCompletionsProvider):
    name, label, key_name = "openrouter", "OpenRouter", "OPENROUTER_API_KEY"

    def _make_client(self):
        from openai import OpenAI

        return OpenAI(api_key=self._api_key, base_url=OPENROUTER_URL, timeout=self.timeout, max_retries=0)

    def list_models(self):
        return free_openrouter_models()

    def check_connection(self):
        def check_key():
            requests.get(
                f"{OPENROUTER_URL}/key",
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=15,
            ).raise_for_status()

        self._guard(check_key)
        if self.model in self._guard(self.list_models):
            return f"Key accepted. '{self.model}' is currently free."
        return f"Key accepted. '{self.model}' is not in the free list, so it may be billed or unavailable."

    def _status_of(self, error):
        response = getattr(error, "response", None)
        return super()._status_of(error) or getattr(response, "status_code", None)


def free_openrouter_models() -> list[str]:
    """Live list of zero-price text models. The endpoint needs no key."""
    response = requests.get(f"{OPENROUTER_URL}/models", timeout=15)
    response.raise_for_status()
    free = []
    for model in response.json()["data"]:
        pricing = model.get("pricing", {})
        outputs = model.get("architecture", {}).get("output_modalities", ["text"])
        if pricing.get("prompt") == "0" and pricing.get("completion") == "0" and "text" in outputs:
            free.append(model["id"])
    return sorted(set(free) | {"openrouter/free"})


class OllamaProvider(BaseLLMProvider):
    name, label = "ollama", "Ollama (Local)"

    def __init__(self, model, base_url="http://localhost:11434", num_ctx=8192, **options):
        options["timeout"] = max(options.get("timeout", 600.0), 600.0)
        super().__init__(model, **options)
        self.base_url = base_url.rstrip("/")
        self.num_ctx = num_ctx

    def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            response = requests.request(method, self.base_url + path, **kwargs)
        except requests.ConnectionError as error:
            hint = "Start it with 'ollama serve'."
            if not shutil.which("ollama"):
                hint = "Install it from https://ollama.com/download, then start it."
            raise ProviderUnavailableError(f"No Ollama server at {self.base_url}. {hint}") from error
        if response.status_code == 404:
            raise ModelNotFoundError(f"Model not downloaded. Run: ollama pull {self.model}")
        if not response.ok:
            error = RuntimeError(response.text[:300])
            error.status_code = response.status_code
            raise error
        return response.json()

    def _complete(self, system, user, json_mode):
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"num_ctx": self.num_ctx},
        }
        if json_mode:
            payload["format"] = "json"
        if self.model.startswith("qwen3"):
            payload["think"] = False
        return self._request("POST", "/api/chat", json=payload, timeout=self.timeout)["message"]["content"]

    def list_models(self):
        return sorted(m["name"] for m in self._request("GET", "/api/tags", timeout=5)["models"])

    def check_connection(self):
        if self.model not in self._guard(self.list_models):
            raise ModelNotFoundError(f"Ollama is running. Download the model: ollama pull {self.model}")
        return f"Ollama is running and '{self.model}' is downloaded."
