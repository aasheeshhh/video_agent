"""Sidebar: navigation and LLM settings."""

import dataclasses
import shutil

import streamlit as st

from core.config import Settings, get_settings
from core.errors import VideoAgentError
from core.llm.base import BaseLLMProvider
from core.llm.factory import PROVIDERS, LLMFactory, default_model
from core.llm.providers import OllamaProvider, free_openrouter_models

PAGES = ("Analyze", "Results", "Transcript", "Ask your video", "Export")
CUSTOM = "Custom model ID"


def app_settings() -> Settings:
    """Environment settings, filled in from Streamlit secrets for deployments."""
    settings = get_settings()
    try:
        secrets = dict(st.secrets)
    except Exception:  # no secrets.toml
        secrets = {}
    keys = dict(settings.api_keys)
    for name in ("gemini", "groq", "openrouter"):
        value = secrets.get(f"{name.upper()}_API_KEY")
        if value:
            keys[name] = str(value)
    return dataclasses.replace(
        settings, api_keys=keys, sarvam_api_key=settings.sarvam_api_key or secrets.get("SARVAM_API_KEY")
    )


@st.cache_data(ttl=900, show_spinner=False)
def _openrouter_models() -> list[str]:
    return free_openrouter_models()


def _model_choices(provider: str, settings: Settings, base_url: str) -> list[str]:
    suggested = list(PROVIDERS[provider].models)
    if provider == "openrouter":
        try:
            return ["openrouter/free"] + [m for m in _openrouter_models() if m != "openrouter/free"]
        except Exception:
            st.caption("Could not load the free model list.")
    if provider == "ollama":
        try:
            installed = OllamaProvider(suggested[0], base_url).list_models()
        except VideoAgentError as error:
            st.error(str(error))
            if not shutil.which("ollama"):
                st.caption("Ollama was not found on this machine.")
        else:
            st.success(f"Ollama server running. {len(installed)} model(s) downloaded.")
            return installed + [m for m in suggested if m not in installed]
    default = default_model(provider, settings)
    return suggested if default in suggested else [default, *suggested]


def llm_settings(settings: Settings) -> BaseLLMProvider | None:
    """Render provider controls and return the configured provider, or None."""
    st.sidebar.subheader("LLM settings")
    with st.sidebar:
        names = list(PROVIDERS)
        current = settings.llm_provider if settings.llm_provider in names else names[0]
        provider = st.selectbox(
            "Provider", names, index=names.index(current), format_func=lambda n: PROVIDERS[n].cls.label
        )
        api_key, base_url = None, settings.ollama_base_url
        if provider == "ollama":
            base_url = st.text_input(
                "Ollama base URL", base_url, disabled=not settings.allow_custom_ollama_url
            )
        else:
            configured = provider in settings.api_keys
            api_key = st.text_input(
                "API key",
                type="password",
                key=f"key_{provider}",
                placeholder="Using configured key" if configured else "Paste your key",
                help="Kept only in this browser session.",
            ).strip() or None

        choice = st.selectbox(
            "Model", _model_choices(provider, settings, base_url) + [CUSTOM], key=f"model_{provider}"
        )
        model = st.text_input("Model ID", key=f"custom_{provider}") if choice == CUSTOM else choice
        if provider == "ollama" and model:
            st.caption("To download a model, run this in a terminal:")
            st.code(f"ollama pull {model}", language="bash")

        try:
            llm = LLMFactory.create(provider, model, api_key, base_url, settings) if model else None
        except VideoAgentError as error:
            st.warning(str(error))
            return None
        if llm and st.button("Test connection", width="stretch"):
            try:
                with st.spinner("Checking"):
                    st.success(llm.check_connection())
            except VideoAgentError as error:
                st.error(str(error))
    return llm
