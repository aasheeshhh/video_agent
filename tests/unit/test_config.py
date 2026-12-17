import pytest

from core.config import DEFAULT_WHISPER_MODEL, get_settings
from core.errors import InvalidInputError


def test_defaults_when_environment_is_empty():
    settings = get_settings()
    assert settings.whisper_model == DEFAULT_WHISPER_MODEL
    assert settings.whisper_device == "auto"
    assert settings.mistral_api_key is None
    assert settings.sarvam_api_key is None
    assert settings.chroma_dir.name == "vector_db"


def test_environment_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("WHISPER_MODEL", "tiny")
    monkeypatch.setenv("MISTRAL_API_KEY", " secret ")
    monkeypatch.setenv("CHUNK_MINUTES", "2.5")
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path))
    settings = get_settings()
    assert settings.whisper_model == "tiny"
    assert settings.mistral_api_key == "secret"
    assert settings.chunk_minutes == 2.5
    assert settings.chroma_dir == tmp_path


def test_blank_values_fall_back_to_defaults(monkeypatch):
    monkeypatch.setenv("WHISPER_MODEL", "  ")
    monkeypatch.setenv("MISTRAL_API_KEY", "")
    settings = get_settings()
    assert settings.whisper_model == DEFAULT_WHISPER_MODEL
    assert settings.mistral_api_key is None


def test_non_numeric_value_is_reported_clearly(monkeypatch):
    monkeypatch.setenv("CHUNK_MINUTES", "ten")
    with pytest.raises(InvalidInputError, match="CHUNK_MINUTES"):
        get_settings()
