"""Central configuration, read from environment variables (and `.env`).

`load_dotenv()` runs when this module is first imported, so any module that
reads settings through `get_settings()` sees the `.env` values regardless of
import order.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from core.errors import InvalidInputError

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]

WHISPER_MODELS = (
    "tiny", "tiny.en",
    "base", "base.en",
    "small", "small.en",
    "medium", "medium.en",
    "large-v1", "large-v2", "large-v3", "large",
    "large-v3-turbo", "turbo",
)
WHISPER_DEVICES = ("auto", "cpu", "cuda")
LANGUAGES = ("english", "hinglish")

DEFAULT_WHISPER_MODEL = "base"
DEFAULT_CHUNK_MINUTES = 10.0
MAX_CHUNK_MINUTES = 60.0


@dataclass(frozen=True)
class Settings:
    """Runtime settings. Build with `get_settings()`."""

    whisper_model: str
    whisper_device: str
    sarvam_api_key: str | None
    sarvam_model: str
    chroma_dir: Path
    embedding_model: str
    chunk_minutes: float
    llm_chunk_chars: int
    llm_provider: str = "gemini"
    llm_timeout: float = 120.0
    api_keys: dict[str, str] = field(default_factory=dict, repr=False)
    models: dict[str, str] = field(default_factory=dict)
    ollama_base_url: str = "http://localhost:11434"
    ollama_num_ctx: int = 8192
    allow_custom_ollama_url: bool = True


def _read_number(name: str, default: float, cast) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError as exc:
        raise InvalidInputError(f"Environment variable {name} must be a number, got {raw!r}.") from exc


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, "").strip() or default


def _per_provider(suffix: str, providers: tuple[str, ...]) -> dict[str, str]:
    values = {name: _env(f"{name.upper()}_{suffix}") for name in providers}
    return {name: value for name, value in values.items() if value}


def get_settings() -> Settings:
    """Read settings from the environment. Cheap, so it is not cached."""
    return Settings(
        whisper_model=_env("DEFAULT_WHISPER_MODEL") or _env("WHISPER_MODEL", DEFAULT_WHISPER_MODEL),
        whisper_device=(_env("DEFAULT_DEVICE") or _env("WHISPER_DEVICE", "auto")).lower(),
        sarvam_api_key=os.getenv("SARVAM_API_KEY", "").strip() or None,
        sarvam_model=os.getenv("SARVAM_STT_MODEL", "").strip() or "saaras:v2.5",
        chroma_dir=Path(os.getenv("CHROMA_DIR", "").strip() or PROJECT_ROOT / "vector_db"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "").strip() or "all-MiniLM-L6-v2",
        chunk_minutes=_read_number("CHUNK_MINUTES", DEFAULT_CHUNK_MINUTES, float),
        llm_chunk_chars=int(_read_number("LLM_CHUNK_CHARS", 12000, int)),
        llm_provider=_env("DEFAULT_LLM_PROVIDER", "gemini").lower(),
        llm_timeout=_read_number("LLM_TIMEOUT", 120.0, float),
        api_keys=_per_provider("API_KEY", ("gemini", "groq", "openrouter")),
        models=_per_provider("MODEL", ("gemini", "groq", "openrouter", "ollama")),
        ollama_base_url=_env("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_num_ctx=int(_read_number("OLLAMA_NUM_CTX", 8192, int)),
        allow_custom_ollama_url=_env("ALLOW_CUSTOM_OLLAMA_URL", "true").lower() != "false",
    )
