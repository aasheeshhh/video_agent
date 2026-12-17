"""Central configuration, read from environment variables (and `.env`).

`load_dotenv()` runs when this module is first imported, so any module that
reads settings through `get_settings()` sees the `.env` values regardless of
import order.
"""

import os
from dataclasses import dataclass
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
    mistral_api_key: str | None
    mistral_model: str
    sarvam_api_key: str | None
    sarvam_model: str
    chroma_dir: Path
    embedding_model: str
    chunk_minutes: float
    llm_chunk_chars: int


def _read_number(name: str, default: float, cast) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError as exc:
        raise InvalidInputError(f"Environment variable {name} must be a number, got {raw!r}.") from exc


def get_settings() -> Settings:
    """Read settings from the environment. Cheap, so it is not cached."""
    return Settings(
        whisper_model=os.getenv("WHISPER_MODEL", "").strip() or DEFAULT_WHISPER_MODEL,
        whisper_device=os.getenv("WHISPER_DEVICE", "").strip().lower() or "auto",
        mistral_api_key=os.getenv("MISTRAL_API_KEY", "").strip() or None,
        mistral_model=os.getenv("MISTRAL_MODEL", "").strip() or "mistral-small-latest",
        sarvam_api_key=os.getenv("SARVAM_API_KEY", "").strip() or None,
        sarvam_model=os.getenv("SARVAM_STT_MODEL", "").strip() or "saaras:v2.5",
        chroma_dir=Path(os.getenv("CHROMA_DIR", "").strip() or PROJECT_ROOT / "vector_db"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "").strip() or "all-MiniLM-L6-v2",
        chunk_minutes=_read_number("CHUNK_MINUTES", DEFAULT_CHUNK_MINUTES, float),
        llm_chunk_chars=int(_read_number("LLM_CHUNK_CHARS", 12000, int)),
    )
