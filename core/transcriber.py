"""Speech-to-text: local Whisper for English, Sarvam AI for Hinglish.

Heavy imports (torch, whisper) are deferred until a model is actually needed,
and loaded Whisper models are cached per (model, device).
"""

import io
import logging
import time
import wave
from collections.abc import Iterator
from functools import lru_cache

import requests

from core.config import LANGUAGES, WHISPER_DEVICES, WHISPER_MODELS, Settings, get_settings
from core.errors import (
    ConfigurationError,
    EmptyTranscriptError,
    InvalidInputError,
    TranscriptionError,
)
from core.models import ProgressCallback, Segment, Transcript
from utils.audio_processor import AudioChunk

logger = logging.getLogger(__name__)

# Sarvam's synchronous STT-translate API rejects audio longer than 30 s, so each
# chunk is sent in 25 s pieces (5 s safety margin).
SARVAM_PIECE_SECONDS = 25
SARVAM_STT_TRANSLATE_URL = "https://api.sarvam.ai/speech-to-text-translate"
SARVAM_TIMEOUT_SECONDS = 120
SARVAM_MAX_ATTEMPTS = 3
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_ERROR_BODY_CHARS = 200


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate_language(language: str) -> str:
    normalized = language.strip().lower()
    if normalized not in LANGUAGES:
        raise InvalidInputError(f"Unsupported language '{language}'. Choose one of: {', '.join(LANGUAGES)}.")
    return normalized


def validate_whisper_model(model_name: str) -> str:
    if model_name not in WHISPER_MODELS:
        raise InvalidInputError(
            f"Unknown Whisper model '{model_name}'. Choose one of: {', '.join(WHISPER_MODELS)}."
        )
    return model_name


def resolve_device(preference: str = "auto") -> str:
    """Map 'auto' | 'cpu' | 'cuda' to a concrete device, falling back to CPU if CUDA is absent."""
    if preference not in WHISPER_DEVICES:
        raise InvalidInputError(f"Unknown device '{preference}'. Choose one of: {', '.join(WHISPER_DEVICES)}.")
    if preference == "cpu":
        return "cpu"

    import torch

    if torch.cuda.is_available():
        return "cuda"
    if preference == "cuda":
        logger.warning("CUDA requested but not available; falling back to CPU.")
    return "cpu"


# --------------------------------------------------------------------------- #
# Whisper (local)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=2)
def _load_whisper_model(model_name: str, device: str):
    import whisper

    logger.info("Loading Whisper model '%s' on %s", model_name, device)
    try:
        return whisper.load_model(model_name, device=device)
    except (OSError, RuntimeError) as exc:
        raise TranscriptionError(
            f"Could not load Whisper model '{model_name}' ({exc}). Check your network connection "
            "(the model is downloaded on first use) and available memory, or pick a smaller model."
        ) from exc


def transcribe_chunk_whisper(chunk: AudioChunk, model_name: str, device: str) -> list[Segment]:
    """Transcribe one chunk with Whisper; segment times include the chunk's offset."""
    model = _load_whisper_model(model_name, device)
    try:
        result = model.transcribe(
            str(chunk.path), task="transcribe", language="en", fp16=device == "cuda", verbose=None
        )
    except RuntimeError as exc:
        raise TranscriptionError(f"Whisper failed on '{chunk.path.name}': {exc}") from exc

    return [
        Segment(chunk.start_seconds + raw["start"], chunk.start_seconds + raw["end"], raw["text"].strip())
        for raw in result["segments"]
        if raw["text"].strip()
    ]


# --------------------------------------------------------------------------- #
# Sarvam AI (remote, translates Hinglish to English)
# --------------------------------------------------------------------------- #
def _iter_wav_pieces(chunk_path, piece_seconds: int) -> Iterator[tuple[float, float, bytes]]:
    """Yield (start, end, wav_bytes) for consecutive pieces of a WAV file, built in memory."""
    with wave.open(str(chunk_path), "rb") as source:
        params = source.getparams()
        frames_per_piece = piece_seconds * params.framerate
        position = 0
        while position < params.nframes:
            frames = source.readframes(frames_per_piece)
            if not frames:
                break
            buffer = io.BytesIO()
            with wave.open(buffer, "wb") as piece:
                piece.setparams(params)
                piece.writeframes(frames)
            frame_count = len(frames) // (params.sampwidth * params.nchannels)
            yield position / params.framerate, (position + frame_count) / params.framerate, buffer.getvalue()
            position += frame_count


def _send_to_sarvam(wav_bytes: bytes, api_key: str, model: str) -> str:
    """POST one <=30 s WAV to Sarvam and return the English transcript, retrying transient failures."""
    last_problem = ""
    for attempt in range(1, SARVAM_MAX_ATTEMPTS + 1):
        try:
            response = requests.post(
                SARVAM_STT_TRANSLATE_URL,
                headers={"api-subscription-key": api_key},
                files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                data={"model": model, "with_diarization": "false"},
                timeout=SARVAM_TIMEOUT_SECONDS,
            )
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_problem = f"network error ({type(exc).__name__})"
        else:
            if response.ok:
                try:
                    return response.json().get("transcript", "")
                except ValueError as exc:
                    raise TranscriptionError("Sarvam returned a response that was not valid JSON.") from exc
            if response.status_code in (401, 403):
                raise TranscriptionError("Sarvam rejected the API key. Check SARVAM_API_KEY.")
            body = response.text[:_ERROR_BODY_CHARS]
            if response.status_code not in _RETRYABLE_STATUS_CODES:
                raise TranscriptionError(f"Sarvam rejected the request (HTTP {response.status_code}): {body}")
            last_problem = f"HTTP {response.status_code}"

        if attempt < SARVAM_MAX_ATTEMPTS:
            delay = 2 ** (attempt - 1)
            logger.warning("Sarvam request failed (%s); retrying in %ss", last_problem, delay)
            time.sleep(delay)

    raise TranscriptionError(f"Sarvam request failed after {SARVAM_MAX_ATTEMPTS} attempts ({last_problem}).")


def _require_sarvam_key(settings: Settings) -> str:
    if not settings.sarvam_api_key:
        raise ConfigurationError("SARVAM_API_KEY is not set. Add it to your .env file to use Hinglish mode.")
    return settings.sarvam_api_key


def transcribe_chunk_sarvam(chunk: AudioChunk) -> list[Segment]:
    """Transcribe one chunk via Sarvam; each 25 s piece becomes one timed segment."""
    settings = get_settings()
    api_key = _require_sarvam_key(settings)

    segments = []
    for start, end, wav_bytes in _iter_wav_pieces(chunk.path, SARVAM_PIECE_SECONDS):
        text = _send_to_sarvam(wav_bytes, api_key, settings.sarvam_model).strip()
        if text:
            segments.append(Segment(chunk.start_seconds + start, chunk.start_seconds + end, text))
    return segments


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def transcribe_chunk(
    chunk: AudioChunk,
    language: str = "english",
    model_name: str | None = None,
    device: str | None = None,
) -> list[Segment]:
    """Route one chunk to Whisper (english) or Sarvam (hinglish)."""
    if validate_language(language) == "hinglish":
        return transcribe_chunk_sarvam(chunk)

    settings = get_settings()
    model_name = validate_whisper_model(model_name or settings.whisper_model)
    return transcribe_chunk_whisper(chunk, model_name, resolve_device(device or settings.whisper_device))


def transcribe_all(
    chunks: list[AudioChunk],
    language: str = "english",
    model_name: str | None = None,
    device: str | None = None,
    progress: ProgressCallback | None = None,
) -> Transcript:
    """Transcribe all chunks in order and return one timed transcript.

    Raises:
        InvalidInputError: bad language, model, or device.
        TranscriptionError: the engine failed.
        EmptyTranscriptError: no speech was found.
    """
    language = validate_language(language)
    settings = get_settings()
    model_name = validate_whisper_model(model_name or settings.whisper_model)
    if not chunks:
        raise InvalidInputError("There is no audio to transcribe.")
    if language == "hinglish":
        _require_sarvam_key(settings)

    resolved_device = resolve_device(device or settings.whisper_device) if language == "english" else None
    engine = "Sarvam AI" if language == "hinglish" else f"Whisper ({model_name}, {resolved_device})"
    logger.info("Transcribing %d chunk(s) with %s", len(chunks), engine)

    transcript = Transcript()
    for index, chunk in enumerate(chunks):
        if progress:
            progress(index / len(chunks), f"Transcribing chunk {index + 1}/{len(chunks)} with {engine}")
        transcript.segments.extend(transcribe_chunk(chunk, language, model_name, resolved_device))

    if progress:
        progress(1.0, "Transcription complete")
    if transcript.is_empty:
        raise EmptyTranscriptError("No speech was detected in the audio.")
    return transcript
