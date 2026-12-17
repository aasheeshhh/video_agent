"""Audio acquisition, validation, conversion, and chunking.

Everything is written into a caller-provided working directory, so the caller
decides when temporary files are deleted and the user's own files are never
modified. Conversion shells out to ffmpeg, which streams the data instead of
decoding the whole recording into memory.
"""

import json
import logging
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import yt_dlp

from core.config import DEFAULT_CHUNK_MINUTES, MAX_CHUNK_MINUTES
from core.models import ProgressCallback
from core.errors import (
    AudioProcessingError,
    ConfigurationError,
    InvalidInputError,
)

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = frozenset({
    # audio
    ".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma",
    # video (only the audio track is used)
    ".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".m4v",
})

TARGET_SAMPLE_RATE = 16_000
_STDERR_TAIL_CHARS = 500


@dataclass(frozen=True)
class AudioChunk:
    """One 16 kHz mono WAV chunk and its position in the original recording."""

    path: Path
    start_seconds: float
    duration_seconds: float


def is_url(source: str) -> bool:
    return source.lower().startswith(("http://", "https://"))


def validate_url(url: str) -> str:
    """Return the stripped URL, or raise `InvalidInputError` if it is not http(s)."""
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise InvalidInputError(f"'{url}' is not a valid http(s) URL.")
    return url


def validate_local_file(path: str | Path) -> Path:
    """Check that `path` is an existing, non-empty file with a supported extension."""
    file_path = Path(path).expanduser()
    if not file_path.exists():
        raise InvalidInputError(f"File not found: {file_path}")
    if not file_path.is_file():
        raise InvalidInputError(f"Not a file: {file_path}")
    if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise InvalidInputError(
            f"Unsupported file type '{file_path.suffix or file_path.name}'. Supported: {supported}"
        )
    if file_path.stat().st_size == 0:
        raise InvalidInputError(f"File is empty: {file_path}")
    return file_path


def validate_chunk_minutes(chunk_minutes: float) -> float:
    if not 0 < chunk_minutes <= MAX_CHUNK_MINUTES:
        raise InvalidInputError(
            f"Chunk duration must be between 0 and {MAX_CHUNK_MINUTES:g} minutes, got {chunk_minutes}."
        )
    return chunk_minutes


def _require_ffmpeg() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise ConfigurationError(
            f"{' and '.join(missing)} not found on PATH. Install FFmpeg from https://ffmpeg.org/download.html."
        )


def _run(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
    )


def probe_duration(media_path: Path) -> float:
    """Return the audio duration in seconds, or raise if the file has no readable audio."""
    _require_ffmpeg()
    result = _run([
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=codec_type:format=duration",
        "-of", "json", str(media_path),
    ])
    if result.returncode != 0:
        logger.error("ffprobe failed for %s: %s", media_path, result.stderr[-_STDERR_TAIL_CHARS:])
        raise AudioProcessingError(f"Could not read '{media_path.name}'. The file may be corrupted.")

    info = json.loads(result.stdout or "{}")
    if not info.get("streams"):
        raise AudioProcessingError(f"'{media_path.name}' contains no audio track.")
    try:
        duration = float(info["format"]["duration"])
    except (KeyError, TypeError, ValueError):
        duration = 0.0
    if duration <= 0:
        raise AudioProcessingError(f"'{media_path.name}' contains no audio (zero duration).")
    return duration


def download_youtube_audio(url: str, output_dir: Path, progress: ProgressCallback | None = None) -> Path:
    """Download the best audio stream of a single video into `output_dir`."""
    options = {
        "format": "bestaudio/best",
        "outtmpl": str(output_dir / "%(id)s.%(ext)s"),
        "remote_components": ["ejs:github"],
        "noplaylist": True,
        "playlistend": 1,
        "quiet": True,
        "no_warnings": True,
    }

    def on_download(status: dict) -> None:
        total = status.get("total_bytes") or status.get("total_bytes_estimate")
        if progress and total and status.get("status") == "downloading":
            progress(min(status.get("downloaded_bytes", 0) / total, 1.0) * 0.8, "Downloading audio")

    options["progress_hooks"] = [on_download]
    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            info = downloader.extract_info(url, download=True)
    except yt_dlp.utils.DownloadError as exc:
        logger.error("yt-dlp failed for %s: %s", url, exc)
        raise AudioProcessingError(
            "Could not download audio from that URL. Check the link, your network connection, "
            "and that the video is public."
        ) from exc

    if info is None:
        raise AudioProcessingError("The URL did not return any downloadable media.")
    if "entries" in info:  # playlist URL: use the first video only
        info = next(iter(info["entries"]), None)
        if info is None:
            raise AudioProcessingError("The playlist is empty.")

    downloads = info.get("requested_downloads") or []
    filepath = downloads[0].get("filepath") if downloads else None
    if not filepath or not Path(filepath).exists():
        raise AudioProcessingError("Download finished but the audio file could not be found.")
    return Path(filepath)


def _wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wav_file:
        return wav_file.getnframes() / wav_file.getframerate()


def convert_and_chunk(media_path: Path, output_dir: Path, chunk_minutes: float) -> list[AudioChunk]:
    """Convert any media file to 16 kHz mono WAV chunks of `chunk_minutes` each."""
    _require_ffmpeg()
    chunk_seconds = validate_chunk_minutes(chunk_minutes) * 60
    chunk_pattern = output_dir / "chunk_%04d.wav"

    result = _run([
        "ffmpeg", "-nostdin", "-y", "-v", "error",
        "-i", str(media_path),
        "-vn", "-ac", "1", "-ar", str(TARGET_SAMPLE_RATE), "-c:a", "pcm_s16le",
        "-f", "segment", "-segment_time", f"{chunk_seconds:g}", "-reset_timestamps", "1",
        str(chunk_pattern),
    ])
    if result.returncode != 0:
        logger.error("ffmpeg failed for %s: %s", media_path, result.stderr[-_STDERR_TAIL_CHARS:])
        raise AudioProcessingError(
            f"Could not convert '{media_path.name}' to WAV. The file may be corrupted or unsupported."
        )

    chunks: list[AudioChunk] = []
    start = 0.0
    for chunk_path in sorted(output_dir.glob("chunk_*.wav")):
        duration = _wav_duration(chunk_path)
        if duration <= 0:
            chunk_path.unlink()
            continue
        chunks.append(AudioChunk(chunk_path, start, duration))
        start += duration

    if not chunks:
        raise AudioProcessingError(f"'{media_path.name}' produced no audio after conversion.")
    return chunks


def process_input(
    source: str,
    work_dir: Path,
    chunk_minutes: float = DEFAULT_CHUNK_MINUTES,
    progress: ProgressCallback | None = None,
) -> list[AudioChunk]:
    """Turn a YouTube URL or local media path into validated WAV chunks in `work_dir`."""
    source = source.strip()
    if not source:
        raise InvalidInputError("Please provide a YouTube URL or a local file path.")
    validate_chunk_minutes(chunk_minutes)
    _require_ffmpeg()  # before downloading anything

    if is_url(source):
        logger.info("Downloading audio from URL")
        media_path = download_youtube_audio(validate_url(source), work_dir, progress)
    else:
        media_path = validate_local_file(source)

    probe_duration(media_path)
    logger.info("Converting and chunking audio")
    if progress:
        progress(0.85, "Processing audio with FFmpeg")
    chunks = convert_and_chunk(media_path, work_dir, chunk_minutes)
    logger.info("Audio ready: %d chunk(s)", len(chunks))
    return chunks
