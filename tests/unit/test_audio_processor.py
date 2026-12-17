import shutil
import wave

import pytest
import yt_dlp

from core.errors import AudioProcessingError, ConfigurationError, InvalidInputError
from tests.conftest import write_wav
from utils import audio_processor
from utils.audio_processor import (
    convert_and_chunk,
    download_youtube_audio,
    probe_duration,
    process_input,
    validate_chunk_minutes,
    validate_local_file,
    validate_url,
)

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg is not installed"
)


# ----------------------------- validation ----------------------------------- #
@pytest.mark.parametrize("url", ["https://youtu.be/abc", " http://example.com/watch?v=1 "])
def test_validate_url_accepts_http_urls(url):
    assert validate_url(url) == url.strip()


@pytest.mark.parametrize("url", ["", "http://", "ftp://example.com/x", "not a url", "youtube.com/watch"])
def test_validate_url_rejects_invalid_urls(url):
    with pytest.raises(InvalidInputError):
        validate_url(url)


def test_validate_local_file_accepts_supported_file(tmp_path):
    file_path = tmp_path / "meeting.MP3"
    file_path.write_bytes(b"data")
    assert validate_local_file(file_path) == file_path


def test_validate_local_file_rejects_missing_file(tmp_path):
    with pytest.raises(InvalidInputError, match="not found"):
        validate_local_file(tmp_path / "missing.wav")


def test_validate_local_file_rejects_directory(tmp_path):
    with pytest.raises(InvalidInputError, match="Not a file"):
        validate_local_file(tmp_path)


def test_validate_local_file_rejects_unsupported_extension(tmp_path):
    file_path = tmp_path / "notes.txt"
    file_path.write_text("hello")
    with pytest.raises(InvalidInputError, match="Unsupported file type"):
        validate_local_file(file_path)


def test_validate_local_file_rejects_empty_file(tmp_path):
    file_path = tmp_path / "empty.wav"
    file_path.touch()
    with pytest.raises(InvalidInputError, match="empty"):
        validate_local_file(file_path)


@pytest.mark.parametrize("minutes", [0, -1, 61])
def test_validate_chunk_minutes_rejects_out_of_range(minutes):
    with pytest.raises(InvalidInputError):
        validate_chunk_minutes(minutes)


def test_missing_ffmpeg_is_a_configuration_error(monkeypatch, tmp_path):
    monkeypatch.setattr(audio_processor.shutil, "which", lambda name: None)
    with pytest.raises(ConfigurationError, match="FFmpeg"):
        probe_duration(tmp_path / "x.wav")


# --------------------------- probing / conversion --------------------------- #
@requires_ffmpeg
def test_probe_duration_of_valid_audio(tmp_path):
    wav_path = write_wav(tmp_path / "tone.wav", seconds=2)
    assert probe_duration(wav_path) == pytest.approx(2.0, abs=0.05)


@requires_ffmpeg
def test_probe_duration_rejects_corrupted_audio(tmp_path):
    broken = tmp_path / "broken.mp3"
    broken.write_bytes(b"this is not audio" * 50)
    with pytest.raises(AudioProcessingError, match="corrupted"):
        probe_duration(broken)


@requires_ffmpeg
def test_probe_duration_rejects_zero_length_audio(tmp_path):
    silent = write_wav(tmp_path / "zero.wav", seconds=0)
    with pytest.raises(AudioProcessingError, match="no audio"):
        probe_duration(silent)


@requires_ffmpeg
def test_convert_and_chunk_splits_and_normalizes_audio(tmp_path):
    source = write_wav(tmp_path / "source.wav", seconds=7, sample_rate=44_100, channels=2)
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    chunks = convert_and_chunk(source, output_dir, chunk_minutes=0.05)  # 3-second chunks

    assert len(chunks) == 3
    assert [round(chunk.duration_seconds) for chunk in chunks] == [3, 3, 1]
    assert chunks[0].start_seconds == 0
    assert chunks[1].start_seconds == pytest.approx(chunks[0].duration_seconds)
    assert chunks[2].start_seconds == pytest.approx(
        chunks[0].duration_seconds + chunks[1].duration_seconds
    )
    with wave.open(str(chunks[0].path), "rb") as wav_file:
        assert wav_file.getframerate() == 16_000
        assert wav_file.getnchannels() == 1


@requires_ffmpeg
def test_convert_and_chunk_rejects_undecodable_file(tmp_path):
    broken = tmp_path / "broken.mp3"
    broken.write_bytes(b"garbage" * 100)
    with pytest.raises(AudioProcessingError, match="corrupted or unsupported"):
        convert_and_chunk(broken, tmp_path, chunk_minutes=1)


@requires_ffmpeg
def test_process_input_local_file_leaves_original_folder_untouched(tmp_path):
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    source = write_wav(media_dir / "talk.wav", seconds=2)
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    chunks = process_input(str(source), work_dir, chunk_minutes=1)

    assert len(chunks) == 1
    assert chunks[0].path.parent == work_dir
    assert [path.name for path in media_dir.iterdir()] == ["talk.wav"]


@requires_ffmpeg
def test_process_input_url_downloads_then_converts(tmp_path, monkeypatch):
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    def fake_download(url, output_dir):
        assert url == "https://youtu.be/abc"
        return write_wav(output_dir / "abc.wav", seconds=2)

    monkeypatch.setattr(audio_processor, "download_youtube_audio", fake_download)
    chunks = process_input("https://youtu.be/abc", work_dir)
    assert len(chunks) == 1


@pytest.mark.parametrize("source", ["", "   "])
def test_process_input_rejects_blank_source(source, tmp_path):
    with pytest.raises(InvalidInputError, match="provide"):
        process_input(source, tmp_path)


def test_process_input_rejects_bad_chunk_duration_before_any_work(tmp_path):
    with pytest.raises(InvalidInputError):
        process_input("https://youtu.be/abc", tmp_path, chunk_minutes=0)


# ------------------------------- download ----------------------------------- #
class _FakeYoutubeDL:
    def __init__(self, info=None, error=None):
        self.info, self.error = info, error

    def __call__(self, options):
        self.options = options
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def extract_info(self, url, download=True):
        if self.error:
            raise self.error
        return self.info


def test_download_returns_downloaded_file(tmp_path, monkeypatch):
    audio = tmp_path / "abc.webm"
    audio.write_bytes(b"x")
    fake = _FakeYoutubeDL(info={"requested_downloads": [{"filepath": str(audio)}]})
    monkeypatch.setattr(yt_dlp, "YoutubeDL", fake)

    assert download_youtube_audio("https://youtu.be/abc", tmp_path) == audio
    assert fake.options["noplaylist"] is True


def test_download_uses_first_video_of_a_playlist(tmp_path, monkeypatch):
    audio = tmp_path / "first.webm"
    audio.write_bytes(b"x")
    info = {"entries": [{"requested_downloads": [{"filepath": str(audio)}]}]}
    monkeypatch.setattr(yt_dlp, "YoutubeDL", _FakeYoutubeDL(info=info))

    assert download_youtube_audio("https://youtube.com/playlist?list=1", tmp_path) == audio


def test_download_failure_becomes_audio_processing_error(tmp_path, monkeypatch):
    fake = _FakeYoutubeDL(error=yt_dlp.utils.DownloadError("HTTP Error 403"))
    monkeypatch.setattr(yt_dlp, "YoutubeDL", fake)

    with pytest.raises(AudioProcessingError, match="Could not download"):
        download_youtube_audio("https://youtu.be/abc", tmp_path)


def test_download_reports_missing_output_file(tmp_path, monkeypatch):
    info = {"requested_downloads": [{"filepath": str(tmp_path / "gone.webm")}]}
    monkeypatch.setattr(yt_dlp, "YoutubeDL", _FakeYoutubeDL(info=info))

    with pytest.raises(AudioProcessingError, match="could not be found"):
        download_youtube_audio("https://youtu.be/abc", tmp_path)


def test_download_handles_empty_result(tmp_path, monkeypatch):
    monkeypatch.setattr(yt_dlp, "YoutubeDL", _FakeYoutubeDL(info=None))
    with pytest.raises(AudioProcessingError):
        download_youtube_audio("https://youtu.be/abc", tmp_path)

