import io
import sys
import wave
from types import SimpleNamespace

import pytest
import requests

from core import transcriber
from core.errors import (
    ConfigurationError,
    EmptyTranscriptError,
    InvalidInputError,
    TranscriptionError,
)
from core.transcriber import (
    _iter_wav_pieces,
    resolve_device,
    transcribe_all,
    transcribe_chunk_sarvam,
    transcribe_chunk_whisper,
    validate_language,
    validate_whisper_model,
)
from tests.conftest import write_wav
from utils.audio_processor import AudioChunk


REAL_LOAD_WHISPER_MODEL = transcriber._load_whisper_model  # tests monkeypatch the module attribute


@pytest.fixture(autouse=True)
def clear_model_cache():
    REAL_LOAD_WHISPER_MODEL.cache_clear()
    yield
    REAL_LOAD_WHISPER_MODEL.cache_clear()


@pytest.fixture
def chunk(tmp_path) -> AudioChunk:
    return AudioChunk(write_wav(tmp_path / "chunk.wav", seconds=1), start_seconds=100.0, duration_seconds=1.0)


class FakeWhisperModel:
    def __init__(self, segments=None, error=None):
        self.segments = segments if segments is not None else [{"start": 0.0, "end": 2.5, "text": " Hello there. "}]
        self.error = error
        self.calls = []

    def transcribe(self, path, **options):
        self.calls.append((path, options))
        if self.error:
            raise self.error
        return {"segments": self.segments}


# ------------------------------ validation ---------------------------------- #
def test_validate_language_normalizes_case():
    assert validate_language(" Hinglish ") == "hinglish"


def test_validate_language_rejects_unknown():
    with pytest.raises(InvalidInputError, match="Unsupported language"):
        validate_language("klingon")


def test_validate_whisper_model():
    assert validate_whisper_model("tiny") == "tiny"
    with pytest.raises(InvalidInputError, match="Unknown Whisper model"):
        validate_whisper_model("gigantic")


def test_resolve_device_cpu_never_imports_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # an import would now fail
    assert resolve_device("cpu") == "cpu"


@pytest.mark.parametrize("preference,cuda_available,expected", [
    ("auto", True, "cuda"), ("auto", False, "cpu"), ("cuda", True, "cuda"), ("cuda", False, "cpu"),
])
def test_resolve_device_uses_cuda_when_available(monkeypatch, preference, cuda_available, expected):
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda_available))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert resolve_device(preference) == expected


def test_resolve_device_rejects_unknown_preference():
    with pytest.raises(InvalidInputError):
        resolve_device("tpu")


# -------------------------------- Whisper ----------------------------------- #
def test_whisper_segments_are_offset_by_chunk_start(monkeypatch, chunk):
    model = FakeWhisperModel(segments=[
        {"start": 0.0, "end": 2.5, "text": " Hello there. "},
        {"start": 2.5, "end": 3.0, "text": "   "},
        {"start": 3.0, "end": 4.0, "text": "Goodbye."},
    ])
    monkeypatch.setattr(transcriber, "_load_whisper_model", lambda name, device: model)

    segments = transcribe_chunk_whisper(chunk, "tiny", "cpu")

    assert [(s.start, s.end, s.text) for s in segments] == [(100.0, 102.5, "Hello there."), (103.0, 104.0, "Goodbye.")]
    assert model.calls[0][1]["fp16"] is False
    assert model.calls[0][1]["language"] == "en"


def test_whisper_uses_fp16_only_on_cuda(monkeypatch, chunk):
    model = FakeWhisperModel()
    monkeypatch.setattr(transcriber, "_load_whisper_model", lambda name, device: model)
    transcribe_chunk_whisper(chunk, "tiny", "cuda")
    assert model.calls[0][1]["fp16"] is True


def test_whisper_failure_becomes_transcription_error(monkeypatch, chunk):
    model = FakeWhisperModel(error=RuntimeError("Failed to load audio"))
    monkeypatch.setattr(transcriber, "_load_whisper_model", lambda name, device: model)
    with pytest.raises(TranscriptionError, match="chunk.wav"):
        transcribe_chunk_whisper(chunk, "tiny", "cpu")


def test_model_is_loaded_once_per_model_and_device(monkeypatch):
    loads = []
    fake_whisper = SimpleNamespace(load_model=lambda name, device: loads.append((name, device)) or object())
    monkeypatch.setitem(sys.modules, "whisper", fake_whisper)

    REAL_LOAD_WHISPER_MODEL("tiny", "cpu")
    REAL_LOAD_WHISPER_MODEL("tiny", "cpu")
    REAL_LOAD_WHISPER_MODEL("base", "cpu")

    assert loads == [("tiny", "cpu"), ("base", "cpu")]


def test_model_load_failure_is_reported_clearly(monkeypatch):
    def failing_load(name, device):
        raise OSError("network unreachable")

    monkeypatch.setitem(sys.modules, "whisper", SimpleNamespace(load_model=failing_load))
    with pytest.raises(TranscriptionError, match="smaller model"):
        REAL_LOAD_WHISPER_MODEL("large", "cpu")


# -------------------------------- transcribe_all ---------------------------- #
def test_transcribe_all_combines_chunks_and_reports_progress(monkeypatch, tmp_path):
    chunks = [
        AudioChunk(write_wav(tmp_path / f"c{i}.wav", 1), start_seconds=i * 60.0, duration_seconds=1.0)
        for i in range(2)
    ]
    model = FakeWhisperModel()
    monkeypatch.setattr(transcriber, "_load_whisper_model", lambda name, device: model)
    updates = []

    transcript = transcribe_all(
        chunks, model_name="tiny", device="cpu", progress=lambda fraction, message: updates.append(fraction)
    )

    assert [segment.start for segment in transcript.segments] == [0.0, 60.0]
    assert transcript.text == "Hello there. Hello there."
    assert updates == [0.0, 0.5, 1.0]


def test_transcribe_all_uses_configured_model_by_default(monkeypatch, chunk):
    monkeypatch.setenv("WHISPER_MODEL", "small")
    requested = []

    def load(name, device):
        requested.append(name)
        return FakeWhisperModel()

    monkeypatch.setattr(transcriber, "_load_whisper_model", load)
    transcribe_all([chunk], device="cpu")
    assert requested == ["small"]


def test_transcribe_all_raises_on_silent_audio(monkeypatch, chunk):
    monkeypatch.setattr(transcriber, "_load_whisper_model", lambda name, device: FakeWhisperModel(segments=[]))
    with pytest.raises(EmptyTranscriptError, match="No speech"):
        transcribe_all([chunk], model_name="tiny", device="cpu")


def test_transcribe_all_rejects_invalid_arguments(chunk):
    with pytest.raises(InvalidInputError):
        transcribe_all([chunk], language="french")
    with pytest.raises(InvalidInputError):
        transcribe_all([chunk], model_name="nope")
    with pytest.raises(InvalidInputError, match="no audio"):
        transcribe_all([])


def test_hinglish_requires_sarvam_key_before_any_work(chunk):
    with pytest.raises(ConfigurationError, match="SARVAM_API_KEY"):
        transcribe_all([chunk], language="hinglish")


# --------------------------------- Sarvam ----------------------------------- #
class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self.ok = status_code < 400
        self._payload = payload if payload is not None else {}
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


@pytest.fixture
def sarvam(monkeypatch):
    """Configure a Sarvam key and queue responses for `requests.post`."""
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    monkeypatch.setattr(transcriber.time, "sleep", lambda seconds: None)
    queue, calls = [], []

    def post(url, **kwargs):
        calls.append(kwargs)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(transcriber.requests, "post", post)
    return SimpleNamespace(queue=queue, calls=calls)


def test_wav_is_split_into_25_second_pieces(tmp_path):
    wav_path = write_wav(tmp_path / "long.wav", seconds=60)

    pieces = list(_iter_wav_pieces(wav_path, 25))

    assert [(start, end) for start, end, _ in pieces] == [(0, 25), (25, 50), (50, 60)]
    for _, _, data in pieces:
        with wave.open(io.BytesIO(data), "rb") as piece:
            assert piece.getframerate() == 16_000
            assert piece.getnchannels() == 1


def test_sarvam_transcribes_each_piece_with_offsets(sarvam, tmp_path):
    chunk = AudioChunk(write_wav(tmp_path / "c.wav", seconds=30), start_seconds=600.0, duration_seconds=30.0)
    sarvam.queue += [FakeResponse(payload={"transcript": " first "}), FakeResponse(payload={"transcript": "second"})]

    segments = transcribe_chunk_sarvam(chunk)

    assert [(s.start, s.end, s.text) for s in segments] == [(600.0, 625.0, "first"), (625.0, 630.0, "second")]
    assert sarvam.calls[0]["headers"] == {"api-subscription-key": "test-key"}
    assert sarvam.calls[0]["data"]["model"] == "saaras:v2.5"


def test_sarvam_skips_pieces_without_speech(sarvam, chunk):
    sarvam.queue.append(FakeResponse(payload={"transcript": ""}))
    assert transcribe_chunk_sarvam(chunk) == []


def test_sarvam_retries_transient_failures(sarvam, chunk):
    sarvam.queue += [
        requests.ConnectionError("boom"),
        FakeResponse(status_code=503),
        FakeResponse(payload={"transcript": "ok"}),
    ]
    segments = transcribe_chunk_sarvam(chunk)
    assert segments[0].text == "ok"
    assert len(sarvam.calls) == 3


def test_sarvam_gives_up_after_max_attempts(sarvam, chunk):
    sarvam.queue += [requests.Timeout("slow")] * 3
    with pytest.raises(TranscriptionError, match="after 3 attempts"):
        transcribe_chunk_sarvam(chunk)


@pytest.mark.parametrize("status,message", [(401, "API key"), (403, "API key"), (400, "HTTP 400")])
def test_sarvam_does_not_retry_client_errors(sarvam, chunk, status, message):
    sarvam.queue.append(FakeResponse(status_code=status, text="bad request"))
    with pytest.raises(TranscriptionError, match=message):
        transcribe_chunk_sarvam(chunk)
    assert len(sarvam.calls) == 1


def test_sarvam_invalid_json_is_reported(sarvam, chunk):
    sarvam.queue.append(FakeResponse(payload=ValueError("no json")))
    with pytest.raises(TranscriptionError, match="not valid JSON"):
        transcribe_chunk_sarvam(chunk)


def test_transcribe_all_routes_hinglish_to_sarvam(sarvam, chunk):
    sarvam.queue.append(FakeResponse(payload={"transcript": "namaste"}))
    transcript = transcribe_all([chunk], language="hinglish")
    assert transcript.text == "namaste"
