from functools import partial
from pathlib import Path

import pytest

from core import pipeline
from core.errors import (
    ConfigurationError,
    EmptyTranscriptError,
    InvalidInputError,
    LLMError,
)
from core.export import to_json, to_markdown, to_transcript_text
from core.models import Transcript, format_timestamp
from tests.conftest import make_transcript, write_wav
from tests.unit.test_audio_processor import requires_ffmpeg
from utils.audio_processor import AudioChunk


@pytest.fixture
def stubbed_pipeline(monkeypatch, tmp_path):
    """Replace every pipeline stage with a fake and record the order of calls."""
    events, work_dirs = [], []

    def fake_process_input(source, work_dir, chunk_minutes):
        work_dirs.append(Path(work_dir))
        (Path(work_dir) / "scratch.wav").write_bytes(b"temp")
        events.append(("audio", source, chunk_minutes))
        return [AudioChunk(Path(work_dir) / "scratch.wav", 0.0, 1.0)]

    def fake_transcribe_all(chunks, language, model_name, device, progress):
        progress(1.0, "transcribed")
        events.append(("transcribe", language, model_name, device))
        return make_transcript("Hello team.", "Ship it Friday.")

    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    monkeypatch.setattr(pipeline, "process_input", fake_process_input)
    monkeypatch.setattr(pipeline, "transcribe_all", fake_transcribe_all)
    monkeypatch.setattr(pipeline, "generate_title", lambda text: "Title")
    monkeypatch.setattr(pipeline, "summarize", lambda text: "Summary")
    monkeypatch.setattr(pipeline, "extract_action_items", lambda text: "Actions")
    monkeypatch.setattr(pipeline, "extract_key_decisions", lambda text: "Decisions")
    monkeypatch.setattr(pipeline, "extract_questions", lambda text: "Questions")
    monkeypatch.setattr(pipeline, "build_rag_chain", lambda transcript, meeting_id: "rag-chain")
    return events, work_dirs


def test_pipeline_returns_all_outputs(stubbed_pipeline):
    result = pipeline.run_pipeline("talk.mp4", whisper_model="tiny", chunk_minutes=5)

    assert (result.title, result.summary) == ("Title", "Summary")
    assert (result.action_items, result.key_decisions, result.open_questions) == ("Actions", "Decisions", "Questions")
    assert result.transcript.text == "Hello team. Ship it Friday."
    assert result.rag_chain == "rag-chain"
    assert len(result.meeting_id) == 16
    events, _ = stubbed_pipeline
    assert events[0] == ("audio", "talk.mp4", 5)
    assert events[1] == ("transcribe", "english", "tiny", None)


def test_pipeline_reports_monotonic_progress(stubbed_pipeline):
    updates = []
    pipeline.run_pipeline("talk.mp4", progress=lambda fraction, message: updates.append((fraction, message)))

    fractions = [fraction for fraction, _ in updates]
    assert fractions == sorted(fractions)
    assert fractions[-1] == 1.0
    assert any("Indexing" in message for _, message in updates)


def test_pipeline_uses_configured_chunk_length_by_default(stubbed_pipeline, monkeypatch):
    monkeypatch.setenv("CHUNK_MINUTES", "3")
    pipeline.run_pipeline("talk.mp4")
    assert stubbed_pipeline[0][0] == ("audio", "talk.mp4", 3.0)


def test_temporary_audio_is_removed_after_success(stubbed_pipeline):
    pipeline.run_pipeline("talk.mp4")
    _, work_dirs = stubbed_pipeline
    assert not work_dirs[0].exists()


def test_temporary_audio_is_removed_after_failure(stubbed_pipeline, monkeypatch):
    def fail(*args, **kwargs):
        raise EmptyTranscriptError("No speech was detected in the audio.")

    monkeypatch.setattr(pipeline, "transcribe_all", fail)
    with pytest.raises(EmptyTranscriptError):
        pipeline.run_pipeline("talk.mp4")
    _, work_dirs = stubbed_pipeline
    assert not work_dirs[0].exists()


def test_missing_mistral_key_fails_before_any_work(stubbed_pipeline, monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY")
    with pytest.raises(ConfigurationError, match="MISTRAL_API_KEY"):
        pipeline.run_pipeline("talk.mp4")
    assert stubbed_pipeline[0] == []


def test_invalid_language_is_rejected_before_any_work(stubbed_pipeline):
    with pytest.raises(InvalidInputError):
        pipeline.run_pipeline("talk.mp4", language="klingon")
    assert stubbed_pipeline[0] == []


def test_llm_failure_propagates_as_user_facing_error(stubbed_pipeline, monkeypatch):
    def fail(text):
        raise LLMError("Mistral rate limit reached.")

    monkeypatch.setattr(pipeline, "summarize", fail)
    with pytest.raises(LLMError, match="rate limit"):
        pipeline.run_pipeline("talk.mp4")


# End-to-end with real ffmpeg and real chunking; only the AI models are faked.
@requires_ffmpeg
def test_pipeline_end_to_end_with_fake_models(monkeypatch, tmp_path, fake_llm, store_options):
    from core import transcriber
    from tests.unit.test_transcriber import REAL_LOAD_WHISPER_MODEL, FakeWhisperModel

    audio = write_wav(tmp_path / "meeting.wav", seconds=3)
    monkeypatch.setattr(transcriber, "_load_whisper_model", lambda name, device: FakeWhisperModel())
    monkeypatch.setattr(pipeline, "build_rag_chain", partial(pipeline.build_rag_chain, **store_options))
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    fake_llm.reply = "LLM output"

    result = pipeline.run_pipeline(str(audio), whisper_model="tiny", device="cpu")

    assert result.transcript.text == "Hello there."
    assert result.summary == "LLM output"
    assert result.rag_chain.ask("What was said?").sources
    assert sorted(path.name for path in tmp_path.iterdir()) == ["meeting.wav"]
    REAL_LOAD_WHISPER_MODEL.cache_clear()


# ----------------------------------- export --------------------------------- #
@pytest.fixture
def result(stubbed_pipeline):
    return pipeline.run_pipeline("talk.mp4")


def test_markdown_export_contains_every_section(result):
    markdown = to_markdown(result)
    for heading in ("# Title", "## Summary", "## Action Items", "## Key Decisions", "## Open Questions", "## Transcript"):
        assert heading in markdown
    assert "[0:00] Hello team." in markdown
    assert "[0:10] Ship it Friday." in markdown


def test_json_export_is_valid_and_has_timestamps(result):
    import json

    data = json.loads(to_json(result))
    assert data["title"] == "Title"
    assert data["transcript"][1] == {"start": 10.0, "end": 20.0, "text": "Ship it Friday.", "timestamp": "0:10"}


def test_transcript_export(result):
    assert to_transcript_text(result) == "[0:00] Hello team.\n[0:10] Ship it Friday.\n"


# ----------------------------------- models --------------------------------- #
@pytest.mark.parametrize("seconds,expected", [(0, "0:00"), (59.9, "0:59"), (61, "1:01"), (3725, "1:02:05"), (-5, "0:00")])
def test_format_timestamp(seconds, expected):
    assert format_timestamp(seconds) == expected


def test_empty_transcript_flags():
    assert Transcript().is_empty
    assert make_transcript("  ").is_empty
    assert not make_transcript("hi").is_empty
