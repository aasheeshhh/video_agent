"""Optional integration tests. They use real models/APIs and are skipped by default.

Run with:  pytest -m integration

Environment:
    VIDEO_AGENT_TEST_AUDIO  path to a short local recording with speech (required for these tests)
    MISTRAL_API_KEY         needed for the full-pipeline test
    VIDEO_AGENT_TEST_URL    optional YouTube URL for the download test
"""

import os
from pathlib import Path

import pytest

from core.pipeline import run_pipeline
from core.transcriber import transcribe_all
from utils.audio_processor import process_input

pytestmark = pytest.mark.integration

TEST_AUDIO = os.getenv("VIDEO_AGENT_TEST_AUDIO")
TEST_URL = os.getenv("VIDEO_AGENT_TEST_URL")


@pytest.fixture
def sample_audio() -> str:
    if not TEST_AUDIO or not Path(TEST_AUDIO).is_file():
        pytest.skip("Set VIDEO_AGENT_TEST_AUDIO to a short local recording with speech.")
    return TEST_AUDIO


def test_real_whisper_transcribes_real_audio(sample_audio, tmp_path):
    """Downloads the 'tiny' Whisper model on first run (~75 MB)."""
    chunks = process_input(sample_audio, tmp_path, chunk_minutes=2)
    transcript = transcribe_all(chunks, model_name="tiny", device="cpu")
    assert transcript.text.strip()
    assert transcript.segments[0].start >= 0


def test_full_pipeline_with_real_services(sample_audio):
    """Needs MISTRAL_API_KEY and downloads the embedding model on first run."""
    if not os.getenv("MISTRAL_API_KEY"):
        pytest.skip("MISTRAL_API_KEY is not set.")
    result = run_pipeline(sample_audio, whisper_model="tiny", device="cpu")
    assert result.title and result.summary
    assert result.rag_chain.ask("What is this recording about?").answer


def test_youtube_download(tmp_path):
    if not TEST_URL:
        pytest.skip("Set VIDEO_AGENT_TEST_URL to a short public YouTube video.")
    chunks = process_input(TEST_URL, tmp_path, chunk_minutes=10)
    assert chunks
