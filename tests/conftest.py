"""Shared fixtures and helpers for the unit tests.

No test here calls a real API or downloads a model: Whisper, Mistral, Sarvam,
yt-dlp and the embedding model are all replaced with fakes.
"""

import math
import struct
import wave
from pathlib import Path

import chromadb
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from core.models import Segment, Transcript

SETTING_VARIABLES = (
    "MISTRAL_API_KEY", "MISTRAL_MODEL", "SARVAM_API_KEY", "SARVAM_STT_MODEL",
    "WHISPER_MODEL", "WHISPER_DEVICE", "CHROMA_DIR", "EMBEDDING_MODEL",
    "CHUNK_MINUTES", "LLM_CHUNK_CHARS",
)


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    """Drop any real keys/settings loaded from the developer's .env file."""
    for name in SETTING_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def write_wav(path: Path, seconds: float, sample_rate: int = 16_000, channels: int = 1) -> Path:
    """Write a sine-wave WAV file."""
    frames = bytearray()
    for index in range(int(seconds * sample_rate)):
        sample = int(8000 * math.sin(2 * math.pi * 440 * index / sample_rate))
        frames += struct.pack("<h", sample) * channels
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(bytes(frames))
    return path


def make_transcript(*texts: str, seconds_each: float = 10.0) -> Transcript:
    """A transcript with one back-to-back segment per text."""
    return Transcript([
        Segment(index * seconds_each, (index + 1) * seconds_each, text)
        for index, text in enumerate(texts)
    ])


class FakeLLM:
    """Records prompts and returns canned replies; stands in for the Mistral chat model."""

    def __init__(self, reply="fake reply"):
        self.reply = reply
        self.calls: list[list[tuple[str, str]]] = []

    def _invoke(self, prompt_input) -> AIMessage:
        messages = prompt_input.to_messages() if hasattr(prompt_input, "to_messages") else prompt_input
        self.calls.append([(message.type, message.content) for message in messages])
        reply = self.reply(self.calls[-1]) if callable(self.reply) else self.reply
        return AIMessage(content=reply)

    def runnable(self) -> RunnableLambda:
        return RunnableLambda(self._invoke)

    def prompts_text(self) -> str:
        return "\n".join(content for call in self.calls for _, content in call)


@pytest.fixture
def fake_llm(monkeypatch) -> FakeLLM:
    """Patch every `get_llm` so no test can reach the Mistral API."""
    llm = FakeLLM()
    factory = lambda temperature=0.3: llm.runnable()  # noqa: E731
    monkeypatch.setattr("core.llm.get_llm", factory)
    monkeypatch.setattr("core.rag_engine.get_llm", factory)
    return llm


@pytest.fixture
def fake_embeddings() -> DeterministicFakeEmbedding:
    return DeterministicFakeEmbedding(size=32)


@pytest.fixture
def chroma_client():
    """In-memory Chroma client, emptied after each test."""
    client = chromadb.EphemeralClient()
    yield client
    for collection in client.list_collections():
        client.delete_collection(collection.name)


@pytest.fixture
def store_options(fake_embeddings, chroma_client) -> dict:
    """Keyword arguments that point the vector store at fakes."""
    return {"embeddings": fake_embeddings, "client": chroma_client}
