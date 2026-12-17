import chromadb
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from conftest import FakeProvider
from core import pipeline
from core.errors import VectorStoreError
from core.rag_engine import build_rag_chain

pytestmark = pytest.mark.integration


def store_options():
    return {"embeddings": DeterministicFakeEmbedding(size=32), "client": chromadb.EphemeralClient()}


def stub_audio(monkeypatch, transcript):
    monkeypatch.setattr(pipeline, "process_input", lambda *a, **k: [])
    monkeypatch.setattr(pipeline, "transcribe_all", lambda *a, **k: transcript)


def test_pipeline_uses_injected_provider_end_to_end(monkeypatch, transcript):
    stub_audio(monkeypatch, transcript)
    options = store_options()
    monkeypatch.setattr(
        pipeline, "build_rag_chain", lambda t, llm, mid: build_rag_chain(t, llm, mid, **options)
    )
    llm = FakeProvider()
    result = pipeline.run_pipeline("x.mp3", llm=llm)
    assert (result.title, result.provider) == ("Launch planning", "fake")

    before = len(llm.calls)
    answer = result.rag_chain.ask("When do we ship?", [("Who writes notes?", "Asha")])
    assert answer.sources and len(llm.calls) == before + 1
    assert "Who writes notes?" in llm.calls[-1][1]


def test_index_failure_keeps_results_and_warns(monkeypatch, transcript):
    stub_audio(monkeypatch, transcript)

    def fail(*args):
        raise VectorStoreError("disk full")

    monkeypatch.setattr(pipeline, "build_rag_chain", fail)
    result = pipeline.run_pipeline("x.mp3", llm=FakeProvider())
    assert result.rag_chain is None and "disk full" in result.warnings[0]
