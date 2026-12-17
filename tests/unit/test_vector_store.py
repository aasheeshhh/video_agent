import pytest

from core.errors import EmptyTranscriptError, VectorStoreError
from core.models import Transcript
from core.vector_store import (
    CHUNK_CHARS,
    build_documents,
    build_vector_store,
    collection_name,
    compute_meeting_id,
    delete_vector_store,
    get_retriever,
    load_vector_store,
)
from tests.conftest import make_transcript


def _chunk_ids(store) -> set[str]:
    return set(store.get(include=[])["ids"])


# --------------------------------- chunking --------------------------------- #
def test_documents_keep_time_range_and_identifiers():
    transcript = make_transcript("a" * 300, "b" * 300, "c" * 100, seconds_each=10)

    documents = build_documents(transcript, "meet123")

    assert len(documents) == 2
    first, second = documents
    assert first.metadata == {
        "meeting_id": "meet123", "chunk_id": "meet123-00000", "chunk_index": 0,
        "start_seconds": 0, "end_seconds": 10,
    }
    assert second.metadata["chunk_id"] == "meet123-00001"
    assert (second.metadata["start_seconds"], second.metadata["end_seconds"]) == (10, 30)
    assert second.page_content == "b" * 300 + " " + "c" * 100


def test_documents_stay_near_the_chunk_size():
    transcript = make_transcript(*["word " * 20] * 30)
    documents = build_documents(transcript, "m")
    assert len(documents) > 1
    assert all(len(doc.page_content) <= CHUNK_CHARS + 100 for doc in documents)


def test_empty_transcript_produces_no_documents():
    assert build_documents(Transcript(), "m") == []


def test_meeting_id_is_stable_and_content_dependent():
    first = make_transcript("hello world")
    assert compute_meeting_id(first) == compute_meeting_id(make_transcript("hello world"))
    assert compute_meeting_id(first) != compute_meeting_id(make_transcript("something else"))


# ------------------------------- vector store ------------------------------- #
def test_build_and_retrieve_chunk_with_metadata(store_options):
    transcript = make_transcript("The launch date is March first.", "x" * 600, "Budget is ten thousand.")
    store = build_vector_store(transcript, **store_options)

    results = get_retriever(store, k=1).invoke("The launch date is March first.")

    assert results[0].page_content.startswith("The launch date is March first.")
    assert results[0].metadata["start_seconds"] == 0
    assert results[0].metadata["chunk_id"].endswith("-00000")


def test_building_the_same_transcript_twice_does_not_duplicate_chunks(store_options):
    transcript = make_transcript("a" * 400, "b" * 400, "c" * 400)

    first = build_vector_store(transcript, **store_options)
    count_after_first = len(_chunk_ids(first))
    second = build_vector_store(transcript, **store_options)

    assert count_after_first > 1
    assert len(_chunk_ids(second)) == count_after_first


def test_meetings_are_isolated_in_separate_collections(store_options, chroma_client):
    meeting_a = make_transcript("Alpha project budget is five hundred dollars.")
    meeting_b = make_transcript("Beta project launches in December.")

    store_a = build_vector_store(meeting_a, **store_options)
    store_b = build_vector_store(meeting_b, **store_options)

    assert len(chroma_client.list_collections()) == 2
    results_a = get_retriever(store_a, k=10).invoke("project")
    results_b = get_retriever(store_b, k=10).invoke("project")
    assert {doc.metadata["meeting_id"] for doc in results_a} == {compute_meeting_id(meeting_a)}
    assert {doc.metadata["meeting_id"] for doc in results_b} == {compute_meeting_id(meeting_b)}
    assert all("Beta" not in doc.page_content for doc in results_a)
    assert all("Alpha" not in doc.page_content for doc in results_b)


def test_empty_transcript_is_rejected(store_options):
    with pytest.raises(EmptyTranscriptError):
        build_vector_store(Transcript(), **store_options)
    with pytest.raises(EmptyTranscriptError):
        build_vector_store(make_transcript("   "), **store_options)


def test_load_returns_previously_built_store(store_options):
    transcript = make_transcript("Remember the quarterly review.")
    build_vector_store(transcript, "saved", **store_options)

    loaded = load_vector_store("saved", **store_options)

    assert len(_chunk_ids(loaded)) == 1


def test_load_unknown_meeting_raises_clear_error(store_options):
    with pytest.raises(VectorStoreError, match="No saved index"):
        load_vector_store("does-not-exist", **store_options)


def test_delete_removes_only_that_meeting(store_options, chroma_client):
    build_vector_store(make_transcript("first meeting"), "first", **store_options)
    build_vector_store(make_transcript("second meeting"), "second", **store_options)

    delete_vector_store("first", **store_options)

    assert [c.name for c in chroma_client.list_collections()] == [collection_name("second")]


def test_chroma_failures_are_wrapped(store_options, monkeypatch):
    from chromadb.errors import ChromaError

    def explode(*args, **kwargs):
        raise ChromaError("disk full")

    monkeypatch.setattr("core.vector_store._open_collection", explode)
    with pytest.raises(VectorStoreError, match="disk full"):
        build_vector_store(make_transcript("hello"), **store_options)
