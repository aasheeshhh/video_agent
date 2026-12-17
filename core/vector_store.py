"""ChromaDB vector store, one collection per meeting.

A meeting's collection name is derived from a hash of its transcript, so:
- different meetings never share a collection (no cross-meeting leakage);
- re-processing the same transcript reuses the collection instead of duplicating chunks.
"""

import hashlib
import logging
from functools import lru_cache

import chromadb
from chromadb.errors import ChromaError
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from core.config import get_settings
from core.errors import EmptyTranscriptError, VectorStoreError
from core.models import Transcript

logger = logging.getLogger(__name__)

CHUNK_CHARS = 500
COLLECTION_PREFIX = "meeting_"


@lru_cache(maxsize=1)
def _load_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    logger.info("Loading embedding model '%s'", model_name)
    return HuggingFaceEmbeddings(model_name=model_name, model_kwargs={"device": "cpu"})


def get_embeddings() -> Embeddings:
    """Return the (cached) sentence-transformers embedding model."""
    try:
        return _load_embeddings(get_settings().embedding_model)
    except OSError as exc:
        raise VectorStoreError(
            f"Could not load the embedding model ({exc}). It is downloaded on first use, "
            "so check your network connection."
        ) from exc


def compute_meeting_id(transcript: Transcript) -> str:
    """Stable ID for a transcript's content and chunking settings."""
    digest = hashlib.sha256(f"{CHUNK_CHARS}|{transcript.text}".encode("utf-8")).hexdigest()
    return digest[:16]


def collection_name(meeting_id: str) -> str:
    return f"{COLLECTION_PREFIX}{meeting_id}"


def build_documents(transcript: Transcript, meeting_id: str) -> list[Document]:
    """Group consecutive segments into ~CHUNK_CHARS chunks that keep their time range."""
    groups: list[list] = []
    current: list = []
    current_chars = 0
    for segment in transcript.segments:
        if current and current_chars + len(segment.text) > CHUNK_CHARS:
            groups.append(current)
            current, current_chars = [], 0
        current.append(segment)
        current_chars += len(segment.text) + 1
    if current:
        groups.append(current)

    return [
        Document(
            page_content=" ".join(segment.text for segment in group),
            metadata={
                "meeting_id": meeting_id,
                "chunk_id": f"{meeting_id}-{index:05d}",
                "chunk_index": index,
                "start_seconds": group[0].start,
                "end_seconds": group[-1].end,
            },
        )
        for index, group in enumerate(groups)
    ]


def _open_collection(meeting_id: str, embeddings: Embeddings | None, client, create: bool) -> Chroma:
    options = {
        "collection_name": collection_name(meeting_id),
        "embedding_function": embeddings or get_embeddings(),
        "create_collection_if_not_exists": create,
    }
    if client is not None:
        options["client"] = client
    else:
        options["persist_directory"] = str(get_settings().chroma_dir)
    return Chroma(**options)


def build_vector_store(
    transcript: Transcript,
    meeting_id: str | None = None,
    embeddings: Embeddings | None = None,
    client: chromadb.ClientAPI | None = None,
) -> Chroma:
    """Index a transcript in its own collection and return the store.

    Safe to call repeatedly with the same transcript: chunks already present
    (same deterministic IDs) are not added again.

    Args:
        transcript: The timed transcript to index.
        meeting_id: Collection key; defaults to a hash of the transcript.
        embeddings: Override the embedding model (used by tests).
        client: Override the Chroma client (defaults to a persistent client).
    """
    if transcript.is_empty:
        raise EmptyTranscriptError("Cannot build a vector store from an empty transcript.")

    meeting_id = meeting_id or compute_meeting_id(transcript)
    documents = build_documents(transcript, meeting_id)
    try:
        store = _open_collection(meeting_id, embeddings, client, create=True)
        existing_ids = set(store.get(include=[])["ids"])
        new_documents = [doc for doc in documents if doc.metadata["chunk_id"] not in existing_ids]
        if new_documents:
            store.add_documents(new_documents, ids=[doc.metadata["chunk_id"] for doc in new_documents])
    except VectorStoreError:
        raise
    except Exception as exc:  # Chroma, disk, and embedding failures share no base class
        logger.error("Vector store build failed: %s", type(exc).__name__)
        raise VectorStoreError("Could not build the vector database. Check disk space and CHROMA_DIR.") from exc

    logger.info("Vector store %s ready with %d chunk(s)", collection_name(meeting_id), len(documents))
    return store


def load_vector_store(
    meeting_id: str,
    embeddings: Embeddings | None = None,
    client: chromadb.ClientAPI | None = None,
) -> Chroma:
    """Open the existing collection of a previously indexed meeting."""
    try:
        return _open_collection(meeting_id, embeddings, client, create=False)
    except ChromaError as exc:
        raise VectorStoreError(f"No saved index found for meeting '{meeting_id}': {exc}") from exc


def delete_vector_store(
    meeting_id: str,
    embeddings: Embeddings | None = None,
    client: chromadb.ClientAPI | None = None,
) -> None:
    """Delete a meeting's collection."""
    load_vector_store(meeting_id, embeddings, client).delete_collection()


def get_retriever(vector_store: Chroma, k: int = 4):
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": k})
