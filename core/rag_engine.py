"""Question answering over a meeting transcript (retrieval-augmented generation)."""

import logging
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from core.errors import InvalidInputError, VectorStoreError
from core.llm.base import BaseLLMProvider
from core.llm.prompts import NOT_FOUND_ANSWER
from core.models import Transcript, format_timestamp
from core.vector_store import (
    build_vector_store,
    get_retriever,
    load_vector_store,
)

logger = logging.getLogger(__name__)

TOP_K = 4


@dataclass(frozen=True)
class SourceChunk:
    """A transcript excerpt that was used to answer a question."""

    chunk_id: str
    text: str
    start_seconds: float
    end_seconds: float

    @property
    def time_range(self) -> str:
        return f"{format_timestamp(self.start_seconds)}-{format_timestamp(self.end_seconds)}"

    @classmethod
    def from_document(cls, document: Document) -> "SourceChunk":
        metadata = document.metadata
        return cls(
            chunk_id=metadata.get("chunk_id", ""),
            text=document.page_content,
            start_seconds=float(metadata.get("start_seconds", 0.0)),
            end_seconds=float(metadata.get("end_seconds", 0.0)),
        )


@dataclass(frozen=True)
class RagAnswer:
    """An answer plus the transcript excerpts it was based on."""

    answer: str
    sources: list[SourceChunk]


class RagChain:
    """Retriever + provider bound to a single meeting's vector store."""

    def __init__(self, retriever: BaseRetriever, llm: BaseLLMProvider):
        self._retriever = retriever
        self.llm = llm

    def ask(self, question: str, history: list[tuple[str, str]] = ()) -> RagAnswer:
        question = question.strip()
        if not question:
            raise InvalidInputError("Please enter a question.")

        # Include the previous question so follow-ups such as "why?" retrieve well.
        query = f"{history[-1][0]} {question}" if history else question
        try:
            documents = self._retriever.invoke(query)
        except Exception as exc:
            logger.warning("Retrieval failed: %s", type(exc).__name__)
            raise VectorStoreError("Could not search the meeting index.") from exc
        if not documents:
            return RagAnswer(NOT_FOUND_ANSWER, [])

        sources = sorted(
            (SourceChunk.from_document(doc) for doc in documents), key=lambda source: source.start_seconds
        )
        answer = self.llm.answer_question(question, format_context(sources), history)
        return RagAnswer(answer, sources)


def format_context(sources: list[SourceChunk]) -> str:
    """Join excerpts, each prefixed with its time range."""
    return "\n\n".join(f"[{source.time_range}] {source.text}" for source in sources)


def build_rag_chain(
    transcript: Transcript,
    llm: BaseLLMProvider,
    meeting_id: str | None = None,
    **store_options,
) -> RagChain:
    """Index `transcript` in its own collection and return a chain that answers questions about it."""
    vector_store = build_vector_store(transcript, meeting_id, **store_options)
    return RagChain(get_retriever(vector_store, k=TOP_K), llm)


def load_rag_chain(meeting_id: str, llm: BaseLLMProvider, **store_options) -> RagChain:
    """Reopen the chain for a meeting that was indexed earlier."""
    vector_store = load_vector_store(meeting_id, **store_options)
    return RagChain(get_retriever(vector_store, k=TOP_K), llm)


def ask_question(rag_chain: RagChain, question: str, history: list[tuple[str, str]] = ()) -> RagAnswer:
    """Answer `question` from the meeting transcript, returning the answer and its sources."""
    return rag_chain.ask(question, history)
