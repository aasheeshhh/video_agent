"""Question answering over a meeting transcript (retrieval-augmented generation)."""

import logging
from dataclasses import dataclass

from chromadb.errors import ChromaError
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever

from core.errors import InvalidInputError, VectorStoreError
from core.llm import call_llm, get_llm
from core.models import Transcript, format_timestamp
from core.vector_store import (
    build_vector_store,
    get_retriever,
    load_vector_store,
)

logger = logging.getLogger(__name__)

TOP_K = 4
NOT_FOUND_ANSWER = "I could not find this information in the meeting transcript."

_SYSTEM_PROMPT = (
    "You are an expert meeting assistant. Answer the user's question based ONLY on the meeting "
    "transcript context provided below. Each excerpt starts with its time range in brackets.\n\n"
    f'If the answer is not found in the context, say: "{NOT_FOUND_ANSWER}"\n\n'
    "Be concise and precise. If quoting someone, say so clearly.\n\n"
    "Context from meeting transcript:\n{context}"
)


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
    """Retriever + LLM bound to a single meeting's vector store."""

    def __init__(self, retriever: BaseRetriever, llm: BaseChatModel):
        prompt = ChatPromptTemplate.from_messages([("system", _SYSTEM_PROMPT), ("human", "{question}")])
        self._retriever = retriever
        self._chain = prompt | llm | StrOutputParser()

    def ask(self, question: str) -> RagAnswer:
        question = question.strip()
        if not question:
            raise InvalidInputError("Please enter a question.")

        try:
            documents = self._retriever.invoke(question)
        except ChromaError as exc:
            raise VectorStoreError(f"Could not search the meeting index: {exc}") from exc
        if not documents:
            return RagAnswer(NOT_FOUND_ANSWER, [])

        sources = sorted(
            (SourceChunk.from_document(doc) for doc in documents), key=lambda source: source.start_seconds
        )
        answer = call_llm(self._chain, {"context": format_context(sources), "question": question})
        return RagAnswer(answer.strip(), sources)


def format_context(sources: list[SourceChunk]) -> str:
    """Join excerpts, each prefixed with its time range."""
    return "\n\n".join(f"[{source.time_range}] {source.text}" for source in sources)


def build_rag_chain(
    transcript: Transcript,
    meeting_id: str | None = None,
    llm: BaseChatModel | None = None,
    **store_options,
) -> RagChain:
    """Index `transcript` in its own collection and return a chain that answers questions about it."""
    vector_store = build_vector_store(transcript, meeting_id, **store_options)
    return RagChain(get_retriever(vector_store, k=TOP_K), llm or get_llm(temperature=0.3))


def load_rag_chain(meeting_id: str, llm: BaseChatModel | None = None, **store_options) -> RagChain:
    """Reopen the chain for a meeting that was indexed earlier."""
    vector_store = load_vector_store(meeting_id, **store_options)
    return RagChain(get_retriever(vector_store, k=TOP_K), llm or get_llm(temperature=0.3))


def ask_question(rag_chain: RagChain, question: str) -> RagAnswer:
    """Answer `question` from the meeting transcript, returning the answer and its sources."""
    logger.info("RAG question: %s", question)
    return rag_chain.ask(question)
