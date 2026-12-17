import httpx
import pytest
from chromadb.errors import ChromaError
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from core.errors import InvalidInputError, LLMError, VectorStoreError
from core.rag_engine import (
    NOT_FOUND_ANSWER,
    RagChain,
    SourceChunk,
    ask_question,
    build_rag_chain,
    format_context,
    load_rag_chain,
)
from core.vector_store import compute_meeting_id
from tests.conftest import FakeLLM, make_transcript

MEETING_A = make_transcript("Alpha: the budget is five hundred dollars.", "Alpha: Dana owns the rollout.")
MEETING_B = make_transcript("Beta: the offsite is in Lisbon.", "Beta: Priya owns the venue.")


class StaticRetriever(BaseRetriever):
    documents: list[Document] = []
    error: Exception | None = None

    def _get_relevant_documents(self, query, *, run_manager=None):
        if self.error:
            raise self.error
        return self.documents


def test_answer_includes_sources_with_timestamps(fake_llm, store_options):
    fake_llm.reply = "Five hundred dollars."
    chain = build_rag_chain(MEETING_A, **store_options)

    answer = ask_question(chain, "What is the budget?")

    assert answer.answer == "Five hundred dollars."
    assert len(answer.sources) == 1  # both segments fit in one chunk
    source = answer.sources[0]
    assert source.chunk_id == f"{compute_meeting_id(MEETING_A)}-00000"
    assert source.time_range == "0:00-0:20"
    assert "budget" in source.text


def test_context_sent_to_llm_has_time_ranges_and_question(fake_llm, store_options):
    chain = build_rag_chain(MEETING_A, **store_options)
    chain.ask("Who owns the rollout?")

    system_prompt, human_prompt = [content for _, content in fake_llm.calls[0]]
    assert "[0:00-0:20] Alpha: the budget" in system_prompt
    assert human_prompt == "Who owns the rollout?"


def test_questions_never_see_another_meetings_transcript(fake_llm, store_options):
    chain_a = build_rag_chain(MEETING_A, **store_options)
    chain_b = build_rag_chain(MEETING_B, **store_options)

    answer_a = chain_a.ask("Where is the offsite?")
    answer_b = chain_b.ask("What is the budget?")

    assert "Lisbon" not in fake_llm.calls[0][0][1] and "Beta" not in fake_llm.calls[0][0][1]
    assert "Alpha" not in fake_llm.calls[1][0][1]
    assert all("Beta" not in source.text for source in answer_a.sources)
    assert all("Alpha" not in source.text for source in answer_b.sources)


def test_load_rag_chain_answers_from_saved_index(fake_llm, store_options):
    """Regression: load_rag_chain used to crash calling get_retriever() with no arguments."""
    meeting_id = compute_meeting_id(MEETING_A)
    build_rag_chain(MEETING_A, meeting_id, **store_options)

    chain = load_rag_chain(meeting_id, **store_options)

    assert chain.ask("Who owns the rollout?").sources


def test_load_rag_chain_for_unknown_meeting(fake_llm, store_options):
    with pytest.raises(VectorStoreError):
        load_rag_chain("unknown", **store_options)


def test_no_retrieved_documents_returns_not_found_without_calling_the_llm():
    llm = FakeLLM()
    chain = RagChain(StaticRetriever(documents=[]), llm.runnable())

    answer = chain.ask("Anything?")

    assert answer.answer == NOT_FOUND_ANSWER
    assert answer.sources == []
    assert llm.calls == []


@pytest.mark.parametrize("question", ["", "   "])
def test_blank_question_is_rejected(fake_llm, question):
    chain = RagChain(StaticRetriever(documents=[]), fake_llm.runnable())
    with pytest.raises(InvalidInputError, match="question"):
        chain.ask(question)


def test_retrieval_failure_is_wrapped(fake_llm):
    chain = RagChain(StaticRetriever(error=ChromaError("index corrupted")), fake_llm.runnable())
    with pytest.raises(VectorStoreError, match="index corrupted"):
        chain.ask("Question?")


def test_llm_failure_is_wrapped():
    request = httpx.Request("POST", "https://api.mistral.ai")

    def fail(_):
        raise httpx.HTTPStatusError("x", request=request, response=httpx.Response(429, request=request))

    from langchain_core.runnables import RunnableLambda

    document = Document(page_content="text", metadata={"chunk_id": "c", "start_seconds": 0, "end_seconds": 1})
    chain = RagChain(StaticRetriever(documents=[document]), RunnableLambda(fail))
    with pytest.raises(LLMError, match="rate limit"):
        chain.ask("Question?")


def test_sources_are_ordered_chronologically():
    late = Document(page_content="late", metadata={"chunk_id": "2", "start_seconds": 90, "end_seconds": 100})
    early = Document(page_content="early", metadata={"chunk_id": "1", "start_seconds": 5, "end_seconds": 15})
    llm = FakeLLM()

    answer = RagChain(StaticRetriever(documents=[late, early]), llm.runnable()).ask("When?")

    assert [source.text for source in answer.sources] == ["early", "late"]
    assert llm.calls[0][0][1].index("early") < llm.calls[0][0][1].index("late")


def test_format_context_and_source_labels():
    sources = [SourceChunk("c1", "hello", 3661, 3700)]
    assert sources[0].time_range == "1:01:01-1:01:40"
    assert format_context(sources) == "[1:01:01-1:01:40] hello"
