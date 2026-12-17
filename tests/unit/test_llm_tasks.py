import httpx
import pytest
from langchain_core.runnables import RunnableLambda

from core import llm as llm_module
from core.errors import ConfigurationError, InvalidInputError, LLMError
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.llm import call_llm, get_llm, map_reduce, split_text
from core.summarizer import generate_title, summarize

LONG_TRANSCRIPT = " ".join(f"Sentence number {i} about the quarterly roadmap." for i in range(120))  # ~6 KB


def _http_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://api.mistral.ai")
    return httpx.HTTPStatusError("error", request=request, response=httpx.Response(status, request=request))


# ------------------------------- get_llm / call_llm ------------------------- #
def test_get_llm_requires_api_key():
    with pytest.raises(ConfigurationError, match="MISTRAL_API_KEY"):
        get_llm()


def test_get_llm_builds_model_from_settings(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "key")
    monkeypatch.setenv("MISTRAL_MODEL", "mistral-large-latest")
    model = get_llm(temperature=0.1)
    assert model.model == "mistral-large-latest"
    assert model.temperature == 0.1


@pytest.mark.parametrize("status,message", [(401, "API key"), (402, "billing"), (429, "rate limit"), (500, "HTTP 500")])
def test_http_status_errors_become_llm_errors(status, message):
    def fail(_):
        raise _http_error(status)

    with pytest.raises(LLMError, match=message):
        call_llm(RunnableLambda(fail), "x")


def test_network_errors_become_llm_errors():
    def fail(_):
        raise httpx.ConnectError("down")

    with pytest.raises(LLMError, match="Could not reach"):
        call_llm(RunnableLambda(fail), "x")


def test_unexpected_errors_are_not_swallowed():
    def fail(_):
        raise KeyError("bug")

    with pytest.raises(KeyError):
        call_llm(RunnableLambda(fail), "x")


# --------------------------------- map_reduce ------------------------------- #
def test_empty_text_is_rejected(fake_llm):
    with pytest.raises(InvalidInputError, match="empty"):
        map_reduce("   ", "partial", "final")
    assert fake_llm.calls == []


def test_short_text_uses_a_single_call_with_the_final_prompt(fake_llm):
    fake_llm.reply = "the answer"
    assert map_reduce("short text", "PARTIAL", "FINAL") == "the answer"
    assert len(fake_llm.calls) == 1
    assert fake_llm.calls[0][0] == ("system", "FINAL")
    assert fake_llm.calls[0][1] == ("human", "short text")


def test_long_text_is_mapped_then_reduced(monkeypatch, fake_llm):
    monkeypatch.setenv("LLM_CHUNK_CHARS", "2000")
    fake_llm.reply = lambda call: "final" if call[0][1] == "FINAL" else "part"
    chunk_count = len(split_text(LONG_TRANSCRIPT, 2000))
    assert chunk_count > 1

    assert map_reduce(LONG_TRANSCRIPT, "PARTIAL", "FINAL") == "final"

    system_prompts = [call[0][1] for call in fake_llm.calls]
    assert system_prompts == ["PARTIAL"] * chunk_count + ["FINAL"]


def test_oversized_partial_results_are_reduced_again(monkeypatch, fake_llm):
    monkeypatch.setenv("LLM_CHUNK_CHARS", "1000")
    # First-round partials stay long enough to need a second round; later ones are tiny.
    replies = iter(["x" * 600] * 20)

    def reply(call):
        if call[0][1] == "FINAL":
            return "final"
        return next(replies, "tiny")

    fake_llm.reply = reply
    assert map_reduce(LONG_TRANSCRIPT, "PARTIAL", "FINAL") == "final"
    partial_calls = [call for call in fake_llm.calls if call[0][1] == "PARTIAL"]
    first_round = len(split_text(LONG_TRANSCRIPT, 1000))
    assert len(partial_calls) > first_round  # a second reduction round happened
    assert [call[0][1] for call in fake_llm.calls].count("FINAL") == 1


# --------------------------------- summarizer ------------------------------- #
def test_summarize_returns_llm_output(fake_llm):
    fake_llm.reply = "## Overview\nA meeting."
    assert summarize("Alice and Bob discussed the launch.") == "## Overview\nA meeting."
    assert "Key Points" in fake_llm.calls[0][0][1]


def test_summarize_rejects_empty_transcript(fake_llm):
    with pytest.raises(InvalidInputError):
        summarize("")


def test_summarize_long_transcript_covers_every_section(monkeypatch, fake_llm):
    monkeypatch.setenv("LLM_CHUNK_CHARS", "2000")
    summarize(LONG_TRANSCRIPT)
    mapped = "".join(content for call in fake_llm.calls for kind, content in call if kind == "human")
    assert "Sentence number 0 " in mapped and "Sentence number 119 " in mapped


def test_generate_title_cleans_the_reply(fake_llm):
    fake_llm.reply = '"**Quarterly Planning Meeting**"\nextra line'
    assert generate_title("some transcript") == "Quarterly Planning Meeting"


def test_generate_title_only_sends_the_beginning(fake_llm):
    generate_title("a" * 10_000)
    assert len(fake_llm.calls[0][1][1]) == 2000


def test_generate_title_rejects_empty_transcript(fake_llm):
    with pytest.raises(InvalidInputError):
        generate_title("  ")


# ---------------------------------- extractor ------------------------------- #
@pytest.mark.parametrize("function,expected_phrase", [
    (extract_action_items, "action items"),
    (extract_key_decisions, "key decisions"),
    (extract_questions, "unresolved questions"),
])
def test_extractors_use_their_own_prompt(fake_llm, function, expected_phrase):
    fake_llm.reply = "1. something"
    assert function("Alice will send the report by Friday.") == "1. something"
    assert expected_phrase in fake_llm.calls[0][0][1]


def test_extractors_reject_empty_transcripts(fake_llm):
    for function in (extract_action_items, extract_key_decisions, extract_questions):
        with pytest.raises(InvalidInputError):
            function("")


def test_extractor_merges_results_from_long_transcripts(monkeypatch, fake_llm):
    monkeypatch.setenv("LLM_CHUNK_CHARS", "2000")
    extract_action_items(LONG_TRANSCRIPT)
    system_prompts = [call[0][1] for call in fake_llm.calls]
    assert "only one portion" in system_prompts[0]
    assert "remove duplicates" in system_prompts[-1]


def test_api_failure_surfaces_as_llm_error(monkeypatch):
    def failing_llm(temperature=0.3):
        return RunnableLambda(lambda _: (_ for _ in ()).throw(_http_error(500)))

    monkeypatch.setattr(llm_module, "get_llm", failing_llm)
    with pytest.raises(LLMError):
        summarize("Some transcript text.")
