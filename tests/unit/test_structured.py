import json

import pytest

from conftest import ANALYSIS, FakeProvider
from core.errors import LLMResponseError


def test_fenced_json_is_parsed_and_cached():
    llm = FakeProvider([f"<think>x</think>```json\n{json.dumps(ANALYSIS)}\n```"])
    assert llm.extract_action_items("talk")[0].deadline == "Not specified"
    assert llm.extract_key_decisions("talk") == ["Ship Friday"]
    assert "Overview" in llm.summarize("talk")
    assert len(llm.calls) == 1


def test_one_repair_retry_then_error():
    assert FakeProvider(["oops", json.dumps(ANALYSIS)]).analyze("talk").overview
    with pytest.raises(LLMResponseError):
        FakeProvider(["oops", '{"overview": 1}']).analyze("talk")


def test_long_transcript_is_mapped_then_merged():
    llm = FakeProvider(chunk_chars=1000)
    llm.analyze("word " * 800)
    assert len(llm.calls) > 2
    assert llm.calls[-1][0].startswith("The input is a list")
