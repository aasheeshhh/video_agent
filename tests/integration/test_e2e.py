import os

import pytest

pytestmark = pytest.mark.e2e


@pytest.mark.skipif(not os.getenv("E2E_YOUTUBE_URL"), reason="set E2E_YOUTUBE_URL to run")
def test_real_video():
    from core.llm.factory import LLMFactory
    from core.pipeline import run_pipeline

    llm = LLMFactory.create(os.getenv("E2E_PROVIDER", "ollama"))
    result = run_pipeline(os.environ["E2E_YOUTUBE_URL"], whisper_model="tiny", llm=llm)
    assert result.transcript.segments and result.summary
