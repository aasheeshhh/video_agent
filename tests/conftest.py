import json

import pytest

from core.config import get_settings
from core.llm.base import BaseLLMProvider
from core.models import Segment, Transcript

ANALYSIS = {
    "overview": "The team planned a launch.",
    "key_points": ["Launch is Friday"],
    "action_items": [{"task": "Write notes", "owner": "Asha", "deadline": None}],
    "key_decisions": ["Ship Friday"],
    "open_questions": [],
}


class FakeProvider(BaseLLMProvider):
    name, label = "fake", "Fake"

    def __init__(self, replies=None, **options):
        super().__init__(options.pop("model", "fake-1"), **options)
        self.replies = list(replies or [])
        self.calls = []
        self.sleep = lambda seconds: None

    def _complete(self, system, user, json_mode):
        self.calls.append((system, user, json_mode))
        if self.replies:
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        return json.dumps(ANALYSIS) if json_mode else "Launch planning"

    def list_models(self):
        return [self.model]


@pytest.fixture(autouse=True)
def clean_env(request, monkeypatch):
    """Keep the developer's real keys and settings out of tests."""
    import os

    if request.node.get_closest_marker("e2e"):
        return
    get_settings()  # loads .env once so it cannot reappear later
    for name in list(os.environ):
        if name.endswith(("_API_KEY", "_MODEL")) or name.startswith(("OLLAMA_", "DEFAULT_", "LLM_")):
            monkeypatch.delenv(name)


@pytest.fixture
def transcript():
    return Transcript([Segment(0, 5, "We will ship on Friday."), Segment(5, 9, "Asha writes the notes.")])
