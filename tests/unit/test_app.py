"""UI smoke tests using Streamlit's headless AppTest runner."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from core import pipeline
from core.errors import InvalidInputError
from core.pipeline import MeetingResult
from core.rag_engine import RagAnswer, SourceChunk
from tests.conftest import make_transcript

APP_PATH = str(Path(__file__).resolve().parents[2] / "app.py")


class _Chain:
    def ask(self, question):
        return RagAnswer("Friday.", [SourceChunk("c1", "ship it Friday", 10, 20)])


@pytest.fixture
def fake_result() -> MeetingResult:
    return MeetingResult(
        "id", "Launch Planning", make_transcript("Hello team.", "Ship it Friday."),
        "## Overview\nA planning meeting.", "1. Send report", "1. Ship Friday", "1. Who QA's?", _Chain(),
    )


def _app() -> AppTest:
    return AppTest.from_file(APP_PATH, default_timeout=30).run()


def test_app_starts_without_errors(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "key")
    app = _app()
    assert not app.exception
    assert [t.value for t in app.title] == ["Video Agent"]
    assert app.button[0].label == "Process"


def test_missing_api_key_is_shown_in_sidebar():
    app = _app()
    assert any("MISTRAL_API_KEY" in error.value for error in app.sidebar.error)


def test_empty_url_shows_a_warning_instead_of_running(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "key")
    monkeypatch.setattr(pipeline, "run_pipeline", lambda *a, **k: pytest.fail("pipeline must not run"))
    app = _app()
    app.button[0].click().run()
    assert any("URL" in warning.value for warning in app.warning)


def test_processing_shows_results(monkeypatch, fake_result):
    monkeypatch.setenv("MISTRAL_API_KEY", "key")
    calls = {}

    def fake_run(source, progress=None, **options):
        calls.update(source=source, **options)
        progress(0.5, "halfway")
        return fake_result

    monkeypatch.setattr(pipeline, "run_pipeline", fake_run)
    app = _app()
    app.text_input[0].set_value("https://youtu.be/abc")
    app.button[0].click().run()

    assert not app.exception and not app.error
    assert calls["source"] == "https://youtu.be/abc"
    assert calls["language"] == "english"
    assert "Launch Planning" in [h.value for h in app.header]
    assert any("A planning meeting." in m.value for m in app.markdown)


def test_user_facing_errors_are_displayed_without_traceback(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "key")

    def fail(*args, **kwargs):
        raise InvalidInputError("'oops' is not a valid http(s) URL.")

    monkeypatch.setattr(pipeline, "run_pipeline", fail)
    app = _app()
    app.text_input[0].set_value("oops")
    app.button[0].click().run()

    assert not app.exception
    assert [e.value for e in app.error] == ["'oops' is not a valid http(s) URL."]
