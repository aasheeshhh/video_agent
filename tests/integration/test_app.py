import pytest
from streamlit.testing.v1 import AppTest

from core.llm.providers import OllamaProvider

pytestmark = pytest.mark.integration


def test_app_renders_and_sidebar_selects_provider(monkeypatch):
    monkeypatch.setattr(OllamaProvider, "list_models", lambda self: ["llama3.2:3b"])
    app = AppTest.from_file("../../app.py", default_timeout=30).run()
    assert not app.exception

    app.sidebar.selectbox[0].set_value("ollama").run()
    assert not app.exception
    assert any("Ollama (Local)" in m.value and "llama3.2:3b" in m.value for m in app.markdown)

    for page in ("Results", "Transcript", "Ask your video", "Export"):
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception and app.info
