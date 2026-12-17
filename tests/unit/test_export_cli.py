import json

import pytest

import main
from conftest import ANALYSIS
from core.export import to_json, to_markdown, to_transcript_text
from core.llm.schemas import Analysis
from core.pipeline import MeetingResult


@pytest.fixture
def result(transcript):
    analysis = Analysis.model_validate(ANALYSIS)
    return MeetingResult(
        "id", "Title", transcript, analysis.summary_markdown(), analysis.action_items_markdown(),
        analysis.decisions_markdown(), analysis.questions_markdown(), None,
        analysis=analysis, provider="groq", model="m",
    )


def test_exports(result):
    data = json.loads(to_json(result))
    assert data["provider"] == "groq" and data["analysis"]["key_decisions"] == ["Ship Friday"]
    assert "Asha" in to_markdown(result)
    assert to_transcript_text(result).startswith("[0:00]")


def test_cli_passes_selection_to_pipeline(monkeypatch, tmp_path, result):
    seen = {}

    def fake_run(source, language, **options):
        seen.update(options)
        return result

    monkeypatch.setattr(main, "run_pipeline", fake_run)
    code = main.main(["a.mp3", "--language", "english", "--provider", "ollama",
                      "--model", "llama3.2:3b", "--no-chat", "--export-dir", str(tmp_path)])
    assert code == 0
    assert (seen["llm"].name, seen["llm"].model) == ("ollama", "llama3.2:3b")
    assert (tmp_path / "report.json").exists()


def test_cli_missing_key(capsys):
    assert main.main(["a.mp3", "--language", "english", "--provider", "gemini"]) == 1
    assert "GEMINI_API_KEY" in capsys.readouterr().err
