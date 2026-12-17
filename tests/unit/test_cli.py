import pytest

import main
from core.errors import InvalidInputError, LLMError
from core.rag_engine import RagAnswer, SourceChunk
from tests.conftest import make_transcript
from core.pipeline import MeetingResult


class _Chain:
    def __init__(self, error=None):
        self.error = error

    def ask(self, question):
        if self.error:
            raise self.error
        return RagAnswer("It is Friday.", [SourceChunk("c1", "ship it Friday", 10, 20)])


def _result(chain) -> MeetingResult:
    return MeetingResult("id", "My Title", make_transcript("hi"), "My summary", "Actions", "Decisions", "Questions", chain)


def test_cli_prints_results_and_answers_questions(monkeypatch, capsys):
    monkeypatch.setattr(main, "run_pipeline", lambda *args, **kwargs: _result(_Chain()))
    answers = iter(["when do we ship?", "", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    exit_code = main.main(["talk.mp4", "--language", "english"])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "Title: My Title" in output and "My summary" in output
    assert "Assistant: It is Friday." in output
    assert "[0:10-0:20] ship it Friday" in output


def test_cli_passes_options_to_the_pipeline(monkeypatch):
    received = {}

    def fake_run(source, language, **options):
        received.update(source=source, language=language, **options)
        return _result(_Chain())

    monkeypatch.setattr(main, "run_pipeline", fake_run)
    monkeypatch.setattr("builtins.input", lambda prompt="": "exit")

    main.main(["talk.mp4", "--language", "hinglish", "--whisper-model", "tiny", "--device", "cpu", "--chunk-minutes", "2"])

    assert received == {
        "source": "talk.mp4", "language": "hinglish", "whisper_model": "tiny", "chunk_minutes": 2.0, "device": "cpu",
    }


def test_cli_prints_friendly_error_and_fails(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise InvalidInputError("File not found: nope.mp3")

    monkeypatch.setattr(main, "run_pipeline", fail)

    assert main.main(["nope.mp3", "--language", "english"]) == 1
    captured = capsys.readouterr()
    assert "Error: File not found: nope.mp3" in captured.err
    assert "Traceback" not in captured.err


def test_cli_chat_survives_an_answer_failure(monkeypatch, capsys):
    monkeypatch.setattr(main, "run_pipeline", lambda *args, **kwargs: _result(_Chain(LLMError("Mistral is down"))))
    answers = iter(["question", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    assert main.main(["talk.mp4", "--language", "english"]) == 0
    assert "Error: Mistral is down" in capsys.readouterr().out


def test_cli_rejects_unknown_whisper_model():
    with pytest.raises(SystemExit):
        main.parse_args(["talk.mp4", "--whisper-model", "gigantic"])
