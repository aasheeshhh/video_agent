"""Command-line interface: process a recording, print insights, then chat about it."""

import argparse
import logging
import sys
from pathlib import Path

from core.config import DEFAULT_CHUNK_MINUTES, LANGUAGES, WHISPER_MODELS
from core.errors import VideoAgentError
from core.export import to_json, to_markdown, to_transcript_text
from core.llm.factory import PROVIDERS, LLMFactory
from core.pipeline import MeetingResult, run_pipeline
from core.rag_engine import ask_question

SEPARATOR = "=" * 60


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize a video/audio recording and chat with it.")
    parser.add_argument("source", nargs="?", help="YouTube URL or path to a local audio/video file")
    parser.add_argument("--language", choices=LANGUAGES, help="english (Whisper) or hinglish (Sarvam)")
    parser.add_argument(
        "--whisper-model", choices=WHISPER_MODELS, help="Whisper model size (default: base)"
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), help="Whisper device (default: auto)")
    parser.add_argument(
        "--chunk-minutes", type=float, help=f"Audio chunk length in minutes (default: {DEFAULT_CHUNK_MINUTES:g})"
    )
    parser.add_argument("--provider", choices=tuple(PROVIDERS), help="default: DEFAULT_LLM_PROVIDER")
    parser.add_argument("--model", help="model ID; default depends on the provider")
    parser.add_argument("--ollama-url", help="default: OLLAMA_BASE_URL")
    parser.add_argument("--export-dir", type=Path, help="write report.md, report.json, transcript.txt here")
    parser.add_argument("--no-chat", action="store_true", help="exit after printing results")
    return parser.parse_args(argv)


def print_results(result: MeetingResult) -> None:
    print(f"\n{SEPARATOR}")
    print(f"Title: {result.title}")
    print(f"\nSummary:\n{result.summary}")
    print(f"\nAction Items:\n{result.action_items}")
    print(f"\nKey Decisions:\n{result.key_decisions}")
    print(f"\nOpen Questions:\n{result.open_questions}")
    print(SEPARATOR)


def export_results(result: MeetingResult, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, render in (
        ("report.md", to_markdown), ("report.json", to_json), ("transcript.txt", to_transcript_text)
    ):
        (directory / name).write_text(render(result), encoding="utf-8")
    print(f"Exports written to {directory}")


def chat_loop(result: MeetingResult) -> None:
    print("\nChat with your meeting (type 'exit' to quit)\n")
    history: list[tuple[str, str]] = []
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if question.lower() in {"exit", "quit", "q"}:
            return
        if not question:
            continue
        try:
            answer = ask_question(result.rag_chain, question, history)
        except VideoAgentError as error:
            print(f"\nError: {error}\n")
            continue
        history.append((question, answer.answer))
        print(f"\nAssistant: {answer.answer}")
        for source in answer.sources:
            print(f"  [{source.time_range}] {source.text[:100]}...")
        print()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)

    source = args.source or input("Enter YouTube URL or local file path: ").strip()
    language = args.language or input(f"Language ({'/'.join(LANGUAGES)}) [english]: ").strip() or "english"

    try:
        llm = LLMFactory.create(args.provider, args.model, base_url=args.ollama_url)
        result = run_pipeline(
            source,
            language,
            whisper_model=args.whisper_model,
            chunk_minutes=args.chunk_minutes,
            device=args.device,
            llm=llm,
        )
    except VideoAgentError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print_results(result)
    for warning in result.warnings:
        print(f"Warning: {warning}", file=sys.stderr)
    if args.export_dir:
        export_results(result, args.export_dir)
    if result.rag_chain and not args.no_chat:
        chat_loop(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
