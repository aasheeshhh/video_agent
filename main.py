"""Command-line interface: process a recording, print insights, then chat about it."""

import argparse
import logging
import sys

from core.config import DEFAULT_CHUNK_MINUTES, LANGUAGES, WHISPER_MODELS
from core.errors import VideoAgentError
from core.pipeline import MeetingResult, run_pipeline
from core.rag_engine import ask_question

SEPARATOR = "=" * 60


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize a video/audio recording and chat with it.")
    parser.add_argument("source", nargs="?", help="YouTube URL or path to a local audio/video file")
    parser.add_argument("--language", choices=LANGUAGES, help="english (Whisper) or hinglish (Sarvam)")
    parser.add_argument("--whisper-model", choices=WHISPER_MODELS, help="Whisper model size (default: WHISPER_MODEL or base)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), help="Whisper device (default: auto)")
    parser.add_argument(
        "--chunk-minutes", type=float, help=f"Audio chunk length in minutes (default: {DEFAULT_CHUNK_MINUTES:g})"
    )
    return parser.parse_args(argv)


def print_results(result: MeetingResult) -> None:
    print(f"\n{SEPARATOR}")
    print(f"Title: {result.title}")
    print(f"\nSummary:\n{result.summary}")
    print(f"\nAction Items:\n{result.action_items}")
    print(f"\nKey Decisions:\n{result.key_decisions}")
    print(f"\nOpen Questions:\n{result.open_questions}")
    print(SEPARATOR)


def chat_loop(result: MeetingResult) -> None:
    print("\nChat with your meeting (type 'exit' to quit)\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            return
        if not question:
            continue
        try:
            answer = ask_question(result.rag_chain, question)
        except VideoAgentError as error:
            print(f"\nError: {error}\n")
            continue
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
        result = run_pipeline(
            source,
            language,
            whisper_model=args.whisper_model,
            chunk_minutes=args.chunk_minutes,
            device=args.device,
        )
    except VideoAgentError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print_results(result)
    chat_loop(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
