"""Meeting summary and title generation."""

from core.errors import InvalidInputError
from core.llm import map_reduce, run_prompt

TITLE_SOURCE_CHARS = 2000

_PARTIAL_PROMPT = (
    "Summarize this portion of a meeting transcript concisely. Keep names, figures, dates, "
    "decisions and commitments. Do not add information that is not in the text."
)

_FINAL_PROMPT = (
    "You are an expert meeting summarizer. Summarize the meeting in Markdown with exactly two sections:\n"
    "## Overview\n"
    "Two to three sentences on what the meeting was about and its outcome.\n"
    "## Key Points\n"
    "A bullet list of the most important topics, facts, figures and outcomes.\n\n"
    "The input is either the full transcript or partial summaries of consecutive sections of "
    "the same meeting; merge overlapping points. Do not add information that is not in the input."
)

_TITLE_PROMPT = (
    "Based on the meeting transcript, generate a short professional meeting title "
    "(max 8 words). Only return the title, nothing else."
)


def summarize(transcript: str) -> str:
    """Return a structured Markdown summary of a transcript of any length."""
    return map_reduce(transcript, _PARTIAL_PROMPT, _FINAL_PROMPT)


def generate_title(transcript: str) -> str:
    """Return a short title based on the beginning of the transcript."""
    if not transcript.strip():
        raise InvalidInputError("The transcript is empty.")
    title = run_prompt(_TITLE_PROMPT, transcript[:TITLE_SOURCE_CHARS])
    first_line = title.splitlines()[0] if title else ""
    return first_line.strip().strip("\"'*#").strip()
