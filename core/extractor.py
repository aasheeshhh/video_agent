"""Extraction of action items, key decisions, and open questions."""

from core.llm import map_reduce

_PORTION_NOTE = "\n\nThis is only one portion of a longer meeting; extract only what appears in it."
_MERGE_NOTE = (
    "\n\nThe input may be lists already extracted from consecutive sections of the same meeting. "
    "Merge them into one list, remove duplicates, and ignore sections that report nothing found."
)

_ACTION_ITEMS_PROMPT = (
    "You are an expert meeting analyst. From the meeting transcript, extract all action items. "
    "For each provide:\n"
    "- Task description\n"
    "- Owner (who is responsible)\n"
    "- Deadline (if mentioned, else write 'Not specified')\n\n"
    "Format as a numbered list. If none found say 'No action items found.'"
)

_DECISIONS_PROMPT = (
    "You are an expert meeting analyst. From the meeting transcript, extract all key decisions made. "
    "Format as a numbered list. If none found say 'No key decisions found.'"
)

_QUESTIONS_PROMPT = (
    "You are an expert meeting analyst. From the meeting transcript, extract all unresolved questions "
    "or topics needing follow-up. Format as a numbered list. If none found say 'No open questions found.'"
)


def _extract(prompt: str, transcript: str) -> str:
    return map_reduce(
        transcript,
        partial_prompt=prompt + _PORTION_NOTE,
        final_prompt=prompt + _MERGE_NOTE,
        temperature=0.2,
    )


def extract_action_items(transcript: str) -> str:
    return _extract(_ACTION_ITEMS_PROMPT, transcript)


def extract_key_decisions(transcript: str) -> str:
    return _extract(_DECISIONS_PROMPT, transcript)


def extract_questions(transcript: str) -> str:
    return _extract(_QUESTIONS_PROMPT, transcript)
