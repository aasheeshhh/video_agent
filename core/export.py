"""Export a processed meeting as Markdown, plain text, or JSON."""

import json
from dataclasses import asdict

from core.models import format_timestamp
from core.pipeline import MeetingResult


def to_markdown(result: MeetingResult) -> str:
    """A complete, human-readable report."""
    sections = [
        f"# {result.title}",
        f"## Summary\n\n{result.summary}",
        f"## Action Items\n\n{result.action_items}",
        f"## Key Decisions\n\n{result.key_decisions}",
        f"## Open Questions\n\n{result.open_questions}",
        f"## Transcript\n\n{result.transcript.to_timestamped_text()}",
    ]
    return "\n\n".join(sections) + "\n"


def to_json(result: MeetingResult) -> str:
    """Machine-readable export including per-segment timestamps."""
    payload = {
        "meeting_id": result.meeting_id,
        "title": result.title,
        "provider": result.provider,
        "model": result.model,
        "summary": result.summary,
        "action_items": result.action_items,
        "key_decisions": result.key_decisions,
        "open_questions": result.open_questions,
        "analysis": result.analysis.model_dump() if result.analysis else None,
        "transcript": [
            {**asdict(segment), "timestamp": format_timestamp(segment.start)}
            for segment in result.transcript.segments
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def to_transcript_text(result: MeetingResult) -> str:
    return result.transcript.to_timestamped_text() + "\n"
