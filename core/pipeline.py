"""End-to-end pipeline: audio -> transcript -> insights -> searchable index.

Shared by the CLI (`main.py`) and the Streamlit app (`app.py`).
"""

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path

from core.config import get_settings
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.llm import require_mistral_key
from core.models import ProgressCallback, Transcript
from core.rag_engine import RagChain, build_rag_chain
from core.summarizer import generate_title, summarize
from core.transcriber import transcribe_all, validate_language
from core.vector_store import compute_meeting_id
from utils.audio_processor import process_input

logger = logging.getLogger(__name__)


@dataclass
class MeetingResult:
    """Everything produced for one processed recording."""

    meeting_id: str
    title: str
    transcript: Transcript
    summary: str
    action_items: str
    key_decisions: str
    open_questions: str
    rag_chain: RagChain


def run_pipeline(
    source: str,
    language: str = "english",
    whisper_model: str | None = None,
    chunk_minutes: float | None = None,
    device: str | None = None,
    progress: ProgressCallback | None = None,
) -> MeetingResult:
    """Process a YouTube URL or local media file.

    Args:
        source: YouTube URL or path to an audio/video file.
        language: "english" (local Whisper) or "hinglish" (Sarvam AI).
        whisper_model: Whisper model size; defaults to the WHISPER_MODEL setting.
        chunk_minutes: Audio chunk length; defaults to the CHUNK_MINUTES setting.
        device: "auto", "cpu" or "cuda"; defaults to the WHISPER_DEVICE setting.
        progress: Optional callback receiving (fraction, message).

    Raises:
        VideoAgentError: for any expected failure; its message is safe to show to users.
    """
    def report(fraction: float, message: str) -> None:
        logger.info(message)
        if progress:
            progress(fraction, message)

    language = validate_language(language)
    require_mistral_key()  # fail before spending minutes on transcription
    chunk_minutes = chunk_minutes if chunk_minutes is not None else get_settings().chunk_minutes

    # Temporary audio is deleted when this block exits, even on failure.
    with tempfile.TemporaryDirectory(prefix="video_agent_") as work_dir:
        report(0.02, "Preparing audio")
        chunks = process_input(source, Path(work_dir), chunk_minutes)

        transcript = transcribe_all(
            chunks,
            language=language,
            model_name=whisper_model,
            device=device,
            progress=lambda fraction, message: report(0.10 + 0.50 * fraction, message),
        )

    text = transcript.text
    report(0.62, "Generating title")
    title = generate_title(text)
    report(0.68, "Summarizing")
    summary = summarize(text)
    report(0.78, "Extracting action items")
    action_items = extract_action_items(text)
    report(0.84, "Extracting key decisions")
    key_decisions = extract_key_decisions(text)
    report(0.90, "Extracting open questions")
    open_questions = extract_questions(text)
    report(0.95, "Indexing transcript for Q&A")
    meeting_id = compute_meeting_id(transcript)
    rag_chain = build_rag_chain(transcript, meeting_id)
    report(1.0, "Done")

    return MeetingResult(
        meeting_id=meeting_id,
        title=title,
        transcript=transcript,
        summary=summary,
        action_items=action_items,
        key_decisions=key_decisions,
        open_questions=open_questions,
        rag_chain=rag_chain,
    )
