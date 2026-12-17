"""End-to-end pipeline: audio -> transcript -> insights -> searchable index.

Shared by the CLI (`main.py`) and the Streamlit app (`app.py`).
"""

import logging
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from core.config import get_settings
from core.errors import VectorStoreError
from core.llm.base import BaseLLMProvider
from core.llm.factory import LLMFactory
from core.llm.schemas import Analysis
from core.models import ProgressCallback, Transcript
from core.rag_engine import RagChain, build_rag_chain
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
    rag_chain: RagChain | None
    analysis: Analysis | None = None
    provider: str = ""
    model: str = ""
    warnings: list[str] = field(default_factory=list)


def run_pipeline(
    source: str,
    language: str = "english",
    whisper_model: str | None = None,
    chunk_minutes: float | None = None,
    device: str | None = None,
    progress: ProgressCallback | None = None,
    llm: BaseLLMProvider | None = None,
) -> MeetingResult:
    """Process a YouTube URL or local media file.

    Args:
        source: YouTube URL or path to an audio/video file.
        language: "english" (local Whisper) or "hinglish" (Sarvam AI).
        whisper_model: Whisper model size; defaults to the WHISPER_MODEL setting.
        chunk_minutes: Audio chunk length; defaults to the CHUNK_MINUTES setting.
        device: "auto", "cpu" or "cuda"; defaults to the WHISPER_DEVICE setting.
        progress: Optional callback receiving (fraction, message).
        llm: Provider to use; defaults to the DEFAULT_LLM_PROVIDER setting.

    Raises:
        VideoAgentError: for any expected failure; its message is safe to show to users.
    """
    def report(fraction: float, message: str) -> None:
        logger.info(message)
        if progress:
            progress(fraction, message)

    language = validate_language(language)
    llm = llm or LLMFactory.create()  # fails early when a key is missing
    llm.check_connection()  # fail before spending minutes on transcription
    chunk_minutes = chunk_minutes if chunk_minutes is not None else get_settings().chunk_minutes

    # Temporary audio is deleted when this block exits, even on failure.
    with tempfile.TemporaryDirectory(prefix="video_agent_") as work_dir:
        report(0.02, "Preparing audio")
        chunks = process_input(
            source,
            Path(work_dir),
            chunk_minutes,
            progress=lambda fraction, message: report(0.02 + 0.08 * fraction, message),
        )

        transcript = transcribe_all(
            chunks,
            language=language,
            model_name=whisper_model,
            device=device,
            progress=lambda fraction, message: report(0.10 + 0.50 * fraction, message),
        )

    text = transcript.text
    report(0.62, f"Generating title with {llm.label}")
    title = llm.generate_title(text)
    report(0.68, "Analyzing transcript")
    analysis = llm.analyze(text)
    report(0.92, "Indexing transcript for Q&A")
    meeting_id = compute_meeting_id(transcript)
    warnings = []
    try:
        rag_chain = build_rag_chain(transcript, llm, meeting_id)
    except VectorStoreError as error:  # keep the finished analysis; say Q&A is off
        rag_chain = None
        warnings.append(f"Q&A is unavailable: {error}")
    report(1.0, "Done")

    return MeetingResult(
        meeting_id=meeting_id,
        title=title,
        transcript=transcript,
        summary=analysis.summary_markdown(),
        action_items=analysis.action_items_markdown(),
        key_decisions=analysis.decisions_markdown(),
        open_questions=analysis.questions_markdown(),
        rag_chain=rag_chain,
        analysis=analysis,
        provider=llm.name,
        model=llm.model,
        warnings=warnings,
    )
