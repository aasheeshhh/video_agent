"""Streamlit interface for Video Agent.

All processing lives in `core.pipeline`; this module only collects input,
shows progress, and renders results.
"""

import re
import tempfile
from pathlib import Path

import streamlit as st

from core.config import LANGUAGES, WHISPER_DEVICES, WHISPER_MODELS, get_settings
from core.errors import VideoAgentError
from core.export import to_json, to_markdown, to_transcript_text
from core.models import format_timestamp
from core.pipeline import MeetingResult, run_pipeline
from core.rag_engine import RagAnswer
from utils.audio_processor import SUPPORTED_EXTENSIONS

# Approximate memory needs from the Whisper documentation.
MODEL_HINTS = {
    "tiny": "fastest, ~1 GB", "base": "fast, ~1 GB", "small": "balanced, ~2 GB",
    "medium": "accurate, ~5 GB", "large": "most accurate, ~10 GB", "turbo": "fast + accurate, ~6 GB",
}
LANGUAGE_LABELS = {"english": "English (local Whisper)", "hinglish": "Hinglish (Sarvam AI, translated to English)"}
SOURCE_URL, SOURCE_UPLOAD = "YouTube URL", "Upload file"
VIEWS = ("Summary", "Action items", "Transcript", "Ask questions", "Export")


def sidebar_settings() -> dict:
    """Render processing options and return them as `run_pipeline` keyword arguments."""
    settings = get_settings()
    st.sidebar.header("Settings")

    language = st.sidebar.radio("Language", LANGUAGES, format_func=LANGUAGE_LABELS.get)
    uses_whisper = language == "english"

    default_model = settings.whisper_model if settings.whisper_model in WHISPER_MODELS else "base"
    whisper_model = st.sidebar.selectbox(
        "Whisper model",
        WHISPER_MODELS,
        index=WHISPER_MODELS.index(default_model),
        format_func=lambda name: f"{name} ({MODEL_HINTS[name]})" if name in MODEL_HINTS else name,
        disabled=not uses_whisper,
        help="Smaller models are faster and need less memory; larger models are more accurate.",
    )
    device = st.sidebar.selectbox(
        "Device", WHISPER_DEVICES, index=WHISPER_DEVICES.index(settings.whisper_device)
        if settings.whisper_device in WHISPER_DEVICES else 0,
        disabled=not uses_whisper, help="'auto' uses the GPU when one is available.",
    )
    chunk_minutes = st.sidebar.number_input(
        "Audio chunk length (minutes)", min_value=1.0, max_value=60.0, value=min(max(settings.chunk_minutes, 1.0), 60.0),
        step=1.0, help="Long recordings are transcribed in chunks of this length.",
    )

    if not settings.mistral_api_key:
        st.sidebar.error("MISTRAL_API_KEY is not set. Add it to your .env file and restart the app.")
    if language == "hinglish" and not settings.sarvam_api_key:
        st.sidebar.error("SARVAM_API_KEY is not set. It is required for Hinglish.")

    return {"language": language, "whisper_model": whisper_model, "device": device, "chunk_minutes": chunk_minutes}


def process_source(source_kind: str, url: str, upload, options: dict) -> None:
    """Run the pipeline for the chosen source and store the result in the session."""
    if source_kind == SOURCE_URL and not url.strip():
        st.warning("Enter a YouTube URL first.")
        return
    if source_kind == SOURCE_UPLOAD and upload is None:
        st.warning("Upload an audio or video file first.")
        return

    progress_bar = st.progress(0.0, text="Starting")

    def update(fraction: float, message: str) -> None:
        progress_bar.progress(min(max(fraction, 0.0), 1.0), text=message)

    try:
        with tempfile.TemporaryDirectory(prefix="video_agent_upload_") as upload_dir:
            if source_kind == SOURCE_UPLOAD:
                source = Path(upload_dir) / f"upload{Path(upload.name).suffix.lower()}"
                source.write_bytes(upload.getbuffer())
            else:
                source = url.strip()
            st.session_state.result = run_pipeline(str(source), progress=update, **options)
        st.session_state.chat_history = []
    except VideoAgentError as error:
        st.session_state.pop("result", None)
        st.error(str(error))
    finally:
        progress_bar.empty()


def render_summary(result: MeetingResult) -> None:
    st.markdown(result.summary)


def render_insights(result: MeetingResult) -> None:
    for heading, body in (
        ("Action items", result.action_items),
        ("Key decisions", result.key_decisions),
        ("Open questions", result.open_questions),
    ):
        st.subheader(heading)
        st.markdown(body)


def render_transcript(result: MeetingResult) -> None:
    with st.container(height=520):
        for segment in result.transcript.segments:
            st.markdown(f"`{format_timestamp(segment.start)}` {segment.text}")


def render_sources(answer: RagAnswer) -> None:
    if not answer.sources:
        return
    with st.expander(f"Sources ({len(answer.sources)})"):
        for source in answer.sources:
            st.markdown(f"**{source.time_range}** - {source.text}")


def render_chat(result: MeetingResult) -> None:
    history = st.session_state.setdefault("chat_history", [])
    for question, answer in history:
        st.chat_message("user").write(question)
        with st.chat_message("assistant"):
            st.write(answer.answer)
            render_sources(answer)

    question = st.chat_input("Ask something about this recording")
    if not question:
        return
    st.chat_message("user").write(question)
    try:
        with st.spinner("Searching the transcript"):
            answer = result.rag_chain.ask(question)
    except VideoAgentError as error:
        st.error(str(error))
        return
    history.append((question, answer))
    with st.chat_message("assistant"):
        st.write(answer.answer)
        render_sources(answer)


def render_export(result: MeetingResult) -> None:
    stem = re.sub(r"[^a-z0-9]+", "-", result.title.lower()).strip("-") or "meeting"
    left, middle, right = st.columns(3)
    left.download_button("Full report (.md)", to_markdown(result), f"{stem}.md", "text/markdown", use_container_width=True)
    middle.download_button("Transcript (.txt)", to_transcript_text(result), f"{stem}-transcript.txt", "text/plain", use_container_width=True)
    right.download_button("All data (.json)", to_json(result), f"{stem}.json", "application/json", use_container_width=True)


RENDERERS = {
    "Summary": render_summary,
    "Action items": render_insights,
    "Transcript": render_transcript,
    "Ask questions": render_chat,
    "Export": render_export,
}


def main() -> None:
    st.set_page_config(page_title="Video Agent", page_icon=":movie_camera:", layout="wide")
    st.title("Video Agent")
    st.caption("Turn a YouTube video or recording into a transcript, summary, action items, and a Q&A chat.")

    options = sidebar_settings()

    source_kind = st.segmented_control("Source", (SOURCE_URL, SOURCE_UPLOAD), default=SOURCE_URL) or SOURCE_URL
    url, upload = "", None
    if source_kind == SOURCE_URL:
        url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
    else:
        extensions = sorted(extension.lstrip(".") for extension in SUPPORTED_EXTENSIONS)
        upload = st.file_uploader("Audio or video file", type=extensions)

    if st.button("Process", type="primary"):
        process_source(source_kind, url, upload, options)

    result: MeetingResult | None = st.session_state.get("result")
    if result is None:
        return

    st.divider()
    st.header(result.title)
    view = st.segmented_control("View", VIEWS, default=VIEWS[0], label_visibility="collapsed") or VIEWS[0]
    RENDERERS[view](result)


main()
