"""Main-area pages."""

import re
import tempfile
from pathlib import Path

import streamlit as st

from core.config import LANGUAGES, WHISPER_DEVICES, WHISPER_MODELS, Settings
from core.errors import VideoAgentError
from core.export import to_json, to_markdown, to_transcript_text
from core.llm.base import BaseLLMProvider
from core.models import format_timestamp
from core.pipeline import MeetingResult, run_pipeline
from utils.audio_processor import SUPPORTED_EXTENSIONS

LANGUAGE_LABELS = {"english": "English (local Whisper)", "hinglish": "Hinglish (Sarvam AI)"}


def analyze_page(settings: Settings, llm: BaseLLMProvider | None) -> None:
    with st.container(border=True):
        st.subheader("Video input")
        kind = st.radio("Source", ("YouTube URL", "Upload file"), horizontal=True)
        url, upload = "", None
        if kind == "YouTube URL":
            url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
        else:
            types = sorted(e.lstrip(".") for e in SUPPORTED_EXTENSIONS)
            upload = st.file_uploader("Audio or video file", type=types)

    with st.container(border=True):
        st.subheader("Configuration")
        if llm:
            st.markdown(f"Analysis by **{llm.label}** using `{llm.model}`. Change this in the sidebar.")
        else:
            st.warning("Finish the LLM settings in the sidebar first.")
        language = st.radio("Language", LANGUAGES, format_func=LANGUAGE_LABELS.get, horizontal=True)
        left, right = st.columns(2)
        model = settings.whisper_model if settings.whisper_model in WHISPER_MODELS else "base"
        device = settings.whisper_device if settings.whisper_device in WHISPER_DEVICES else "auto"
        english = language == "english"
        model = left.selectbox(
            "Whisper model", WHISPER_MODELS, WHISPER_MODELS.index(model), disabled=not english
        )
        device = right.selectbox(
            "Device", WHISPER_DEVICES, WHISPER_DEVICES.index(device), disabled=not english
        )
        minutes = st.slider(
            "Audio chunk length (minutes)", 1, 60, int(min(max(settings.chunk_minutes, 1), 60))
        )

    if not st.button("Analyze recording", type="primary", disabled=llm is None):
        return
    if not (url.strip() or upload):
        st.warning("Add a YouTube URL or upload a file first.")
        return
    bar = st.progress(0.0, text="Starting")
    try:
        with tempfile.TemporaryDirectory(prefix="video_agent_upload_") as folder:
            source = url.strip()
            if upload:
                path = Path(folder) / f"upload{Path(upload.name).suffix.lower()}"
                path.write_bytes(upload.getbuffer())
                source = str(path)
            elif not source.lower().startswith(("http://", "https://")):
                st.error("Enter a full http(s) URL.")  # never read server-side paths from the web UI
                return
            result = run_pipeline(
                source,
                language,
                whisper_model=model,
                chunk_minutes=float(minutes),
                device=device,
                progress=lambda f, m: bar.progress(min(max(f, 0.0), 1.0), text=m),
                llm=llm,
            )
    except VideoAgentError as error:
        st.error(str(error))
    else:
        st.session_state.result = result
        st.session_state.chat = []
        st.success("Analysis complete. Open Results in the sidebar.")
    finally:
        bar.empty()


def results_page(result: MeetingResult) -> None:
    st.caption(f"Analyzed with {result.provider}, model {result.model}")
    for warning in result.warnings:
        st.warning(warning)
    with st.container(border=True):
        st.markdown(result.summary)
    columns = st.columns(3)
    for column, heading, body in zip(
        columns,
        ("Action items", "Key decisions", "Open questions"),
        (result.action_items, result.key_decisions, result.open_questions),
    ):
        with column.container(border=True):
            st.subheader(heading)
            st.markdown(body)


def transcript_page(result: MeetingResult) -> None:
    query = st.text_input("Search transcript", placeholder="Word or phrase").strip().lower()
    matches = [s for s in result.transcript.segments if query in s.text.lower()]
    if query:
        st.caption(f"{len(matches)} matching segment(s)")
    rows = [{"Time": format_timestamp(s.start), "Text": s.text} for s in matches]
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        height=520,
        column_config={"Time": st.column_config.TextColumn(width="small"),
                       "Text": st.column_config.TextColumn(width="large")},
    )


def chat_page(result: MeetingResult, llm: BaseLLMProvider | None) -> None:
    if result.rag_chain is None:
        st.warning("Q&A is unavailable for this recording. Analyze it again to rebuild the index.")
        return
    if llm is None:
        st.warning("Finish the LLM settings in the sidebar first.")
        return
    result.rag_chain.llm = llm  # answers always use the provider selected now
    st.caption(f"Answering with {llm.label}, model {llm.model}")
    history = st.session_state.setdefault("chat", [])
    for question, answer in history:
        _show_turn(question, answer)
    question = st.chat_input("Ask something about this recording")
    if not question:
        return
    try:
        with st.spinner("Searching the transcript"):
            answer = result.rag_chain.ask(question, [(q, a.answer) for q, a in history])
    except VideoAgentError as error:
        st.error(str(error))
        return
    history.append((question, answer))
    _show_turn(question, answer)


def _show_turn(question, answer) -> None:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        st.write(answer.answer)
        if answer.sources:
            with st.expander(f"Sources ({len(answer.sources)})"):
                for source in answer.sources:
                    st.markdown(f"**{source.time_range}**  {source.text}")


def export_page(result: MeetingResult) -> None:
    stem = re.sub(r"[^a-z0-9]+", "-", result.title.lower()).strip("-") or "meeting"
    for column, label, render, suffix, mime in zip(
        st.columns(3),
        ("Report (Markdown)", "Transcript (text)", "All data (JSON)"),
        (to_markdown, to_transcript_text, to_json),
        (".md", "-transcript.txt", ".json"),
        ("text/markdown", "text/plain", "application/json"),
    ):
        column.download_button(label, render(result), stem + suffix, mime, width="stretch")
