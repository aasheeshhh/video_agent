"""Streamlit entry point. Processing lives in `core`; presentation lives in `ui`."""

import logging

import streamlit as st

from ui import views
from ui.sidebar import PAGES, app_settings, llm_settings

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("video_agent")


def main() -> None:
    st.set_page_config(page_title="Video Agent", page_icon="🎬", layout="wide")
    st.sidebar.title("Video Agent")
    page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed")
    settings = app_settings()
    llm = llm_settings(settings)

    result = st.session_state.get("result")
    st.title(result.title if result and page != "Analyze" else page)
    try:
        if page == "Analyze":
            views.analyze_page(settings, llm)
        elif result is None:
            st.info("Nothing to show yet. Analyze a recording first.")
        elif page == "Results":
            views.results_page(result)
        elif page == "Transcript":
            views.transcript_page(result)
        elif page == "Ask your video":
            views.chat_page(result, llm)
        else:
            views.export_page(result)
    except Exception as error:  # last resort: no stack traces in the browser
        logger.error("Unexpected UI error: %s", type(error).__name__, exc_info=True)
        st.error("Something unexpected went wrong. Details are in the server log.")


main()
