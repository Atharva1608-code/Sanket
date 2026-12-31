"""Streamlit entry point for Sanket ("Sign in. Words out.")."""

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import streamlit as st

from pages_about import render_about
from pages_home import render_home
from pages_sign_to_text import render_sign_to_text
from pages_team_intro import render_team_intro
from pages_text_to_sign import render_text_to_sign
from runtime import get_camera_worker, stop_camera_worker
from sanket.config import DEFAULT_LETTER_MODEL_DIR, DEFAULT_WORD_MODEL_DIR, MEDIAPIPE_VERSION
from ui import NAV_PAGES, inject_theme


def main() -> None:
    """Configure page, render sidebar shell, and dispatch to the active page."""
    st.set_page_config(
        page_title="Sanket — Sign in. Words out.",
        page_icon="🤟",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()

    if "page" not in st.session_state or st.session_state["page"] not in NAV_PAGES:
        st.session_state["page"] = "Home"

    with st.sidebar:
        st.markdown(
            '<div class="sanket-brand">'
            '<div class="sanket-logo">🤟</div>'
            '<div>'
            '<div class="sanket-brand-title">Sanket</div>'
            '<div class="sanket-brand-sub">Sign in. Words out.</div>'
            "</div></div>",
            unsafe_allow_html=True,
        )

        current_index = NAV_PAGES.index(st.session_state["page"])
        selected = st.radio(
            "Navigation",
            options=NAV_PAGES,
            index=current_index,
            label_visibility="collapsed",
        )
        if selected != st.session_state["page"]:
            if selected != "Sign to Text":
                stop_camera_worker()
            st.session_state["page"] = selected
            st.rerun()

        st.markdown("---")
        worker = get_camera_worker()
        cam_active = worker.is_running
        st.session_state["camera_active"] = cam_active
        cam_text = "🟢 Camera is on" if cam_active else "📷 Camera is off"
        st.markdown(f'<div class="sanket-cam-status">{cam_text}</div>', unsafe_allow_html=True)

        st.markdown(
            '<div class="sanket-privacy">'
            "<b>🔒 Privacy first</b><br/>"
            "Your video is never saved. Everything stays on this computer."
            "</div>",
            unsafe_allow_html=True,
        )

        show_details = st.toggle("Show details", value=False, key="show_details")
        if show_details:
            st.caption(
                f"MediaPipe: `{MEDIAPIPE_VERSION}`  \n"
                f"Letter helper: `{DEFAULT_LETTER_MODEL_DIR.name}`  \n"
                f"Word helper: `{DEFAULT_WORD_MODEL_DIR.name}`"
            )

        st.markdown(
            '<div class="sanket-disclaimer">'
            "Sanket is an assistive prototype. It does not replace human interpreters."
            "</div>",
            unsafe_allow_html=True,
        )

    page = st.session_state["page"]
    if page == "Home":
        render_home()
    elif page == "Sign to Text":
        render_sign_to_text()
    elif page == "Text to Sign":
        render_text_to_sign()
    elif page == "Team Intro":
        render_team_intro()
    elif page == "Help & About":
        render_about()


if __name__ == "__main__":
    main()
