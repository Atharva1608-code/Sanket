"""Home page matching the Stitch soft-dark welcome layout."""

import streamlit as st

from ui import navigate_to


def render_home() -> None:
    """Render the Sanket Home landing page."""
    st.markdown(
        '<h1 style="font-size:52px; margin-bottom:8px;">Sign in. Words out.</h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p style="font-size:18px; color:#C0C6DA; max-width:720px; margin-bottom:28px;">'
        "A friendly helper for everyday conversations in American Sign Language—"
        "show a sign to read or hear it, or type a message to see it signed back."
        "</p>",
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        st.markdown(
            '<div class="sanket-card">'
            '<div class="sanket-icon-badge sanket-icon-teal">📹</div>'
            '<div class="sanket-card-title">Sign to Text</div>'
            '<div class="sanket-card-body">Sign in front of your camera and read or hear what you said.</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        if st.button("Open camera →", key="home_open_cam", use_container_width=True, type="primary"):
            navigate_to("Sign to Text")

    with col2:
        st.markdown(
            '<div class="sanket-card">'
            '<div class="sanket-icon-badge sanket-icon-amber">💬</div>'
            '<div class="sanket-card-title">Text to Sign</div>'
            '<div class="sanket-card-body">Type a message and see it signed back, word or letter.</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        if st.button("Type a message →", key="home_open_t2s", use_container_width=True):
            navigate_to("Text to Sign")

    with col3:
        st.markdown(
            '<div class="sanket-card">'
            '<div class="sanket-icon-badge sanket-icon-teal">👋</div>'
            '<div class="sanket-card-title">Team Intro</div>'
            '<div class="sanket-card-body">Watch Sanket introduce our team, step by step.</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        if st.button("Meet the team →", key="home_open_intro", use_container_width=True):
            navigate_to("Team Intro")

    st.markdown(
        '<div class="sanket-steps">'
        '<div class="sanket-step-item"><span class="sanket-step-num">1</span>'
        "<span>Show your hand to the camera.</span></div>"
        '<div class="sanket-step-item"><span class="sanket-step-num">2</span>'
        "<span>Sanket reads your sign.</span></div>"
        '<div class="sanket-step-item"><span class="sanket-step-num">3</span>'
        "<span>Read it or hear it.</span></div>"
        "</div>",
        unsafe_allow_html=True,
    )

    if st.button("New here? Read the quick tips", key="home_quick_tips"):
        navigate_to("Help & About")
