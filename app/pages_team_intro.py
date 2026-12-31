"""Team Intro page shell (full stepper and playback added in M5)."""

import streamlit as st


def render_team_intro() -> None:
    """Render the Team Intro page placeholder."""
    st.markdown(
        '<h1 style="font-size:38px; margin-bottom:4px;">Meet Sanket</h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p style="font-size:17px; color:#C0C6DA; margin-bottom:18px;">'
        "Follow along as Sanket signs our team introduction, step by step."
        "</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sanket-card">'
        '<div class="sanket-card-title">Guided introduction is coming in M5</div>'
        '<div class="sanket-card-body">'
        "Step-by-step animations and spoken playback for our Team 8 introduction will appear here."
        "</div></div>",
        unsafe_allow_html=True,
    )
