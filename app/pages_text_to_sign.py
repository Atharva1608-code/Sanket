"""Text to Sign page shell (asset rendering connected in M3)."""

import streamlit as st


def render_text_to_sign() -> None:
    """Render the Text to Sign page placeholder."""
    st.markdown(
        '<h1 style="font-size:38px; margin-bottom:4px;">Type a message and see it signed.</h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p style="font-size:17px; color:#C0C6DA; margin-bottom:18px;">'
        "Words Sanket doesn't know yet will be spelled letter by letter."
        "</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sanket-card">'
        '<div class="sanket-card-title">Sign playback is coming in M3</div>'
        '<div class="sanket-card-body">'
        "Once the sign animations are generated from stored landmarks, you can type any message here and play it back."
        "</div></div>",
        unsafe_allow_html=True,
    )
