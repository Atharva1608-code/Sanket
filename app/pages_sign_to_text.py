"""Sign to Text page shell (full live engines added in M2 and M4)."""

import streamlit as st


def render_sign_to_text() -> None:
    """Render the Sign to Text page with Letters and Words tabs."""
    st.markdown(
        '<h1 style="font-size:38px; margin-bottom:4px;">Sign to Text</h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p style="font-size:17px; color:#C0C6DA; margin-bottom:18px;">'
        "Show your hand in front of your camera and read or hear what you signed."
        "</p>",
        unsafe_allow_html=True,
    )

    tab_letters, tab_words = st.tabs(["Letters", "Words"])
    with tab_letters:
        st.markdown(
            '<div class="sanket-card">'
            '<div class="sanket-card-title">Letters camera view</div>'
            '<div class="sanket-card-body">'
            "The live letter reader will be connected here in the next step (M2). "
            "Until then, you can still explore Home and Help &amp; About."
            "</div></div>",
            unsafe_allow_html=True,
        )
    with tab_words:
        st.markdown(
            '<div class="sanket-card">'
            '<div class="sanket-card-title">Whole words camera view</div>'
            '<div class="sanket-card-body">'
            "The 13-word phrase reader will be connected here in step M4."
            "</div></div>",
            unsafe_allow_html=True,
        )
