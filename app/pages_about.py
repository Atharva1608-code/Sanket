"""Help & About page with tips, FAQ, limitations, and collapsible results."""

import streamlit as st

from sanket.config import load_vocab
from ui import load_metrics_summary, render_chip


def render_about() -> None:
    """Render the Help & About page."""
    st.markdown(
        '<h1 style="font-size:38px; margin-bottom:4px;">Help &amp; About</h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p style="font-size:17px; color:#C0C6DA; margin-bottom:24px;">'
        "Simple tips, answers to common questions, and what Sanket can and can't do."
        "</p>",
        unsafe_allow_html=True,
    )

    st.subheader("Tips for best results")
    tips = [
        ("☀️", "Face a light", "Sit facing a window or lamp so your hand is clearly lit."),
        ("↔️", "Arm's length", "Stay about an arm's length from your laptop camera."),
        ("🧱", "Plain wall", "A simple, uncluttered background helps Sanket see your hand."),
        ("✋", "One hand", "Keep one hand fully inside the camera frame at a time."),
        ("⏱️", "Hold steady", "Pause for about one second on each letter so it registers."),
    ]
    cols = st.columns(5, gap="small")
    for col, (icon, title, desc) in zip(cols, tips):
        with col:
            st.markdown(
                f'<div class="sanket-card-compact">'
                f'<div style="font-size:20px; margin-bottom:8px;">{icon}</div>'
                f'<div style="font-weight:600; font-size:15px; margin-bottom:4px;">{title}</div>'
                f'<div style="font-size:13.5px; color:#C0C6DA; line-height:1.4;">{desc}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown("")
    st.subheader("Common questions")
    with st.expander("Why doesn't it see my hand?", expanded=True):
        st.write(
            "Make sure your hand is fully inside the frame and not in shadow. "
            "Try moving slightly closer to a light or stepping back so your whole hand is visible."
        )
    with st.expander("Is my video saved?"):
        st.write(
            "No. Everything runs right on this computer. Your camera feed is never saved or uploaded anywhere."
        )
    with st.expander("Which words does Sanket know?"):
        try:
            words = sorted(load_vocab().keys())
        except Exception:
            words = [
                "ALWAYS", "BUILD", "FOREVER", "HELLO", "LOVE", "ME",
                "MY", "NAME", "PROJECT", "TEAM", "THANK_YOU", "WE", "YOU",
            ]
        chips = "".join(
            render_chip(w.replace("_", " ").title()) for w in words
        )
        st.markdown(chips, unsafe_allow_html=True)
    with st.expander("Why does it mix up some letters?"):
        st.write(
            "A few letters look very similar as closed fists (such as S, T, N, E, and A). "
            "Facing a light, keeping the thumb clearly visible, and pausing briefly between letters helps."
        )

    st.markdown("")
    st.subheader("What Sanket can and can't do")
    c1, c2, c3 = st.columns(3, gap="medium")
    limits = [
        ("Small vocabulary", "Works with spelled letters and 13 everyday words."),
        ("Needs good light", "Works best when your hand is well lit against a plain wall."),
        ("Helpful prototype", "Built for quick everyday chats, not to replace human interpreters."),
    ]
    for col, (title, body) in zip((c1, c2, c3), limits):
        with col:
            st.markdown(
                f'<div class="sanket-card-compact">'
                f'<div style="font-weight:600; font-size:16px; margin-bottom:4px;">{title}</div>'
                f'<div style="font-size:14px; color:#C0C6DA;">{body}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown("")
    with st.expander("For the curious: how well does it work?", expanded=False):
        summary = load_metrics_summary()
        m1, m2, m3 = st.columns(3)

        word_m = summary["words"]
        with m1:
            if word_m and "test_acc" in word_m:
                st.metric("13 everyday words (test)", f"{word_m['test_acc'] * 100:.1f}%")
                st.caption(f"Validation: {word_m.get('val_acc', 0) * 100:.1f}% · {word_m.get('epochs', '?')} rounds")
            else:
                st.metric("13 everyday words (test)", "Not available yet")
                st.caption("Place a trained word summary file in models/words_seed0/.")

        live_m = summary["live_eval"]
        with m2:
            if live_m and "overall_frame_acc" in live_m:
                st.metric("Live letters (guided check)", f"{live_m['overall_frame_acc'] * 100:.1f}%")
                st.caption(f"Measured on signer {live_m.get('signer', '—')}.")
            else:
                st.metric("Live letters (guided check)", "Not run yet")
                st.caption("Run a guided check to populate live results here.")

        letter_m = summary["letters"]
        with m3:
            if letter_m:
                exps = letter_m.get("experiments", {})
                best_key = letter_m.get("best_experiment")
                best_acc = None
                if best_key and best_key in exps:
                    best_acc = exps[best_key].get("own_raw", {}).get("overall_acc")
                if best_acc is not None:
                    st.metric("Demo letters (held-out)", f"{best_acc * 100:.1f}%")
                    st.caption("Same-session split is optimistic; prefer the live check above.")
                else:
                    st.metric("Demo letters (held-out)", "Available")
                    st.caption("See saved evaluation file for details.")
            else:
                st.metric("Demo letters (held-out)", "Not available yet")
                st.caption("Train a letter helper to populate this card.")

    st.markdown(
        '<div class="sanket-footer">'
        "<span>🔒 Privacy: Your camera feed stays on your device and is never recorded or stored.</span>"
        "<span>Built by Team 8 · Tarun &amp; teammates</span>"
        "</div>",
        unsafe_allow_html=True,
    )
