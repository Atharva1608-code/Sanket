"""Sign to Text page (Letters tab live via LetterEngine + CameraWorker)."""

import subprocess
import sys
from pathlib import Path

import streamlit as st

from runtime import get_camera_worker, get_letter_engine, get_speaker, stop_camera_worker
from sanket.config import DEFAULT_LETTER_MODEL_DIR, DEMO_KNOWN_NAMES, PROJECT_ROOT
from sanket.engine.camera import encode_frame_jpeg_b64
from ui import certainty_label, render_chip


def _launch_live_window(model_dir: Path) -> tuple[bool, str]:
    script = PROJECT_ROOT / "scripts" / "live_letters.py"
    if not script.exists():
        return False, "We couldn't find the live window script. Check your project folder."
    try:
        subprocess.Popen(
            [
                sys.executable,
                str(script),
                "--model",
                str(model_dir),
                "--names",
                ",".join(DEMO_KNOWN_NAMES),
            ],
            cwd=str(PROJECT_ROOT),
        )
        return True, "Opened the separate live window. Look for 'Sanket Live Letters' on your taskbar."
    except Exception as exc:
        return False, f"We couldn't open the live window ({exc})."


def _render_preview_html(frame_rgb) -> str:
    """Embed the frame inline as a JPEG data URI so browser refreshes never break."""
    b64 = encode_frame_jpeg_b64(frame_rgb, quality=75)
    return (
        '<div style="border-radius:18px; overflow:hidden; background:#151B2A; '
        'border:1px solid #2E3544; line-height:0;">'
        f'<img src="data:image/jpeg;base64,{b64}" alt="Live camera preview" '
        'style="width:100%; max-height:420px; object-fit:contain; display:block;" />'
        "</div>"
    )


@st.fragment(run_every=0.12)
def _render_live_letter_panel(model_dir_str: str, show_details: bool) -> None:
    """Periodically pull the latest frame & decoder state from the background worker."""
    worker = get_camera_worker()
    engine = get_letter_engine(model_dir_str)
    state = worker.latest_state
    err = worker.error
    if err:
        st.markdown(render_chip(f"⚠ {err}", "coral"), unsafe_allow_html=True)

    col_cam, col_out = st.columns([1.15, 1.0], gap="large")

    with col_cam:
        if state is not None:
            st.markdown(_render_preview_html(state.preview_rgb), unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="sanket-card" style="text-align:center; padding:64px 24px;">'
                '<div style="font-size:44px; margin-bottom:10px;">👋</div>'
                '<div style="font-size:17px; color:#C0C6DA;">Starting your camera…</div>'
                '<div style="font-size:13px; color:#8E97B0; margin-top:6px;">'
                "If this takes more than a few seconds, check other camera apps or press Stop and try again."
                "</div></div>",
                unsafe_allow_html=True,
            )

        if state is not None:
            if state.accepted_letter:
                chip = render_chip(f"✓ Letter {state.accepted_letter} added", "teal")
            elif state.hand_present:
                chip = render_chip("✓ I can see your hand", "teal")
            else:
                chip = render_chip("✋ Show your hand to the camera", "amber")
            st.markdown(chip, unsafe_allow_html=True)

            st.markdown(
                '<div style="font-size:13px; color:#C0C6DA; margin-top:10px; margin-bottom:4px;">'
                "Hold steady</div>",
                unsafe_allow_html=True,
            )
            st.progress(float(state.stability))
            if show_details:
                st.caption(
                    f"FPS: `{state.fps:.1f}` · Handedness: `{state.handedness or '—'}` · "
                    f"Variant: `{engine.classifier.feature_variant}`"
                )
        else:
            st.progress(0.0)

    with col_out:
        snap = engine.snapshot_text()
        raw_text = state.raw_text if state is not None else snap["raw_text"]
        snapped_text = state.snapped_text if state is not None else snap["snapped_text"]
        snap_rule = state.snap_rule if state is not None else snap["snap_rule"]
        display_text = raw_text if raw_text else "…"

        suggestion_html = ""
        if snap["snap_enabled"] and snap_rule != "none" and snapped_text != raw_text:
            suggestion_html = (
                f'<div style="color:#FFB95F; font-size:16px; margin-top:6px;">'
                f"💡 Did you mean <b>{snapped_text}</b>?</div>"
            )
        helper_badge = (
            '<span style="color:#FFB95F; font-size:13px;">✨ Name Helper active</span>'
            if snap["snap_enabled"]
            else '<span style="color:#8E97B0; font-size:13px;">Name Helper off</span>'
        )
        st.markdown(
            f'<div class="sanket-card">'
            f'<div style="display:flex; justify-content:space-between; margin-bottom:10px;">'
            f'<span style="font-size:14px; color:#C0C6DA;">What I see</span>{helper_badge}</div>'
            f'<div style="font-family:Wix Madefor Display, sans-serif; font-size:44px; '
            f'font-weight:700; letter-spacing:2px; min-height:58px;">{display_text}</div>'
            f"{suggestion_html}"
            f"</div>",
            unsafe_allow_html=True,
        )

        # Friendly "Did you mean?" row replacing raw top-3 probabilities
        st.markdown(
            '<div style="font-size:14px; color:#C0C6DA; margin-bottom:4px;">Did you mean?</div>',
            unsafe_allow_html=True,
        )
        if state is not None and state.top3:
            chips = []
            for rank, (lbl, prob) in enumerate(state.top3):
                level = certainty_label(prob)
                variant = "teal" if (rank == 0 and level == "very sure") else ("amber" if level == "fairly sure" else "default")
                text = f"{lbl} · {level}" if not show_details else f"{lbl} · {level} ({prob * 100:.0f}%)"
                chips.append(render_chip(text, variant))
            st.markdown("".join(chips), unsafe_allow_html=True)
        else:
            st.markdown(render_chip("Hold your hand steady to see guesses"), unsafe_allow_html=True)


def _render_letters_tab(show_details: bool) -> None:
    st.markdown(
        '<div class="sanket-card-compact" style="border-color:rgba(255,185,95,0.45); margin-bottom:16px;">'
        '<span style="color:#FFB95F; font-weight:600;">💡 Before you start</span><br/>'
        '<span style="color:#C0C6DA; font-size:14px;">'
        "Stand an arm's length from the camera, face a light, use a plain background, "
        "keep your hand fully in view, and hold each letter for about one second."
        "</span></div>",
        unsafe_allow_html=True,
    )

    model_dir = DEFAULT_LETTER_MODEL_DIR
    model_ready = (model_dir / "model.joblib").exists()
    if not model_ready:
        st.error(
            f"We couldn't find your letter helper in `{model_dir}`. "
            "Run `python scripts\\train_letters.py` to create it, or try Text to Sign."
        )
        return

    worker = get_camera_worker()
    is_this_active = worker.is_running and worker.owner == "letters"
    st.session_state["camera_active"] = worker.is_running

    # Camera Start / Stop + Fallback button
    btn_c1, btn_c2, btn_c3 = st.columns([1.2, 1.4, 2.0])
    with btn_c1:
        if not is_this_active:
            if st.button("▶ Start camera", key="letters_start", type="primary", use_container_width=True):
                try:
                    engine = get_letter_engine(str(model_dir))
                    ok, err_msg = worker.start(owner="letters", process_fn=engine.process)
                    if ok:
                        st.session_state["camera_active"] = True
                        st.session_state["letters_cam_error"] = None
                    else:
                        st.session_state["camera_active"] = False
                        st.session_state["letters_cam_error"] = err_msg
                except Exception as exc:
                    st.session_state["letters_cam_error"] = (
                        f"Couldn't get the letter helper ready. ({exc})"
                    )
                st.rerun()
        else:
            if st.button("■ Stop camera", key="letters_stop", use_container_width=True):
                stop_camera_worker()
                st.rerun()

    with btn_c2:
        if st.button("Open the live window", key="letters_fallback", use_container_width=True):
            stop_camera_worker()
            ok, msg = _launch_live_window(model_dir)
            if ok:
                st.info(msg)
            else:
                st.error(msg)

    if st.session_state.get("letters_cam_error"):
        st.error(st.session_state["letters_cam_error"])

    engine = get_letter_engine(str(model_dir)) if (is_this_active or "letters_engine_loaded" in st.session_state) else None
    if is_this_active:
        st.session_state["letters_engine_loaded"] = True
        _render_live_letter_panel(str(model_dir), show_details)
    else:
        col_cam, col_out = st.columns([1.15, 1.0], gap="large")
        with col_cam:
            st.markdown(
                '<div class="sanket-card" style="text-align:center; padding:64px 24px;">'
                '<div style="font-size:48px; margin-bottom:10px;">👋</div>'
                '<div style="font-size:16px; color:#C0C6DA;">Camera is off. Press Start camera to begin.</div>'
                "</div>",
                unsafe_allow_html=True,
            )
            st.markdown(render_chip("✋ Show your hand to the camera"), unsafe_allow_html=True)
            st.markdown(
                '<div style="font-size:13px; color:#C0C6DA; margin-top:10px; margin-bottom:4px;">'
                "Hold steady</div>",
                unsafe_allow_html=True,
            )
            st.progress(0.0)
        with col_out:
            snap = engine.snapshot_text() if engine is not None else {"raw_text": "", "snapped_text": "", "snap_rule": "none"}
            shown = snap["raw_text"] if snap["raw_text"] else "…"
            st.markdown(
                f'<div class="sanket-card">'
                f'<div style="font-size:14px; color:#C0C6DA; margin-bottom:10px;">What I see</div>'
                f'<div style="font-family:Wix Madefor Display, sans-serif; font-size:44px; '
                f'font-weight:700; letter-spacing:2px; min-height:58px;">{shown}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div style="font-size:14px; color:#C0C6DA; margin-bottom:4px;">Did you mean?</div>',
                unsafe_allow_html=True,
            )
            st.markdown(render_chip("Start camera to see guesses"), unsafe_allow_html=True)

    # Action controls & Name Helper card
    st.markdown("")
    a1, a2, a3, a4 = st.columns(4)
    if a1.button("⌫ Delete last letter", key="letters_bksp", use_container_width=True, disabled=engine is None):
        engine.backspace()
        st.rerun()
    if a2.button("␣ Add space", key="letters_space", use_container_width=True, disabled=engine is None):
        engine.add_space()
        st.rerun()
    if a3.button("↻ Start again", key="letters_clear", use_container_width=True, disabled=engine is None):
        engine.clear()
        st.rerun()
    if a4.button("🔊 Say it out loud", key="letters_speak", type="primary", use_container_width=True, disabled=engine is None):
        snap = engine.snapshot_text()
        to_say = snap["snapped_text"] if snap["snap_enabled"] else snap["raw_text"]
        speaker = get_speaker()
        if not speaker.available:
            st.warning(speaker.error or "Speech isn't available right now.")
        elif not to_say.strip():
            st.info("Sign a few letters first, then tap Say it out loud.")
        else:
            speaker.say(to_say)

    # Name Helper toggle & spelling target chips
    st.markdown("")
    nh1, nh2 = st.columns([2.2, 1.0])
    with nh1:
        st.markdown(
            '<div class="sanket-card-compact">'
            '<div style="font-weight:600; font-size:16px; margin-bottom:4px;">Name Helper</div>'
            '<div style="font-size:13.5px; color:#C0C6DA; margin-bottom:8px;">'
            "Fixes small spelling slips when you spell a known name.</div>"
            + "".join(render_chip(name, "teal") for name in DEMO_KNOWN_NAMES)
            + "</div>",
            unsafe_allow_html=True,
        )
    with nh2:
        current_snap = engine.snap_enabled if engine is not None else True
        new_snap = st.toggle("Name Helper", value=current_snap, key="letters_name_helper", disabled=engine is None)
        if engine is not None and new_snap != engine.snap_enabled:
            engine.set_snap_enabled(new_snap)

    if show_details:
        st.caption(
            f"Letter helper folder: `{model_dir}` · "
            f"Mode: `{engine.running_mode if engine is not None else 'IMAGE'}`"
        )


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

    show_details = bool(st.session_state.get("show_details", False))
    tab_letters, tab_words = st.tabs(["Letters", "Words"])
    with tab_letters:
        _render_letters_tab(show_details=show_details)
    with tab_words:
        st.markdown(
            '<div class="sanket-card">'
            '<div class="sanket-card-title">Whole words camera view</div>'
            '<div class="sanket-card-body">'
            "The 13-word phrase reader will be connected here in step M4."
            "</div></div>",
            unsafe_allow_html=True,
        )
