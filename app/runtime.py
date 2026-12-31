"""Cached Streamlit runtime singletons (camera worker, speaker, engines)."""

from pathlib import Path

import streamlit as st

from sanket.config import DEFAULT_LETTER_MODEL_DIR, DEMO_KNOWN_NAMES
from sanket.engine.camera import CameraWorker, LocalMjpegServer
from sanket.engine.letter_engine import LetterEngine
from sanket.engine.speech import Speaker


@st.cache_resource
def get_camera_worker() -> CameraWorker:
    """Return the single app-wide camera worker thread."""
    return CameraWorker()


@st.cache_resource
def get_mjpeg_server() -> LocalMjpegServer:
    """Return the single localhost-only MJPEG streamer for live preview."""
    server = LocalMjpegServer(get_camera_worker())
    server.start()
    return server


@st.cache_resource
def get_speaker() -> Speaker:
    """Return the single app-wide offline speaker."""
    return Speaker()


@st.cache_resource
def get_letter_engine(model_dir: str = str(DEFAULT_LETTER_MODEL_DIR)) -> LetterEngine:
    """Load and cache the `LetterEngine` (model + MediaPipe HandLandmarker)."""
    return LetterEngine(model_dir=Path(model_dir), names=DEMO_KNOWN_NAMES)


def stop_camera_worker() -> None:
    """Stop any running camera stream and release the webcam device."""
    worker = get_camera_worker()
    worker.stop()
    st.session_state["camera_active"] = False
