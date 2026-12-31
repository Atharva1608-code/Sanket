"""Offline tests for CameraSource/FakeCamera/CameraWorker, LetterEngine, and Speaker."""

import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np

from sanket.engine.camera import (
    CameraWorker,
    FakeCamera,
    LocalMjpegServer,
    encode_frame_jpeg_b64,
    encode_frame_jpeg_bytes,
)
from sanket.engine.letter_engine import LetterEngine
from sanket.engine.speech import Speaker


def test_engine_modules_do_not_import_streamlit() -> None:
    """Engine modules must never import streamlit."""
    code = (
        "import sys; "
        "import sanket.engine.camera, sanket.engine.letter_engine, sanket.engine.speech; "
        "assert 'streamlit' not in sys.modules; "
        "print('OK')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "OK"


def test_fake_camera_and_worker_single_owner_release() -> None:
    """CameraWorker stops cleanly, releases camera, and enforces single owner."""
    cam1 = FakeCamera([np.zeros((100, 120, 3), dtype=np.uint8)] * 5)
    cam2 = FakeCamera([np.zeros((100, 120, 3), dtype=np.uint8)] * 5)
    worker = CameraWorker()

    ok, err = worker.start(owner="letters", process_fn=lambda f: f.shape, camera_factory=lambda: cam1)
    assert ok and err is None
    time.sleep(0.05)
    assert worker.owner == "letters"

    # Starting a new owner automatically stops and releases the previous camera.
    ok2, err2 = worker.start(owner="words", process_fn=lambda f: f.shape, camera_factory=lambda: cam2)
    assert ok2 and err2 is None
    assert cam1.released is True
    assert worker.owner == "words"

    worker.stop()
    assert cam2.released is True
    assert worker.is_running is False

    # Failed open returns a friendly message without raising.
    bad_cam = FakeCamera(open_ok=False)
    ok3, err3 = worker.start(owner="letters", process_fn=lambda f: f, camera_factory=lambda: bad_cam)
    assert ok3 is False
    assert err3 is not None and "camera" in err3.lower()


def test_letter_engine_with_fake_landmarker_and_classifier() -> None:
    """LetterEngine produces expected LetterState fields and drives decoder transitions."""
    rng = np.random.default_rng(0)
    norm_pts = rng.uniform(0.2, 0.8, size=(21, 3)).astype(np.float32)
    norm_pts[9] = norm_pts[0] + np.array([0.0, -0.2, 0.0], dtype=np.float32)
    fake_lms = [SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in norm_pts]
    fake_hd = [[SimpleNamespace(category_name="Right", score=0.95)]]

    class FakeMP:
        class ImageFormat:
            SRGB = 1

        @staticmethod
        def Image(image_format: int, data: np.ndarray) -> np.ndarray:
            return data

    class FakeHands:
        def __init__(self) -> None:
            self.present = True

        def detect(self, _img: np.ndarray) -> SimpleNamespace:
            if not self.present:
                return SimpleNamespace(hand_landmarks=[], handedness=[])
            return SimpleNamespace(hand_landmarks=[fake_lms], handedness=fake_hd)

    class FakeClassifier:
        feature_variant = "dist_xyz"
        labels = {"A": 0, "S": 1, "T": 2, "IDLE": 3}
        model_class_names = ["A", "S", "T", "IDLE"]

        def predict_proba_vector(self, _feat: np.ndarray) -> np.ndarray:
            return np.array([0.92, 0.04, 0.03, 0.01], dtype=np.float32)

        def predict_topk(self, _feat: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
            return [("A", 0.92), ("S", 0.04), ("T", 0.03)][:k]

    hands = FakeHands()
    engine = LetterEngine(
        names=("SANKET", "TARUN"),
        classifier=FakeClassifier(),  # type: ignore[arg-type]
        landmarker=hands,
        mp_module=FakeMP,
    )

    # Distinct left/right colors to verify preview is horizontally mirrored.
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[:, :80, 0] = 255  # blue on left side in BGR

    accepted_list = []
    state = None
    for i in range(12):
        state = engine.process(frame, draw_landmarks=True, now=1.0 + i * 0.05)
        if state.accepted_letter:
            accepted_list.append(state.accepted_letter)

    assert state is not None
    assert state.preview_rgb.shape == (120, 160, 3)
    # Mirrored preview puts original left-side blue on the right side (RGB channel 2).
    assert int(state.preview_rgb[5, 150, 2]) > 200
    assert state.hand_present is True
    assert state.top3[0][0] == "A"
    assert state.fps > 0.0
    assert accepted_list == ["A"]
    assert state.raw_text == "A"

    # Controls work
    engine.add_space()
    assert engine.snapshot_text()["raw_text"] == "A "
    engine.backspace()
    assert engine.snapshot_text()["raw_text"] == "A"
    assert engine.toggle_snap() is False
    engine.clear()
    assert engine.snapshot_text()["raw_text"] == ""


def test_speaker_fallback_never_raises() -> None:
    """Speaker marks available=False and never raises when TTS engine fails."""
    def broken_factory():
        raise RuntimeError("No audio device")

    sp = Speaker(engine_factory=broken_factory)
    assert sp.available is False
    assert sp.error is not None
    assert sp.say("Hello") is False

    # Working mock engine
    spoken: list[str] = []
    done = threading.Event()

    class FakeTTS:
        def say(self, text: str) -> None:
            spoken.append(text)

        def runAndWait(self) -> None:
            done.set()

        def stop(self) -> None:
            pass

    sp_ok = Speaker(engine_factory=FakeTTS)
    assert sp_ok.available is True
    assert sp_ok.say("Hi Sanket") is True
    assert done.wait(timeout=2.0), "Speaker worker did not finish in time"
    assert spoken == ["Hi Sanket"]


def test_encode_frame_jpeg_b64() -> None:
    """Inline preview JPEG encoder returns valid base64 bytes for an RGB frame."""
    import base64

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[:, :80, 0] = 220
    b64 = encode_frame_jpeg_b64(frame, quality=75)
    raw = base64.b64decode(b64)
    # JPEG magic bytes: FF D8 FF
    assert raw[:3] == b"\xff\xd8\xff"
    assert len(raw) > 200


def test_local_mjpeg_server_streams_frames_and_404s_other_paths() -> None:
    """LocalMjpegServer serves valid multipart JPEG frames strictly on 127.0.0.1."""
    import urllib.error
    import urllib.request

    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    frame[:, :60, 1] = 200
    cam = FakeCamera([frame] * 5)
    worker = CameraWorker()
    server = LocalMjpegServer(worker)
    port = server.start()
    try:
        # Unknown path returns 404
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/secret", timeout=2.0)
            raise AssertionError("Expected 404 for unknown path")
        except urllib.error.HTTPError as exc:
            assert exc.code == 404

        ok, err = worker.start(
            owner="mjpeg_test",
            process_fn=lambda f: f,
            jpeg_fn=lambda f: encode_frame_jpeg_bytes(f, quality=75),
            camera_factory=lambda: cam,
        )
        assert ok and err is None
        url = server.stream_url(worker.stream_id)
        assert url.startswith(f"http://127.0.0.1:{port}/stream.mjpg?t=")

        with urllib.request.urlopen(url, timeout=3.0) as resp:
            ctype = resp.headers.get("Content-Type", "")
            assert "multipart/x-mixed-replace" in ctype
            chunk = resp.read(4096)
        assert b"Content-Type: image/jpeg" in chunk
        assert b"\xff\xd8\xff" in chunk
    finally:
        worker.stop()
        server.stop()
