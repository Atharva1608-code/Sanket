"""Camera capture abstraction and single-owner background worker thread.

No Streamlit imports. OpenCV is imported lazily inside `CameraSource.open()`.
"""

import base64
import sys
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np


def encode_frame_jpeg_b64(frame_rgb: np.ndarray, *, quality: int = 75) -> str:
    """Encode an RGB uint8 frame as a base64 JPEG string (no media-URL caching)."""
    import cv2

    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode preview frame as JPEG.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


class CameraSource:
    """Thin wrapper over OpenCV VideoCapture targeting 640x480 frames."""

    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480) -> None:
        self.camera_index = int(camera_index)
        self.width = int(width)
        self.height = int(height)
        self._cap: Any = None

    @property
    def is_open(self) -> bool:
        return self._cap is not None and bool(self._cap.isOpened())

    def open(self) -> bool:
        """Open the webcam device. Returns True on success, False otherwise."""
        import cv2

        if self.is_open:
            return True
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened() and sys.platform == "win32":
            cap.release()
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            self._cap = None
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap = cap
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read one BGR frame. Returns `(ok, frame_bgr_or_None)`."""
        if not self.is_open:
            return False, None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None
        return True, frame

    def release(self) -> None:
        """Release the underlying camera handle."""
        cap = self._cap
        self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def __enter__(self) -> "CameraSource":
        self.open()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


class FakeCamera:
    """In-memory camera double for fast deterministic unit tests."""

    def __init__(
        self,
        frames: Sequence[np.ndarray] | None = None,
        *,
        open_ok: bool = True,
        width: int = 640,
        height: int = 480,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self._open_ok = bool(open_ok)
        self._frames = list(frames) if frames is not None else [
            np.zeros((self.height, self.width, 3), dtype=np.uint8)
        ]
        self._idx = 0
        self._open = False
        self.released = False

    @property
    def is_open(self) -> bool:
        return self._open

    def open(self) -> bool:
        if not self._open_ok:
            return False
        self._open = True
        self.released = False
        self._idx = 0
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._open or self._idx >= len(self._frames):
            return False, None
        frame = self._frames[self._idx]
        self._idx += 1
        return True, frame

    def release(self) -> None:
        self._open = False
        self.released = True


class CameraWorker:
    """Single-owner background thread reading frames and feeding an engine callback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._camera: Any = None
        self._owner: str | None = None
        self._latest_state: Any = None
        self._error: str | None = None
        self._running = False

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def owner(self) -> str | None:
        with self._lock:
            return self._owner

    @property
    def latest_state(self) -> Any:
        with self._lock:
            return self._latest_state

    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error

    def start(
        self,
        *,
        owner: str,
        process_fn: Callable[[np.ndarray], Any],
        camera_factory: Callable[[], Any] | None = None,
        camera_index: int = 0,
    ) -> tuple[bool, str | None]:
        """Start capturing for `owner`, stopping any previous camera owner first."""
        self.stop()
        cam = camera_factory() if camera_factory is not None else CameraSource(camera_index)
        if not cam.open():
            msg = (
                "We couldn't open your camera. Close any other app using it "
                "(like Zoom or Teams), check camera permissions, or use "
                "'Open the live window' below."
            )
            with self._lock:
                self._error = msg
                self._running = False
                self._owner = None
            return False, msg

        self._stop_event.clear()
        with self._lock:
            self._camera = cam
            self._owner = owner
            self._error = None
            self._latest_state = None
            self._running = True

        def _loop() -> None:
            no_frame_since: float | None = None
            try:
                while not self._stop_event.is_set():
                    ok, frame = cam.read()
                    if not ok or frame is None:
                        now = time.monotonic()
                        if no_frame_since is None:
                            no_frame_since = now
                        elif (now - no_frame_since) >= 5.0:
                            with self._lock:
                                if self._error is None:
                                    self._error = (
                                        "Your camera turned on, but no video is coming through yet. "
                                        "Close other camera apps (or pause Windows Studio Effects), "
                                        "then stop and start the camera again."
                                    )
                        time.sleep(0.02)
                        continue
                    no_frame_since = None
                    try:
                        state = process_fn(frame)
                    except Exception as exc:
                        with self._lock:
                            self._error = (
                                "Something went wrong while reading your sign. "
                                f"Try stopping and starting the camera again. ({exc})"
                            )
                        break
                    with self._lock:
                        self._latest_state = state
                        self._error = None
                    # Tiny yield so Streamlit UI thread stays responsive
                    time.sleep(0.005)
            finally:
                try:
                    cam.release()
                finally:
                    with self._lock:
                        if self._camera is cam:
                            self._camera = None
                        self._running = False
                        self._owner = None

        thread = threading.Thread(target=_loop, name=f"sanket-cam-{owner}", daemon=True)
        self._thread = thread
        thread.start()
        return True, None

    def stop(self) -> None:
        """Signal the worker thread to stop and guarantee the camera is released."""
        self._stop_event.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.5)
        with self._lock:
            cam = self._camera
            self._camera = None
            self._running = False
            self._owner = None
        if cam is not None:
            try:
                cam.release()
            except Exception:
                pass
