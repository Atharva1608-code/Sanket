"""Offline non-blocking text-to-speech via pyttsx3.

No Streamlit imports. Handles missing TTS engines gracefully without raising.
"""

import logging
import threading
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)


class Speaker:
    """Offline non-blocking speaker processing one utterance at a time."""

    def __init__(self, engine_factory: Callable[[], Any] | None = None) -> None:
        self._engine_factory = engine_factory
        self._lock = threading.Lock()
        self._busy = False
        self.available: bool = False
        self.error: str | None = None
        self._probe_availability()

    def _default_factory(self) -> Any:
        import pyttsx3

        return pyttsx3.init()

    def _probe_availability(self) -> None:
        factory = self._engine_factory or self._default_factory
        try:
            engine = factory()
            # Clean up probe instance if supported.
            stop_fn = getattr(engine, "stop", None)
            if callable(stop_fn):
                stop_fn()
            self.available = True
            self.error = None
        except Exception as exc:
            logger.warning("Speech engine unavailable: %r", exc)
            self.available = False
            self.error = (
                "Speech isn't available on this computer right now. "
                "You can still read all signed text on screen."
            )

    def say(self, text: str) -> bool:
        """Speak `text` asynchronously. Never raises; returns False if unavailable/busy."""
        clean = str(text or "").strip()
        if not clean or not self.available:
            return False
        with self._lock:
            if self._busy:
                return False
            self._busy = True

        factory = self._engine_factory or self._default_factory

        def _speak_worker() -> None:
            try:
                # On Windows SAPI5, initialize COM per worker thread if pythoncom is installed.
                try:
                    import pythoncom  # type: ignore[import-not-found]

                    pythoncom.CoInitialize()
                except Exception:
                    pass
                engine = factory()
                engine.say(clean)
                engine.runAndWait()
            except Exception as exc:
                logger.warning("Speech playback failed: %r", exc)
            finally:
                try:
                    import pythoncom  # type: ignore[import-not-found]

                    pythoncom.CoUninitialize()
                except Exception:
                    pass
                with self._lock:
                    self._busy = False

        threading.Thread(target=_speak_worker, name="sanket-speaker", daemon=True).start()
        return True
