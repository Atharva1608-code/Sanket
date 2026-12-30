"""Pure streaming decoder and name-snapping buffer for live letter recognition.

Free of OpenCV and MediaPipe imports so it can be unit-tested deterministically.
"""

import difflib
from collections import deque
from collections.abc import Sequence

from sanket.config import (
    DECODER_MAJORITY_FRAC,
    DECODER_MIN_CONFIDENCE,
    DECODER_RELEASE_FRAMES,
    DECODER_SNAP_CUTOFF,
    DECODER_STABLE_FRAMES,
    DECODER_WINDOW_SIZE,
    DEMO_KNOWN_NAMES,
)


class LetterDecoder:
    """Debounces per-frame letter predictions into a stable text buffer."""

    def __init__(
        self,
        *,
        min_confidence: float = DECODER_MIN_CONFIDENCE,
        window_size: int = DECODER_WINDOW_SIZE,
        majority_frac: float = DECODER_MAJORITY_FRAC,
        stable_frames: int = DECODER_STABLE_FRAMES,
        release_frames: int = DECODER_RELEASE_FRAMES,
        known_names: Sequence[str] = DEMO_KNOWN_NAMES,
        snap_cutoff: float = DECODER_SNAP_CUTOFF,
        idle_label: str = "IDLE",
        snap_enabled: bool = True,
    ) -> None:
        self.min_confidence = float(min_confidence)
        self.window_size = int(window_size)
        self.majority_frac = float(majority_frac)
        self.stable_frames = int(stable_frames)
        self.release_frames = int(release_frames)
        self.known_names: tuple[str, ...] = tuple(str(n).upper() for n in known_names)
        self.snap_cutoff = float(snap_cutoff)
        self.idle_label = str(idle_label)
        self.snap_enabled = bool(snap_enabled)

        self.history: deque[str | None] = deque(maxlen=self.window_size)
        self._buffer: list[str] = []
        self._candidate_label: str | None = None
        self._streak: int = 0
        self._release_count: int = 0
        self._last_accepted: str | None = None

    @property
    def raw_text(self) -> str:
        """Unmodified accepted text buffer."""
        return "".join(self._buffer)

    @property
    def snapped_text(self) -> str:
        """Text buffer with each space-separated token snapped to the closest known name."""
        raw = self.raw_text
        if not self.snap_enabled or not self.known_names or not raw:
            return raw
        parts = raw.split(" ")
        out: list[str] = []
        for token in parts:
            if not token:
                out.append("")
                continue
            matches = difflib.get_close_matches(
                token.upper(),
                self.known_names,
                n=1,
                cutoff=self.snap_cutoff,
            )
            out.append(matches[0] if matches else token)
        return " ".join(out)

    @property
    def candidate_label(self) -> str | None:
        """Currently tracked stable candidate label, if any."""
        return self._candidate_label

    @property
    def progress(self) -> float:
        """Acceptance progress in `[0.0, 1.0]` for the live HUD bar."""
        label = self._candidate_label
        if label is None or label == self._last_accepted or not self.history:
            return 0.0
        streak_prog = self._streak / max(1, self.stable_frames)
        maj = sum(1 for item in self.history if item == label) / len(self.history)
        maj_prog = maj / max(1e-6, self.majority_frac)
        return float(max(0.0, min(1.0, min(streak_prog, maj_prog))))

    def update(
        self,
        label: str | None,
        confidence: float,
        hand_present: bool,
    ) -> str | None:
        """Process one frame prediction and return the newly accepted letter or `None`."""
        is_release = (not hand_present) or (label is None) or (label == self.idle_label)
        if is_release:
            self.history.append(None)
            self._candidate_label = None
            self._streak = 0
            self._release_count += 1
            if self._release_count >= self.release_frames:
                self._last_accepted = None
            return None

        # Hand is present with a non-IDLE label, so release streak resets.
        self._release_count = 0

        if confidence < self.min_confidence:
            self.history.append(None)
            self._candidate_label = None
            self._streak = 0
            return None

        self.history.append(label)
        if label == self._candidate_label:
            self._streak += 1
        else:
            self._candidate_label = label
            self._streak = 1

        if label == self._last_accepted:
            return None

        maj = sum(1 for item in self.history if item == label) / len(self.history)
        if maj >= self.majority_frac and self._streak >= self.stable_frames:
            self._buffer.append(str(label))
            self._last_accepted = label
            return str(label)
        return None

    def backspace(self) -> None:
        """Delete the last character from the text buffer."""
        if self._buffer:
            self._buffer.pop()

    def clear(self) -> None:
        """Clear the text buffer and reset decoder state."""
        self._buffer.clear()
        self.history.clear()
        self._candidate_label = None
        self._streak = 0
        self._release_count = 0
        self._last_accepted = None

    def add_space(self) -> None:
        """Append a space to the text buffer and allow repeating the previous letter."""
        self._buffer.append(" ")
        self._last_accepted = None

    def toggle_snap(self) -> bool:
        """Toggle name snapping and return the new state."""
        self.snap_enabled = not self.snap_enabled
        return self.snap_enabled
