"""Reusable live letter recognition engine wrapping the existing pipeline.

Uses the exact same `extract_single_hand_features`, `LetterClassifier`,
`LetterDecoder`, and `NameSpotter` as `scripts/live_letters.py`.
No Streamlit imports.
"""

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sanket.alphabet import (
    HAND_CONNECTIONS,
    extract_single_hand_features,
    make_single_hand_landmarker,
    next_timestamp_ms,
)
from sanket.config import (
    DECODER_RELEASE_FRAMES,
    DEFAULT_DET_CONFIDENCE,
    DEFAULT_LETTER_MODEL_DIR,
    DEFAULT_PRES_CONFIDENCE,
    DEMO_KNOWN_NAMES,
    MP_MODELS_DIR,
)
from sanket.decoder import LetterDecoder, NameSpotter
from sanket.letters import LetterClassifier


@dataclass
class LetterState:
    """Output state produced by `LetterEngine.process(frame_bgr)`."""

    preview_rgb: np.ndarray
    hand_present: bool
    top3: list[tuple[str, float]]
    accepted_letter: str | None
    raw_text: str
    snapped_text: str
    snap_rule: str
    stability: float
    candidate_label: str | None
    fps: float
    handedness: str = ""
    handedness_score: float = 0.0
    spotter_mode: bool = False
    spotter_text: str = ""
    spotter_result: dict[str, Any] | None = None


def draw_mirrored_skeleton(preview_bgr: np.ndarray, pts_px: np.ndarray | None) -> None:
    """Draw hand skeleton on a horizontally mirrored preview frame."""
    import cv2

    if pts_px is None:
        return
    w = preview_bgr.shape[1]
    mirrored = [(int(round((w - 1) - pt[0])), int(round(pt[1]))) for pt in pts_px]
    for a, b in HAND_CONNECTIONS:
        cv2.line(preview_bgr, mirrored[a], mirrored[b], (200, 219, 79), 2)
    for i, pt in enumerate(mirrored):
        color = (150, 135, 255) if i == 0 else (200, 219, 79)
        cv2.circle(preview_bgr, pt, 4, color, -1)


class LetterEngine:
    """Stateful per-frame single-hand letter recognition engine."""

    def __init__(
        self,
        model_dir: Path | str = DEFAULT_LETTER_MODEL_DIR,
        names: Sequence[str] = DEMO_KNOWN_NAMES,
        *,
        det: float = DEFAULT_DET_CONFIDENCE,
        pres: float = DEFAULT_PRES_CONFIDENCE,
        tracking: bool = False,
        mp_model_dir: Path = MP_MODELS_DIR,
        classifier: LetterClassifier | None = None,
        landmarker: Any = None,
        mp_module: Any = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.names: tuple[str, ...] = tuple(str(n).upper() for n in names if str(n).strip())
        self.det = float(det)
        self.pres = float(pres)
        self.tracking = bool(tracking)
        self._lock = threading.Lock()

        if classifier is not None:
            self.classifier = classifier
        else:
            if not (self.model_dir / "model.joblib").exists():
                raise FileNotFoundError(
                    f"Letter helper files were not found in '{self.model_dir}'. "
                    "Train it first with scripts/train_letters.py or check the folder path."
                )
            self.classifier = LetterClassifier.load(self.model_dir)

        if landmarker is not None and mp_module is not None:
            self._mp = mp_module
            self._hands = landmarker
            self.running_mode = "VIDEO" if tracking else "IMAGE"
            self._owns_landmarker = False
        else:
            mp, hands, active_mode = make_single_hand_landmarker(
                det=self.det,
                pres=self.pres,
                model_dir=mp_model_dir,
                tracking=self.tracking,
                return_mode=True,
            )
            self._mp = mp
            self._hands = hands
            self.running_mode = active_mode
            self._owns_landmarker = True

        self.decoder = LetterDecoder(known_names=self.names)
        self.spotter = NameSpotter(
            class_names=self.classifier.model_class_names,
            known_names=self.names,
        )
        self._spotter_mode = False
        self._spotter_segment: list[np.ndarray] = []
        self._spotter_release_streak = 0
        self._spotter_result: dict[str, Any] | None = None
        self._spotter_text = ""

        self._prev_t: float | None = None
        self._last_ts_ms: int | None = None
        self._fps: float = 0.0

    def process(
        self,
        frame_bgr: np.ndarray,
        *,
        draw_landmarks: bool = True,
        now: float | None = None,
    ) -> LetterState:
        """Process one raw non-mirrored BGR frame and return `LetterState`."""
        import cv2

        t_now = time.monotonic() if now is None else float(now)
        if self._prev_t is not None:
            dt = t_now - self._prev_t
            if dt > 0:
                inst = 1.0 / dt
                self._fps = 0.9 * self._fps + 0.1 * inst if self._fps > 0 else inst
        self._prev_t = t_now

        # Process raw (non-mirrored) frame through the shared extractor.
        rgb_raw = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ts_ms: int | None = None
        if self.running_mode == "VIDEO":
            self._last_ts_ms = next_timestamp_ms(self._last_ts_ms, t_now)
            ts_ms = self._last_ts_ms

        feat, pts_px, hd_label, hd_score = extract_single_hand_features(
            rgb_raw,
            self._hands,
            mp=self._mp,
            return_landmarks=True,
            timestamp_ms=ts_ms,
        )

        hand_present = feat is not None
        if feat is not None:
            prob_vec = self.classifier.predict_proba_vector(feat)
            top3 = self.classifier.predict_topk(feat, k=3)
            top_label, top_conf = top3[0]
        else:
            prob_vec = None
            top3 = []
            top_label, top_conf = None, 0.0

        with self._lock:
            if hand_present and prob_vec is not None and top_label != "IDLE":
                self._spotter_segment.append(prob_vec)
                self._spotter_release_streak = 0
            else:
                self._spotter_release_streak += 1
                if self._spotter_segment and self._spotter_release_streak >= DECODER_RELEASE_FRAMES:
                    self._spotter_result = self.spotter.spot(self._spotter_segment)
                    if self._spotter_mode and self._spotter_result["accepted"] is not None:
                        self._spotter_text = self._spotter_result["accepted"]
                    self._spotter_segment.clear()

            accepted = self.decoder.update(top_label, top_conf, hand_present)
            raw_text = self.decoder.raw_text
            snapped_text = self.decoder.snapped_text
            snap_rule = self.decoder.snap_rule
            stability = self.decoder.progress
            candidate_label = self.decoder.candidate_label
            spotter_mode = self._spotter_mode
            spotter_text = self._spotter_text
            spotter_result = self._spotter_result

        # Mirror ONLY the display preview and landmarks.
        preview_bgr = cv2.flip(frame_bgr, 1)
        if draw_landmarks and pts_px is not None:
            draw_mirrored_skeleton(preview_bgr, pts_px)
        preview_rgb = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)

        return LetterState(
            preview_rgb=preview_rgb,
            hand_present=hand_present,
            top3=top3,
            accepted_letter=accepted,
            raw_text=raw_text,
            snapped_text=snapped_text,
            snap_rule=snap_rule,
            stability=stability,
            candidate_label=candidate_label,
            fps=self._fps,
            handedness=hd_label,
            handedness_score=hd_score,
            spotter_mode=spotter_mode,
            spotter_text=spotter_text,
            spotter_result=spotter_result,
        )

    def backspace(self) -> None:
        with self._lock:
            self.decoder.backspace()

    def add_space(self) -> None:
        with self._lock:
            self.decoder.add_space()

    def clear(self) -> None:
        with self._lock:
            self.decoder.clear()
            self._spotter_segment.clear()
            self._spotter_result = None
            self._spotter_text = ""

    def set_snap_enabled(self, enabled: bool) -> None:
        with self._lock:
            self.decoder.snap_enabled = bool(enabled)

    def toggle_snap(self) -> bool:
        with self._lock:
            return self.decoder.toggle_snap()

    @property
    def snap_enabled(self) -> bool:
        with self._lock:
            return self.decoder.snap_enabled

    def toggle_spotter(self) -> bool:
        with self._lock:
            self._spotter_mode = not self._spotter_mode
            self._spotter_segment.clear()
            self._spotter_result = None
            self._spotter_text = ""
            return self._spotter_mode

    def snapshot_text(self) -> dict[str, Any]:
        with self._lock:
            return {
                "raw_text": self.decoder.raw_text,
                "snapped_text": self.decoder.snapped_text,
                "snap_rule": self.decoder.snap_rule,
                "snap_enabled": self.decoder.snap_enabled,
                "spotter_mode": self._spotter_mode,
                "spotter_text": self._spotter_text,
            }

    def close(self) -> None:
        if self._owns_landmarker and self._hands is not None:
            try:
                self._hands.close()
            except Exception:
                pass
            self._hands = None
