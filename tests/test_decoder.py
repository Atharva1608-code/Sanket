"""Unit tests for LetterDecoder and LetterClassifier.predict_topk (no webcam/MediaPipe)."""

import subprocess
import sys

import numpy as np

from sanket.decoder import LetterDecoder
from sanket.letters import LetterClassifier


def test_decoder_does_not_import_mediapipe_or_cv2() -> None:
    """Importing sanket.decoder loads neither mediapipe nor cv2."""
    code = (
        "import sys; "
        "import sanket.decoder; "
        "assert 'mediapipe' not in sys.modules; "
        "assert 'cv2' not in sys.modules; "
        "print('OK')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "OK"


def test_decoder_stable_acceptance_and_low_confidence_ignored() -> None:
    """Ignores low-confidence frames and enforces both K consecutive and 70% majority."""
    dec = LetterDecoder(min_confidence=0.6, window_size=15, majority_frac=0.7, stable_frames=8, release_frames=5)

    for _ in range(10):
        assert dec.update("A", 0.55, True) is None
    assert dec.raw_text == ""

    # After 10 low-conf frames, 10 high-conf frames give 10/15 = 66.7% < 70% -> still waiting.
    for _ in range(10):
        assert dec.update("A", 0.85, True) is None
        assert 0.0 < dec.progress < 1.0
    # 11th high-conf frame gives 11/15 = 73.3% >= 70% and streak=11 >= 8 -> accepted.
    assert dec.update("A", 0.85, True) == "A"
    assert dec.raw_text == "A"

    # Digit 8 appends as "8" once it reaches 11/15 = 73.3% majority
    for _ in range(10):
        assert dec.update("8", 0.9, True) is None
    assert dec.update("8", 0.9, True) == "8"
    assert dec.raw_text == "A8"


def test_decoder_no_repeat_without_release_and_double_letter_after_idle() -> None:
    """Blocks repeat of same letter until R IDLE release frames occur."""
    dec = LetterDecoder(min_confidence=0.6, window_size=15, majority_frac=0.7, stable_frames=8, release_frames=5)

    accepted = [dec.update("T", 0.9, True) for _ in range(25)]
    assert accepted.count("T") == 1

    # Only 3 IDLE frames is not enough to release
    for _ in range(3):
        assert dec.update("IDLE", 0.9, True) is None
    for _ in range(12):
        assert dec.update("T", 0.9, True) is None
    assert dec.raw_text == "T"

    # 5 IDLE frames releases -> second T accepted once 11/15 majority is reached
    for _ in range(5):
        assert dec.update("IDLE", 0.9, True) is None
    accepted2 = [dec.update("T", 0.9, True) for _ in range(12)]
    assert accepted2.count("T") == 1
    assert dec.raw_text == "TT"


def test_decoder_no_hand_releases_for_double_letter() -> None:
    """No-hand frames count as a release so double letters work after pausing out of view."""
    dec = LetterDecoder(stable_frames=4, release_frames=3, window_size=8, majority_frac=0.7)

    for _ in range(4):
        dec.update("E", 0.9, True)
    assert dec.raw_text == "E"

    for _ in range(3):
        assert dec.update(None, 0.0, False) is None
    # With window=8 and 3 None frames, 6 'E' frames yield 6/8 = 75% >= 70%.
    for _ in range(6):
        dec.update("E", 0.9, True)
    assert dec.raw_text == "EE"


def test_decoder_buffer_edits_and_name_snapping() -> None:
    """Tests backspace, clear, space, and close-match name snapping."""
    dec = LetterDecoder(
        known_names=("SANKET", "TARUN"),
        snap_cutoff=0.6,
        stable_frames=3,
        window_size=4,
        majority_frac=0.7,
    )
    for ch in "SANKEF":
        for _ in range(3):  # 3/4 = 75% >= 70%
            dec.update(ch, 0.95, True)
    assert dec.raw_text == "SANKEF"
    assert dec.snapped_text == "SANKET"

    dec.add_space()
    for ch in "XY8":
        for _ in range(3):
            dec.update(ch, 0.95, True)
    assert dec.raw_text == "SANKEF XY8"
    assert dec.snapped_text == "SANKET XY8"

    dec.backspace()
    assert dec.raw_text == "SANKEF XY"

    assert dec.toggle_snap() is False
    assert dec.snapped_text == "SANKEF XY"

    dec.clear()
    assert dec.raw_text == ""
    assert dec.snapped_text == ""


def test_predict_topk_and_internal_variant_transform() -> None:
    """predict_topk returns sorted (label, prob) pairs and applies feature_variant internally."""
    seen_shapes: list[tuple[int, ...]] = []

    class FakeEstimator:
        classes_ = np.array([2, 0, 1], dtype=np.int64)

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            seen_shapes.append(X.shape)
            return np.array([[0.15, 0.65, 0.20]], dtype=np.float32)

    labels = {"A": 0, "E": 1, "T": 2}
    clf = LetterClassifier(
        model_type="knn",
        feature_variant="dist_xyz",
        labels=labels,
        estimator=FakeEstimator(),
    )
    feat63 = np.random.default_rng(0).normal(size=63).astype(np.float32)
    topk = clf.predict_topk(feat63, k=3)
    assert seen_shapes == [(1, 210)]
    assert [lbl for lbl, _p in topk] == ["A", "E", "T"]
    probs = [p for _lbl, p in topk]
    assert probs == sorted(probs, reverse=True)
    assert abs(sum(probs) - 1.0) < 1e-5
