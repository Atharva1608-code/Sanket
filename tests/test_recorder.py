"""Unit tests for shared single-hand extractor and own-letter recorder (no webcam/MediaPipe)."""

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sanket.alphabet import extract_single_hand_features, normalize_single_hand
from sanket.recorder import (
    RecordingSession,
    load_session,
    save_session,
    should_record_sample,
    summarize_sessions,
    unique_session_path,
)


def test_extract_single_hand_features_matches_normalize_single_hand() -> None:
    """Shared extractor matches normalize_single_hand exactly on fake landmarks."""
    rng = np.random.default_rng(3)
    norm_pts = rng.uniform(0.1, 0.9, size=(21, 3)).astype(np.float32)
    norm_pts[9] = norm_pts[0] + np.array([0.05, -0.2, 0.01], dtype=np.float32)
    h, w = 200, 300
    pts_px = np.column_stack([norm_pts[:, 0] * w, norm_pts[:, 1] * h, norm_pts[:, 2] * w])
    expected = normalize_single_hand(pts_px)

    fake_lms = [SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in norm_pts]
    fake_hd = [[SimpleNamespace(category_name="Right", score=0.92)]]

    class FakeMP:
        class ImageFormat:
            SRGB = 1

        @staticmethod
        def Image(image_format: int, data: np.ndarray) -> np.ndarray:
            return data

    class FakeHands:
        def detect(self, _img: np.ndarray) -> SimpleNamespace:
            return SimpleNamespace(hand_landmarks=[fake_lms], handedness=fake_hd)

    class FakeEmptyHands:
        def detect(self, _img: np.ndarray) -> SimpleNamespace:
            return SimpleNamespace(hand_landmarks=[], handedness=[])

    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    feat, label, score = extract_single_hand_features(rgb, FakeHands(), mp=FakeMP)
    assert feat is not None
    np.testing.assert_allclose(feat, expected, rtol=1e-6, atol=1e-6)
    assert label == "Right"
    assert abs(score - 0.92) < 1e-6

    empty_feat, empty_label, empty_score = extract_single_hand_features(
        rgb, FakeEmptyHands(), mp=FakeMP
    )
    assert empty_feat is None
    assert empty_label == ""
    assert empty_score == 0.0


def test_should_record_sample_scheduler_rules() -> None:
    """Enforces recording mode, hand presence, min score for letters, min interval, and target."""
    base = dict(
        is_recording=True,
        hand_present=True,
        handedness_score=0.9,
        is_idle_class=False,
        now=1.0,
        last_sample_time=None,
        min_interval=0.1,
        class_count=0,
        target=5,
    )
    assert should_record_sample(**base) is True
    assert should_record_sample(**{**base, "is_recording": False}) is False
    assert should_record_sample(**{**base, "hand_present": False}) is False
    assert should_record_sample(**{**base, "hand_present": False, "is_idle_class": True}) is False
    assert should_record_sample(**{**base, "handedness_score": 0.5}) is False
    assert should_record_sample(**{**base, "handedness_score": 0.3, "is_idle_class": True}) is True
    assert should_record_sample(**{**base, "last_sample_time": 0.95}) is False
    assert should_record_sample(**{**base, "last_sample_time": 0.90}) is True
    assert should_record_sample(**{**base, "class_count": 5}) is False


def test_recording_session_countdown_target_cycling_and_undo() -> None:
    """Exercises countdown, auto-stop at target, class cycling wrap-around, and undo."""
    sess = RecordingSession(
        classes=("T", "A", "IDLE"),
        signer="alice",
        target=2,
        min_interval=0.1,
        countdown_seconds=3.0,
    )
    # Class cycling wraps forward and backward
    assert sess.current_class == "T"
    assert sess.next_class() == "A"
    assert sess.next_class() == "IDLE"
    assert sess.next_class() == "T"
    assert sess.prev_class() == "IDLE"
    assert sess.next_class() == "T"

    # Start countdown; nothing recorded until countdown expires
    assert sess.toggle_recording(now=10.0) == "countdown"
    feat = np.ones(63, dtype=np.float32)
    rec, done = sess.maybe_record(feat, "Right", 0.9, mono_now=12.0, wall_timestamp=100.0)
    assert (rec, done) == (False, False)

    # Countdown ends at 13.0 -> record first sample
    rec, done = sess.maybe_record(feat, "Right", 0.9, mono_now=13.0, wall_timestamp=101.0)
    assert (rec, done) == (True, False)
    assert sess.mode == "recording"

    # Too soon (< 0.1s) -> skipped
    rec, done = sess.maybe_record(feat, "Right", 0.9, mono_now=13.05, wall_timestamp=101.05)
    assert (rec, done) == (False, False)

    # Second sample hits target=2 -> auto-stops burst
    rec, done = sess.maybe_record(feat * 2, "Right", 0.95, mono_now=13.15, wall_timestamp=101.15)
    assert (rec, done) == (True, True)
    assert sess.mode == "idle"
    assert sess.sample_count == 2
    assert sess.count_for("T") == 2

    # Undo removes entire burst of 2 samples
    assert sess.undo_last_burst() == 2
    assert sess.sample_count == 0
    assert sess.undo_last_burst() == 0


def test_session_save_load_round_trip_and_no_overwrite(tmp_path: Path) -> None:
    """Session files round-trip cleanly without pickle and never overwrite existing paths."""
    dt = datetime(2026, 12, 29, 18, 55, 0)
    p1 = unique_session_path(tmp_path, "tarun", dt=dt)
    spec = {"mediapipe_version": "0.10.35", "det_confidence": 0.5, "mirrored_input": False}
    X = np.arange(2 * 63, dtype=np.float32).reshape(2, 63)
    save_session(
        p1,
        X=X,
        y=np.array([0, 1], dtype=np.int64),
        class_names=["T", "A"],
        handedness=["Right", "Right"],
        handedness_score=np.array([0.9, 0.85], dtype=np.float32),
        timestamps=np.array([1.0, 1.2], dtype=np.float64),
        signer="tarun",
        feature_spec=spec,
    )
    loaded = load_session(p1)
    np.testing.assert_array_equal(loaded["X"], X)
    np.testing.assert_array_equal(loaded["y"], np.array([0, 1], dtype=np.int64))
    assert loaded["class_names"] == ["T", "A"]
    assert loaded["handedness"] == ["Right", "Right"]
    assert loaded["signer"] == "tarun"
    assert loaded["feature_spec"] == spec

    # Same timestamp yields a new path instead of overwriting
    p2 = unique_session_path(tmp_path, "tarun", dt=dt)
    assert p2 != p1
    assert not p2.exists()

    # Save second signer session and check summary table
    save_session(
        tmp_path / "maya_20261229_185600.npz",
        X=X[:1],
        y=np.array([0], dtype=np.int64),
        class_names=["T", "A"],
        handedness=["Left"],
        handedness_score=np.array([0.8], dtype=np.float32),
        timestamps=np.array([2.0], dtype=np.float64),
        signer="maya",
        feature_spec=spec,
    )
    table, num_sessions, total = summarize_sessions(tmp_path)
    assert num_sessions == 2
    assert total == 3
    assert int(table.loc["T", "tarun"]) == 1
    assert int(table.loc["A", "tarun"]) == 1
    assert int(table.loc["T", "maya"]) == 1
    assert int(table.loc["T", "TOTAL"]) == 2
