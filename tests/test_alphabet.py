"""Unit tests for single-hand alphabet helpers (no network, no MediaPipe, no OpenCV)."""

import subprocess
import sys
from pathlib import Path

import numpy as np

from sanket.alphabet import HAND_CONNECTIONS, normalize_single_hand, sample_class_images


def test_alphabet_module_does_not_import_mediapipe_or_cv2() -> None:
    """Importing sanket.alphabet loads neither mediapipe nor cv2."""
    code = (
        "import sys; "
        "import sanket.alphabet; "
        "assert 'mediapipe' not in sys.modules; "
        "assert 'cv2' not in sys.modules; "
        "print('OK')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "OK"


def test_hand_connections_valid_indices() -> None:
    """Hard-coded skeleton uses valid 0..20 landmark indices and has 21 edges."""
    assert len(HAND_CONNECTIONS) == 21
    for a, b in HAND_CONNECTIONS:
        assert 0 <= a <= 20
        assert 0 <= b <= 20
        assert a != b


def test_normalize_single_hand_translation_and_scale_invariant() -> None:
    """Same hand shape translated and uniformly scaled gives identical 63-dim features."""
    rng = np.random.default_rng(7)
    hand = rng.normal(loc=100.0, scale=15.0, size=(21, 3)).astype(np.float32)
    hand[9] = hand[0] + np.array([0.0, -30.0, 4.0], dtype=np.float32)

    shift = np.array([45.0, -22.0, 10.0], dtype=np.float32)
    scale_factor = 3.2
    hand_tx = (hand + shift) * scale_factor

    feat_a = normalize_single_hand(hand)
    feat_b = normalize_single_hand(hand_tx)

    assert feat_a.shape == (63,)
    assert feat_a.dtype == np.float32
    np.testing.assert_allclose(feat_a[:3], [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(feat_a, feat_b, rtol=1e-5, atol=1e-5)


def test_normalize_single_hand_zero_wrist_mcp_distance() -> None:
    """Zero wrist-to-middle-MCP distance returns finite zeros without crashing."""
    hand = np.zeros((21, 3), dtype=np.float32)
    hand[5] = [10.0, 5.0, 0.0]
    hand[9] = hand[0]  # zero distance to wrist

    feat = normalize_single_hand(hand)
    assert feat.shape == (63,)
    assert feat.dtype == np.float32
    assert np.isfinite(feat).all()
    np.testing.assert_array_equal(feat, np.zeros(63, dtype=np.float32))


def test_sample_class_images_reproducible(tmp_path: Path) -> None:
    """Fixed seed yields identical image samples on a fake folder tree."""
    for cls in ("A", "B"):
        cls_dir = tmp_path / cls
        cls_dir.mkdir(parents=True)
        for i in range(10):
            (cls_dir / f"{cls}{i}.jpg").write_bytes(b"fake")

    s1 = sample_class_images(tmp_path, ("A", "B"), per_class=4, seed=42)
    s2 = sample_class_images(tmp_path, ("A", "B"), per_class=4, seed=42)
    s3 = sample_class_images(tmp_path, ("A", "B"), per_class=4, seed=99)

    assert s1 == s2
    assert len(s1["A"]) == 4
    assert len(s1["B"]) == 4
    assert (s1["A"] != s3["A"]) or (s1["B"] != s3["B"])
