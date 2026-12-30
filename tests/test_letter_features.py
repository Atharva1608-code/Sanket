"""Unit tests for raw v2 sessions, letter feature variants, and mirror verification."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sanket.alphabet import extract_single_hand_features, normalize_single_hand
from sanket.letter_features import (
    BONE_EDGES,
    available_feature_variants,
    compute_features,
    rotate_align_xy,
)
from sanket.letters import mirror_features
from sanket.recorder import load_session, save_session


def test_letter_features_does_not_import_mediapipe_or_cv2() -> None:
    """Importing sanket.letter_features loads neither mediapipe nor cv2."""
    code = (
        "import sys; "
        "import sanket.letter_features; "
        "assert 'mediapipe' not in sys.modules; "
        "assert 'cv2' not in sys.modules; "
        "print('OK')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "OK"


def test_load_old_v1_and_new_v2_session_formats(tmp_path: Path) -> None:
    """Both legacy v1 sessions (no raw fields) and v2 sessions (with raw) load cleanly."""
    # Fake v1 file saved directly without format_version / raw arrays
    v1_path = tmp_path / "old_session.npz"
    X = np.zeros((2, 63), dtype=np.float32)
    np.savez_compressed(
        v1_path,
        X=X,
        y=np.array([0, 1], dtype=np.int64),
        class_names=np.array(["A", "T"]),
        handedness=np.array(["Right", "Right"]),
        handedness_score=np.array([0.9, 0.9], dtype=np.float32),
        timestamps=np.array([1.0, 2.0], dtype=np.float64),
        signer=np.array("old_user"),
        feature_spec_json=np.array('{"mediapipe_version": "0.10.35"}'),
    )
    v1 = load_session(v1_path)
    assert v1["format_version"] == 1
    assert v1["landmarks_img"] is None
    assert v1["landmarks_world"] is None
    assert v1["frame_w"] is None
    assert v1["frame_h"] is None

    # v2 file with raw landmarks
    v2_path = tmp_path / "new_session.npz"
    lm_img = np.random.default_rng(0).uniform(0, 1, size=(2, 21, 3)).astype(np.float32)
    lm_world = np.random.default_rng(1).normal(size=(2, 21, 3)).astype(np.float32)
    save_session(
        v2_path,
        X=X,
        y=np.array([0, 1], dtype=np.int64),
        class_names=["A", "T"],
        handedness=["Right", "Left"],
        handedness_score=np.array([0.95, 0.85], dtype=np.float32),
        timestamps=np.array([10.0, 11.0], dtype=np.float64),
        signer="new_user",
        feature_spec={"mediapipe_version": "0.10.35"},
        landmarks_img=lm_img,
        landmarks_world=lm_world,
        frame_w=np.array([640, 640], dtype=np.int32),
        frame_h=np.array([480, 480], dtype=np.int32),
    )
    v2 = load_session(v2_path)
    assert v2["format_version"] == 2
    np.testing.assert_array_equal(v2["landmarks_img"], lm_img)
    np.testing.assert_array_equal(v2["landmarks_world"], lm_world)
    np.testing.assert_array_equal(v2["frame_w"], np.array([640, 640], dtype=np.int32))
    np.testing.assert_array_equal(v2["frame_h"], np.array([480, 480], dtype=np.int32))


def test_extract_single_hand_features_return_raw_keeps_63d_identical() -> None:
    """Enabling return_raw preserves bit-identical 63-d features and returns img/world arrays."""
    rng = np.random.default_rng(9)
    norm_pts = rng.uniform(0.1, 0.9, size=(21, 3)).astype(np.float32)
    world_pts = rng.normal(scale=0.05, size=(21, 3)).astype(np.float32)
    h, w = 240, 320
    pts_px = np.column_stack([norm_pts[:, 0] * w, norm_pts[:, 1] * h, norm_pts[:, 2] * w])
    expected = normalize_single_hand(pts_px)

    fake_img = [SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in norm_pts]
    fake_world = [SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in world_pts]
    fake_hd = [[SimpleNamespace(category_name="Right", score=0.91)]]

    class FakeMP:
        class ImageFormat:
            SRGB = 1

        @staticmethod
        def Image(image_format: int, data: np.ndarray) -> np.ndarray:
            return data

    class FakeHands:
        def detect(self, _img: np.ndarray) -> SimpleNamespace:
            return SimpleNamespace(
                hand_landmarks=[fake_img],
                hand_world_landmarks=[fake_world],
                handedness=fake_hd,
            )

    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    feat, _pts, label, score, raw = extract_single_hand_features(
        rgb, FakeHands(), mp=FakeMP, return_raw=True
    )
    assert feat is not None and raw is not None
    np.testing.assert_array_equal(feat, expected)
    assert label == "Right"
    assert abs(score - 0.91) < 1e-6
    assert raw["landmarks_img"].shape == (21, 3)
    assert raw["landmarks_world"].shape == (21, 3)
    assert (raw["frame_w"], raw["frame_h"]) == (w, h)


def _rotate_pts_xy(pts: np.ndarray, angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    out = pts.copy()
    x, y = pts[:, :, 0], pts[:, :, 1]
    out[:, :, 0] = c * x - s * y
    out[:, :, 1] = s * x + c * y
    return out


def test_feature_variants_shapes_and_invariances() -> None:
    """Checks shapes, scale invariance for bones, rot/mirror invariance for dist, and rot alignment."""
    assert len(BONE_EDGES) == 20
    assert "world_bones_xyz" not in available_feature_variants(has_world=False)
    assert "world_bones_xyz" in available_feature_variants(has_world=True)

    rng = np.random.default_rng(12)
    pts = rng.normal(loc=0.0, scale=0.5, size=(3, 21, 3)).astype(np.float32)
    pts[:, 0, :] = 0.0
    pts[:, 9, :] = np.array([0.4, -0.3, 0.05], dtype=np.float32)
    X63 = pts.reshape(3, 63)

    expected_dims = {
        "xyz63": 63,
        "xy42": 42,
        "bones_xyz": 60,
        "bones_xy": 40,
        "dist_xyz": 210,
        "dist_xy": 210,
        "rot_aligned": 63,
        "bones_dist_xyz": 270,
        "bones_dist_xy": 250,
    }
    for name, dim in expected_dims.items():
        feat = compute_features(X63, name)
        assert feat.shape == (3, dim)
        assert feat.dtype == np.float32

    # Bones invariant to uniform scale
    X_scaled = (pts * 2.7).reshape(3, 63)
    np.testing.assert_allclose(
        compute_features(X63, "bones_xyz"),
        compute_features(X_scaled, "bones_xyz"),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        compute_features(X63, "bones_xy"),
        compute_features(X_scaled, "bones_xy"),
        atol=1e-5,
    )

    # Distances invariant to xy rotation and mirroring
    X_rot = _rotate_pts_xy(pts, angle_rad=1.1).reshape(3, 63)
    X_mir = mirror_features(X63)
    np.testing.assert_allclose(
        compute_features(X63, "dist_xyz"),
        compute_features(X_rot, "dist_xyz"),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        compute_features(X63, "dist_xy"),
        compute_features(X_rot, "dist_xy"),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        compute_features(X63, "dist_xyz"),
        compute_features(X_mir, "dist_xyz"),
        atol=1e-5,
    )

    # rot_aligned makes wrist -> middle-MCP point straight up (0, -norm)
    aligned = rotate_align_xy(pts).reshape(3, 21, 3)
    np.testing.assert_allclose(aligned[:, 9, 0], 0.0, atol=1e-5)
    assert np.all(aligned[:, 9, 1] < 0.0)


def test_mirrored_test_set_differs_from_raw() -> None:
    """Verifies mirrored evaluation inputs genuinely negate x and differ from raw."""
    rng = np.random.default_rng(99)
    X_raw = rng.normal(loc=0.5, scale=0.3, size=(5, 63)).astype(np.float32)
    X_raw[:, 0] = 0.0  # wrist x is 0
    X_mir = mirror_features(X_raw)
    np.testing.assert_array_equal(X_mir[:, 0::3], -X_raw[:, 0::3])
    assert not np.allclose(X_raw, X_mir)
