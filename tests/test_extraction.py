"""Unit tests for the refactored extraction pipeline (no network, no MediaPipe)."""

import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sanket.asl_citizen import map_vocabulary
from sanket.config import (
    DEFAULT_DET_CONFIDENCE,
    DEFAULT_PRES_CONFIDENCE,
    FEATURE_DIM,
    FLAGS_SLICE,
    HAND0_SLICE,
    HAND1_SLICE,
    POSE_SLICE,
    T,
    load_vocab,
)
from sanket.dataset import consolidate, load_words_dataset, save_clip
from sanket.features import (
    assemble_frame_vector,
    compute_shoulder_transform,
    make_landmarkers,
    normalize_hand_points,
    normalize_pose_points,
    resample_sequence,
)


def test_hand_normalization_translation_and_scale_invariant() -> None:
    """Same hand shape translated and uniformly scaled yields identical features."""
    rng = np.random.default_rng(42)
    hand = rng.normal(loc=100.0, scale=20.0, size=(21, 3)).astype(np.float32)
    centre = np.array([200.0, 150.0], dtype=np.float32)
    scale = 80.0

    shift = np.array([55.0, -30.0], dtype=np.float32)
    factor = 2.5

    hand_tx = hand.copy()
    hand_tx[:, :2] = (hand[:, :2] + shift) * factor
    hand_tx[:, 2] = hand[:, 2] * factor
    centre_tx = (centre + shift) * factor
    scale_tx = scale * factor

    norm_a = normalize_hand_points(hand, centre, scale)
    norm_b = normalize_hand_points(hand_tx, centre_tx, scale_tx)

    assert norm_a.shape == (63,)
    assert norm_a.dtype == np.float32
    np.testing.assert_allclose(norm_a, norm_b, rtol=1e-5, atol=1e-5)


def test_pose_normalization_and_shoulder_transform() -> None:
    """Shoulders map symmetrically to (-0.5, 0) and (+0.5, 0) around the origin."""
    pose_pts = np.zeros((9, 2), dtype=np.float32)
    pose_pts[3] = [100.0, 200.0]  # left shoulder (pose 11)
    pose_pts[4] = [180.0, 200.0]  # right shoulder (pose 12)
    pose_pts[0] = [140.0, 120.0]  # nose

    centre, scale = compute_shoulder_transform(pose_pts)
    np.testing.assert_allclose(centre, [140.0, 200.0])
    np.testing.assert_allclose(scale, 80.0)

    norm = normalize_pose_points(pose_pts, centre, scale).reshape(9, 2)
    np.testing.assert_allclose(norm[3], [-0.5, 0.0], atol=1e-6)
    np.testing.assert_allclose(norm[4], [0.5, 0.0], atol=1e-6)
    np.testing.assert_allclose(norm[0], [0.0, -1.0], atol=1e-6)


def test_frame_feature_layout_length_146() -> None:
    """Frame vector has length 146 with exact spec slice layout."""
    slot0 = np.full(63, 1.0, dtype=np.float32)
    slot1 = np.full(63, 2.0, dtype=np.float32)
    pose = np.full(18, 3.0, dtype=np.float32)
    flags = [1.0, 0.0]

    vec = assemble_frame_vector([slot0, slot1], pose, flags)
    assert vec.shape == (FEATURE_DIM,)
    assert vec.shape == (146,)
    assert vec.dtype == np.float32
    np.testing.assert_array_equal(vec[HAND0_SLICE], slot0)
    np.testing.assert_array_equal(vec[HAND1_SLICE], slot1)
    np.testing.assert_array_equal(vec[POSE_SLICE], pose)
    np.testing.assert_array_equal(vec[FLAGS_SLICE], np.array(flags, dtype=np.float32))


def test_resample_sequence_shape() -> None:
    """Resampling maps arbitrary clip lengths to (T, 146) float32."""
    frames = [np.full(FEATURE_DIM, float(i), dtype=np.float32) for i in range(17)]
    seq = resample_sequence(frames, target_len=T)
    assert seq.shape == (T, FEATURE_DIM)
    assert seq.dtype == np.float32
    assert seq[0, 0] == 0.0
    assert seq[-1, 0] == 16.0


def test_make_landmarkers_defaults_and_signature() -> None:
    """make_landmarkers exposes det and pres parameters defaulting to 0.5."""
    sig = inspect.signature(make_landmarkers)
    assert sig.parameters["det"].default == DEFAULT_DET_CONFIDENCE == 0.5
    assert sig.parameters["pres"].default == DEFAULT_PRES_CONFIDENCE == 0.5


def test_consolidate_fake_clips(tmp_path: Path) -> None:
    """consolidate() writes exact keys, shapes, labels, metadata, and spec."""
    rng = np.random.default_rng(0)
    seq_a = rng.normal(size=(T, FEATURE_DIM)).astype(np.float32)
    seq_a[:, FLAGS_SLICE] = 1.0
    seq_b = rng.normal(size=(T, FEATURE_DIM)).astype(np.float32)
    seq_b[:, FLAGS_SLICE] = 0.0
    seq_c = rng.normal(size=(T, FEATURE_DIM)).astype(np.float32)
    seq_c[:16, FLAGS_SLICE] = 1.0
    seq_c[16:, FLAGS_SLICE] = 0.0

    save_clip(tmp_path, seq_a, word="NAME", gloss="name", signer="P1", split="train", video="v1")
    save_clip(tmp_path, seq_b, word="HELLO", gloss="hello", signer="P2", split="val", video="v2")
    save_clip(tmp_path, seq_c, word="HELLO", gloss="hello", signer="P3", split="test", video="v3")

    vocab = load_vocab()
    result = consolidate(
        tmp_path,
        mp_version="0.10.35",
        det_confidence=0.3,
        pres_confidence=0.4,
        vocab=vocab,
    )
    assert result is not None

    npz_path = tmp_path / "sanket_words.npz"
    labels_path = tmp_path / "labels.json"
    spec_path = tmp_path / "feature_spec.json"
    meta_path = tmp_path / "meta.csv"
    assert npz_path.exists()
    assert labels_path.exists()
    assert spec_path.exists()
    assert meta_path.exists()

    loaded = load_words_dataset(npz_path)
    assert set(loaded.keys()) == {"X", "y", "signer", "split", "hand_frac", "labels"}
    assert loaded["X"].shape == (3, T, FEATURE_DIM)
    assert loaded["X"].dtype == np.float32
    assert loaded["y"].shape == (3,)
    assert loaded["signer"].shape == (3,)
    assert loaded["split"].shape == (3,)
    assert loaded["hand_frac"].shape == (3,)

    expected_labels = {"HELLO": 0, "NAME": 1}
    assert json.loads(labels_path.read_text(encoding="utf-8")) == expected_labels
    assert loaded["labels"] == expected_labels
    # Files sorted alphabetically: HELLO__v2, HELLO__v3, NAME__v1
    np.testing.assert_array_equal(loaded["y"], np.array([0, 0, 1]))
    np.testing.assert_allclose(loaded["hand_frac"], [0.0, 0.5, 1.0])

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    assert spec["T"] == 32
    assert spec["STRIDE"] == 2
    assert spec["F"] == 146
    assert spec["pose_idx"] == [0, 9, 10, 11, 12, 13, 14, 15, 16]
    assert spec["det_confidence"] == 0.3
    assert spec["pres_confidence"] == 0.4
    assert spec["mediapipe_version"] == "0.10.35"

    meta = pd.read_csv(meta_path)
    assert list(meta.columns) == ["video", "word", "signer", "split", "hand_frac"]
    assert len(meta) == 3


def test_every_vocab_alias_maps_to_expected_word() -> None:
    """Every alias in configs/vocab.yaml maps cleanly to its parent word."""
    vocab = load_vocab()
    rows = []
    expected = []
    for word, aliases in vocab.items():
        for alias in aliases:
            # Test uppercase and padded whitespace just like real CSV glosses
            rows.append(
                {
                    "Participant ID": "P1",
                    "Video file": f"{alias}.mp4",
                    "Gloss": f" {alias.upper()} ",
                    "split": "train",
                }
            )
            expected.append(word)
    rows.append(
        {
            "Participant ID": "P1",
            "Video file": "unrelated.mp4",
            "Gloss": "APPLE",
            "split": "train",
        }
    )
    expected.append(None)

    df = pd.DataFrame(rows)
    mapped, gloss_col, vid_col, signer_col = map_vocabulary(df, vocab)
    assert (gloss_col, vid_col, signer_col) == ("Gloss", "Video file", "Participant ID")
    actual = [None if pd.isna(v) else v for v in mapped["word"].tolist()]
    assert actual == expected
