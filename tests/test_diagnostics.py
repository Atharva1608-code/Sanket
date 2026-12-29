"""Unit tests for dataset diagnostics (no network, no MediaPipe, no OpenCV)."""

import numpy as np
import pandas as pd

from sanket.config import FEATURE_DIM, POSE_SLICE, T
from sanket.diagnostics import (
    body_detection_summary,
    low_hand_counts_by_word,
    split_counts_by_word,
)


def test_low_hand_counts_by_word() -> None:
    """Counts samples strictly below threshold per word, including zero-count words."""
    meta = pd.DataFrame(
        {
            "video": ["v1", "v2", "v3", "v4", "v5", "v6"],
            "word": ["ME", "ME", "ME", "YOU", "HELLO", "HELLO"],
            "signer": ["P1", "P2", "P3", "P1", "P2", "P3"],
            "split": ["train", "val", "test", "train", "train", "test"],
            "hand_frac": [0.0, 0.29, 0.30, 0.10, 0.50, 0.95],
        }
    )
    counts = low_hand_counts_by_word(meta, threshold=0.3)
    assert counts.to_dict() == {"ME": 2, "YOU": 1, "HELLO": 0}
    assert int(counts.sum()) == 3


def test_body_detection_summary() -> None:
    """Computes exact non-zero pose-block fractions for low-hand vs good clips."""
    X = np.zeros((3, T, FEATURE_DIM), dtype=np.float32)
    # Sample 0 (low-hand): pose present in 16 / 32 frames = 0.5
    X[0, :16, POSE_SLICE] = 1.0
    # Sample 1 (low-hand): pose present in 32 / 32 frames = 1.0
    X[1, :, POSE_SLICE] = 0.5
    # Sample 2 (good): pose present in 24 / 32 frames = 0.75
    X[2, :24, POSE_SLICE] = 1.0
    hand_frac = np.array([0.1, 0.2, 0.8])

    summary = body_detection_summary(X, hand_frac, threshold=0.3)
    assert summary["low_hand"]["count"] == 2
    assert summary["low_hand"]["mean"] == 0.75
    assert summary["low_hand"]["min"] == 0.5
    assert summary["low_hand"]["max"] == 1.0
    assert summary["good"]["count"] == 1
    assert summary["good"]["mean"] == 0.75


def test_split_counts_by_word() -> None:
    """Split table counts clips accurately by word and split."""
    meta = pd.DataFrame(
        {
            "word": ["ME", "ME", "YOU"],
            "split": ["train", "test", "train"],
        }
    )
    table = split_counts_by_word(meta)
    assert table.loc["ME", "train"] == 1
    assert table.loc["ME", "test"] == 1
    assert table.loc["YOU", "train"] == 1
    assert table.loc["YOU", "test"] == 0
