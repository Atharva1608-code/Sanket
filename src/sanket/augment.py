"""Sequence augmentations for Sanket word training.

Uses NumPy only (no MediaPipe, OpenCV, or PyTorch).
"""

import numpy as np

from sanket.config import FLAGS_SLICE, HAND0_SLICE, HAND1_SLICE

COORD_END: int = 144  # hands (0:126) + pose (126:144); excludes hand flags (144:146)
HAND_END: int = HAND1_SLICE.stop
HAND_START: int = HAND0_SLICE.start


def augment_sequence(
    seq: np.ndarray,
    rng: np.random.Generator,
    *,
    min_crop_frac: float = 0.8,
    max_crop_frac: float = 1.0,
    scale_low: float = 0.9,
    scale_high: float = 1.1,
    noise_sigma: float = 0.01,
    hand_drop_prob: float = 0.5,
    hand_drop_min_frames: int = 1,
    hand_drop_max_frames: int = 5,
) -> np.ndarray:
    """Return an augmented copy of a `(T, F)` sequence without modifying `seq`."""
    x = np.array(seq, dtype=np.float32, copy=True)
    num_frames = x.shape[0]

    # 1. Random time crop (80-100% of frames), resampled back to T
    crop_frac = float(rng.uniform(min_crop_frac, max_crop_frac))
    crop_len = max(1, min(num_frames, int(round(num_frames * crop_frac))))
    if crop_len < num_frames:
        start = int(rng.integers(0, num_frames - crop_len + 1))
        cropped = x[start : start + crop_len]
        idx = np.linspace(0, crop_len - 1, num_frames).round().astype(int)
        x = cropped[idx].copy()

    # 2. Global scale and Gaussian noise on coordinate features (0:144)
    scale = float(rng.uniform(scale_low, scale_high))
    x[:, :COORD_END] *= scale
    noise = rng.normal(loc=0.0, scale=noise_sigma, size=x[:, :COORD_END].shape)
    x[:, :COORD_END] += noise.astype(np.float32)

    # 3. Hand dropout on 1-5 random frames with probability 0.5
    if rng.random() < hand_drop_prob and num_frames > 0:
        max_k = min(hand_drop_max_frames, num_frames)
        min_k = min(hand_drop_min_frames, max_k)
        k = int(rng.integers(min_k, max_k + 1))
        drop_idx = rng.choice(num_frames, size=k, replace=False)
        x[drop_idx, HAND_START:HAND_END] = 0.0
        x[drop_idx, FLAGS_SLICE] = 0.0

    return x.astype(np.float32, copy=False)
