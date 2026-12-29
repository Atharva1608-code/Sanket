"""Dataset diagnostics and optional contact-sheet generation for Sanket.

Pure summary functions use only NumPy and pandas. OpenCV is imported lazily
inside `save_contact_sheet` so notebooks and training environments do not need it.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sanket.config import LOW_HAND_FRAC_THRESHOLD, POSE_SLICE


def low_hand_counts_by_word(
    meta: pd.DataFrame,
    threshold: float = LOW_HAND_FRAC_THRESHOLD,
) -> pd.Series:
    """Count samples with `hand_frac < threshold` for each word (including zeros)."""
    all_words = sorted(meta["word"].astype(str).unique())
    low = meta[meta["hand_frac"] < threshold]
    counts = low["word"].astype(str).value_counts().reindex(all_words, fill_value=0)
    counts.name = "low_hand_count"
    counts.index.name = "word"
    # Sort descending by count, then alphabetically by word for deterministic output.
    return counts.iloc[
        np.lexsort((counts.index.to_numpy(), -counts.to_numpy()))
    ].astype(int)


def body_found_fraction(X: np.ndarray) -> np.ndarray:
    """Return per-sample fraction of frames where the pose block (126:144) is non-zero."""
    pose_block = np.asarray(X)[:, :, POSE_SLICE]
    return (np.abs(pose_block).sum(axis=2) > 0).mean(axis=1)


def body_detection_summary(
    X: np.ndarray,
    hand_frac: np.ndarray,
    threshold: float = LOW_HAND_FRAC_THRESHOLD,
) -> dict[str, dict[str, float | int]]:
    """Compare body-found frame fraction between low-hand and good samples."""
    body_frac = body_found_fraction(X)
    hf = np.asarray(hand_frac, dtype=np.float64)
    low_mask = hf < threshold
    good_mask = ~low_mask

    def _stats(vals: np.ndarray) -> dict[str, float | int]:
        if vals.size == 0:
            return {"count": 0, "mean": float("nan"), "min": float("nan"), "max": float("nan")}
        return {
            "count": int(vals.size),
            "mean": float(vals.mean()),
            "min": float(vals.min()),
            "max": float(vals.max()),
        }

    return {
        "low_hand": _stats(body_frac[low_mask]),
        "good": _stats(body_frac[good_mask]),
    }


def split_counts_by_word(meta: pd.DataFrame) -> pd.DataFrame:
    """Return per-word clip counts broken down by dataset split."""
    return meta.groupby(["word", "split"]).size().unstack(fill_value=0)


def save_contact_sheet(
    video_path: str | Path,
    out_path: str | Path,
    num_frames: int = 6,
    target_height: int = 240,
) -> dict[str, Any]:
    """Save a horizontal JPEG strip of evenly spaced frames from a video."""
    import cv2

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"No frames decoded from {video_path}")

    frame_count = len(frames)
    indices = np.linspace(0, frame_count - 1, num_frames).round().astype(int)
    strip_frames: list[np.ndarray] = []
    brightness_values: list[float] = []
    for idx in indices:
        frame = frames[int(idx)]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness_values.append(float(gray.mean()))
        h, w = frame.shape[:2]
        if h != target_height:
            scale = target_height / float(h)
            frame = cv2.resize(frame, (max(1, int(round(w * scale))), target_height))
        strip_frames.append(frame)

    strip = np.concatenate(strip_frames, axis=1)
    ok = cv2.imwrite(str(out_path), strip)
    if not ok:
        raise IOError(f"Failed to write contact sheet to {out_path}")

    return {
        "path": out_path,
        "frame_count": frame_count,
        "mean_brightness": float(np.mean(brightness_values)),
    }
