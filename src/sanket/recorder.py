"""Pure session-recording state, burst scheduling, and I/O helpers.

Free of MediaPipe and OpenCV imports so all scheduling, cycling, undo, and
serialization logic can be unit-tested without a webcam.
"""

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sanket.config import HAND_FEATURE_DIM

MIN_HANDEDNESS_SCORE_LETTER: float = 0.5
IDLE_CLASS_NAME: str = "IDLE"
SESSION_FORMAT_VERSION: int = 2


def should_record_sample(
    *,
    is_recording: bool,
    hand_present: bool,
    handedness_score: float,
    is_idle_class: bool,
    now: float,
    last_sample_time: float | None,
    min_interval: float,
    class_count: int,
    target: int,
    min_handedness_score: float = MIN_HANDEDNESS_SCORE_LETTER,
) -> bool:
    """Return True if the current frame should be stored as a recorded sample."""
    if not is_recording:
        return False
    if not hand_present:
        return False
    if not is_idle_class and handedness_score <= min_handedness_score:
        return False
    if class_count >= target:
        return False
    if last_sample_time is not None and (now - last_sample_time) + 1e-9 < min_interval:
        return False
    return True


def cycle_class_index(current: int, step: int, num_classes: int) -> int:
    """Wrap-around class index stepping."""
    if num_classes <= 0:
        raise ValueError("num_classes must be >= 1")
    return (current + step) % num_classes


@dataclass
class RecordingSession:
    """Tracks class selection, countdown/burst state, undo history, and samples."""

    classes: tuple[str, ...]
    signer: str
    target: int = 150
    min_interval: float = 0.1
    countdown_seconds: float = 3.0
    min_handedness_score: float = MIN_HANDEDNESS_SCORE_LETTER

    class_index: int = 0
    mode: str = "idle"  # "idle" | "countdown" | "recording"
    countdown_end: float | None = None
    last_sample_time: float | None = None
    current_burst_count: int = 0
    burst_history: list[int] = field(default_factory=list)

    features: list[np.ndarray] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)
    handedness: list[str] = field(default_factory=list)
    handedness_scores: list[float] = field(default_factory=list)
    timestamps: list[float] = field(default_factory=list)
    landmarks_img: list[np.ndarray] = field(default_factory=list)
    landmarks_world: list[np.ndarray] = field(default_factory=list)
    frame_w: list[int] = field(default_factory=list)
    frame_h: list[int] = field(default_factory=list)

    @property
    def current_class(self) -> str:
        return self.classes[self.class_index]

    @property
    def sample_count(self) -> int:
        return len(self.labels)

    def count_for(self, class_name: str) -> int:
        idx = self.classes.index(class_name)
        return sum(1 for lbl in self.labels if lbl == idx)

    def counts_by_class(self) -> dict[str, int]:
        counts = {cls: 0 for cls in self.classes}
        for lbl in self.labels:
            counts[self.classes[lbl]] += 1
        return counts

    def next_class(self) -> str:
        self.stop_burst()
        self.class_index = cycle_class_index(self.class_index, 1, len(self.classes))
        return self.current_class

    def prev_class(self) -> str:
        self.stop_burst()
        self.class_index = cycle_class_index(self.class_index, -1, len(self.classes))
        return self.current_class

    def toggle_recording(self, now: float) -> str:
        """Start countdown if idle, or cancel/stop if in countdown/recording."""
        if self.mode == "idle":
            if self.count_for(self.current_class) >= self.target:
                return "idle"
            self.mode = "countdown"
            self.countdown_end = now + self.countdown_seconds
            self.last_sample_time = None
            self.current_burst_count = 0
        else:
            self.stop_burst()
        return self.mode

    def update_countdown(self, now: float) -> float | None:
        """Advance countdown timer; returns remaining seconds or None if not counting."""
        if self.mode != "countdown" or self.countdown_end is None:
            return None
        remaining = self.countdown_end - now
        if remaining <= 0.0:
            self.mode = "recording"
            self.countdown_end = None
            self.last_sample_time = None
            self.current_burst_count = 0
            return None
        return remaining

    def stop_burst(self) -> bool:
        """End any active countdown/burst. Returns True if samples were recorded."""
        had_burst = self.current_burst_count > 0
        if had_burst:
            self.burst_history.append(self.current_burst_count)
        self.mode = "idle"
        self.countdown_end = None
        self.last_sample_time = None
        self.current_burst_count = 0
        return had_burst

    def maybe_record(
        self,
        feat: np.ndarray | None,
        handedness_label: str,
        handedness_score: float,
        *,
        mono_now: float,
        wall_timestamp: float,
        raw: dict[str, Any] | None = None,
    ) -> tuple[bool, bool]:
        """Try recording one frame.

        Returns `(recorded, burst_completed)` where `burst_completed` is True
        when reaching `target` automatically stops the burst.
        """
        self.update_countdown(mono_now)
        is_idle_cls = self.current_class.upper() == IDLE_CLASS_NAME
        cur_count = self.count_for(self.current_class)
        ok = should_record_sample(
            is_recording=(self.mode == "recording"),
            hand_present=(feat is not None),
            handedness_score=handedness_score,
            is_idle_class=is_idle_cls,
            now=mono_now,
            last_sample_time=self.last_sample_time,
            min_interval=self.min_interval,
            class_count=cur_count,
            target=self.target,
            min_handedness_score=self.min_handedness_score,
        )
        if not ok or feat is None:
            return False, False

        self.features.append(np.asarray(feat, dtype=np.float32).copy())
        self.labels.append(self.class_index)
        self.handedness.append(str(handedness_label))
        self.handedness_scores.append(float(handedness_score))
        self.timestamps.append(float(wall_timestamp))
        if raw is not None:
            self.landmarks_img.append(np.asarray(raw["landmarks_img"], dtype=np.float32).copy())
            self.landmarks_world.append(np.asarray(raw["landmarks_world"], dtype=np.float32).copy())
            self.frame_w.append(int(raw["frame_w"]))
            self.frame_h.append(int(raw["frame_h"]))
        self.last_sample_time = mono_now
        self.current_burst_count += 1

        if (cur_count + 1) >= self.target:
            self.stop_burst()
            return True, True
        return True, False

    def undo_last_burst(self) -> int:
        """Undo the last completed (or active) recording burst. Returns removed count."""
        if self.current_burst_count > 0:
            n = self.current_burst_count
            self.mode = "idle"
            self.countdown_end = None
            self.last_sample_time = None
            self.current_burst_count = 0
        elif self.burst_history:
            n = self.burst_history.pop()
        else:
            return 0

        del self.features[-n:]
        del self.labels[-n:]
        del self.handedness[-n:]
        del self.handedness_scores[-n:]
        del self.timestamps[-n:]
        if self.landmarks_img:
            del self.landmarks_img[-n:]
            del self.landmarks_world[-n:]
            del self.frame_w[-n:]
            del self.frame_h[-n:]
        return n

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Convert accumulated samples to NumPy arrays for saving."""
        X = (
            np.stack(self.features).astype(np.float32)
            if self.features
            else np.zeros((0, HAND_FEATURE_DIM), dtype=np.float32)
        )
        out: dict[str, np.ndarray] = {
            "X": X,
            "y": np.array(self.labels, dtype=np.int64),
            "class_names": np.array(self.classes),
            "handedness": np.array(self.handedness),
            "handedness_score": np.array(self.handedness_scores, dtype=np.float32),
            "timestamps": np.array(self.timestamps, dtype=np.float64),
            "signer": np.array(str(self.signer)),
        }
        if self.landmarks_img:
            out["landmarks_img"] = np.stack(self.landmarks_img).astype(np.float32)
            out["landmarks_world"] = np.stack(self.landmarks_world).astype(np.float32)
            out["frame_w"] = np.array(self.frame_w, dtype=np.int32)
            out["frame_h"] = np.array(self.frame_h, dtype=np.int32)
        return out


def unique_session_path(
    out_dir: Path,
    signer: str,
    dt: datetime | None = None,
) -> Path:
    """Build a non-colliding `<out>/<signer>_<YYYYMMDD_HHMMSS>.npz` path."""
    out_dir = Path(out_dir)
    stamp = (dt or datetime.now()).strftime("%Y%m%d_%H%M%S")
    safe_signer = "".join(c if (c.isalnum() or c in "-_") else "_" for c in signer.strip())
    if not safe_signer:
        raise ValueError("signer name must contain at least one alphanumeric character")
    candidate = out_dir / f"{safe_signer}_{stamp}.npz"
    suffix = 1
    while candidate.exists():
        candidate = out_dir / f"{safe_signer}_{stamp}_{suffix}.npz"
        suffix += 1
    return candidate


def save_session(
    path: Path,
    *,
    X: np.ndarray,
    y: np.ndarray,
    class_names: Sequence[str],
    handedness: Sequence[str],
    handedness_score: np.ndarray,
    timestamps: np.ndarray,
    signer: str,
    feature_spec: dict[str, Any],
    landmarks_img: np.ndarray | None = None,
    landmarks_world: np.ndarray | None = None,
    frame_w: np.ndarray | None = None,
    frame_h: np.ndarray | None = None,
    format_version: int = SESSION_FORMAT_VERSION,
) -> Path:
    """Atomically save a recorded session `.npz` file without using pickle."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.npz")
    payload: dict[str, Any] = {
        "X": np.asarray(X, dtype=np.float32),
        "y": np.asarray(y, dtype=np.int64),
        "class_names": np.array([str(c) for c in class_names]),
        "handedness": np.array([str(h) for h in handedness]),
        "handedness_score": np.asarray(handedness_score, dtype=np.float32),
        "timestamps": np.asarray(timestamps, dtype=np.float64),
        "signer": np.array(str(signer)),
        "feature_spec_json": np.array(json.dumps(feature_spec)),
        "format_version": np.array(int(format_version), dtype=np.int32),
    }
    if landmarks_img is not None:
        payload["landmarks_img"] = np.asarray(landmarks_img, dtype=np.float32)
    if landmarks_world is not None:
        payload["landmarks_world"] = np.asarray(landmarks_world, dtype=np.float32)
    if frame_w is not None:
        payload["frame_w"] = np.asarray(frame_w, dtype=np.int32)
    if frame_h is not None:
        payload["frame_h"] = np.asarray(frame_h, dtype=np.int32)
    np.savez_compressed(tmp_path, **payload)
    os.replace(tmp_path, path)
    return path


def load_session(path: Path) -> dict[str, Any]:
    """Load a v1 (legacy) or v2 (with raw landmarks) session `.npz` file without pickle."""
    with np.load(Path(path), allow_pickle=False) as d:
        files = set(d.files)
        fmt_ver = int(d["format_version"].item()) if "format_version" in files else 1
        result: dict[str, Any] = {
            "X": d["X"],
            "y": d["y"],
            "class_names": d["class_names"].tolist(),
            "handedness": d["handedness"].tolist(),
            "handedness_score": d["handedness_score"],
            "timestamps": d["timestamps"],
            "signer": str(d["signer"].item()),
            "feature_spec": json.loads(str(d["feature_spec_json"].item())),
            "format_version": fmt_ver,
            "landmarks_img": d["landmarks_img"] if "landmarks_img" in files else None,
            "landmarks_world": d["landmarks_world"] if "landmarks_world" in files else None,
            "frame_w": d["frame_w"] if "frame_w" in files else None,
            "frame_h": d["frame_h"] if "frame_h" in files else None,
        }
    return result


def summarize_sessions(sessions_dir: Path) -> tuple[pd.DataFrame, int, int]:
    """Return `(class_by_signer_df, num_sessions, total_samples)`."""
    sessions_dir = Path(sessions_dir)
    files = sorted(sessions_dir.glob("*.npz")) if sessions_dir.is_dir() else []
    if not files:
        return pd.DataFrame(), 0, 0

    rows: list[dict[str, str]] = []
    for path in files:
        sess = load_session(path)
        signer = sess["signer"]
        class_names = sess["class_names"]
        for cls_idx in sess["y"].tolist():
            rows.append({"class": str(class_names[cls_idx]), "signer": signer})

    if not rows:
        return pd.DataFrame(), len(files), 0

    df = pd.DataFrame(rows)
    table = pd.crosstab(df["class"], df["signer"])
    table["TOTAL"] = table.sum(axis=1)
    return table, len(files), len(rows)
