"""Landmark extraction and normalization for Sanket.

MediaPipe and OpenCV are imported lazily inside the functions that need them so
pure-numpy normalization helpers and training code can run without them.
"""

import logging
import sys
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sanket.config import (
    DEFAULT_DET_CONFIDENCE,
    DEFAULT_PRES_CONFIDENCE,
    FEATURE_DIM,
    FLAGS_SLICE,
    HAND_FEATURE_DIM,
    HAND_MODEL_URL,
    LEFT_SHOULDER_POS,
    MAX_WIDTH,
    MP_MODELS_DIR,
    NUM_HANDS,
    POSE_FEATURE_DIM,
    POSE_IDX,
    POSE_MODEL_URL,
    RIGHT_SHOULDER_POS,
    STRIDE,
    SWAP_HANDS,
    T,
)

logger = logging.getLogger(__name__)


def compute_shoulder_transform(
    pose_pts: np.ndarray,
    left_idx: int = LEFT_SHOULDER_POS,
    right_idx: int = RIGHT_SHOULDER_POS,
) -> tuple[np.ndarray, float]:
    """Compute shoulder midpoint (centre) and shoulder distance (scale) in pixels."""
    left = np.asarray(pose_pts[left_idx], dtype=np.float32)
    right = np.asarray(pose_pts[right_idx], dtype=np.float32)
    centre = (left + right) / 2.0
    scale = float(np.linalg.norm(left - right))
    return centre, scale


def normalize_pose_points(
    pose_pts: np.ndarray,
    centre: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Centre (x, y) pose points on `centre` and divide by `scale`."""
    pts = np.asarray(pose_pts, dtype=np.float32)
    c = np.asarray(centre, dtype=np.float32)
    return ((pts - c) / scale).astype(np.float32).flatten()


def normalize_hand_points(
    hand_pts_px: np.ndarray,
    centre: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Normalize (21, 3) hand points (x*w, y*h, z*w) using shoulder centre and scale."""
    pts = np.asarray(hand_pts_px, dtype=np.float32).copy()
    c = np.asarray(centre, dtype=np.float32)
    pts[:, :2] -= c
    pts /= scale
    return pts.astype(np.float32).flatten()


def assemble_frame_vector(
    hand_slots: Sequence[np.ndarray],
    pose_feat: np.ndarray,
    flags: Sequence[float],
) -> np.ndarray:
    """Concatenate hand slots, pose features, and hand flags into an F=146 vector."""
    slot0 = np.asarray(hand_slots[0], dtype=np.float32)
    slot1 = np.asarray(hand_slots[1], dtype=np.float32)
    pose = np.asarray(pose_feat, dtype=np.float32)
    flag_arr = np.asarray(flags, dtype=np.float32)
    vec = np.concatenate([slot0, slot1, pose, flag_arr]).astype(np.float32)
    if vec.shape != (FEATURE_DIM,):
        raise ValueError(f"Expected frame vector shape ({FEATURE_DIM},), got {vec.shape}")
    return vec


def resample_sequence(feats: Sequence[np.ndarray], target_len: int = T) -> np.ndarray:
    """Resample a sequence of frame feature vectors to `target_len` using np.linspace."""
    idx = np.linspace(0, len(feats) - 1, target_len).round().astype(int)
    return np.stack([feats[k] for k in idx]).astype(np.float32)


def hand_presence_fraction(seq: np.ndarray) -> float:
    """Fraction of frames where at least one hand presence flag is > 0."""
    return float((seq[:, FLAGS_SLICE].max(axis=1) > 0).mean())


def ensure_model(url: str, model_dir: Path = MP_MODELS_DIR) -> Path:
    """Return path to a MediaPipe .task model, downloading it if missing."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / url.rsplit("/", maxsplit=1)[-1]
    if not path.exists():
        logger.info("Downloading %s", path.name)
        print("Downloading", path.name)
        try:
            urllib.request.urlretrieve(url, path)
        except Exception as exc:
            raise RuntimeError(
                f"Could not download {url} ({exc}). Get the current link from the "
                "MediaPipe docs (HandLandmarker / PoseLandmarker) and update the URL."
            ) from exc
    return path


def make_landmarkers(
    det: float = DEFAULT_DET_CONFIDENCE,
    pres: float = DEFAULT_PRES_CONFIDENCE,
    model_dir: Path = MP_MODELS_DIR,
    num_hands: int = NUM_HANDS,
) -> tuple[Any, Any, Any]:
    """Create MediaPipe Tasks HandLandmarker and PoseLandmarker in IMAGE mode.

    Fixes the original notebook bug where detection and presence thresholds were
    hard-coded to 0.5 instead of using `det` and `pres`.
    """
    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision

    print("python", sys.version.split()[0], "| mediapipe", mp.__version__)
    hand_path = ensure_model(HAND_MODEL_URL, model_dir=model_dir)
    pose_path = ensure_model(POSE_MODEL_URL, model_dir=model_dir)

    def build(with_mode: bool) -> tuple[Any, Any]:
        mode = {"running_mode": vision.RunningMode.IMAGE} if with_mode else {}
        hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=str(hand_path)),
                num_hands=num_hands,
                min_hand_detection_confidence=det,
                min_hand_presence_confidence=pres,
                **mode,
            )
        )
        pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=str(pose_path)),
                num_poses=1,
                min_pose_detection_confidence=det,
                min_pose_presence_confidence=pres,
                **mode,
            )
        )
        return hands, pose

    try:
        hands, pose = build(True)
    except Exception as exc:
        logger.warning("Creating with running_mode failed: %r -> retrying without it", exc)
        print(
            "Creating with running_mode failed:",
            repr(exc),
            "-> retrying without it (defaults to image mode)",
        )
        hands, pose = build(False)

    # Smoke test on a blank frame: should run and return empty lists
    blank = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((240, 320, 3), np.uint8))
    hr, pr = hands.detect(blank), pose.detect(blank)
    print(
        "smoke test OK:",
        type(hr).__name__,
        len(hr.hand_landmarks),
        type(pr).__name__,
        len(pr.pose_landmarks),
    )
    return mp, hands, pose


def frame_features(
    rgb: np.ndarray,
    mp: Any,
    hands: Any,
    pose: Any,
    state: dict[str, Any],
    swap_hands: bool = SWAP_HANDS,
) -> np.ndarray:
    """Extract the 146-dim normalized landmark vector for a single RGB frame.

    Known limitation (preserved intentionally from the legacy notebook):
    returns all zeros until the first pose with shoulder distance > 1e-3 is
    detected, skipping hand detection on those earlier frames.
    """
    h, w = rgb.shape[:2]
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

    pr = pose.detect(mp_img)
    pts: np.ndarray | None = None
    if pr.pose_landmarks:
        lm = pr.pose_landmarks[0]
        pts = np.array([[lm[i].x * w, lm[i].y * h] for i in POSE_IDX], np.float32)
        c, s = compute_shoulder_transform(pts)
        if s > 1e-3:
            state["c"], state["s"] = c, s

    # Known limitation: all zeros returned until first valid pose is found.
    if "c" not in state:
        return np.zeros(FEATURE_DIM, np.float32)

    c, s = state["c"], state["s"]
    pose_feat = np.zeros(POSE_FEATURE_DIM, np.float32)
    if pts is not None:
        pose_feat = normalize_pose_points(pts, c, s)

    slots = [
        np.zeros(HAND_FEATURE_DIM, np.float32),
        np.zeros(HAND_FEATURE_DIM, np.float32),
    ]
    flags = [0.0, 0.0]
    hr = hands.detect(mp_img)
    for lms, hd in zip(hr.hand_landmarks, hr.handedness):
        is_left = hd[0].category_name == "Left"
        slot = 0 if (is_left != swap_hands) else 1
        pts_px = np.array([[l.x * w, l.y * h, l.z * w] for l in lms], np.float32)
        slots[slot] = normalize_hand_points(pts_px, c, s)
        flags[slot] = 1.0

    return assemble_frame_vector(slots, pose_feat, flags)


def video_to_sequence(
    path: str | Path,
    mp: Any,
    hands: Any,
    pose: Any,
    stride: int = STRIDE,
    max_width: int = MAX_WIDTH,
    target_len: int = T,
    swap_hands: bool = SWAP_HANDS,
) -> np.ndarray | None:
    """Decode a video file, extract strided frame features, and resample to `target_len`."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    feats: list[np.ndarray] = []
    state: dict[str, Any] = {}
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % stride == 0:
                if frame.shape[1] > max_width:
                    f = max_width / frame.shape[1]
                    frame = cv2.resize(frame, None, fx=f, fy=f)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                feats.append(frame_features(rgb, mp, hands, pose, state, swap_hands=swap_hands))
            i += 1
    finally:
        cap.release()

    if not feats:
        return None
    return resample_sequence(feats, target_len=target_len)
