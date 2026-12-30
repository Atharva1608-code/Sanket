"""Feature variants derived from 63-d hand features (or raw world landmarks).

Pure NumPy only — no MediaPipe or OpenCV imports.
"""

import numpy as np

# 20 anatomical bone vectors forming a tree over the 21 MediaPipe hand landmarks.
BONE_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),       # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # index
    (0, 9), (9, 10), (10, 11), (11, 12),  # middle
    (0, 13), (13, 14), (14, 15), (15, 16),# ring
    (0, 17), (17, 18), (18, 19), (19, 20),# pinky
)

# All 210 unique landmark index pairs (i < j) for pairwise distances.
PAIR_I, PAIR_J = np.triu_indices(21, k=1)

BASE_VARIANTS: tuple[str, ...] = (
    "xyz63",
    "xy42",
    "bones_xyz",
    "bones_xy",
    "dist_xyz",
    "dist_xy",
    "rot_aligned",
    "bones_dist_xyz",
    "bones_dist_xy",
)
WORLD_VARIANTS: tuple[str, ...] = ("world_bones_xyz",)


def available_feature_variants(has_world: bool = False) -> list[str]:
    """Return enabled feature variant names."""
    variants = list(BASE_VARIANTS)
    if has_world:
        variants.extend(WORLD_VARIANTS)
    return variants


def _as_points(X63: np.ndarray) -> np.ndarray:
    arr = np.asarray(X63, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != 63:
        raise ValueError(f"Expected shape (N, 63), got {arr.shape}")
    return arr.reshape(-1, 21, 3)


def unit_bone_vectors(pts: np.ndarray, *, use_z: bool = True, eps: float = 1e-6) -> np.ndarray:
    """Compute 20 unit bone direction vectors from `(N, 21, 3)` landmarks."""
    coords = pts if use_z else pts[:, :, :2]
    parents = [a for a, _b in BONE_EDGES]
    children = [b for _a, b in BONE_EDGES]
    vecs = coords[:, children, :] - coords[:, parents, :]  # (N, 20, D)
    norms = np.linalg.norm(vecs, axis=2, keepdims=True)
    safe_norms = np.where(norms > eps, norms, 1.0)
    unit = np.where(norms > eps, vecs / safe_norms, 0.0)
    return unit.reshape(pts.shape[0], -1).astype(np.float32)


def pairwise_distances(pts: np.ndarray, *, use_z: bool = True) -> np.ndarray:
    """Compute all 210 pairwise Euclidean distances from `(N, 21, 3)` landmarks."""
    coords = pts if use_z else pts[:, :, :2]
    diffs = coords[:, PAIR_I, :] - coords[:, PAIR_J, :]  # (N, 210, D)
    dists = np.linalg.norm(diffs, axis=2)
    return dists.astype(np.float32)


def rotate_align_xy(pts: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Rotate `(N, 21, 3)` landmarks in xy so wrist->middle-MCP points up (0, -1)."""
    rel = pts - pts[:, 0:1, :]
    v = rel[:, 9, :2]  # (N, 2)
    norm = np.linalg.norm(v, axis=1)
    safe = np.where(norm > eps, norm, 1.0)
    # Target angle is -pi/2 (0, -1 in image coordinates where y points down).
    vx = v[:, 0] / safe
    vy = v[:, 1] / safe
    # Rotation R bringing (vx, vy) -> (0, -1):
    # cos(theta) = -vy, sin(theta) = -vx
    cos_t = np.where(norm > eps, -vy, 1.0)
    sin_t = np.where(norm > eps, -vx, 0.0)

    x = rel[:, :, 0]
    y = rel[:, :, 1]
    xr = cos_t[:, None] * x - sin_t[:, None] * y
    yr = sin_t[:, None] * x + cos_t[:, None] * y

    out = rel.copy()
    out[:, :, 0] = xr
    out[:, :, 1] = yr
    return out.reshape(pts.shape[0], 63).astype(np.float32)


def compute_features(
    X63: np.ndarray,
    variant: str,
    *,
    landmarks_world: np.ndarray | None = None,
) -> np.ndarray:
    """Transform `(N, 63)` hand features (or `(N, 21, 3)` world landmarks) into `variant`."""
    if variant == "world_bones_xyz":
        if landmarks_world is None:
            raise ValueError("world_bones_xyz requires landmarks_world")
        wpts = np.asarray(landmarks_world, dtype=np.float32)
        if wpts.ndim == 2:
            wpts = wpts.reshape(1, 21, 3)
        return unit_bone_vectors(wpts, use_z=True)

    pts = _as_points(X63)
    if variant == "xyz63":
        return pts.reshape(-1, 63).astype(np.float32)
    if variant == "xy42":
        return pts[:, :, :2].reshape(-1, 42).astype(np.float32)
    if variant == "bones_xyz":
        return unit_bone_vectors(pts, use_z=True)
    if variant == "bones_xy":
        return unit_bone_vectors(pts, use_z=False)
    if variant == "dist_xyz":
        return pairwise_distances(pts, use_z=True)
    if variant == "dist_xy":
        return pairwise_distances(pts, use_z=False)
    if variant == "rot_aligned":
        return rotate_align_xy(pts)
    if variant == "bones_dist_xyz":
        return np.concatenate(
            [unit_bone_vectors(pts, use_z=True), pairwise_distances(pts, use_z=True)],
            axis=1,
        ).astype(np.float32)
    if variant == "bones_dist_xy":
        return np.concatenate(
            [unit_bone_vectors(pts, use_z=False), pairwise_distances(pts, use_z=False)],
            axis=1,
        ).astype(np.float32)
    raise ValueError(f"Unknown feature variant: {variant!r}")
