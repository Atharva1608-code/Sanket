"""Single-hand letter dataset loading, mirror augmentation, and sklearn classifiers.

Kept free of MediaPipe and OpenCV imports so training and tests run without them.
"""

import json
import string
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sanket.config import HAND_FEATURE_DIM, LOCKED_TEST_LIST_PATH
from sanket.letter_features import compute_features
from sanket.recorder import load_session

FULL_ALPHABET_PLUS_EXTRAS: tuple[str, ...] = tuple(string.ascii_uppercase) + ("8", "IDLE")


def load_locked_test_names(path: Path = LOCKED_TEST_LIST_PATH) -> list[str]:
    """Read locked test session filenames from `configs/locked_test.txt`."""
    path = Path(path)
    if not path.exists():
        return []
    names: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        names.append(Path(line).name)
    return names


def append_locked_session(
    session_file: str | Path,
    path: Path = LOCKED_TEST_LIST_PATH,
) -> str:
    """Append a session filename to `locked_test.txt`, refusing duplicates."""
    name = Path(session_file).name
    if not name:
        raise ValueError("session_file cannot be empty")
    existing = load_locked_test_names(path)
    if name in existing:
        raise ValueError(f"Session is already locked: {name}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = path.read_text(encoding="utf-8") if path.exists() else ""
    sep = "" if (not content or content.endswith("\n")) else "\n"
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(f"{sep}{name}\n")
    return name


def check_no_locked_in_training(
    train_paths: Sequence[Path],
    locked_names: Sequence[str],
) -> None:
    """Raise ValueError if any locked test session file is present in `train_paths`."""
    locked_set = {Path(n).name for n in locked_names}
    found = sorted({Path(p).name for p in train_paths if Path(p).name in locked_set})
    if found:
        raise ValueError(f"Locked test session(s) cannot be used for training: {found}")


def repeat_samples(
    X: np.ndarray,
    y: np.ndarray,
    repeat: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Repeat `(X, y)` arrays `repeat` times along axis 0."""
    if repeat < 1:
        raise ValueError("repeat must be >= 1")
    if len(y) == 0 or repeat == 1:
        return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64)
    return (
        np.tile(np.asarray(X, dtype=np.float32), (repeat, 1)),
        np.tile(np.asarray(y, dtype=np.int64), repeat),
    )


def mirror_features(X: np.ndarray) -> np.ndarray:
    """Flip x-coordinates (indices 0, 3, 6, ...) of wrist-centred 63-dim hand features.

    Supports both `(63,)` and `(N, 63)` arrays and never mutates the input.
    """
    arr = np.asarray(X, dtype=np.float32).copy()
    if arr.shape[-1] != HAND_FEATURE_DIM:
        raise ValueError(f"Expected last dimension {HAND_FEATURE_DIM}, got {arr.shape}")
    arr[..., 0::3] = -arr[..., 0::3]
    return arr


def build_union_labels(*class_lists: Sequence[str]) -> dict[str, int]:
    """Build a deterministic sorted union label map `{class_name: id}`."""
    names = set(FULL_ALPHABET_PLUS_EXTRAS)
    for cls_list in class_lists:
        names.update(str(c) for c in cls_list)
    return {name: idx for idx, name in enumerate(sorted(names))}


def load_alphabet_dataset(
    npz_path: Path,
    label_to_id: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Load `alphabet_landmarks.npz` and optionally remap labels into `label_to_id`."""
    npz_path = Path(npz_path)
    with np.load(npz_path, allow_pickle=False) as d:
        X = np.asarray(d["X"], dtype=np.float32)
        y_raw = np.asarray(d["y"], dtype=np.int64)
        class_names = [str(c) for c in d["class_names"].tolist()]

    if label_to_id is not None:
        remap = np.array([label_to_id[name] for name in class_names], dtype=np.int64)
        y = remap[y_raw]
    else:
        y = y_raw

    spec_path = npz_path.parent / "feature_spec.json"
    feature_spec: dict[str, Any] = {}
    if spec_path.exists():
        with spec_path.open("r", encoding="utf-8") as fh:
            feature_spec = json.load(fh)

    return {
        "X": X,
        "y": y,
        "class_names": class_names,
        "feature_spec": feature_spec,
    }


def load_own_sessions(
    paths: Sequence[Path],
    label_to_id: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Load multiple own-letter session `.npz` files and remap via each file's `class_names`."""
    if not paths:
        raise ValueError("No own-letter session files provided")

    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    ts_parts: list[np.ndarray] = []
    signer_parts: list[str] = []
    all_classes: set[str] = set()
    specs: list[dict[str, Any]] = []

    for path in sorted(Path(p) for p in paths):
        sess = load_session(path)
        class_names = [str(c) for c in sess["class_names"]]
        all_classes.update(class_names)
        y_raw = np.asarray(sess["y"], dtype=np.int64)
        X_sess = np.asarray(sess["X"], dtype=np.float32)
        if X_sess.shape[0] == 0:
            continue
        if label_to_id is not None:
            remap = np.array([label_to_id[name] for name in class_names], dtype=np.int64)
            y_mapped = remap[y_raw]
        else:
            y_mapped = y_raw

        X_parts.append(X_sess)
        y_parts.append(y_mapped)
        ts_parts.append(np.asarray(sess["timestamps"], dtype=np.float64))
        signer_parts.extend([sess["signer"]] * int(X_sess.shape[0]))
        specs.append(sess["feature_spec"])

    if not X_parts:
        return {
            "X": np.zeros((0, HAND_FEATURE_DIM), dtype=np.float32),
            "y": np.zeros((0,), dtype=np.int64),
            "timestamps": np.zeros((0,), dtype=np.float64),
            "signers": np.array([], dtype=str),
            "class_names": sorted(all_classes),
            "feature_specs": specs,
        }

    return {
        "X": np.concatenate(X_parts, axis=0).astype(np.float32),
        "y": np.concatenate(y_parts, axis=0).astype(np.int64),
        "timestamps": np.concatenate(ts_parts, axis=0).astype(np.float64),
        "signers": np.array(signer_parts),
        "class_names": sorted(all_classes),
        "feature_specs": specs,
    }


def split_own_by_time(
    X: np.ndarray,
    y: np.ndarray,
    timestamps: np.ndarray,
    train_frac: float = 0.7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split each class's own samples chronologically: first `train_frac` train, rest test."""
    train_idx: list[int] = []
    test_idx: list[int] = []
    for cls_id in np.unique(y):
        idx = np.flatnonzero(y == cls_id)
        order = np.argsort(timestamps[idx], kind="mergesort")
        ordered = idx[order]
        n = ordered.size
        if n <= 1:
            train_idx.extend(ordered.tolist())
            continue
        split_at = int(round(n * train_frac))
        split_at = max(1, min(n - 1, split_at))
        train_idx.extend(ordered[:split_at].tolist())
        test_idx.extend(ordered[split_at:].tolist())

    tr = np.array(train_idx, dtype=np.int64)
    te = np.array(test_idx, dtype=np.int64)
    return X[tr], y[tr], X[te], y[te]


class LetterClassifier:
    """Wrapper over sklearn classifiers providing a stable live `predict()` interface."""

    def __init__(
        self,
        model_type: str = "knn",
        *,
        feature_variant: str = "xyz63",
        seed: int = 0,
        labels: Mapping[str, int] | None = None,
        estimator: Any = None,
        feature_spec: Mapping[str, Any] | None = None,
    ) -> None:
        self.model_type = model_type
        self.feature_variant = str(feature_variant)
        self.seed = seed
        self.labels: dict[str, int] = dict(labels) if labels is not None else {}
        self.id_to_label: dict[int, str] = {v: k for k, v in self.labels.items()}
        self.feature_spec: dict[str, Any] = dict(feature_spec) if feature_spec is not None else {}

        if estimator is not None:
            self.model = estimator
        elif model_type in ("knn", "knn5"):
            self.model = KNeighborsClassifier(n_neighbors=5, weights="distance")
        elif model_type == "knn15":
            self.model = KNeighborsClassifier(n_neighbors=15, weights="distance")
        elif model_type == "svm":
            self.model = make_pipeline(
                StandardScaler(),
                SVC(kernel="rbf", probability=True, random_state=seed),
            )
        elif model_type == "mlp":
            self.model = MLPClassifier(
                hidden_layer_sizes=(128, 64),
                early_stopping=True,
                random_state=seed,
                max_iter=300,
            )
        else:
            raise ValueError(
                f"Unsupported model_type: {model_type!r} (expected knn, knn5, knn15, svm, or mlp)"
            )

    def _to_model_features(self, X63: np.ndarray) -> np.ndarray:
        """Transform base 63-d hand features into this model's `feature_variant`."""
        return compute_features(X63, self.feature_variant)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LetterClassifier":
        """Fit the underlying scikit-learn estimator on base 63-d hand features."""
        X_feat = self._to_model_features(X)
        y_arr = np.asarray(y, dtype=np.int64)
        self.model.fit(X_feat, y_arr)
        return self

    def predict_batch(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(predicted_class_ids, confidences)` for a batch of base 63-d vectors."""
        X_feat = self._to_model_features(X)
        probs = self.model.predict_proba(X_feat)
        best_pos = np.argmax(probs, axis=1)
        confidences = probs[np.arange(probs.shape[0]), best_pos].astype(np.float32)
        pred_ids = np.asarray(self.model.classes_, dtype=np.int64)[best_pos]
        return pred_ids, confidences

    @property
    def model_class_names(self) -> list[str]:
        """Class names ordered to match `predict_proba` columns."""
        return [
            self.id_to_label.get(int(c), str(int(c)))
            for c in np.asarray(self.model.classes_, dtype=np.int64).tolist()
        ]

    def predict_proba_vector(self, features63: np.ndarray) -> np.ndarray:
        """Return the 1D probability vector aligned with `model_class_names`."""
        X_feat = self._to_model_features(features63)
        return np.asarray(self.model.predict_proba(X_feat)[0], dtype=np.float32)

    def predict_topk(self, features63: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
        """Return top-`k` `(label, probability)` predictions for a single 63-d vector."""
        X_feat = self._to_model_features(features63)
        probs = self.model.predict_proba(X_feat)[0]
        k_eff = max(1, min(int(k), int(probs.shape[0])))
        order = np.argsort(probs)[::-1][:k_eff]
        classes = np.asarray(self.model.classes_, dtype=np.int64)
        results: list[tuple[str, float]] = []
        for pos in order:
            cls_id = int(classes[pos])
            label = self.id_to_label.get(cls_id, str(cls_id))
            results.append((label, float(probs[pos])))
        return results

    def predict(self, features63: np.ndarray) -> tuple[str, float]:
        """Predict `(label, confidence)` for a single 63-dim hand feature vector."""
        pred_ids, confs = self.predict_batch(features63)
        cls_id = int(pred_ids[0])
        conf = float(confs[0])
        label = self.id_to_label.get(cls_id, str(cls_id))
        return label, conf

    def save(
        self,
        out_dir: Path,
        *,
        labels: Mapping[str, int] | None = None,
        feature_spec: Mapping[str, Any] | None = None,
    ) -> None:
        """Save `model.joblib`, `labels.json`, and `feature_spec.json` to `out_dir`."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        lbls = dict(labels) if labels is not None else self.labels
        spec = dict(feature_spec) if feature_spec is not None else dict(self.feature_spec)
        spec.setdefault("feature_variant", self.feature_variant)
        self.labels = lbls
        self.id_to_label = {v: k for k, v in lbls.items()}
        self.feature_spec = spec

        joblib.dump(self.model, out_dir / "model.joblib")
        with (out_dir / "labels.json").open("w", encoding="utf-8") as fh:
            json.dump(lbls, fh, indent=2)
        with (out_dir / "feature_spec.json").open("w", encoding="utf-8") as fh:
            json.dump(spec, fh, indent=2)

    @classmethod
    def load(cls, model_dir: Path) -> "LetterClassifier":
        """Load a saved `LetterClassifier` from `model_dir`."""
        model_dir = Path(model_dir)
        estimator = joblib.load(model_dir / "model.joblib")
        with (model_dir / "labels.json").open("r", encoding="utf-8") as fh:
            labels = json.load(fh)
        spec_path = model_dir / "feature_spec.json"
        spec: dict[str, Any] = {}
        if spec_path.exists():
            with spec_path.open("r", encoding="utf-8") as fh:
                spec = json.load(fh)
        return cls(
            model_type=str(spec.get("model_type", "knn")),
            feature_variant=str(spec.get("feature_variant", "xyz63")),
            seed=int(spec.get("seed", 0)),
            labels=labels,
            estimator=estimator,
            feature_spec=spec,
        )
