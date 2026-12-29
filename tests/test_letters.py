"""Unit tests for letter classifier helpers (no webcam, no MediaPipe, no OpenCV)."""

import subprocess
import sys
from pathlib import Path

import numpy as np

from sanket.letters import (
    LetterClassifier,
    build_union_labels,
    load_alphabet_dataset,
    load_own_sessions,
    mirror_features,
    split_own_by_time,
)
from sanket.recorder import save_session


def test_letters_module_does_not_import_mediapipe_or_cv2() -> None:
    """Importing sanket.letters loads neither mediapipe nor cv2."""
    code = (
        "import sys; "
        "import sanket.letters; "
        "assert 'mediapipe' not in sys.modules; "
        "assert 'cv2' not in sys.modules; "
        "print('OK')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "OK"


def test_mirror_features_properties() -> None:
    """Mirroring twice returns the original; only x indices (0, 3, 6, ...) change."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(4, 63)).astype(np.float32)
    orig = X.copy()

    mirrored = mirror_features(X)
    np.testing.assert_array_equal(X, orig)  # input not mutated
    np.testing.assert_array_equal(mirrored[:, 0::3], -orig[:, 0::3])
    np.testing.assert_array_equal(mirrored[:, 1::3], orig[:, 1::3])
    np.testing.assert_array_equal(mirrored[:, 2::3], orig[:, 2::3])
    np.testing.assert_array_equal(mirror_features(mirrored), orig)

    # Also works on 1D (63,)
    single = X[0]
    np.testing.assert_array_equal(mirror_features(mirror_features(single)), single)


def test_load_and_map_fake_dataset_and_own_session(tmp_path: Path) -> None:
    """Maps dataset and own-session files with different class orders into one union map."""
    ds_path = tmp_path / "alphabet_landmarks.npz"
    X_ds = np.arange(2 * 63, dtype=np.float32).reshape(2, 63)
    np.savez_compressed(
        ds_path,
        X=X_ds,
        y=np.array([0, 1], dtype=np.int64),
        class_names=np.array(["B", "A"]),
    )

    own_path = tmp_path / "alice_20261229_000000.npz"
    X_own = np.ones((3, 63), dtype=np.float32)
    save_session(
        own_path,
        X=X_own,
        y=np.array([0, 1, 2], dtype=np.int64),
        class_names=["IDLE", "8", "A"],
        handedness=["Right", "Right", "Left"],
        handedness_score=np.array([0.9, 0.9, 0.8], dtype=np.float32),
        timestamps=np.array([1.0, 2.0, 3.0], dtype=np.float64),
        signer="alice",
        feature_spec={"mediapipe_version": "0.10.35"},
    )

    union = build_union_labels(["B", "A"], ["IDLE", "8", "A"])
    assert len(union) == 28
    assert {"A", "Z", "8", "IDLE"}.issubset(union.keys())

    ds = load_alphabet_dataset(ds_path, label_to_id=union)
    assert ds["y"].tolist() == [union["B"], union["A"]]

    own = load_own_sessions([own_path], label_to_id=union)
    assert own["y"].tolist() == [union["IDLE"], union["8"], union["A"]]


def test_letter_classifier_fit_predict_save_load_round_trip(tmp_path: Path) -> None:
    """Both kNN and MLP fit, predict (label, conf in 0..1), save, and load cleanly."""
    rng = np.random.default_rng(1)
    labels = {"A": 0, "8": 1, "IDLE": 2}
    X = np.concatenate(
        [
            rng.normal(loc=0.0, scale=0.1, size=(12, 63)),
            rng.normal(loc=2.0, scale=0.1, size=(12, 63)),
            rng.normal(loc=-2.0, scale=0.1, size=(12, 63)),
        ],
        axis=0,
    ).astype(np.float32)
    y = np.array([0] * 12 + [1] * 12 + [2] * 12, dtype=np.int64)

    for model_type in ("knn", "mlp"):
        clf = LetterClassifier(model_type=model_type, seed=0, labels=labels)
        clf.fit(X, y)
        label, conf = clf.predict(X[0])
        assert label in labels
        assert 0.0 <= conf <= 1.0

        save_dir = tmp_path / model_type
        clf.save(save_dir, labels=labels, feature_spec={"model_type": model_type, "seed": 0})
        loaded = LetterClassifier.load(save_dir)
        label2, conf2 = loaded.predict(X[0])
        assert label2 == label
        assert abs(conf2 - conf) < 1e-6


def test_split_own_by_time_order() -> None:
    """Earlier timestamps go to train, later timestamps go to test for each class."""
    X = np.arange(10 * 63, dtype=np.float32).reshape(10, 63)
    y = np.array([0] * 5 + [1] * 5, dtype=np.int64)
    # Shuffle timestamps to ensure sorting by time actually happens
    timestamps = np.array([50.0, 10.0, 40.0, 20.0, 30.0, 5.0, 4.0, 3.0, 2.0, 1.0])

    X_tr, y_tr, X_te, y_te = split_own_by_time(X, y, timestamps, train_frac=0.6)
    assert len(y_tr) == 6  # 3 per class
    assert len(y_te) == 4  # 2 per class
    # Class 0 earliest 3 timestamps are 10, 20, 30 (original indices 1, 3, 4)
    assert set(X_tr[y_tr == 0][:, 0].tolist()) == {1 * 63, 3 * 63, 4 * 63}
    assert set(X_te[y_te == 0][:, 0].tolist()) == {0 * 63, 2 * 63}
    # Class 1 earliest 3 timestamps are 1, 2, 3 (original indices 9, 8, 7)
    assert set(X_tr[y_tr == 1][:, 0].tolist()) == {9 * 63, 8 * 63, 7 * 63}
    assert set(X_te[y_te == 1][:, 0].tolist()) == {5 * 63, 6 * 63}
