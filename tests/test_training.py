"""Unit tests for models, augmentation, and training (no network, no MediaPipe/OpenCV)."""

import math
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from sanket.augment import augment_sequence
from sanket.config import FEATURE_DIM, T
from sanket.models import WordGRU
from sanket.training import WordSequenceDataset, check_signer_disjoint, train_one_epoch


def test_training_modules_do_not_import_mediapipe_or_cv2() -> None:
    """Fresh subprocess importing models, augment, and training loads neither mediapipe nor cv2."""
    code = (
        "import sys; "
        "import sanket.models, sanket.augment, sanket.training; "
        "assert 'mediapipe' not in sys.modules, 'mediapipe imported'; "
        "assert 'cv2' not in sys.modules, 'cv2 imported'; "
        "print('OK')"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "OK"


def test_word_gru_forward_shape() -> None:
    """WordGRU maps (B, 32, 146) -> (B, n_classes)."""
    model = WordGRU(input_dim=FEATURE_DIM, hidden_dim=96, n_classes=13)
    x = torch.randn(4, T, FEATURE_DIM)
    logits = model(x)
    assert logits.shape == (4, 13)
    assert torch.isfinite(logits).all()


def test_augment_preserves_shape_and_does_not_mutate_input() -> None:
    """Augmentation returns (32, 146) float32 without modifying the input array."""
    rng = np.random.default_rng(123)
    seq = rng.normal(size=(T, FEATURE_DIM)).astype(np.float32)
    seq[:, 144:146] = 1.0
    snapshot = seq.copy()

    for _ in range(20):
        aug = augment_sequence(seq, rng)
        assert aug.shape == (T, FEATURE_DIM)
        assert aug.dtype == np.float32
        np.testing.assert_array_equal(seq, snapshot)


def test_check_signer_disjoint() -> None:
    """Passes on disjoint splits and raises ValueError on overlap."""
    signer_ok = np.array(["P1", "P2", "P3", "P4"])
    split = np.array(["train", "train", "val", "test"])
    shared = check_signer_disjoint(signer_ok, split)
    assert shared == {"train_val": 0, "train_test": 0, "val_test": 0}

    signer_bad = np.array(["P1", "P2", "P1", "P4"])
    with pytest.raises(ValueError, match="Signer leakage"):
        check_signer_disjoint(signer_bad, split)


def test_one_epoch_synthetic_finite_loss() -> None:
    """One training epoch on tiny synthetic data runs and yields a finite loss."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, T, FEATURE_DIM)).astype(np.float32)
    y = rng.integers(0, 3, size=(10,)).astype(np.int64)

    ds = WordSequenceDataset(X, y, augment=True, seed=0)
    loader = DataLoader(ds, batch_size=4, shuffle=True)
    model = WordGRU(input_dim=FEATURE_DIM, hidden_dim=16, n_classes=3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    loss = train_one_epoch(model, loader, optimizer, criterion, torch.device("cpu"))
    assert math.isfinite(loss)
    assert loss > 0.0
