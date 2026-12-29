"""Training, evaluation, and signer-disjoint validation logic for word models.

Contains library logic only (no argparse) and does not import MediaPipe or OpenCV.
"""

import csv
import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import classification_report
from torch import nn
from torch.utils.data import DataLoader, Dataset

from sanket.augment import augment_sequence
from sanket.config import LOW_HAND_FRAC_THRESHOLD
from sanket.dataset import load_words_dataset
from sanket.models import WordGRU

logger = logging.getLogger(__name__)

BATCH_SIZE: int = 32
LEARNING_RATE: float = 2e-3
WEIGHT_DECAY: float = 1e-2
LABEL_SMOOTHING: float = 0.1
DROPOUT: float = 0.3
EVAL_EVERY: int = 5


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def check_signer_disjoint(signer: np.ndarray, split: np.ndarray) -> dict[str, int]:
    """Verify no signer appears in more than one split; raise ValueError if any do."""
    train_signers = set(signer[split == "train"].tolist())
    val_signers = set(signer[split == "val"].tolist())
    test_signers = set(signer[split == "test"].tolist())

    shared = {
        "train_val": len(train_signers & val_signers),
        "train_test": len(train_signers & test_signers),
        "val_test": len(val_signers & test_signers),
    }
    print(
        f"Shared signers — train/val: {shared['train_val']}, "
        f"train/test: {shared['train_test']}, val/test: {shared['val_test']}"
    )
    if shared["train_val"] != 0 or shared["train_test"] != 0 or shared["val_test"] != 0:
        raise ValueError(f"Signer leakage detected across splits: {shared}")
    return shared


class WordSequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Dataset of landmark sequences with optional on-the-fly augmentation."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        augment: bool = False,
        seed: int = 0,
    ) -> None:
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq = self.X[idx]
        if self.augment:
            seq = augment_sequence(seq, self.rng)
        return torch.from_numpy(seq), torch.tensor(self.y[idx], dtype=torch.long)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Run one training epoch and return mean batch loss."""
    model.train()
    total_loss = 0.0
    total_items = 0
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()

        batch_n = int(batch_x.size(0))
        total_loss += float(loss.item()) * batch_n
        total_items += batch_n
    return total_loss / max(1, total_items)


@torch.no_grad()
def evaluate_accuracy(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate classification accuracy and return `(acc, y_true, y_pred)`."""
    model.eval()
    ys: list[np.ndarray] = []
    preds: list[np.ndarray] = []
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        logits = model(batch_x)
        pred = logits.argmax(dim=1).cpu().numpy()
        ys.append(batch_y.numpy())
        preds.append(pred)
    y_true = np.concatenate(ys) if ys else np.array([], dtype=np.int64)
    y_pred = np.concatenate(preds) if preds else np.array([], dtype=np.int64)
    acc = float((y_true == y_pred).mean()) if y_true.size > 0 else 0.0
    return acc, y_true, y_pred


def _ordered_class_names(labels_map: dict[str, int]) -> list[str]:
    return [name for name, _idx in sorted(labels_map.items(), key=lambda kv: kv[1])]


def train_model(
    data_dir: Path,
    out_dir: Path,
    *,
    epochs: int = 80,
    seed: int = 0,
    hidden: int = 96,
    exclude_low_hand: bool = False,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    label_smoothing: float = LABEL_SMOOTHING,
    dropout: float = DROPOUT,
    eval_every: int = EVAL_EVERY,
    low_hand_threshold: float = LOW_HAND_FRAC_THRESHOLD,
) -> dict[str, Any]:
    """Train WordGRU on `sanket_words.npz` and save artifacts to `out_dir`."""
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    device = select_device()
    print(f"Device: {device} | seed={seed} | epochs={epochs} | hidden={hidden}")

    data = load_words_dataset(data_dir / "sanket_words.npz")
    X: np.ndarray = data["X"]
    y: np.ndarray = data["y"]
    signer: np.ndarray = data["signer"]
    split: np.ndarray = data["split"]
    hand_frac: np.ndarray = data["hand_frac"]
    labels_map: dict[str, int] = data["labels"]
    class_names = _ordered_class_names(labels_map)
    n_classes = len(class_names)

    shared_signers = check_signer_disjoint(signer, split)

    train_mask = split == "train"
    val_mask = split == "val"
    test_mask = split == "test"

    dropped_low_hand = 0
    if exclude_low_hand:
        keep_mask = hand_frac >= low_hand_threshold
        dropped_low_hand = int((train_mask & ~keep_mask).sum())
        train_mask = train_mask & keep_mask
        print(
            f"--exclude-low-hand: dropped {dropped_low_hand} training clips "
            f"with hand_frac < {low_hand_threshold}"
        )

    print(
        f"Samples — train: {int(train_mask.sum())}, "
        f"val: {int(val_mask.sum())}, test: {int(test_mask.sum())}, "
        f"classes: {n_classes}"
    )

    train_ds = WordSequenceDataset(X[train_mask], y[train_mask], augment=True, seed=seed)
    val_ds = WordSequenceDataset(X[val_mask], y[val_mask], augment=False)
    test_ds = WordSequenceDataset(X[test_mask], y[test_mask], augment=False)

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = WordGRU(
        input_dim=int(X.shape[2]),
        hidden_dim=hidden,
        n_classes=n_classes,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    best_val_acc = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    log_rows: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()

        val_acc_val: float | str = ""
        if epoch % eval_every == 0 or epoch == epochs:
            val_acc, _yv, _pv = evaluate_accuracy(model, val_loader, device)
            val_acc_val = round(val_acc, 6)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"Epoch {epoch:3d}/{epochs} | loss={train_loss:.4f} "
                f"| val_acc={val_acc:.4f} | best={best_val_acc:.4f} (ep {best_epoch}) "
                f"| lr={current_lr:.2e}"
            )
        log_rows.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_acc": val_acc_val,
                "lr": current_lr,
            }
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)
    test_acc, y_true, y_pred = evaluate_accuracy(model, test_loader, device)

    chance = 1.0 / n_classes
    below_2x_chance = test_acc < (2.0 * chance)

    label_indices = list(range(n_classes))
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=class_names,
        zero_division=0,
    )

    print(f"\nBest val_acc: {best_val_acc:.4f} (epoch {best_epoch})")
    print(f"Test accuracy: {test_acc:.4f} | chance: {chance:.4f} (2x chance: {2.0 * chance:.4f})")
    if below_2x_chance:
        logger.warning(
            "Test accuracy %.4f is below 2x chance (%.4f)", test_acc, 2.0 * chance
        )
        print(
            f"WARNING: Test accuracy ({test_acc:.4f}) is below 2x chance ({2.0 * chance:.4f})."
        )
    print("\nPer-class test report:")
    print(report_text)

    # Save artifacts
    torch.save(best_state, out_dir / "model.pt")
    with (out_dir / "labels.json").open("w", encoding="utf-8") as fh:
        json.dump(labels_map, fh, indent=2)

    metrics: dict[str, Any] = {
        "seed": seed,
        "val_acc": float(best_val_acc),
        "test_acc": float(test_acc),
        "chance": float(chance),
        "flags": {
            "exclude_low_hand": bool(exclude_low_hand),
            "below_2x_chance": bool(below_2x_chance),
        },
        "hidden": hidden,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "n_classes": n_classes,
        "device": str(device),
        "train_samples": int(train_mask.sum()),
        "dropped_low_hand": dropped_low_hand,
        "val_samples": int(val_mask.sum()),
        "test_samples": int(test_mask.sum()),
        "shared_signers": shared_signers,
        "per_word_report": report_dict,
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    with (out_dir / "train_log.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["epoch", "train_loss", "val_acc", "lr"])
        writer.writeheader()
        writer.writerows(log_rows)

    print(f"Saved model.pt, labels.json, metrics.json, train_log.csv to {out_dir}")
    return metrics
