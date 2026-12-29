"""Clip storage, dataset consolidation, and loading helpers for Sanket."""

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sanket.config import (
    DEFAULT_DET_CONFIDENCE,
    DEFAULT_PRES_CONFIDENCE,
    FEATURE_DIM,
    FEATURE_LAYOUT,
    FLAGS_SLICE,
    LOW_HAND_FRAC_THRESHOLD,
    NORMALIZATION_SPEC,
    POSE_IDX,
    SANKET_DATA_DIR,
    STRIDE,
    SWAP_HANDS,
    T,
)

logger = logging.getLogger(__name__)


def clip_path(out_dir: Path, word: str, video_stem: str) -> Path:
    """Return the path for a per-clip `.npz` file."""
    return Path(out_dir) / "clips" / f"{word}__{video_stem}.npz"


def save_clip(
    out_dir: Path,
    seq: np.ndarray,
    *,
    word: str,
    gloss: str,
    signer: str,
    split: str,
    video: str,
    hand_frac: float | None = None,
) -> Path:
    """Save a single extracted clip as a compressed `.npz` matching the legacy schema."""
    out = clip_path(out_dir, word, video)
    out.parent.mkdir(parents=True, exist_ok=True)
    seq_arr = np.asarray(seq, dtype=np.float32)
    if hand_frac is None:
        hand_frac = float((seq_arr[:, FLAGS_SLICE].max(axis=1) > 0).mean())
    np.savez_compressed(
        out,
        x=seq_arr,
        word=word,
        gloss=gloss,
        signer=str(signer),
        split=split,
        video=video,
        hand_frac=float(hand_frac),
    )
    return out


def consolidate(
    out_dir: Path,
    *,
    mp_version: str,
    det_confidence: float = DEFAULT_DET_CONFIDENCE,
    pres_confidence: float = DEFAULT_PRES_CONFIDENCE,
    vocab: Mapping[str, Sequence[str]] | None = None,
    stride: int = STRIDE,
    swap_hands: bool = SWAP_HANDS,
    target_len: int = T,
    low_hand_frac_threshold: float = LOW_HAND_FRAC_THRESHOLD,
) -> dict[str, Any] | None:
    """Consolidate per-clip `.npz` files into dataset, label map, spec, and metadata CSV."""
    out_dir = Path(out_dir)
    files = sorted((out_dir / "clips").glob("*.npz"))
    if not files:
        print("No clips saved, nothing to consolidate.")
        return None

    X: list[np.ndarray] = []
    words: list[str] = []
    signers: list[str] = []
    splits: list[str] = []
    vids: list[str] = []
    hfrac: list[float] = []

    for path in files:
        with np.load(path, allow_pickle=False) as d:
            X.append(d["x"])
            words.append(str(d["word"]))
            signers.append(str(d["signer"]))
            splits.append(str(d["split"]))
            vids.append(str(d["video"]))
            hfrac.append(float(d["hand_frac"]))

    names = sorted(set(words))
    w2id = {w: i for i, w in enumerate(names)}
    X_arr = np.stack(X)
    y_arr = np.array([w2id[w] for w in words])
    signer_arr = np.array(signers)
    split_arr = np.array(splits)
    hfrac_arr = np.array(hfrac)

    np.savez_compressed(
        out_dir / "sanket_words.npz",
        X=X_arr,
        y=y_arr,
        signer=signer_arr,
        split=split_arr,
        hand_frac=hfrac_arr,
    )

    with (out_dir / "labels.json").open("w", encoding="utf-8") as fh:
        json.dump(w2id, fh, indent=2)

    spec: dict[str, Any] = {
        "T": target_len,
        "STRIDE": stride,
        "F": FEATURE_DIM,
        "pose_idx": list(POSE_IDX),
        "swap_hands": swap_hands,
        "det_confidence": float(det_confidence),
        "pres_confidence": float(pres_confidence),
        "mediapipe_version": str(mp_version),
        "api": "tasks (HandLandmarker + PoseLandmarker lite)",
        "vocab": {str(k): [str(v) for v in vals] for k, vals in vocab.items()}
        if vocab is not None
        else {},
        "layout": FEATURE_LAYOUT,
        "normalization": NORMALIZATION_SPEC,
    }
    with (out_dir / "feature_spec.json").open("w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=2)

    meta = pd.DataFrame(
        {
            "video": vids,
            "word": words,
            "signer": signers,
            "split": splits,
            "hand_frac": hfrac,
        }
    )
    meta.to_csv(out_dir / "meta.csv", index=False)

    low_hand = int((meta["hand_frac"] < low_hand_frac_threshold).sum())
    print("\nFinal dataset:", X_arr.shape, "(samples, frames, features)")
    print(meta.groupby(["word", "split"]).size().unstack(fill_value=0))
    print(
        f"Samples where hands were found in under "
        f"{int(low_hand_frac_threshold * 100)}% of frames: {low_hand}"
    )

    return {
        "X": X_arr,
        "y": y_arr,
        "signer": signer_arr,
        "split": split_arr,
        "hand_frac": hfrac_arr,
        "labels": w2id,
        "feature_spec": spec,
        "meta": meta,
    }


def load_words_dataset(
    npz_path: Path = SANKET_DATA_DIR / "sanket_words.npz",
    labels_path: Path | None = None,
) -> dict[str, Any]:
    """Load `sanket_words.npz` (and optional `labels.json`) without pickle."""
    npz_path = Path(npz_path)
    with np.load(npz_path, allow_pickle=False) as d:
        data: dict[str, Any] = {k: d[k] for k in d.files}

    if labels_path is None:
        candidate = npz_path.parent / "labels.json"
        if candidate.exists():
            labels_path = candidate
    if labels_path is not None:
        with Path(labels_path).open("r", encoding="utf-8") as fh:
            data["labels"] = json.load(fh)
    return data
