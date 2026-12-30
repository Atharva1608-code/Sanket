"""Pure evaluation and live-log analysis helpers (no MediaPipe, no OpenCV)."""

import random
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


def build_balanced_schedule(
    sequence: Sequence[str],
    repeats: int,
    seed: int = 0,
) -> list[str]:
    """Return `repeats` randomly shuffled passes over `sequence`."""
    rng = random.Random(seed)
    schedule: list[str] = []
    for _ in range(repeats):
        block = list(sequence)
        rng.shuffle(block)
        schedule.extend(block)
    return schedule


def compute_eval_metrics(frame_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-target guided evaluation metrics and live confusion matrix.

    Each record requires: `trial_id`, `target`, `hand_present`, `pred`,
    `confidence`, `accepted`.
    """
    if not frame_records:
        return {
            "per_letter": pd.DataFrame(),
            "confusion_matrix": pd.DataFrame(),
            "top_confusions": [],
            "overall_frame_acc": 0.0,
        }

    df = pd.DataFrame(frame_records)
    df["hand_present"] = df["hand_present"].astype(bool)

    trial_rows: list[dict[str, Any]] = []
    for (trial_id, target), grp in df.groupby(["trial_id", "target"], sort=True):
        hand_grp = grp[grp["hand_present"]]
        hand_frac = float(len(hand_grp) / max(1, len(grp)))
        frame_acc = (
            float((hand_grp["pred"] == target).mean())
            if len(hand_grp) > 0
            else float("nan")
        )
        mean_conf = (
            float(hand_grp["confidence"].mean())
            if len(hand_grp) > 0
            else float("nan")
        )
        accepted_vals = [str(v) for v in grp["accepted"].tolist() if isinstance(v, str) and v]
        accepted_target = target in accepted_vals
        accepted_wrong = any(v != target for v in accepted_vals)
        trial_rows.append(
            {
                "trial_id": trial_id,
                "target": target,
                "hand_frac": hand_frac,
                "frame_acc": frame_acc,
                "mean_conf": mean_conf,
                "accepted_target": int(accepted_target),
                "accepted_wrong": int(accepted_wrong),
            }
        )

    trials_df = pd.DataFrame(trial_rows)
    per_letter = (
        trials_df.groupby("target", sort=True)
        .agg(
            trials=("trial_id", "count"),
            hand_frac=("hand_frac", "mean"),
            frame_acc=("frame_acc", "mean"),
            accepted_target_rate=("accepted_target", "mean"),
            accepted_wrong_rate=("accepted_wrong", "mean"),
            mean_conf=("mean_conf", "mean"),
        )
        .reset_index()
    )

    hand_df = df[df["hand_present"] & df["pred"].notna() & (df["pred"] != "")]
    if hand_df.empty:
        cm = pd.DataFrame()
        top_confs: list[dict[str, Any]] = []
        overall_acc = 0.0
    else:
        overall_acc = float((hand_df["pred"] == hand_df["target"]).mean())
        cm = pd.crosstab(hand_df["target"], hand_df["pred"])
        counts: Counter[tuple[str, str]] = Counter()
        for t, p in zip(hand_df["target"].tolist(), hand_df["pred"].tolist()):
            if t != p:
                counts[(str(t), str(p))] += 1
        top_confs = [
            {"true": a, "pred": b, "count": int(c)}
            for (a, b), c in counts.most_common(10)
        ]

    return {
        "per_letter": per_letter,
        "confusion_matrix": cm,
        "top_confusions": top_confs,
        "overall_frame_acc": overall_acc,
        "trials": trials_df,
    }


def analyze_live_log_df(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize a CSV log produced by `scripts/live_letters.py`."""
    if df.empty:
        return {
            "rows": 0,
            "hand_frac": 0.0,
            "fps_estimate": 0.0,
            "label_counts": {},
            "mean_conf_by_label": {},
            "switches_per_hand_sec": 0.0,
            "accepted_events": [],
        }

    times = pd.to_numeric(df["time"], errors="coerce").to_numpy(dtype=np.float64)
    hand = df["hand_present"].astype(int).to_numpy() == 1
    labels = df["label"].fillna("").astype(str).to_numpy()
    confs = pd.to_numeric(df["confidence"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    accepted = df["accepted"].fillna("").astype(str).to_numpy()

    valid_dts = np.diff(times)
    valid_dts = valid_dts[(valid_dts > 0) & np.isfinite(valid_dts)]
    fps = float(1.0 / np.median(valid_dts)) if valid_dts.size > 0 else 0.0
    hand_frac = float(hand.mean())

    hand_df = pd.DataFrame({"label": labels[hand], "confidence": confs[hand]})
    hand_df = hand_df[hand_df["label"] != ""]
    label_counts = hand_df["label"].value_counts().to_dict() if not hand_df.empty else {}
    mean_conf = (
        hand_df.groupby("label")["confidence"].mean().round(4).to_dict()
        if not hand_df.empty
        else {}
    )

    # Count label transitions across consecutive hand-present frames
    hand_labels = labels[hand]
    switches = int(np.sum(hand_labels[1:] != hand_labels[:-1])) if hand_labels.size > 1 else 0
    hand_seconds = float(hand.sum() / fps) if fps > 0 else 0.0
    switches_per_sec = (switches / hand_seconds) if hand_seconds > 0 else 0.0

    t0 = float(times[0]) if times.size > 0 and np.isfinite(times[0]) else 0.0
    events = [
        {"t_rel": round(float(times[i] - t0), 2), "time": float(times[i]), "letter": accepted[i]}
        for i in range(len(accepted))
        if accepted[i] != ""
    ]

    return {
        "rows": int(len(df)),
        "hand_frac": hand_frac,
        "fps_estimate": fps,
        "label_counts": {str(k): int(v) for k, v in label_counts.items()},
        "mean_conf_by_label": {str(k): float(v) for k, v in mean_conf.items()},
        "switches_per_hand_sec": switches_per_sec,
        "hand_seconds": hand_seconds,
        "accepted_events": events,
    }
