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


def bootstrap_trial_ci(
    trial_values: Sequence[float],
    *,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap confidence interval of the mean by resampling trials (not frames).

    Drops NaN entries first. Returns `(mean, ci_low, ci_high)`.
    """
    arr = np.asarray(trial_values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean_val = float(arr.mean())
    if arr.size == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    boot_means = arr[idx].mean(axis=1)
    alpha = (1.0 - float(ci)) / 2.0
    low, high = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return mean_val, float(low), float(high)


def _conf_stats(sub_df: pd.DataFrame) -> dict[str, float | int]:
    if sub_df.empty:
        return {
            "n_correct": 0,
            "n_wrong": 0,
            "mean_conf_correct": float("nan"),
            "mean_conf_wrong": float("nan"),
        }
    correct = sub_df["pred"] == sub_df["target"]
    c_vals = sub_df.loc[correct, "confidence"]
    w_vals = sub_df.loc[~correct, "confidence"]
    return {
        "n_correct": int(correct.sum()),
        "n_wrong": int((~correct).sum()),
        "mean_conf_correct": float(c_vals.mean()) if not c_vals.empty else float("nan"),
        "mean_conf_wrong": float(w_vals.mean()) if not w_vals.empty else float("nan"),
    }


def compute_eval_metrics(
    frame_records: Sequence[dict[str, Any]],
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute per-target guided evaluation metrics, trial-bootstrap 95% CIs, and confusion matrix.

    Each record requires: `trial_id`, `target`, `hand_present`, `pred`,
    `confidence`, `accepted`.
    """
    if not frame_records:
        return {
            "per_letter": pd.DataFrame(),
            "confusion_matrix": pd.DataFrame(),
            "top_confusions": [],
            "overall_frame_acc": 0.0,
            "overall_trial_ci": (float("nan"), float("nan"), float("nan")),
            "conf_correct_vs_wrong": {},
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
    per_letter_rows: list[dict[str, Any]] = []
    for target, grp in trials_df.groupby("target", sort=True):
        n_trials = int(len(grp))
        acc_k = int(grp["accepted_target"].sum())
        _m, ci_lo, ci_hi = bootstrap_trial_ci(
            grp["frame_acc"].to_numpy(), n_boot=n_boot, seed=seed
        )
        per_letter_rows.append(
            {
                "target": target,
                "trials": n_trials,
                "accepted_k": acc_k,
                "accepted_k_of_n": f"{acc_k}/{n_trials}",
                "hand_frac": float(grp["hand_frac"].mean()),
                "frame_acc": float(grp["frame_acc"].mean()),
                "frame_acc_ci_low": ci_lo,
                "frame_acc_ci_high": ci_hi,
                "accepted_target_rate": float(acc_k / n_trials),
                "accepted_wrong_rate": float(grp["accepted_wrong"].mean()),
                "mean_conf": float(grp["mean_conf"].mean()),
            }
        )
    per_letter = pd.DataFrame(per_letter_rows)
    overall_trial_ci = bootstrap_trial_ci(
        trials_df["frame_acc"].to_numpy(), n_boot=n_boot, seed=seed
    )

    hand_df = df[df["hand_present"] & df["pred"].notna() & (df["pred"] != "")]
    if hand_df.empty:
        cm = pd.DataFrame()
        top_confs: list[dict[str, Any]] = []
        overall_acc = 0.0
        conf_stats: dict[str, dict[str, float | int]] = {
            "overall": _conf_stats(hand_df),
            "T": _conf_stats(hand_df),
            "S": _conf_stats(hand_df),
        }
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
        conf_stats = {
            "overall": _conf_stats(hand_df),
            "T": _conf_stats(hand_df[hand_df["target"] == "T"]),
            "S": _conf_stats(hand_df[hand_df["target"] == "S"]),
        }

    return {
        "per_letter": per_letter,
        "confusion_matrix": cm,
        "top_confusions": top_confs,
        "overall_frame_acc": overall_acc,
        "overall_trial_ci": overall_trial_ci,
        "conf_correct_vs_wrong": conf_stats,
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
