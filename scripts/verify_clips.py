"""Compare newly extracted ASL Citizen clips against stored legacy clips.

Picks N clips (guaranteeing at least one with hand_frac < 0.3 and one with
hand_frac >= 0.9 if both exist), downloads only those small videos, re-extracts
them with `sanket.features`, prints comparison metrics, and deletes the videos.
"""

import argparse
import os
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any

# Reduce noisy MediaPipe / TFLite INFO/WARNING logs in this script only.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from sanket.asl_citizen import build_video_index, fetch_video, open_zip
from sanket.config import (
    CLIPS_DIR,
    DEFAULT_DET_CONFIDENCE,
    DEFAULT_PRES_CONFIDENCE,
    FLAGS_SLICE,
    HAND0_SLICE,
    HAND1_SLICE,
    LOW_HAND_FRAC_THRESHOLD,
    MP_MODELS_DIR,
    POSE_SLICE,
)
from sanket.features import make_landmarkers, video_to_sequence


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Re-extract N stored clips and compare against saved .npz arrays."
    )
    parser.add_argument("--n", type=int, default=3, help="Number of clips to verify (default: 3).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument(
        "--clips-dir",
        type=Path,
        default=CLIPS_DIR,
        help="Directory with stored clip .npz files (default: data/sanket_data/clips).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=MP_MODELS_DIR,
        help="Directory containing MediaPipe .task files (default: mp_models).",
    )
    parser.add_argument(
        "--det",
        type=float,
        default=DEFAULT_DET_CONFIDENCE,
        help="MediaPipe detection confidence (default: 0.5).",
    )
    parser.add_argument(
        "--pres",
        type=float,
        default=DEFAULT_PRES_CONFIDENCE,
        help="MediaPipe presence confidence (default: 0.5).",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=2e-3,
        help="Maximum allowed absolute difference for PASS (default: 2e-3).",
    )
    return parser.parse_args(argv)


def select_clips(clips_dir: Path, n: int, seed: int) -> list[dict[str, Any]]:
    """Select N clip records, including >=1 low-hand and >=1 high-hand clip if available."""
    files = sorted(Path(clips_dir).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz clips found in {clips_dir}")

    records: list[dict[str, Any]] = []
    for path in files:
        with np.load(path, allow_pickle=False) as d:
            records.append(
                {
                    "path": path,
                    "word": str(d["word"]),
                    "video": str(d["video"]),
                    "hand_frac": float(d["hand_frac"]),
                }
            )

    rng = random.Random(seed)
    low = [r for r in records if r["hand_frac"] < LOW_HAND_FRAC_THRESHOLD]
    high = [r for r in records if r["hand_frac"] >= 0.9]

    chosen: list[dict[str, Any]] = []
    chosen_paths: set[Path] = set()

    if n >= 1 and low:
        pick = rng.choice(low)
        chosen.append(pick)
        chosen_paths.add(pick["path"])
    if len(chosen) < n and high:
        candidates = [r for r in high if r["path"] not in chosen_paths]
        if candidates:
            pick = rng.choice(candidates)
            chosen.append(pick)
            chosen_paths.add(pick["path"])

    remaining = [r for r in records if r["path"] not in chosen_paths]
    rng.shuffle(remaining)
    for rec in remaining:
        if len(chosen) >= n:
            break
        chosen.append(rec)
    return chosen


def compare_arrays(stored: np.ndarray, fresh: np.ndarray, atol: float) -> dict[str, Any]:
    """Compute shape, allclose, diff, pose, and flag comparison metrics."""
    shape_match = stored.shape == fresh.shape
    result: dict[str, Any] = {
        "stored_shape": stored.shape,
        "fresh_shape": fresh.shape,
        "shape_match": shape_match,
    }
    if not shape_match:
        result["passed"] = False
        return result

    diff = np.abs(stored - fresh)
    hands_diff = np.abs(
        np.concatenate([stored[:, HAND0_SLICE], stored[:, HAND1_SLICE]], axis=1)
        - np.concatenate([fresh[:, HAND0_SLICE], fresh[:, HAND1_SLICE]], axis=1)
    )
    pose_stored = stored[:, POSE_SLICE]
    pose_fresh = fresh[:, POSE_SLICE]
    pose_diff = np.abs(pose_stored - pose_fresh)
    flags_stored = stored[:, FLAGS_SLICE]
    flags_fresh = fresh[:, FLAGS_SLICE]
    flags_exact = bool(np.array_equal(flags_stored, flags_fresh))
    flags_mismatches = int(np.sum(flags_stored != flags_fresh))
    max_abs_diff = float(diff.max())
    passed = shape_match and flags_exact and (max_abs_diff < atol)

    result.update(
        {
            "allclose": bool(np.allclose(stored, fresh, atol=atol)),
            "max_abs_diff": max_abs_diff,
            "mean_abs_diff": float(diff.mean()),
            "hands_max_abs_diff": float(hands_diff.max()),
            "hands_mean_abs_diff": float(hands_diff.mean()),
            "pose_allclose": bool(np.allclose(pose_stored, pose_fresh, atol=atol)),
            "pose_max_abs_diff": float(pose_diff.max()),
            "pose_mean_abs_diff": float(pose_diff.mean()),
            "flags_exact_match": flags_exact,
            "flags_mismatches": flags_mismatches,
            "flags_total": int(flags_stored.size),
            "passed": passed,
        }
    )
    return result


def main(argv: list[str] | None = None) -> int:
    """Run clip verification against the remote ASL Citizen zip."""
    args = parse_args(argv)
    if args.n <= 0:
        raise ValueError("--n must be >= 1")

    selected = select_clips(args.clips_dir, n=args.n, seed=args.seed)
    print(f"Selected {len(selected)} clip(s) (seed={args.seed}, atol={args.atol}):")
    for rec in selected:
        print(f"  - {rec['word']} / {rec['video']} (stored hand_frac={rec['hand_frac']:.3f})")

    tmp_dir = Path(tempfile.gettempdir()) / "sanket_verify_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    z = open_zip()
    mp, hands, pose = make_landmarkers(
        det=args.det,
        pres=args.pres,
        model_dir=args.model_dir,
    )
    try:
        index = build_video_index(z.namelist())
        stem_to_member = {Path(member).stem: member for member in index.values()}

        all_passed = True
        for rec in selected:
            stem = rec["video"]
            member = stem_to_member.get(stem)
            if member is None:
                print(f"\n[{rec['word']} | {stem}] ERROR: video stem not found in zip")
                print("FAIL")
                all_passed = False
                continue

            local_path: str | None = None
            try:
                local_path, z = fetch_video(z, member, tmp_dir=tmp_dir)
                if local_path is None:
                    print(f"\n[{rec['word']} | {stem}] ERROR: download failed after retries")
                    print("FAIL")
                    all_passed = False
                    continue
                fresh = video_to_sequence(local_path, mp, hands, pose)
            finally:
                if local_path and os.path.exists(local_path):
                    os.remove(local_path)

            if fresh is None:
                print(f"\n[{rec['word']} | {stem}] ERROR: no frames decoded")
                print("FAIL")
                all_passed = False
                continue

            with np.load(rec["path"], allow_pickle=False) as d:
                stored = d["x"]

            metrics = compare_arrays(stored, fresh, atol=args.atol)
            print(f"\n=== {rec['word']} | {stem} (hand_frac={rec['hand_frac']:.3f}) ===")
            print(
                f"  shapes match: {metrics['shape_match']} "
                f"(stored={metrics['stored_shape']}, new={metrics['fresh_shape']})"
            )
            if metrics["shape_match"]:
                print(f"  np.allclose(atol={args.atol}): {metrics['allclose']}")
                print(f"  max_abs_diff:  {metrics['max_abs_diff']:.6g}")
                print(f"  mean_abs_diff: {metrics['mean_abs_diff']:.6g}")
                print(
                    f"  hands (0:126): "
                    f"max={metrics['hands_max_abs_diff']:.6g}, "
                    f"mean={metrics['hands_mean_abs_diff']:.6g}"
                )
                print(
                    f"  pose (126:144): "
                    f"allclose(atol={args.atol})={metrics['pose_allclose']}, "
                    f"max={metrics['pose_max_abs_diff']:.6g}, "
                    f"mean={metrics['pose_mean_abs_diff']:.6g}"
                )
                print(
                    f"  flags (144:146): "
                    f"exact_match={metrics['flags_exact_match']} "
                    f"(mismatches={metrics['flags_mismatches']}/{metrics['flags_total']})"
                )
            clip_status = "PASS" if metrics["passed"] else "FAIL"
            print(f"  Result: {clip_status}")
            if not metrics["passed"]:
                all_passed = False

        overall_status = "PASS" if all_passed else "FAIL"
        print(f"\nOVERALL: {overall_status}")
    finally:
        hands.close()
        pose.close()
        try:
            z.close()
        except Exception:
            pass
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
