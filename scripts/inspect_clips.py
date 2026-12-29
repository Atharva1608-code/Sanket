"""Inspect dataset quality diagnostics and optionally export low-hand contact sheets."""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from sanket.asl_citizen import build_video_index, fetch_video, open_zip
from sanket.config import LOW_HAND_FRAC_THRESHOLD, PROJECT_ROOT, SANKET_DATA_DIR
from sanket.dataset import load_words_dataset
from sanket.diagnostics import (
    body_detection_summary,
    low_hand_counts_by_word,
    save_contact_sheet,
    split_counts_by_word,
)

DEFAULT_CONTACT_DIR: Path = PROJECT_ROOT / "reports" / "contact_sheets"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Print diagnostics for sanket_words.npz and meta.csv."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=SANKET_DATA_DIR,
        help="Processed dataset directory (default: data/sanket_data).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=LOW_HAND_FRAC_THRESHOLD,
        help="Low-hand threshold on hand_frac (default: 0.3).",
    )
    parser.add_argument(
        "--contact-sheet",
        nargs=2,
        metavar=("WORD", "N"),
        default=None,
        help="Download N low-hand clips of WORD and save 6-frame JPEG strips.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_CONTACT_DIR,
        help="Output folder for contact sheets (default: reports/contact_sheets).",
    )
    return parser.parse_args(argv)


def _export_contact_sheets(
    meta: pd.DataFrame,
    word: str,
    count: int,
    out_dir: Path,
    threshold: float,
) -> None:
    target_word = word.upper()
    candidates = (
        meta[(meta["word"] == target_word) & (meta["hand_frac"] < threshold)]
        .sort_values("hand_frac", ascending=True)
        .head(count)
    )
    if candidates.empty:
        print(f"\nNo low-hand clips found for {target_word} (hand_frac < {threshold}).")
        return

    print(f"\n=== Contact sheets for {target_word} (up to {count} low-hand clips) ===")
    tmp_dir = Path(tempfile.gettempdir()) / "sanket_contact_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    z = open_zip()
    try:
        index = build_video_index(z.namelist())
        stem_to_member = {Path(member).stem: member for member in index.values()}
        for row in candidates.to_dict("records"):
            stem = str(row["video"])
            member = stem_to_member.get(stem)
            if member is None:
                print(f"  MISSING in zip: {stem}")
                continue
            local_path: str | None = None
            try:
                local_path, z = fetch_video(z, member, tmp_dir=tmp_dir)
                if local_path is None:
                    print(f"  DOWNLOAD FAILED: {stem}")
                    continue
                sheet_path = out_dir / f"{target_word}__{stem}.jpg"
                info = save_contact_sheet(local_path, sheet_path, num_frames=6)
                print(
                    f"  {info['path']} | frames={info['frame_count']} "
                    f"| mean_brightness={info['mean_brightness']:.1f} "
                    f"| hand_frac={float(row['hand_frac']):.3f}"
                )
            finally:
                if local_path and os.path.exists(local_path):
                    os.remove(local_path)
    finally:
        try:
            z.close()
        except Exception:
            pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    """Print dataset diagnostics and optionally generate contact sheets."""
    args = parse_args(argv)
    data = load_words_dataset(args.data_dir / "sanket_words.npz")
    meta = pd.read_csv(args.data_dir / "meta.csv")
    X = data["X"]
    hand_frac = data["hand_frac"]

    low_counts = low_hand_counts_by_word(meta, threshold=args.threshold)
    total_low = int(low_counts.sum())
    print(f"Dataset: {X.shape} (samples, frames, features) | meta rows: {len(meta)}")
    print(f"\n=== Low-hand samples (hand_frac < {args.threshold}) per word ===")
    print(f"Total low-hand samples: {total_low} / {len(meta)}")
    for word, cnt in low_counts.items():
        print(f"  {word:<12} {int(cnt)}")

    body = body_detection_summary(X, hand_frac, threshold=args.threshold)
    print("\n=== Body-found fraction (non-zero pose block 126:144) ===")
    for group in ("low_hand", "good"):
        stats = body[group]
        print(
            f"  {group:<9} n={stats['count']:3d} | mean={stats['mean']:.3f} "
            f"| min={stats['min']:.3f} | max={stats['max']:.3f}"
        )

    print("\n=== Clips by word and split ===")
    print(split_counts_by_word(meta))

    if args.contact_sheet is not None:
        word, raw_n = args.contact_sheet
        count = int(raw_n)
        if count <= 0:
            raise ValueError("Contact sheet count N must be >= 1")
        _export_contact_sheets(meta, word=word, count=count, out_dir=args.out_dir, threshold=args.threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
