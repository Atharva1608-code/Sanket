"""Analyze a per-frame CSV log produced by `scripts/live_letters.py`."""

import argparse
from pathlib import Path

import pandas as pd

from sanket.config import PROJECT_ROOT
from sanket.live_eval import analyze_live_log_df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Summarize a live_letters.py CSV log.")
    parser.add_argument(
        "--log",
        type=Path,
        default=PROJECT_ROOT / "logs" / "live_letters.csv",
        help="Path to live_letters CSV log (default: logs/live_letters.csv).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Print summary statistics for the live log CSV."""
    args = parse_args(argv)
    df = pd.read_csv(args.log)
    stats = analyze_live_log_df(df)

    print(f"Log: {args.log} | rows: {stats['rows']}")
    print(f"Hand-frame fraction: {stats['hand_frac']:.4f} ({stats['hand_frac'] * 100:.1f}%)")
    print(f"Estimated FPS:       {stats['fps_estimate']:.2f}")
    print(f"Label switches/sec (hand time): {stats['switches_per_hand_sec']:.2f}")

    print("\n=== Label distribution & mean confidence (hand frames) ===")
    total_hand = sum(stats["label_counts"].values())
    for label, count in stats["label_counts"].items():
        pct = (100.0 * count / total_hand) if total_hand else 0.0
        conf = stats["mean_conf_by_label"].get(label, 0.0)
        print(f"  {label:<6} {count:5d} ({pct:5.1f}%) | mean_conf={conf:.4f}")

    print("\n=== Accepted letters ===")
    if stats["accepted_events"]:
        seq = "".join(ev["letter"] for ev in stats["accepted_events"])
        print(f"Sequence: {seq}")
        for ev in stats["accepted_events"]:
            print(f"  t=+{ev['t_rel']:6.2f}s | {ev['letter']}")
    else:
        print("  (none)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
