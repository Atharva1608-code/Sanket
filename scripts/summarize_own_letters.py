"""Summarize recorded own-letter sessions by class and signer."""

import argparse
from pathlib import Path

from sanket.config import OWN_LETTERS_DIR
from sanket.recorder import summarize_sessions


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Print sample counts per class per signer from own_letters sessions."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=OWN_LETTERS_DIR,
        help="Folder containing session .npz files (default: data/own_letters).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Print summary table for all session `.npz` files."""
    args = parse_args(argv)
    table, num_sessions, total_samples = summarize_sessions(args.data)
    if num_sessions == 0:
        print(f"No session .npz files found in {args.data}")
        return 0
    print(f"Sessions: {num_sessions} | Total samples: {total_samples}")
    if total_samples == 0:
        print("All session files are empty.")
        return 0
    print("\n=== Samples per class per signer ===")
    print(table.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
