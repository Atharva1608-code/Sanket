"""Append a session filename to configs/locked_test.txt (refuses duplicates)."""

import argparse
from pathlib import Path

from sanket.config import LOCKED_TEST_LIST_PATH
from sanket.letters import append_locked_session


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Lock a session file as test-only so train_letters.py never trains on it."
    )
    parser.add_argument("session_file", help="Session .npz file path or filename to lock.")
    parser.add_argument(
        "--list",
        type=Path,
        default=LOCKED_TEST_LIST_PATH,
        help="Path to locked test list file (default: configs/locked_test.txt).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Append the session filename to locked_test.txt."""
    args = parse_args(argv)
    locked_name = append_locked_session(args.session_file, path=args.list)
    print(f"Locked test session: {locked_name} -> {args.list}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
