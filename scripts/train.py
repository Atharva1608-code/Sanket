"""CLI entrypoint for training the Sanket WordGRU classifier."""

import argparse
from pathlib import Path

from sanket.config import PROJECT_ROOT, SANKET_DATA_DIR
from sanket.training import train_model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train WordGRU on sanket_words.npz.")
    parser.add_argument(
        "--data",
        type=Path,
        default=SANKET_DATA_DIR,
        help="Dataset directory containing sanket_words.npz (default: data/sanket_data).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "models" / "run",
        help="Output directory for model and metrics (default: models/run).",
    )
    parser.add_argument("--epochs", type=int, default=80, help="Training epochs (default: 80).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument(
        "--hidden",
        type=int,
        default=96,
        help="Projection and GRU hidden size (default: 96).",
    )
    parser.add_argument(
        "--exclude-low-hand",
        action="store_true",
        help="Drop training clips with hand_frac < 0.3.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run training with CLI arguments."""
    args = parse_args(argv)
    train_model(
        data_dir=args.data,
        out_dir=args.out,
        epochs=args.epochs,
        seed=args.seed,
        hidden=args.hidden,
        exclude_low_hand=args.exclude_low_hand,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
