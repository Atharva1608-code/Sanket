"""Draw MediaPipe hand landmarks and skeleton on sample ASL Alphabet images."""

import argparse
import os
from pathlib import Path

# Quiet noisy MediaPipe/TFLite info logs in this inspection script only.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from sanket.alphabet import (
    HAND_CONNECTIONS,
    detect_hand_in_rgb,
    make_single_hand_landmarker,
    parse_class_list,
    sample_class_images,
)
from sanket.config import (
    ASL_ALPHABET_TRAIN_DIR,
    DEFAULT_DET_CONFIDENCE,
    MP_MODELS_DIR,
    PROJECT_ROOT,
)

DEFAULT_INSPECT_CLASSES: tuple[str, ...] = ("T", "A", "R", "U", "N", "S", "K", "E")
DEFAULT_OUT_DIR: Path = PROJECT_ROOT / "reports" / "alphabet_sheets"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Save landmark-overlay contact sheets for ASL Alphabet classes."
    )
    parser.add_argument(
        "--src",
        type=Path,
        default=ASL_ALPHABET_TRAIN_DIR,
        help="Path to asl_alphabet_train folder.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output folder for JPEG contact sheets (default: reports/alphabet_sheets).",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=list(DEFAULT_INSPECT_CLASSES),
        help="Classes to inspect (default: T A R U N S K E).",
    )
    parser.add_argument(
        "--per-class",
        type=int,
        default=4,
        help="Random images to draw per class (default: 4).",
    )
    parser.add_argument(
        "--det",
        type=float,
        default=DEFAULT_DET_CONFIDENCE,
        help="MediaPipe detection/presence confidence (default: 0.5).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=MP_MODELS_DIR,
        help="Directory containing hand_landmarker.task (default: mp_models).",
    )
    return parser.parse_args(argv)


def _draw_hand_overlay(
    bgr: np.ndarray,
    pts_px: np.ndarray | None,
    label: str,
    title: str,
    tile_size: int = 240,
) -> np.ndarray:
    import cv2

    canvas = bgr.copy()
    h, w = canvas.shape[:2]
    if pts_px is not None:
        for a, b in HAND_CONNECTIONS:
            pa = (int(round(pts_px[a, 0])), int(round(pts_px[a, 1])))
            pb = (int(round(pts_px[b, 0])), int(round(pts_px[b, 1])))
            cv2.line(canvas, pa, pb, (0, 255, 0), 2)
        for i in range(21):
            pt = (int(round(pts_px[i, 0])), int(round(pts_px[i, 1])))
            color = (0, 0, 255) if i == 0 else (255, 255, 0)
            cv2.circle(canvas, pt, 3, color, -1)
        caption = f"{title} {label}"
        cap_color = (0, 255, 0)
    else:
        cv2.rectangle(canvas, (2, 2), (w - 3, h - 3), (0, 0, 255), 3)
        cv2.line(canvas, (0, 0), (w - 1, h - 1), (0, 0, 255), 2)
        cv2.line(canvas, (w - 1, 0), (0, h - 1), (0, 0, 255), 2)
        caption = f"{title} NO HAND"
        cap_color = (0, 0, 255)

    canvas = cv2.resize(canvas, (tile_size, tile_size))
    cv2.rectangle(canvas, (0, 0), (tile_size, 24), (0, 0, 0), -1)
    cv2.putText(
        canvas,
        caption,
        (6, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        cap_color,
        1,
        cv2.LINE_AA,
    )
    return canvas


def main(argv: list[str] | None = None) -> int:
    """Render contact sheets for the selected ASL Alphabet classes."""
    import cv2

    args = parse_args(argv)
    classes = parse_class_list(args.classes)
    sampled = sample_class_images(args.src, classes, per_class=args.per_class, seed=args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    mp, hands = make_single_hand_landmarker(det=args.det, pres=args.det, model_dir=args.model_dir)
    rows: list[np.ndarray] = []
    try:
        for cls in classes:
            tiles: list[np.ndarray] = []
            found = 0
            for img_path in sampled[cls]:
                bgr = cv2.imread(str(img_path))
                if bgr is None:
                    blank = np.zeros((200, 200, 3), dtype=np.uint8)
                    tiles.append(_draw_hand_overlay(blank, None, "", f"{cls}:READ_ERR"))
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                det_res = detect_hand_in_rgb(rgb, mp, hands)
                if det_res is None:
                    tiles.append(_draw_hand_overlay(bgr, None, "", cls))
                else:
                    _feat, pts_px, hd_label, hd_score = det_res
                    found += 1
                    tiles.append(
                        _draw_hand_overlay(bgr, pts_px, f"{hd_label} {hd_score:.2f}", cls)
                    )
            row = np.concatenate(tiles, axis=1)
            class_out = args.out_dir / f"{cls}.jpg"
            cv2.imwrite(str(class_out), row)
            rows.append(row)
            print(f"{cls}: {found}/{len(sampled[cls])} detected -> {class_out}")

        if rows:
            grid = np.concatenate(rows, axis=0)
            grid_out = args.out_dir / "alphabet_grid.jpg"
            cv2.imwrite(str(grid_out), grid)
            print(f"Combined grid saved -> {grid_out}")
    finally:
        hands.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
