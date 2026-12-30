"""Live webcam ASL letter demo (MVP).

Uses the exact same single-hand feature extractor as `collect_letters.py`
(`sanket.alphabet.extract_single_hand_features`), processes raw non-mirrored
frames, and displays a mirrored preview with drawn landmarks and decoder HUD.
"""

import argparse
import csv
import os
import time
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from sanket.alphabet import (
    HAND_CONNECTIONS,
    extract_single_hand_features,
    make_single_hand_landmarker,
)
from sanket.config import DEFAULT_DET_CONFIDENCE, DEMO_KNOWN_NAMES, MP_MODELS_DIR
from sanket.decoder import LetterDecoder
from sanket.letters import LetterClassifier


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run the live Sanket letter recognition demo.")
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to trained model folder containing model.joblib, labels.json, feature_spec.json.",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument(
        "--names",
        default=",".join(DEMO_KNOWN_NAMES),
        help="Comma-separated known names for snapping (default: SANKET,TARUN).",
    )
    parser.add_argument(
        "--det",
        type=float,
        default=DEFAULT_DET_CONFIDENCE,
        help="MediaPipe hand detection/presence confidence (default: 0.5).",
    )
    parser.add_argument(
        "--log-csv",
        type=Path,
        default=None,
        help="Optional CSV path to log per-frame predictions.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=MP_MODELS_DIR,
        help="Directory containing hand_landmarker.task (default: mp_models).",
    )
    return parser.parse_args(argv)


def _draw_mirrored_landmarks(preview: np.ndarray, pts_px: np.ndarray | None) -> None:
    import cv2

    if pts_px is None:
        return
    w = preview.shape[1]
    mirrored = [(int(round((w - 1) - pt[0])), int(round(pt[1]))) for pt in pts_px]
    for a, b in HAND_CONNECTIONS:
        cv2.line(preview, mirrored[a], mirrored[b], (0, 255, 0), 2)
    for i, pt in enumerate(mirrored):
        color = (0, 0, 255) if i == 0 else (255, 255, 0)
        cv2.circle(preview, pt, 4, color, -1)


def _draw_hud(
    preview: np.ndarray,
    decoder: LetterDecoder,
    *,
    hand_present: bool,
    topk: list[tuple[str, float]],
    fps: float,
    flash_text: str,
) -> None:
    import cv2

    h, w = preview.shape[:2]

    # Top-left translucent panel for hand state, top-3, and progress bar
    overlay = preview.copy()
    cv2.rectangle(overlay, (0, 0), (260, 175), (0, 0, 0), -1)
    cv2.rectangle(overlay, (0, h - 105), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.58, preview, 0.42, 0, preview)

    hand_txt = "HAND: YES" if hand_present else "HAND: NO"
    hand_col = (0, 255, 0) if hand_present else (0, 0, 255)
    cv2.putText(preview, f"{hand_txt} | FPS: {fps:.1f}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, hand_col, 1, cv2.LINE_AA)

    y_pos = 52
    for rank, (lbl, prob) in enumerate(topk[:3], 1):
        txt = f"{rank}. {lbl:<5} {prob * 100:5.1f}%"
        col = (0, 255, 255) if rank == 1 else (220, 220, 220)
        cv2.putText(preview, txt, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        y_pos += 24
    if not topk:
        cv2.putText(preview, "(no hand)", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1, cv2.LINE_AA)

    # Progress bar toward accepting current candidate letter
    prog = decoder.progress
    cand = decoder.candidate_label or "-"
    cv2.putText(preview, f"ACCEPT ({cand}): {int(prog * 100)}%", (10, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    bar_x, bar_y, bar_w, bar_h = 10, 144, 235, 18
    cv2.rectangle(preview, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (120, 120, 120), 1)
    fill_w = int(round(bar_w * prog))
    if fill_w > 0:
        cv2.rectangle(preview, (bar_x + 1, bar_y + 1), (bar_x + fill_w - 1, bar_y + bar_h - 1), (0, 255, 0), -1)

    if flash_text:
        cv2.putText(preview, f"+ {flash_text}", (w - 130, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)

    # Bottom text banner
    cv2.putText(preview, f"RAW:  {decoder.raw_text}", (12, h - 72), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    snap_state = "ON" if decoder.snap_enabled else "OFF"
    cv2.putText(
        preview,
        f"SNAP ({snap_state}): {decoder.snapped_text}",
        (12, h - 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (0, 255, 255) if decoder.snap_enabled else (180, 180, 180),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        preview,
        "q: quit | BACKSPACE: del | c: clear | SPACE: space | n: toggle snap",
        (12, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )


def main(argv: list[str] | None = None) -> int:
    """Run live webcam letter recognition loop."""
    import cv2

    args = parse_args(argv)
    known_names = [n.strip().upper() for n in args.names.split(",") if n.strip()]
    clf = LetterClassifier.load(args.model)
    decoder = LetterDecoder(known_names=known_names)
    print(
        f"Loaded model from {args.model} | variant={clf.feature_variant} "
        f"| classes={len(clf.labels)} | snap names={known_names}"
    )

    csv_fh = None
    csv_writer = None
    if args.log_csv is not None:
        args.log_csv.parent.mkdir(parents=True, exist_ok=True)
        csv_fh = args.log_csv.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_fh)
        csv_writer.writerow(["time", "label", "confidence", "hand_present", "accepted"])

    mp, hands = make_single_hand_landmarker(det=args.det, pres=args.det, model_dir=args.model_dir)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        hands.close()
        if csv_fh is not None:
            csv_fh.close()
        raise RuntimeError(f"Could not open webcam index {args.camera}")

    prev_t = time.monotonic()
    fps = 0.0
    flash_text = ""
    flash_until = 0.0
    window_name = "Sanket Live Letters"

    try:
        while True:
            ok, bgr_raw = cap.read()
            if not ok:
                print("Camera read failed; stopping.")
                break

            now = time.monotonic()
            dt = now - prev_t
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
            prev_t = now

            # Process raw non-mirrored frame using the exact same extractor as collect_letters.py.
            rgb_raw = cv2.cvtColor(bgr_raw, cv2.COLOR_BGR2RGB)
            feat, pts_px, _hd_label, _hd_score = extract_single_hand_features(
                rgb_raw,
                hands,
                mp=mp,
                return_landmarks=True,
            )

            hand_present = feat is not None
            if feat is not None:
                topk = clf.predict_topk(feat, k=3)
                top_label, top_conf = topk[0]
            else:
                topk = []
                top_label, top_conf = None, 0.0

            accepted = decoder.update(top_label, top_conf, hand_present)
            if accepted is not None:
                flash_text = accepted
                flash_until = now + 0.8

            if csv_writer is not None:
                csv_writer.writerow(
                    [
                        f"{time.time():.4f}",
                        top_label or "",
                        f"{top_conf:.4f}",
                        int(hand_present),
                        accepted or "",
                    ]
                )

            preview = cv2.flip(bgr_raw, 1)
            _draw_mirrored_landmarks(preview, pts_px)
            _draw_hud(
                preview,
                decoder,
                hand_present=hand_present,
                topk=topk,
                fps=fps,
                flash_text=flash_text if now < flash_until else "",
            )
            cv2.imshow(window_name, preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key in (8, 127):  # Backspace
                decoder.backspace()
            elif key == ord("c"):
                decoder.clear()
            elif key == ord(" "):
                decoder.add_space()
            elif key == ord("n"):
                decoder.toggle_snap()
    finally:
        cap.release()
        cv2.destroyAllWindows()
        hands.close()
        if csv_fh is not None:
            csv_fh.close()
    print(f"Final RAW:  {decoder.raw_text}")
    print(f"Final SNAP: {decoder.snapped_text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
