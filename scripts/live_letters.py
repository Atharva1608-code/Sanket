"""Live webcam ASL letter demo (MVP), backed by `sanket.engine.letter_engine`."""

import argparse
import csv
import os
import time
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from sanket.config import (
    DEFAULT_DET_CONFIDENCE,
    DEFAULT_PRES_CONFIDENCE,
    DEMO_KNOWN_NAMES,
    MP_MODELS_DIR,
)
from sanket.engine.camera import CameraSource
from sanket.engine.letter_engine import LetterEngine, LetterState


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
        help="MediaPipe min hand detection confidence (default: 0.5).",
    )
    parser.add_argument(
        "--presence",
        type=float,
        default=DEFAULT_PRES_CONFIDENCE,
        help="MediaPipe min hand presence confidence (default: 0.5).",
    )
    parser.add_argument(
        "--tracking",
        action="store_true",
        help="Use MediaPipe VIDEO running mode with detect_for_video (default: off).",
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


def _draw_hud(preview: np.ndarray, state: LetterState, snap_enabled: bool, flash_text: str) -> None:
    import cv2

    h, w = preview.shape[:2]
    overlay = preview.copy()
    cv2.rectangle(overlay, (0, 0), (275, 225 if state.spotter_mode else 175), (0, 0, 0), -1)
    cv2.rectangle(overlay, (0, h - 125), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.58, preview, 0.42, 0, preview)

    hand_txt = "HAND: YES" if state.hand_present else "HAND: NO"
    hand_col = (0, 255, 0) if state.hand_present else (0, 0, 255)
    cv2.putText(preview, f"{hand_txt} | FPS: {state.fps:.1f}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, hand_col, 1, cv2.LINE_AA)

    y_pos = 52
    for rank, (lbl, prob) in enumerate(state.top3[:3], 1):
        txt = f"{rank}. {lbl:<5} {prob * 100:5.1f}%"
        col = (0, 255, 255) if rank == 1 else (220, 220, 220)
        cv2.putText(preview, txt, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        y_pos += 24
    if not state.top3:
        cv2.putText(preview, "(no hand)", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1, cv2.LINE_AA)

    cand = state.candidate_label or "-"
    cv2.putText(preview, f"ACCEPT ({cand}): {int(state.stability * 100)}%", (10, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    bar_x, bar_y, bar_w, bar_h = 10, 144, 245, 18
    cv2.rectangle(preview, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (120, 120, 120), 1)
    fill_w = int(round(bar_w * state.stability))
    if fill_w > 0:
        cv2.rectangle(preview, (bar_x + 1, bar_y + 1), (bar_x + fill_w - 1, bar_y + bar_h - 1), (0, 255, 0), -1)

    if state.spotter_mode and state.spotter_result and state.spotter_result.get("scores"):
        sy = 186
        for name, score in sorted(state.spotter_result["scores"].items(), key=lambda kv: kv[1], reverse=True)[:3]:
            s_txt = f"{name}: {score:.2f}" if np.isfinite(score) else f"{name}: -inf"
            cv2.putText(preview, s_txt, (10, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 200, 100), 1, cv2.LINE_AA)
            sy += 18

    if flash_text:
        cv2.putText(preview, f"+ {flash_text}", (w - 150, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)

    mode_banner = (
        "MODE: NAME-SPOTTING (CLOSED VOCABULARY)"
        if state.spotter_mode
        else "MODE: OPEN SPELLING"
    )
    banner_col = (255, 180, 0) if state.spotter_mode else (100, 255, 100)
    cv2.putText(preview, mode_banner, (12, h - 100), cv2.FONT_HERSHEY_SIMPLEX, 0.55, banner_col, 2, cv2.LINE_AA)
    cv2.putText(preview, f"RAW:  {state.raw_text}", (12, h - 72), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

    if state.spotter_mode and state.spotter_text:
        shown = f"SPOT (CLOSED): {state.spotter_text}"
        shown_col = (255, 200, 0)
    else:
        snap_state = "ON" if snap_enabled else "OFF"
        rule_tag = f"/{state.snap_rule}" if state.snap_rule != "none" else ""
        shown = f"SNAP ({snap_state}{rule_tag}): {state.snapped_text}"
        shown_col = (0, 255, 255) if snap_enabled else (180, 180, 180)
    cv2.putText(preview, shown, (12, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, shown_col, 2, cv2.LINE_AA)
    cv2.putText(
        preview,
        "q: quit | BKSP: del | c: clear | SPACE: space | n: snap | m: spotter",
        (12, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )


def main(argv: list[str] | None = None) -> int:
    """Run live webcam letter recognition loop using LetterEngine."""
    import cv2

    args = parse_args(argv)
    known_names = [n.strip().upper() for n in args.names.split(",") if n.strip()]
    engine = LetterEngine(
        model_dir=args.model,
        names=known_names,
        det=args.det,
        pres=args.presence,
        tracking=args.tracking,
        mp_model_dir=args.model_dir,
    )
    print(
        f"Loaded model from {args.model} | variant={engine.classifier.feature_variant} "
        f"| classes={len(engine.classifier.labels)} | snap names={known_names}"
    )

    csv_fh = None
    csv_writer = None
    if args.log_csv is not None:
        args.log_csv.parent.mkdir(parents=True, exist_ok=True)
        csv_fh = args.log_csv.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_fh)
        csv_writer.writerow(["time", "label", "confidence", "hand_present", "accepted"])

    cam = CameraSource(args.camera)
    if not cam.open():
        engine.close()
        if csv_fh is not None:
            csv_fh.close()
        raise RuntimeError(f"Could not open webcam index {args.camera}")

    flash_text = ""
    flash_until = 0.0
    window_name = "Sanket Live Letters"
    last_raw = ""
    last_snapped = ""

    try:
        while True:
            ok, bgr_raw = cam.read()
            if not ok or bgr_raw is None:
                print("Camera read failed; stopping.")
                break

            now = time.monotonic()
            state = engine.process(bgr_raw, draw_landmarks=True, now=now)
            last_raw = state.raw_text
            last_snapped = state.snapped_text

            if state.accepted_letter is not None and not state.spotter_mode:
                flash_text = state.accepted_letter
                flash_until = now + 0.8

            if csv_writer is not None:
                top_label, top_conf = state.top3[0] if state.top3 else ("", 0.0)
                csv_writer.writerow(
                    [
                        f"{time.time():.4f}",
                        top_label,
                        f"{top_conf:.4f}",
                        int(state.hand_present),
                        state.accepted_letter or "",
                    ]
                )

            preview_bgr = cv2.cvtColor(state.preview_rgb, cv2.COLOR_RGB2BGR)
            _draw_hud(
                preview_bgr,
                state,
                snap_enabled=engine.snap_enabled,
                flash_text=flash_text if now < flash_until else "",
            )
            cv2.imshow(window_name, preview_bgr)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key in (8, 127):
                engine.backspace()
            elif key == ord("c"):
                engine.clear()
            elif key == ord(" "):
                engine.add_space()
            elif key == ord("n"):
                engine.toggle_snap()
            elif key == ord("m"):
                engine.toggle_spotter()
    finally:
        cam.release()
        cv2.destroyAllWindows()
        engine.close()
        if csv_fh is not None:
            csv_fh.close()
    print(f"Final RAW:  {last_raw}")
    print(f"Final SNAP: {last_snapped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
