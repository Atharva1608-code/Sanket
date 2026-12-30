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
    next_timestamp_ms,
)
from sanket.config import (
    DECODER_RELEASE_FRAMES,
    DEFAULT_DET_CONFIDENCE,
    DEFAULT_PRES_CONFIDENCE,
    DEMO_KNOWN_NAMES,
    MP_MODELS_DIR,
)
from sanket.decoder import LetterDecoder, NameSpotter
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
    spotter_mode: bool,
    spotter_result: dict | None,
    spotter_text: str,
) -> None:
    import cv2

    h, w = preview.shape[:2]

    # Top-left translucent panel for hand state, top-3, and progress bar
    overlay = preview.copy()
    cv2.rectangle(overlay, (0, 0), (275, 225 if spotter_mode else 175), (0, 0, 0), -1)
    cv2.rectangle(overlay, (0, h - 125), (w, h), (0, 0, 0), -1)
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
    bar_x, bar_y, bar_w, bar_h = 10, 144, 245, 18
    cv2.rectangle(preview, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (120, 120, 120), 1)
    fill_w = int(round(bar_w * prog))
    if fill_w > 0:
        cv2.rectangle(preview, (bar_x + 1, bar_y + 1), (bar_x + fill_w - 1, bar_y + bar_h - 1), (0, 255, 0), -1)

    if spotter_mode and spotter_result and spotter_result.get("scores"):
        sy = 186
        for name, score in sorted(spotter_result["scores"].items(), key=lambda kv: kv[1], reverse=True)[:3]:
            s_txt = f"{name}: {score:.2f}" if np.isfinite(score) else f"{name}: -inf"
            cv2.putText(preview, s_txt, (10, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 200, 100), 1, cv2.LINE_AA)
            sy += 18

    if flash_text:
        cv2.putText(preview, f"+ {flash_text}", (w - 150, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)

    # Mode banner clearly distinguishes closed-vocabulary name-spotting vs open spelling.
    mode_banner = (
        "MODE: NAME-SPOTTING (CLOSED VOCABULARY)"
        if spotter_mode
        else "MODE: OPEN SPELLING"
    )
    banner_col = (255, 180, 0) if spotter_mode else (100, 255, 100)
    cv2.putText(preview, mode_banner, (12, h - 100), cv2.FONT_HERSHEY_SIMPLEX, 0.55, banner_col, 2, cv2.LINE_AA)

    cv2.putText(preview, f"RAW:  {decoder.raw_text}", (12, h - 72), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    if spotter_mode and spotter_text:
        shown = f"SPOT (CLOSED): {spotter_text}"
        shown_col = (255, 200, 0)
    else:
        snap_state = "ON" if decoder.snap_enabled else "OFF"
        rule = decoder.snap_rule
        rule_tag = f"/{rule}" if rule != "none" else ""
        shown = f"SNAP ({snap_state}{rule_tag}): {decoder.snapped_text}"
        shown_col = (0, 255, 255) if decoder.snap_enabled else (180, 180, 180)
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
    """Run live webcam letter recognition loop."""
    import cv2

    args = parse_args(argv)
    known_names = [n.strip().upper() for n in args.names.split(",") if n.strip()]
    clf = LetterClassifier.load(args.model)
    decoder = LetterDecoder(known_names=known_names)
    spotter = NameSpotter(class_names=clf.model_class_names, known_names=known_names)
    spotter_mode = False
    spotter_segment: list[np.ndarray] = []
    spotter_release_streak = 0
    spotter_result: dict | None = None
    spotter_text = ""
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

    mp, hands, active_mode = make_single_hand_landmarker(
        det=args.det,
        pres=args.presence,
        model_dir=args.model_dir,
        tracking=args.tracking,
        return_mode=True,
    )
    last_ts_ms: int | None = None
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
            ts_ms: int | None = None
            if active_mode == "VIDEO":
                last_ts_ms = next_timestamp_ms(last_ts_ms, now)
                ts_ms = last_ts_ms
            feat, pts_px, _hd_label, _hd_score = extract_single_hand_features(
                rgb_raw,
                hands,
                mp=mp,
                return_landmarks=True,
                timestamp_ms=ts_ms,
            )

            hand_present = feat is not None
            if feat is not None:
                prob_vec = clf.predict_proba_vector(feat)
                topk = clf.predict_topk(feat, k=3)
                top_label, top_conf = topk[0]
            else:
                prob_vec = None
                topk = []
                top_label, top_conf = None, 0.0

            # Track hand-present segment for closed-vocabulary Viterbi name spotting.
            if hand_present and prob_vec is not None and top_label != "IDLE":
                spotter_segment.append(prob_vec)
                spotter_release_streak = 0
            else:
                spotter_release_streak += 1
                if spotter_segment and spotter_release_streak >= DECODER_RELEASE_FRAMES:
                    spotter_result = spotter.spot(spotter_segment)
                    if spotter_mode and spotter_result["accepted"] is not None:
                        spotter_text = spotter_result["accepted"]
                        flash_text = spotter_text
                        flash_until = now + 1.0
                    spotter_segment.clear()

            accepted = decoder.update(top_label, top_conf, hand_present)
            if accepted is not None and not spotter_mode:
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
                spotter_mode=spotter_mode,
                spotter_result=spotter_result,
                spotter_text=spotter_text,
            )
            cv2.imshow(window_name, preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key in (8, 127):  # Backspace
                decoder.backspace()
            elif key == ord("c"):
                decoder.clear()
                spotter_segment.clear()
                spotter_result = None
                spotter_text = ""
            elif key == ord(" "):
                decoder.add_space()
            elif key == ord("n"):
                decoder.toggle_snap()
            elif key == ord("m"):
                spotter_mode = not spotter_mode
                spotter_segment.clear()
                spotter_result = None
                spotter_text = ""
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
