"""Guided live webcam evaluation for Sanket letter classifiers.

Supports two modes:
  - Per-letter mode (default): prompts random balanced passes over `--sequence`.
  - Spelling mode (`--names TARUN,SANKET`): prompts "Spell: <NAME>" and scores
    raw decoded text, snapped output, and edit distance to the target name.
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

from sanket.alphabet import (
    HAND_CONNECTIONS,
    NORMALIZATION_SPEC,
    extract_single_hand_features,
    make_single_hand_landmarker,
    next_timestamp_ms,
)
from sanket.config import (
    DEFAULT_DET_CONFIDENCE,
    DEFAULT_PRES_CONFIDENCE,
    HAND_FEATURE_DIM,
    HAND_MODEL_FILE,
    MP_MODELS_DIR,
    OWN_LETTERS_DIR,
    PROJECT_ROOT,
)
from sanket.decoder import LetterDecoder, levenshtein_distance
from sanket.letters import LetterClassifier
from sanket.live_eval import build_balanced_schedule, compute_eval_metrics
from sanket.recorder import save_session, unique_session_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Guided live webcam evaluation for letter models.")
    parser.add_argument("--model", type=Path, required=True, help="Trained model directory.")
    parser.add_argument("--signer", required=True, help="Signer name/ID.")
    parser.add_argument(
        "--sequence",
        default="T,A,R,U,N,S,K,E,8",
        help="Comma-separated letters for per-letter mode (default: T,A,R,U,N,S,K,E,8).",
    )
    parser.add_argument(
        "--hold-seconds",
        type=float,
        default=3.0,
        help="Seconds to hold each letter (default: 3.0).",
    )
    parser.add_argument(
        "--rest-seconds",
        type=float,
        default=1.5,
        help="Seconds to rest between trials (default: 1.5).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of balanced passes over the sequence/names (default: 3).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "logs" / "live_eval",
        help="Output directory for CSV/JSON reports (default: logs/live_eval).",
    )
    parser.add_argument(
        "--save-session",
        action="store_true",
        help="Also save observed 63-d features labeled with the TARGET letter to data/own_letters.",
    )
    parser.add_argument(
        "--names",
        default=None,
        help="Optional comma-separated names for spelling mode (e.g. TARUN,SANKET).",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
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


def _draw_eval_hud(
    preview: np.ndarray,
    *,
    header: str,
    subheader: str,
    remaining_s: float,
    pred_label: str | None,
    pred_conf: float,
    hand_present: bool,
    trial_num: int,
    total_trials: int,
    extra_line: str = "",
) -> None:
    import cv2

    h, w = preview.shape[:2]
    overlay = preview.copy()
    cv2.rectangle(overlay, (0, 0), (w, 120), (0, 0, 0), -1)
    cv2.rectangle(overlay, (0, h - 55), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.58, preview, 0.42, 0, preview)

    cv2.putText(preview, header, (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(preview, f"{remaining_s:4.1f}s  ({trial_num}/{total_trials})", (w - 220, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(preview, subheader, (16, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1, cv2.LINE_AA)
    if extra_line:
        cv2.putText(preview, extra_line, (16, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)

    pred_txt = f"PRED: {pred_label} ({pred_conf * 100:.0f}%)" if hand_present and pred_label else "PRED: (no hand)"
    col = (0, 255, 0) if hand_present else (0, 0, 255)
    cv2.putText(preview, pred_txt, (16, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
    cv2.putText(preview, "q: quit | SPACE: finish word (spelling mode)", (w - 420, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)


def main(argv: list[str] | None = None) -> int:
    """Run guided live evaluation or spelling evaluation."""
    import cv2

    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clf = LetterClassifier.load(args.model)

    spelling_mode = args.names is not None
    if spelling_mode:
        targets = [n.strip().upper() for n in args.names.split(",") if n.strip()]
        schedule = build_balanced_schedule(targets, repeats=args.repeats, seed=args.seed)
        print(f"Spelling mode | targets={targets} | total trials={len(schedule)}")
    else:
        targets = [c.strip().upper() for c in args.sequence.split(",") if c.strip()]
        schedule = build_balanced_schedule(targets, repeats=args.repeats, seed=args.seed)
        print(f"Per-letter mode | sequence={targets} | repeats={args.repeats} | total trials={len(schedule)}")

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
        raise RuntimeError(f"Could not open webcam index {args.camera}")

    frame_records: list[dict[str, Any]] = []
    spelling_results: list[dict[str, Any]] = []
    saved_feats: list[np.ndarray] = []
    saved_labels: list[int] = []
    saved_hd: list[str] = []
    saved_scores: list[float] = []
    saved_ts: list[float] = []
    saved_img: list[np.ndarray] = []
    saved_world: list[np.ndarray] = []
    saved_w: list[int] = []
    saved_h: list[int] = []

    save_classes = sorted(set(targets))
    save_c2i = {c: i for i, c in enumerate(save_classes)}
    window_name = "Sanket Live Eval"
    aborted = False

    try:
        for trial_idx, target in enumerate(schedule, 1):
            if aborted:
                break

            # Rest phase
            rest_end = time.monotonic() + args.rest_seconds
            while time.monotonic() < rest_end:
                ok, bgr_raw = cap.read()
                if not ok:
                    aborted = True
                    break
                preview = cv2.flip(bgr_raw, 1)
                prompt = f"Spell: {target}" if spelling_mode else f"Sign: {target}"
                _draw_eval_hud(
                    preview,
                    header=f"NEXT -> {prompt}",
                    subheader="Get ready (REST)",
                    remaining_s=max(0.0, rest_end - time.monotonic()),
                    pred_label=None,
                    pred_conf=0.0,
                    hand_present=False,
                    trial_num=trial_idx,
                    total_trials=len(schedule),
                )
                cv2.imshow(window_name, preview)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    aborted = True
                    break
            if aborted:
                break

            # Hold / spell phase
            decoder = LetterDecoder(known_names=targets if spelling_mode else ("SANKET", "TARUN"))
            hold_end = time.monotonic() + (120.0 if spelling_mode else args.hold_seconds)
            while time.monotonic() < hold_end:
                ok, bgr_raw = cap.read()
                if not ok:
                    aborted = True
                    break

                rgb_raw = cv2.cvtColor(bgr_raw, cv2.COLOR_BGR2RGB)
                ts_ms: int | None = None
                if active_mode == "VIDEO":
                    last_ts_ms = next_timestamp_ms(last_ts_ms, time.monotonic())
                    ts_ms = last_ts_ms
                feat, pts_px, hd_label, hd_score, raw = extract_single_hand_features(
                    rgb_raw, hands, mp=mp, return_raw=True, timestamp_ms=ts_ms
                )
                hand_present = feat is not None
                if feat is not None:
                    pred_label, pred_conf = clf.predict(feat)
                else:
                    pred_label, pred_conf = None, 0.0

                accepted = decoder.update(pred_label, pred_conf, hand_present)
                now_wall = time.time()
                frame_records.append(
                    {
                        "trial_id": trial_idx,
                        "target": target,
                        "time": now_wall,
                        "hand_present": int(hand_present),
                        "pred": pred_label or "",
                        "confidence": float(pred_conf),
                        "accepted": accepted or "",
                    }
                )

                if args.save_session and not spelling_mode and feat is not None and raw is not None:
                    saved_feats.append(feat.copy())
                    saved_labels.append(save_c2i[target])
                    saved_hd.append(hd_label)
                    saved_scores.append(hd_score)
                    saved_ts.append(now_wall)
                    saved_img.append(raw["landmarks_img"].copy())
                    saved_world.append(raw["landmarks_world"].copy())
                    saved_w.append(raw["frame_w"])
                    saved_h.append(raw["frame_h"])

                preview = cv2.flip(bgr_raw, 1)
                _draw_mirrored_landmarks(preview, pts_px)
                header = f"Spell: {target}" if spelling_mode else f"Sign: {target}"
                extra = f"RAW: {decoder.raw_text} | SNAP: {decoder.snapped_text}" if spelling_mode else (
                    f"ACCEPTED: {decoder.raw_text}" if decoder.raw_text else ""
                )
                _draw_eval_hud(
                    preview,
                    header=header,
                    subheader="HOLD STEADY" if not spelling_mode else "PRESS SPACE WHEN DONE",
                    remaining_s=max(0.0, hold_end - time.monotonic()),
                    pred_label=pred_label,
                    pred_conf=pred_conf,
                    hand_present=hand_present,
                    trial_num=trial_idx,
                    total_trials=len(schedule),
                    extra_line=extra,
                )
                cv2.imshow(window_name, preview)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    aborted = True
                    break
                if spelling_mode and key == ord(" "):
                    break

            if spelling_mode:
                raw_out = decoder.raw_text
                snap_out = decoder.snapped_text
                spelling_results.append(
                    {
                        "trial_id": trial_idx,
                        "target": target,
                        "raw_text": raw_out,
                        "snapped_text": snap_out,
                        "snap_rule": decoder.snap_rule,
                        "edit_dist_raw": levenshtein_distance(raw_out, target),
                        "edit_dist_snapped": levenshtein_distance(snap_out, target),
                    }
                )
    finally:
        cap.release()
        cv2.destroyAllWindows()
        hands.close()

    if not frame_records:
        print("No frames recorded.")
        return 0

    frames_path = args.out / f"eval_frames_{args.signer}_{stamp}.csv"
    pd.DataFrame(frame_records).to_csv(frames_path, index=False)

    if spelling_mode:
        print("\n=== Spelling Mode Results ===")
        sp_df = pd.DataFrame(spelling_results)
        print(sp_df.to_string(index=False))
        summary_path = args.out / f"spelling_{args.signer}_{stamp}.json"
        with summary_path.open("w", encoding="utf-8") as fh:
            json.dump(spelling_results, fh, indent=2)
        print(f"\nSaved frames -> {frames_path}")
        print(f"Saved spelling summary -> {summary_path}")
    else:
        metrics = compute_eval_metrics(frame_records, seed=args.seed)
        ci_mean, ci_lo, ci_hi = metrics["overall_trial_ci"]
        print(f"\n=== Guided Live Evaluation ({args.signer}) ===")
        print(
            f"Detector: det={args.det} | presence={args.presence} "
            f"| tracking_requested={args.tracking} | running_mode={active_mode}"
        )
        print(
            f"Overall per-frame accuracy (hand frames): {metrics['overall_frame_acc']:.4f} "
            f"| trial-mean={ci_mean:.4f} (95% bootstrap CI over trials: [{ci_lo:.4f}, {ci_hi:.4f}])"
        )
        print("\nPer target letter (accepted shown as k/n trials; 95% CI resampled over trials):")
        cols = [
            "target",
            "accepted_k_of_n",
            "hand_frac",
            "frame_acc",
            "frame_acc_ci_low",
            "frame_acc_ci_high",
            "accepted_wrong_rate",
            "mean_conf",
        ]
        print(metrics["per_letter"][cols].to_string(index=False))

        print("\nMean confidence (correct vs wrong hand frames):")
        for grp_name in ("overall", "T", "S"):
            st = metrics["conf_correct_vs_wrong"][grp_name]
            print(
                f"  {grp_name:<8} correct={st['mean_conf_correct']:.4f} (n={st['n_correct']}) | "
                f"wrong={st['mean_conf_wrong']:.4f} (n={st['n_wrong']})"
            )

        print("\nLive confusion matrix (target x predicted):")
        print(metrics["confusion_matrix"].to_string())
        print("\nTop 10 confusions (true -> predicted):")
        for c in metrics["top_confusions"]:
            print(f"  {c['true']} -> {c['pred']}: {c['count']}")

        summary = {
            "signer": args.signer,
            "model": str(args.model),
            "det_confidence": float(args.det),
            "pres_confidence": float(args.presence),
            "tracking_requested": bool(args.tracking),
            "running_mode": active_mode,
            "overall_frame_acc": metrics["overall_frame_acc"],
            "overall_trial_ci": {
                "mean": ci_mean,
                "ci_low": ci_lo,
                "ci_high": ci_hi,
            },
            "conf_correct_vs_wrong": metrics["conf_correct_vs_wrong"],
            "per_letter": metrics["per_letter"].to_dict(orient="records"),
            "top_confusions": metrics["top_confusions"],
        }
        summary_path = args.out / f"eval_summary_{args.signer}_{stamp}.json"
        cm_path = args.out / f"eval_cm_{args.signer}_{stamp}.csv"
        metrics["confusion_matrix"].to_csv(cm_path)
        with summary_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"\nSaved frames -> {frames_path}")
        print(f"Saved summary -> {summary_path}")
        print(f"Saved confusion matrix -> {cm_path}")

    if args.save_session and saved_feats:
        sess_path = unique_session_path(OWN_LETTERS_DIR, f"{args.signer}_eval")
        save_session(
            sess_path,
            X=np.stack(saved_feats).astype(np.float32),
            y=np.array(saved_labels, dtype=np.int64),
            class_names=save_classes,
            handedness=saved_hd,
            handedness_score=np.array(saved_scores, dtype=np.float32),
            timestamps=np.array(saved_ts, dtype=np.float64),
            signer=args.signer,
            feature_spec={
                "mediapipe_version": str(mp.__version__),
                "api": "tasks (HandLandmarker)",
                "model_file": HAND_MODEL_FILE,
                "num_hands": 1,
                "det_confidence": float(args.det),
                "pres_confidence": float(args.presence),
                "running_mode": active_mode,
                "feature_dim": HAND_FEATURE_DIM,
                "normalization": NORMALIZATION_SPEC,
                "mirrored_input": False,
                "source": "live_eval_letters",
            },
            landmarks_img=np.stack(saved_img).astype(np.float32),
            landmarks_world=np.stack(saved_world).astype(np.float32),
            frame_w=np.array(saved_w, dtype=np.int32),
            frame_h=np.array(saved_h, dtype=np.int32),
        )
        print(f"Saved hard-example session ({len(saved_feats)} samples) -> {sess_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
