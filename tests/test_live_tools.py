"""Unit tests for snap_tail, NameSpotter, live_eval metrics, and log analysis."""

import subprocess
import sys

import numpy as np
import pandas as pd

from sanket.decoder import LetterDecoder, NameSpotter, levenshtein_distance, snap_tail
from sanket.live_eval import analyze_live_log_df, build_balanced_schedule, compute_eval_metrics


def test_live_eval_and_decoder_do_not_import_mediapipe_or_cv2() -> None:
    """Pure modules import neither mediapipe nor cv2."""
    code = (
        "import sys; "
        "import sanket.decoder, sanket.live_eval; "
        "assert 'mediapipe' not in sys.modules; "
        "assert 'cv2' not in sys.modules; "
        "print('OK')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "OK"


def test_levenshtein_distance() -> None:
    """Checks basic edit distances."""
    assert levenshtein_distance("SANKET", "SANKET") == 0
    assert levenshtein_distance("SANKEF", "SANKET") == 1
    assert levenshtein_distance("XXSANKET", "SANKET") == 2
    assert levenshtein_distance("", "ABC") == 3


def test_snap_tail_and_decoder_rules() -> None:
    """Verifies snap_tail cases and LetterDecoder.snap_rule tracking."""
    names = ("SANKET", "TARUN")
    assert snap_tail("SANKEF", names, max_edits=2) == ("SANKET", "SANKET")
    assert snap_tail("XXSANKET", names, max_edits=2) == ("SANKET", "SANKET")
    out, matched = snap_tail("QQQEEETARUN", names, max_edits=2)
    assert matched == "TARUN"
    assert out.endswith("TARUN")
    assert snap_tail("ZZZZZZZ", names, max_edits=2) == ("ZZZZZZZ", None)

    dec = LetterDecoder(known_names=names, stable_frames=1, window_size=1, majority_frac=0.5)
    for ch in "ABCDEFGHITARUN":
        dec.update(ch, 0.95, True)
    assert dec.raw_text == "ABCDEFGHITARUN"
    assert dec.snapped_text.endswith("TARUN")
    assert dec.snap_rule == "tail"


def _make_stream(classes: list[str], letters: list[tuple[str, int, dict[str, float]]]) -> np.ndarray:
    c2i = {c: i for i, c in enumerate(classes)}
    rows = []
    for _target, n_frames, dist in letters:
        vec = np.full(len(classes), 0.01, dtype=np.float32)
        for lbl, prob in dist.items():
            vec[c2i[lbl]] = prob
        vec /= vec.sum()
        for _ in range(n_frames):
            rows.append(vec.copy())
    return np.stack(rows)


def test_name_spotter_confused_tarun_and_rejections() -> None:
    """NameSpotter handles confused T/S/N for TARUN, rejects SANKET, and handles edge cases."""
    classes = ["T", "A", "R", "U", "N", "S", "K", "E", "8", "IDLE"]
    spotter = NameSpotter(
        class_names=classes,
        known_names=("TARUN", "SANKET"),
        min_frames_per_letter=3,
    )

    # TARUN stream where T, S, and N are confused at ~0.3 each on T and N frames.
    tarun_stream = _make_stream(
        classes,
        [
            ("T", 6, {"T": 0.3, "S": 0.3, "N": 0.3}),
            ("A", 6, {"A": 0.85}),
            ("R", 6, {"R": 0.85}),
            ("U", 6, {"U": 0.85}),
            ("N", 6, {"N": 0.3, "T": 0.3, "S": 0.3}),
        ],
    )
    res_t = spotter.spot(tarun_stream)
    assert res_t["accepted"] == "TARUN"
    assert res_t["margin_runner_up"] > 0.25

    # SANKET stream must NOT pick TARUN.
    sanket_stream = _make_stream(
        classes,
        [
            ("S", 6, {"S": 0.85}),
            ("A", 6, {"A": 0.85}),
            ("N", 6, {"N": 0.85}),
            ("K", 6, {"K": 0.85}),
            ("E", 6, {"E": 0.85}),
            ("T", 6, {"T": 0.85}),
        ],
    )
    res_s = spotter.spot(sanket_stream)
    assert res_s["accepted"] == "SANKET"

    # Empty and very short streams return None.
    assert spotter.spot([])["accepted"] is None
    assert spotter.spot(np.ones((4, len(classes)), dtype=np.float32) / len(classes))["accepted"] is None

    # One-class vector does not crash.
    one_class_spotter = NameSpotter(class_names=["A"], known_names=("A", "TARUN"), min_frames_per_letter=2)
    res_one = one_class_spotter.spot(np.ones((5, 1), dtype=np.float32))
    assert res_one["n_frames"] == 5


def test_guided_eval_metrics_and_live_log_analysis() -> None:
    """Computes accurate per-letter eval metrics, confusion matrix, and log stats."""
    sched = build_balanced_schedule(["A", "B"], repeats=3, seed=7)
    assert len(sched) == 6
    assert sched.count("A") == 3 and sched.count("B") == 3

    records = [
        {"trial_id": 1, "target": "A", "hand_present": 1, "pred": "A", "confidence": 0.9, "accepted": ""},
        {"trial_id": 1, "target": "A", "hand_present": 1, "pred": "A", "confidence": 0.9, "accepted": "A"},
        {"trial_id": 2, "target": "S", "hand_present": 1, "pred": "T", "confidence": 0.8, "accepted": "T"},
        {"trial_id": 2, "target": "S", "hand_present": 0, "pred": "", "confidence": 0.0, "accepted": ""},
    ]
    metrics = compute_eval_metrics(records)
    per = metrics["per_letter"].set_index("target")
    assert per.loc["A", "hand_frac"] == 1.0
    assert per.loc["A", "frame_acc"] == 1.0
    assert per.loc["A", "accepted_target_rate"] == 1.0
    assert per.loc["A", "accepted_wrong_rate"] == 0.0
    assert per.loc["S", "hand_frac"] == 0.5
    assert per.loc["S", "frame_acc"] == 0.0
    assert per.loc["S", "accepted_wrong_rate"] == 1.0
    assert metrics["top_confusions"] == [{"true": "S", "pred": "T", "count": 1}]

    log_df = pd.DataFrame(
        {
            "time": [10.0, 10.1, 10.2, 10.3, 10.4],
            "label": ["A", "A", "T", "", "T"],
            "confidence": [0.9, 0.95, 0.8, 0.0, 0.85],
            "hand_present": [1, 1, 1, 0, 1],
            "accepted": ["", "A", "", "", "T"],
        }
    )
    stats = analyze_live_log_df(log_df)
    assert stats["rows"] == 5
    assert abs(stats["hand_frac"] - 0.8) < 1e-6
    assert abs(stats["fps_estimate"] - 10.0) < 1e-4
    assert stats["label_counts"] == {"A": 2, "T": 2}
    assert [e["letter"] for e in stats["accepted_events"]] == ["A", "T"]
