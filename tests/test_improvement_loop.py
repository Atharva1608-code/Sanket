"""Offline tests for timestamp helper, trial bootstrap CI, locked tests, and hard repeats."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sanket.alphabet import next_timestamp_ms
from sanket.letters import (
    append_locked_session,
    check_no_locked_in_training,
    load_locked_test_names,
    repeat_samples,
)
from sanket.live_eval import bootstrap_trial_ci, compute_eval_metrics


def test_eval_and_training_modules_do_not_import_mediapipe_or_cv2() -> None:
    """Pure evaluation and training modules import neither mediapipe nor cv2."""
    code = (
        "import sys; "
        "import sanket.live_eval, sanket.letters, sanket.decoder; "
        "assert 'mediapipe' not in sys.modules; "
        "assert 'cv2' not in sys.modules; "
        "print('OK')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "OK"


def test_next_timestamp_ms_strictly_monotonic() -> None:
    """Ensures strictly increasing integer milliseconds for MediaPipe VIDEO mode."""
    t1 = next_timestamp_ms(None, 10.0)
    assert isinstance(t1, int) and t1 == 10000
    assert next_timestamp_ms(t1, 10.0) == 10001
    assert next_timestamp_ms(10005, 9.5) == 10006
    assert next_timestamp_ms(10005, 10.050) == 10050


def test_bootstrap_trial_ci_and_conf_correct_vs_wrong() -> None:
    """Bootstrap CI resamples trials deterministically and computes T/S confidence split."""
    m, lo, hi = bootstrap_trial_ci([0.5, 0.8, 1.0], n_boot=500, ci=0.95, seed=0)
    assert abs(m - (2.3 / 3.0)) < 1e-6
    assert 0.5 <= lo <= m <= hi <= 1.0

    # Single-trial and empty edge cases
    assert bootstrap_trial_ci([0.7]) == (0.7, 0.7, 0.7)
    empty_m, empty_lo, empty_hi = bootstrap_trial_ci([])
    assert np.isnan(empty_m) and np.isnan(empty_lo) and np.isnan(empty_hi)

    records = [
        {"trial_id": 1, "target": "T", "hand_present": 1, "pred": "T", "confidence": 0.9, "accepted": "T"},
        {"trial_id": 1, "target": "T", "hand_present": 1, "pred": "S", "confidence": 0.6, "accepted": ""},
        {"trial_id": 2, "target": "T", "hand_present": 1, "pred": "T", "confidence": 0.8, "accepted": ""},
        {"trial_id": 3, "target": "S", "hand_present": 1, "pred": "S", "confidence": 0.95, "accepted": "S"},
        {"trial_id": 3, "target": "S", "hand_present": 1, "pred": "T", "confidence": 0.75, "accepted": ""},
    ]
    metrics = compute_eval_metrics(records, n_boot=200, seed=0)
    per = metrics["per_letter"].set_index("target")
    assert per.loc["T", "accepted_k_of_n"] == "1/2"
    assert per.loc["S", "accepted_k_of_n"] == "1/1"
    cw = metrics["conf_correct_vs_wrong"]
    assert abs(cw["T"]["mean_conf_correct"] - 0.85) < 1e-6
    assert abs(cw["T"]["mean_conf_wrong"] - 0.60) < 1e-6
    assert abs(cw["S"]["mean_conf_correct"] - 0.95) < 1e-6
    assert abs(cw["S"]["mean_conf_wrong"] - 0.75) < 1e-6


def test_locked_session_list_and_training_guard(tmp_path: Path) -> None:
    """Locked sessions append without duplicates and block training when forced."""
    locked_file = tmp_path / "locked_test.txt"
    locked_file.write_text("# comment line\n", encoding="utf-8")

    assert append_locked_session("data/own_letters/ATHARVA_LOCKED.npz", path=locked_file) == "ATHARVA_LOCKED.npz"
    assert load_locked_test_names(locked_file) == ["ATHARVA_LOCKED.npz"]

    with pytest.raises(ValueError, match="already locked"):
        append_locked_session("ATHARVA_LOCKED.npz", path=locked_file)

    ok_paths = [tmp_path / "OTHER.npz"]
    check_no_locked_in_training(ok_paths, load_locked_test_names(locked_file))

    bad_paths = [tmp_path / "OTHER.npz", tmp_path / "ATHARVA_LOCKED.npz"]
    with pytest.raises(ValueError, match="Locked test session"):
        check_no_locked_in_training(bad_paths, load_locked_test_names(locked_file))


def test_hard_example_repetition_count() -> None:
    """repeat_samples tiles X and y exactly R times."""
    X = np.arange(3 * 63, dtype=np.float32).reshape(3, 63)
    y = np.array([0, 1, 2], dtype=np.int64)
    Xr, yr = repeat_samples(X, y, repeat=2)
    assert Xr.shape == (6, 63)
    assert yr.tolist() == [0, 1, 2, 0, 1, 2]
    np.testing.assert_array_equal(Xr[:3], X)
    np.testing.assert_array_equal(Xr[3:], X)
