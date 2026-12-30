"""Pure streaming decoder, tail/token snapping, and closed-vocabulary NameSpotter.

Free of OpenCV and MediaPipe imports so all logic can be unit-tested cleanly.
"""

import difflib
import math
from collections import deque
from collections.abc import Sequence
from typing import Any

import numpy as np

from sanket.config import (
    DECODER_MAJORITY_FRAC,
    DECODER_MIN_CONFIDENCE,
    DECODER_RELEASE_FRAMES,
    DECODER_SNAP_CUTOFF,
    DECODER_STABLE_FRAMES,
    DECODER_TAIL_MAX_EDITS,
    DECODER_WINDOW_SIZE,
    DEMO_KNOWN_NAMES,
    SPOTTER_EPS,
    SPOTTER_MIN_FRAMES_PER_LETTER,
    SPOTTER_MIN_MARGIN_BASELINE,
    SPOTTER_MIN_MARGIN_RUNNER_UP,
)


def levenshtein_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, ch_b in enumerate(b, 1):
            cost = 0 if ch_a == ch_b else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def snap_tail(
    text: str,
    known_names: Sequence[str],
    *,
    max_edits: int = DECODER_TAIL_MAX_EDITS,
) -> tuple[str, str | None]:
    """Snap the trailing letters of `text` to a known name if edit distance <= `max_edits`.

    Checks tail lengths `len(name) - 1 .. len(name) + 2` (within the last
    space-delimited token). Prefers the longest matching tail when multiple
    lengths qualify so stray prefix letters like `XXSANKET` collapse to `SANKET`.
    Returns `(new_text, matched_name_or_None)`.
    """
    if not text or not known_names:
        return text, None

    # Operate within the trailing non-space token so earlier words stay intact.
    if " " in text:
        prefix, tail_token = text.rsplit(" ", 1)
        prefix = prefix + " "
    else:
        prefix, tail_token = "", text

    if not tail_token:
        return text, None

    upper_token = tail_token.upper()
    best: tuple[int, int, int, str, int] | None = None  # (key_len_desc, -dist, ...)
    for raw_name in known_names:
        name = str(raw_name).upper()
        n = len(name)
        lo = max(1, n - 1)
        hi = min(len(upper_token), n + 2)
        if lo > hi:
            continue
        for tail_len in range(hi, lo - 1, -1):
            cand = upper_token[-tail_len:]
            dist = levenshtein_distance(cand, name)
            if dist <= max_edits:
                # Prefer absorbing more of the trailing noise (larger tail_len),
                # then smaller edit distance, then longer name.
                rank = (tail_len, -dist, n)
                if best is None or rank > (best[0], best[1], best[2]):
                    best = (tail_len, -dist, n, name, tail_len)
                break

    if best is None:
        return text, None

    matched_name = best[3]
    matched_len = best[4]
    replaced = prefix + tail_token[:-matched_len] + matched_name
    return replaced, matched_name


class LetterDecoder:
    """Debounces per-frame letter predictions into a stable text buffer."""

    def __init__(
        self,
        *,
        min_confidence: float = DECODER_MIN_CONFIDENCE,
        window_size: int = DECODER_WINDOW_SIZE,
        majority_frac: float = DECODER_MAJORITY_FRAC,
        stable_frames: int = DECODER_STABLE_FRAMES,
        release_frames: int = DECODER_RELEASE_FRAMES,
        known_names: Sequence[str] = DEMO_KNOWN_NAMES,
        snap_cutoff: float = DECODER_SNAP_CUTOFF,
        tail_max_edits: int = DECODER_TAIL_MAX_EDITS,
        idle_label: str = "IDLE",
        snap_enabled: bool = True,
    ) -> None:
        self.min_confidence = float(min_confidence)
        self.window_size = int(window_size)
        self.majority_frac = float(majority_frac)
        self.stable_frames = int(stable_frames)
        self.release_frames = int(release_frames)
        self.known_names: tuple[str, ...] = tuple(str(n).upper() for n in known_names)
        self.snap_cutoff = float(snap_cutoff)
        self.tail_max_edits = int(tail_max_edits)
        self.idle_label = str(idle_label)
        self.snap_enabled = bool(snap_enabled)

        self.history: deque[str | None] = deque(maxlen=self.window_size)
        self._buffer: list[str] = []
        self._candidate_label: str | None = None
        self._streak: int = 0
        self._release_count: int = 0
        self._last_accepted: str | None = None
        self._last_snap_rule: str = "none"

    @property
    def raw_text(self) -> str:
        """Unmodified accepted text buffer."""
        return "".join(self._buffer)

    def _compute_snap(self) -> tuple[str, str]:
        """Return `(snapped_text, rule)` where rule is `'none'`, `'token'`, or `'tail'`."""
        raw = self.raw_text
        if not self.snap_enabled or not self.known_names or not raw:
            return raw, "none"

        # 1. Token snapping (difflib close match per space-separated token)
        parts = raw.split(" ")
        snapped_parts: list[str] = []
        token_changed = False
        for token in parts:
            if not token:
                snapped_parts.append("")
                continue
            matches = difflib.get_close_matches(
                token.upper(),
                self.known_names,
                n=1,
                cutoff=self.snap_cutoff,
            )
            if matches:
                snapped_parts.append(matches[0])
                token_changed = True
            else:
                snapped_parts.append(token)

        if token_changed:
            return " ".join(snapped_parts), "token"

        # 2. Fallback: tail snapping for continuous noisy buffers (no spaces)
        tail_text, matched = snap_tail(raw, self.known_names, max_edits=self.tail_max_edits)
        if matched is not None:
            return tail_text, "tail"
        return raw, "none"

    @property
    def snapped_text(self) -> str:
        """Text buffer snapped via token matching or tail edit-distance fallback."""
        text, rule = self._compute_snap()
        self._last_snap_rule = rule
        return text

    @property
    def snap_rule(self) -> str:
        """Rule that fired for the latest snapping (`'none'`, `'token'`, or `'tail'`)."""
        _text, rule = self._compute_snap()
        self._last_snap_rule = rule
        return rule

    @property
    def candidate_label(self) -> str | None:
        """Currently tracked stable candidate label, if any."""
        return self._candidate_label

    @property
    def progress(self) -> float:
        """Acceptance progress in `[0.0, 1.0]` for the live HUD bar."""
        label = self._candidate_label
        if label is None or label == self._last_accepted or not self.history:
            return 0.0
        streak_prog = self._streak / max(1, self.stable_frames)
        maj = sum(1 for item in self.history if item == label) / len(self.history)
        maj_prog = maj / max(1e-6, self.majority_frac)
        return float(max(0.0, min(1.0, min(streak_prog, maj_prog))))

    def update(
        self,
        label: str | None,
        confidence: float,
        hand_present: bool,
    ) -> str | None:
        """Process one frame prediction and return the newly accepted letter or `None`."""
        is_release = (not hand_present) or (label is None) or (label == self.idle_label)
        if is_release:
            self.history.append(None)
            self._candidate_label = None
            self._streak = 0
            self._release_count += 1
            if self._release_count >= self.release_frames:
                self._last_accepted = None
            return None

        self._release_count = 0

        if confidence < self.min_confidence:
            self.history.append(None)
            self._candidate_label = None
            self._streak = 0
            return None

        self.history.append(label)
        if label == self._candidate_label:
            self._streak += 1
        else:
            self._candidate_label = label
            self._streak = 1

        if label == self._last_accepted:
            return None

        maj = sum(1 for item in self.history if item == label) / len(self.history)
        if maj >= self.majority_frac and self._streak >= self.stable_frames:
            self._buffer.append(str(label))
            self._last_accepted = label
            return str(label)
        return None

    def backspace(self) -> None:
        """Delete the last character from the text buffer."""
        if self._buffer:
            self._buffer.pop()

    def clear(self) -> None:
        """Clear the text buffer and reset decoder state."""
        self._buffer.clear()
        self.history.clear()
        self._candidate_label = None
        self._streak = 0
        self._release_count = 0
        self._last_accepted = None
        self._last_snap_rule = "none"

    def add_space(self) -> None:
        """Append a space to the text buffer and allow repeating the previous letter."""
        self._buffer.append(" ")
        self._last_accepted = None

    def toggle_snap(self) -> bool:
        """Toggle name snapping and return the new state."""
        self.snap_enabled = not self.snap_enabled
        return self.snap_enabled


class NameSpotter:
    """Closed-vocabulary left-to-right Viterbi spotter over per-frame probabilities."""

    def __init__(
        self,
        class_names: Sequence[str],
        known_names: Sequence[str] = DEMO_KNOWN_NAMES,
        *,
        min_frames_per_letter: int = SPOTTER_MIN_FRAMES_PER_LETTER,
        min_margin_runner_up: float = SPOTTER_MIN_MARGIN_RUNNER_UP,
        min_margin_baseline: float = SPOTTER_MIN_MARGIN_BASELINE,
        eps: float = SPOTTER_EPS,
    ) -> None:
        self.class_names: tuple[str, ...] = tuple(str(c) for c in class_names)
        self.class_to_idx: dict[str, int] = {name: i for i, name in enumerate(self.class_names)}
        self.known_names: tuple[str, ...] = tuple(str(n).upper() for n in known_names)
        self.min_frames_per_letter = max(1, int(min_frames_per_letter))
        self.min_margin_runner_up = float(min_margin_runner_up)
        self.min_margin_baseline = float(min_margin_baseline)
        self.eps = float(eps)

    def _emission_log_probs(self, probs: np.ndarray, ch: str) -> np.ndarray:
        idx = self.class_to_idx.get(ch)
        if idx is None or idx >= probs.shape[1]:
            return np.full(probs.shape[0], math.log(self.eps), dtype=np.float64)
        p = np.clip(probs[:, idx].astype(np.float64), self.eps, 1.0)
        return np.log(p)

    def score_name(self, probs: np.ndarray, name: str) -> float:
        """Compute mean per-frame log-probability of the optimal left-to-right alignment."""
        name = name.upper()
        n_frames = int(probs.shape[0])
        m = self.min_frames_per_letter
        n_letters = len(name)
        if n_letters == 0 or n_frames < n_letters * m:
            return float("-inf")

        # Sub-state encoding: state k = letter_idx * m + sub_idx (0..m-1).
        # Transitions:
        #   if sub_idx < m - 1: k -> k + 1 (enforce min duration m)
        #   if sub_idx == m - 1: k -> k (self-loop) or k -> k + 1 (next letter)
        n_states = n_letters * m
        emit = np.empty((n_states, n_frames), dtype=np.float64)
        for li, ch in enumerate(name):
            lp = self._emission_log_probs(probs, ch)
            emit[li * m : (li + 1) * m, :] = lp

        neg_inf = float("-inf")
        dp = np.full(n_states, neg_inf, dtype=np.float64)
        dp[0] = emit[0, 0]

        can_self_loop = np.array([(k % m) == (m - 1) for k in range(n_states)], dtype=bool)
        for t in range(1, n_frames):
            new_dp = np.full(n_states, neg_inf, dtype=np.float64)
            # Self-loop only on the last sub-state of each letter
            new_dp[can_self_loop] = dp[can_self_loop]
            # Advance from state k - 1 -> k
            adv = dp[:-1]
            new_dp[1:] = np.maximum(new_dp[1:], adv)
            dp = new_dp + emit[:, t]

        final_score = float(dp[-1])
        return final_score / n_frames if math.isfinite(final_score) else float("-inf")

    def free_path_baseline(self, probs: np.ndarray) -> float:
        """Mean log-probability of picking the highest-probability class at each frame."""
        if probs.size == 0:
            return float("-inf")
        best_p = np.clip(probs.max(axis=1).astype(np.float64), self.eps, 1.0)
        return float(np.log(best_p).mean())

    def spot(self, probs_seq: Sequence[np.ndarray] | np.ndarray) -> dict[str, Any]:
        """Score all known names on a hand-present probability segment."""
        arr = np.asarray(probs_seq, dtype=np.float32)
        if arr.size == 0:
            return {
                "accepted": None,
                "best_name": None,
                "best_score": float("-inf"),
                "second_name": None,
                "second_score": float("-inf"),
                "baseline": float("-inf"),
                "margin_runner_up": 0.0,
                "margin_baseline": 0.0,
                "scores": {},
                "n_frames": 0,
            }
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        n_frames = int(arr.shape[0])
        baseline = self.free_path_baseline(arr)
        scores = {name: self.score_name(arr, name) for name in self.known_names}
        if not scores:
            return {
                "accepted": None,
                "best_name": None,
                "best_score": float("-inf"),
                "second_name": None,
                "second_score": float("-inf"),
                "baseline": baseline,
                "margin_runner_up": 0.0,
                "margin_baseline": 0.0,
                "scores": {},
                "n_frames": n_frames,
            }

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best_name, best_score = ranked[0]
        if len(ranked) > 1:
            second_name, second_score = ranked[1]
            margin_runner_up = (
                best_score - second_score
                if math.isfinite(best_score) and math.isfinite(second_score)
                else (float("inf") if math.isfinite(best_score) else 0.0)
            )
        else:
            second_name, second_score = None, float("-inf")
            margin_runner_up = float("inf") if math.isfinite(best_score) else 0.0

        margin_baseline = (
            best_score - baseline
            if math.isfinite(best_score) and math.isfinite(baseline)
            else float("-inf")
        )
        accepted = (
            best_name
            if (
                math.isfinite(best_score)
                and margin_runner_up >= self.min_margin_runner_up
                and margin_baseline >= self.min_margin_baseline
            )
            else None
        )
        return {
            "accepted": accepted,
            "best_name": best_name if math.isfinite(best_score) else None,
            "best_score": float(best_score),
            "second_name": second_name,
            "second_score": float(second_score),
            "baseline": float(baseline),
            "margin_runner_up": float(margin_runner_up),
            "margin_baseline": float(margin_baseline),
            "scores": {k: float(v) for k, v in scores.items()},
            "n_frames": n_frames,
        }
