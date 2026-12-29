# Decisions Log

## 2026-12-29 — Extraction refactor verification tolerance (`verify_clips.py`)

- **Context:** Re-extracted 3 stored ASL Citizen clips (`MY`, `WE`, `FOREVER`) using the refactored `sanket` pipeline and compared against the legacy `.npz` arrays.
- **Result:** Shapes matched on all 3 clips; hand-presence flags (`144:146`) matched exactly (`0/64` mismatches each); maximum absolute differences were `5e-4` to `8e-4` (under `1e-3`, mean `4e-6` to `2.5e-5`) in shoulder-width units.
- **Decision:** Because the stored dataset came from a different run/hardware (Colab vs laptop), small floating-point differences under `1e-3` are expected numerical noise rather than a pipeline bug. Set the default `--atol` / PASS threshold in `scripts/verify_clips.py` to `2e-3`, requiring equal shapes, identical hand flags (`144:146`), and `max_abs_diff < atol`.

## 2026-12-29 — ASL Alphabet extraction & handedness decisions

- **Detection result:** On the 300-per-class extraction (`A`–`Z`, 7,800 images, `det=0.5`), MediaPipe detected hands in **5,999 / 7,800 (76.9%)** images. Weakest classes: **N (45%)**, **M (53%)**, **C (64%)**.
- **Handedness:** MediaPipe labels were **95% Right**. Handedness labels are **not** used as a model feature.
- **Canonicalisation plan:** Do **not** mirror/canonicalise inputs using handedness labels. Instead, apply **mirror augmentation** (flip `x` after wrist-centring) at training time so the classifier handles both left and right hands cleanly.
- **Live camera orientation:** Process live webcam frames in **raw camera orientation**; mirror **only** the displayed preview for the user.

## 2026-12-29 — Single-hand letter classifier decisions

- **Union label set:** Final classifier uses **28 classes** — `A`–`Z` (from Kaggle ASL Alphabet) plus `8` and `IDLE` (from own webcam sessions). Built deterministically from the union of class names and saved in `labels.json`.
- **Mirror augmentation:** Training sets only are augmented by flipping `x` (`0, 3, 6, ...`) after wrist-centring and scaling. Every test set is evaluated both raw and mirrored.
- **`--own-repeat`:** Own webcam training samples are repeated `R` times (default `3`) when combined with the public dataset so they carry more weight for the target webcam domain.
- **Optimistic test-set caveat:** Both the public dataset 80/20 stratified split (single signer, plain background, near-duplicate images) and the fallback own-data 70/30 time split (same session, lighting, and signer) produce **optimistic** accuracy numbers. Use `--own-test` pointing to a separate session/signer for realistic evaluation.
