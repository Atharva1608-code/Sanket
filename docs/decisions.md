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
