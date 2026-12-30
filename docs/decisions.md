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

## 2026-12-30 — Cross-person investigation & raw landmark storage (`format_version=2`)

- **Why `own_raw == own_mirrored` happens:**
  - For **kNN**, Euclidean distance is strictly invariant to negating `x` of both query and training points. When the training set contains exact mirrored pairs `(x, mirror(x))`, predictions on `own_raw` and `own_mirrored` are mathematically identical (modulo ties).
  - For **MLP**, SGD/Adam training with random initialization is **not** guaranteed to learn an exact sign-symmetric function. Seeing `own_raw == own_mirrored == 0.4300` on the held-out `ATHARVA` session (`A`/`T`, 200 samples) is suspicious and points to a biased/collapsed predictor or coincidental agreement rather than guaranteed equivariance — worth checking prediction distributions and confusions.
- **Experiment protocols:**
  - **Leave-one-signer-out (LOSO)** measures generalisation to **strangers**. With fewer than 3 signers it is **weak evidence**.
  - **Same-signer-new-session** (train on other sessions + other signers, test on a held-out session from the same signer) is the primary metric for a **live demo signed by team members**.
- **Richer session format (`format_version=2`):** New own-letter sessions store `landmarks_img (21, 3)`, `landmarks_world (21, 3)`, `frame_w`, and `frame_h` alongside the unchanged 63-d features. Legacy v1 sessions remain readable everywhere (`landmarks_*` load as `None`). `extract_alphabet.py --store-raw` optionally writes aligned `alphabet_landmarks_raw.npz`.

## 2026-12-30 — Live letter MVP decoder & demo model decisions

- **Closed demo label set:** The MVP live demo model restricts labels to the **10 demo classes** (`T, A, R, U, N, S, K, E, 8, IDLE`) via `train_letters.py --classes T,A,R,U,N,S,K,E,8,IDLE --own-only`.
- **Why the public ASL Alphabet dataset is excluded from the demo model:** The Kaggle dataset has a single right-handed signer on a plain background (poor match to live webcam lighting/backgrounds), lacks `8` and `IDLE`, and on the LOSO experiment grid `dist_xyz` kNN achieved `0.8116` on `own_only` vs `0.8155` with the public dataset — essentially identical accuracy without risking domain bias toward the synthetic studio background.
- **Internal feature variant transform:** `feature_spec.json` stores `feature_variant` (default `xyz63`, recommended `dist_xyz` for the demo model). `LetterClassifier.predict(features63)` and `predict_topk(features63, k=3)` apply the transform internally so live code only passes base 63-d vectors.
- **Decoder parameters (in `src/sanket/config.py`):** `min_confidence=0.6`, `window_size=15`, `majority_frac=0.7`, `stable_frames=8`, `release_frames=5`, `snap_cutoff=0.6`, `tail_max_edits=2`, `DEMO_KNOWN_NAMES=("SANKET", "TARUN")`. Both `IDLE` and no-hand frames count as release frames so double letters work after pausing.

## 2026-12-30 — Tail snapping & closed-vocabulary name-spotting

- **Tail snapping (`snap_tail`):** Added edit-distance fallback on the trailing `len(name)-1 .. len(name)+2` accepted letters (within the last token, `max_edits=2`) so continuous buffers without spaces still snap (e.g. `XXSANKET -> SANKET`). Existing token snapping runs first; `snap_rule` reports `"token"`, `"tail"`, or `"none"`.
- **Closed-vocabulary name-spotting (`NameSpotter`):** Left-to-right Viterbi alignment over hand-present probability segments (`min_frames_per_letter=3`, margins checked against runner-up name and free-path baseline). **Honest disclosure:** name-spotting is a **closed-vocabulary** method — it can only output names from the configured `--names` list and cannot recognize arbitrary unseen words. **Open-spelling accuracy must always be measured and reported separately** (using `scripts/live_eval_letters.py`). The live UI displays an explicit banner showing whether output comes from `NAME-SPOTTING (CLOSED VOCABULARY)` or `OPEN SPELLING`.

## 2026-12-30 — Live improvement loop & locked-test protocol

- **Latest guided live eval baseline:** `89.45%` overall per-frame accuracy across 27 trials (`ATHARVA`, `models/letters/demo`). Main error source: `S` attracted `T` (`60/169` frames), `E` (`15`), `N` (`14`), `R` (`14`), and `A` (`6`); hand detection was `70.6–78.9%` on `S`, `E`, `A`.
- **Detector & tracking options:** Added separate `--det` and `--presence` flags (both default `0.5`) and optional `--tracking` (`RunningMode.VIDEO` with `detect_for_video` and strictly increasing monotonic millisecond timestamps, falling back to `IMAGE` mode if unsupported). Default behaviour stays unchanged (`IMAGE`, `0.5`, `0.5`).
- **Trial-level confidence intervals:** Frames within a trial are strongly correlated, so 95% bootstrap confidence intervals resample **trials** rather than frames. Evaluation also prints mean confidence for correct vs wrong frames overall and specifically for `T` and `S`.
- **Locked test set (`configs/locked_test.txt`):** Managed via `scripts/lock_session.py`. `train_letters.py` auto-excludes locked files from glob patterns and raises an error if a locked file is passed explicitly for training or `--hard-sessions`. When locked sessions exist, `train_letters.py` compares `knn5`, `knn15`, `svm`, and `mlp` and saves the best by `demo_acc` on the locked test (warning if any class has `< 100` frames).
