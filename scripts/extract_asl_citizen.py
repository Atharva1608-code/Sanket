"""Extract ASL Citizen landmark sequences into Sanket's dataset layout.

Reproduces the legacy notebook pipeline (`legacy/Parsing_ASL_citizen.ipynb`)
using the reusable `sanket` modules, with `det`/`pres` thresholds properly
wired into MediaPipe landmarker options and recorded in `feature_spec.json`.
"""

import argparse
import os
import shutil
import tempfile
import time
from pathlib import Path

import pandas as pd

from sanket.asl_citizen import (
    attach_zip_members,
    build_vocab_report,
    extract_metadata_csvs,
    fetch_video,
    load_metadata,
    map_vocabulary,
    open_zip,
    print_vocab_report,
)
from sanket.config import (
    DEFAULT_DET_CONFIDENCE,
    DEFAULT_PRES_CONFIDENCE,
    DEFAULT_VOCAB_PATH,
    MP_MODELS_DIR,
    SANKET_DATA_DIR,
    load_vocab_config,
)
from sanket.dataset import clip_path, consolidate, save_clip
from sanket.features import make_landmarkers, video_to_sequence


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Extract ASL Citizen word landmarks into sanket_words.npz."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=SANKET_DATA_DIR,
        help="Output dataset directory (default: data/sanket_data).",
    )
    parser.add_argument(
        "--max-per-word",
        type=int,
        default=None,
        help="Optional cap on videos per word (seeded random sample).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print vocabulary report and zip size estimate without extracting videos.",
    )
    parser.add_argument(
        "--det",
        type=float,
        default=DEFAULT_DET_CONFIDENCE,
        help="MediaPipe min detection confidence for hands and pose (default: 0.5).",
    )
    parser.add_argument(
        "--pres",
        type=float,
        default=DEFAULT_PRES_CONFIDENCE,
        help="MediaPipe min presence confidence for hands and pose (default: 0.5).",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=DEFAULT_VOCAB_PATH,
        help="Path to vocabulary YAML (default: configs/vocab.yaml).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=MP_MODELS_DIR,
        help="Directory containing MediaPipe .task files (default: mp_models).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the ASL Citizen extraction pipeline."""
    args = parse_args(argv)
    t0 = time.time()

    out_dir: Path = args.out
    meta_dir = out_dir / "meta"
    tmp_dir = Path(tempfile.gettempdir()) / "asl_tmp"
    for directory in (out_dir / "clips", meta_dir, tmp_dir):
        directory.mkdir(parents=True, exist_ok=True)

    vocab_cfg = load_vocab_config(args.vocab)
    vocab = {str(w): [str(g) for g in gs] for w, gs in vocab_cfg["vocab"].items()}
    search_hints = vocab_cfg.get("search_hints", {})

    z = open_zip()
    try:
        names = z.namelist()
        sizes = {info.filename: info.file_size for info in z.infolist()}
        extract_metadata_csvs(z, meta_dir)
        df = load_metadata(meta_dir)
        df, _gloss_col, vid_col, signer_col = map_vocabulary(df, vocab)
        print("Columns:", list(df.columns), "| total videos:", len(df))

        sub = df.dropna(subset=["word"]).copy()
        if args.max_per_word is not None:
            sub = (
                sub.sample(frac=1, random_state=0)
                .groupby("word")
                .head(args.max_per_word)
            )

        report, messages = build_vocab_report(
            df,
            sub,
            vocab,
            vid_col=vid_col,
            signer_col=signer_col,
            search_hints=search_hints,
        )
        print_vocab_report(report, messages)

        sub, missing_count = attach_zip_members(sub, names, vid_col=vid_col)
        print(f"\nVideos not found in the zip: {missing_count}")
        total_mb = sum(sizes.get(m, 0) for m in sub["member"]) / 1e6
        print(f"To process: {len(sub)} videos, about {total_mb:.0f} MB")

        if args.dry_run or sub.empty:
            return 0

        mp, hands, pose = make_landmarkers(
            det=args.det,
            pres=args.pres,
            model_dir=args.model_dir,
        )
        failed: list[tuple[str, str]] = []
        done = 0
        skipped = 0
        rows = sub.to_dict("records")
        try:
            for idx, row in enumerate(rows, 1):
                stem = Path(row["member"]).stem
                out = clip_path(out_dir, row["word"], stem)
                if out.exists():  # resume support
                    skipped += 1
                    continue
                try:
                    path, z = fetch_video(z, row["member"], tmp_dir=tmp_dir)
                    if path is None:
                        raise IOError("download failed after retries")
                    seq = video_to_sequence(path, mp, hands, pose)
                    os.remove(path)
                    if seq is None:
                        raise ValueError("no frames decoded")
                    save_clip(
                        out_dir,
                        seq,
                        word=row["word"],
                        gloss=row["_g"],
                        signer=str(row[signer_col]),
                        split=row["split"],
                        video=stem,
                    )
                    done += 1
                except Exception as exc:
                    failed.append((row["member"], repr(exc)))
                if idx % 10 == 0 or idx == len(rows):
                    elapsed_min = (time.time() - t0) / 60.0
                    print(
                        f"{idx}/{len(rows)} done={done} skipped={skipped} "
                        f"failed={len(failed)} elapsed={elapsed_min:.1f} min"
                    )
        finally:
            hands.close()
            pose.close()

        if failed:
            pd.DataFrame(failed, columns=["member", "error"]).to_csv(
                out_dir / "failed.csv", index=False
            )
            print(f"{len(failed)} videos failed, see {out_dir / 'failed.csv'}")

        consolidate(
            out_dir,
            mp_version=mp.__version__,
            det_confidence=args.det,
            pres_confidence=args.pres,
            vocab=vocab,
        )
        shutil.rmtree(tmp_dir, ignore_errors=True)
        size_mb = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / 1e6
        print(f"\nTotal size of {out_dir}: {size_mb:.0f} MB | time: {(time.time() - t0) / 60:.1f} min")
    finally:
        try:
            z.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
