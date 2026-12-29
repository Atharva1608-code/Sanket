"""ASL Citizen remote zip access, metadata loading, and vocabulary mapping."""

import logging
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from sanket.config import ASL_CITIZEN_URL, MIN_VIDEOS_WARN

logger = logging.getLogger(__name__)

SPLITS: tuple[str, ...] = ("train", "val", "test")
VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".mov", ".avi", ".webm", ".mkv")


def open_zip(url: str = ASL_CITIZEN_URL) -> Any:
    """Open the remote ASL Citizen zip using absolute HTTP range requests."""
    from remotezip import RemoteZip

    # Suffix ranges are rejected by this server, so use absolute ranges.
    return RemoteZip(url, support_suffix_range=False)


def find_col(df: pd.DataFrame, *keys: str) -> str:
    """Return the first column name containing any of `keys` (case-insensitive)."""
    for col in df.columns:
        lower = col.lower()
        if any(k in lower for k in keys):
            return col
    raise KeyError(f"No column matching {keys}; columns are {list(df.columns)}")


def extract_metadata_csvs(
    z: Any,
    meta_dir: Path,
    splits: Sequence[str] = SPLITS,
) -> list[Path]:
    """Extract ASL Citizen split CSVs from an open RemoteZip into `meta_dir`."""
    meta_dir = Path(meta_dir)
    meta_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    for split in splits:
        member = f"ASL_Citizen/splits/{split}.csv"
        out_path = Path(z.extract(member, meta_dir))
        extracted.append(out_path)
    return extracted


def load_metadata(
    meta_dir: Path,
    splits: Sequence[str] = SPLITS,
) -> pd.DataFrame:
    """Load and concatenate split CSVs from `meta_dir/ASL_Citizen/splits/`."""
    splits_dir = Path(meta_dir) / "ASL_Citizen" / "splits"
    frames = [
        pd.read_csv(splits_dir / f"{split}.csv").assign(split=split)
        for split in splits
    ]
    return pd.concat(frames, ignore_index=True)


def map_vocabulary(
    df: pd.DataFrame,
    vocab: Mapping[str, Sequence[str]],
) -> tuple[pd.DataFrame, str, str, str]:
    """Map dataset glosses to target words using `vocab`.

    Returns `(mapped_df, gloss_col, vid_col, signer_col)` with `_g` and `word`
    columns added.
    """
    gloss_col = find_col(df, "gloss")
    vid_col = find_col(df, "video")
    signer_col = find_col(df, "particip", "signer")

    mapped = df.copy()
    mapped["_g"] = mapped[gloss_col].astype(str).str.lower().str.strip()
    alias2word = {
        str(alias).lower().strip(): str(word)
        for word, aliases in vocab.items()
        for alias in aliases
    }
    mapped["word"] = mapped["_g"].map(alias2word)
    return mapped, gloss_col, vid_col, signer_col


def build_vocab_report(
    df: pd.DataFrame,
    sub: pd.DataFrame,
    vocab: Mapping[str, Sequence[str]],
    vid_col: str,
    signer_col: str,
    search_hints: Mapping[str, Sequence[str]] | None = None,
    min_videos_warn: int = MIN_VIDEOS_WARN,
) -> tuple[pd.DataFrame, list[str]]:
    """Build per-word counts table and MISSING / LOW DATA diagnostic lines."""
    report = (
        sub.groupby("word")
        .agg(videos=(vid_col, "size"), signers=(signer_col, "nunique"))
        .join(sub.groupby(["word", "split"]).size().unstack(fill_value=0))
    )
    hints = search_hints or {}
    all_glosses = sorted(df["_g"].unique())
    messages: list[str] = []
    for word, aliases in vocab.items():
        if word not in report.index:
            keys = [a.lower() for a in aliases] + [h.lower() for h in hints.get(word, ())]
            near = [g for g in all_glosses if any(k in g for k in keys)][:15]
            messages.append(f"MISSING {word}: possible glosses -> {near}")
        elif int(report.loc[word, "videos"]) < min_videos_warn:
            messages.append(
                f"LOW DATA {word}: only {report.loc[word, 'videos']} videos, "
                "plan to record your own"
            )
    return report, messages


def print_vocab_report(report: pd.DataFrame, messages: Sequence[str]) -> None:
    """Print the vocabulary report and warnings in the legacy notebook format."""
    print("\n=== Vocabulary report ===\n", report)
    for msg in messages:
        print(msg)


def build_video_index(names: Sequence[str]) -> dict[str, str]:
    """Index zip video members by basename."""
    return {
        os.path.basename(n): n
        for n in names
        if n.lower().endswith(VIDEO_EXTENSIONS)
    }


def attach_zip_members(
    sub: pd.DataFrame,
    names: Sequence[str],
    vid_col: str,
) -> tuple[pd.DataFrame, int]:
    """Match rows in `sub` to zip members by basename and drop missing entries."""
    index = build_video_index(names)
    result = sub.copy()
    result["member"] = result[vid_col].map(lambda f: index.get(os.path.basename(str(f))))
    missing = int(result["member"].isna().sum())
    return result.dropna(subset=["member"]), missing


def fetch_video(
    z: Any,
    member: str,
    tmp_dir: Path,
    url: str = ASL_CITIZEN_URL,
    retries: int = 3,
) -> tuple[str | None, Any]:
    """Extract one video from the remote zip, retrying with a fresh connection."""
    tmp_dir = Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            return z.extract(member, tmp_dir), z
        except Exception as exc:
            logger.warning("Download attempt %d failed for %s: %r", attempt + 1, member, exc)
            time.sleep(2 * (attempt + 1))
            try:
                z.close()
            except Exception:
                pass
            z = open_zip(url)
    return None, z
