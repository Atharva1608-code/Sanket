"""Shared configuration constants and paths for Sanket.

Kept free of MediaPipe and OpenCV imports so training environments can import
this module without those packages installed.
"""

from pathlib import Path
from typing import Any

import yaml

# Paths
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CONFIGS_DIR: Path = PROJECT_ROOT / "configs"
DEFAULT_VOCAB_PATH: Path = CONFIGS_DIR / "vocab.yaml"
LOCKED_TEST_LIST_PATH: Path = CONFIGS_DIR / "locked_test.txt"
DATA_DIR: Path = PROJECT_ROOT / "data"
SANKET_DATA_DIR: Path = DATA_DIR / "sanket_data"
CLIPS_DIR: Path = SANKET_DATA_DIR / "clips"
ASL_ALPHABET_DIR: Path = DATA_DIR / "asl_alphabet"
ASL_ALPHABET_TRAIN_DIR: Path = (
    ASL_ALPHABET_DIR / "asl_alphabet_train" / "asl_alphabet_train"
)
ASL_ALPHABET_TEST_DIR: Path = (
    ASL_ALPHABET_DIR / "asl_alphabet_test" / "asl_alphabet_test"
)
OWN_LETTERS_DIR: Path = DATA_DIR / "own_letters"
OWN_LETTER_CLASSES: tuple[str, ...] = ("T", "A", "R", "U", "N", "S", "K", "E", "8", "IDLE")

# Live letter decoder defaults
DECODER_MIN_CONFIDENCE: float = 0.6
DECODER_WINDOW_SIZE: int = 15
DECODER_MAJORITY_FRAC: float = 0.7
DECODER_STABLE_FRAMES: int = 8
DECODER_RELEASE_FRAMES: int = 5
DECODER_SNAP_CUTOFF: float = 0.6
DECODER_TAIL_MAX_EDITS: int = 2
DEMO_KNOWN_NAMES: tuple[str, ...] = ("SANKET", "TARUN")

# Closed-vocabulary Viterbi name spotter defaults
SPOTTER_MIN_FRAMES_PER_LETTER: int = 3
SPOTTER_MIN_MARGIN_RUNNER_UP: float = 0.25
SPOTTER_MIN_MARGIN_BASELINE: float = -0.75
SPOTTER_EPS: float = 1e-4

# MediaPipe Tasks models
MP_MODELS_DIR: Path = PROJECT_ROOT / "mp_models"
MODELS_DIR: Path = PROJECT_ROOT / "models"
LOGS_DIR: Path = PROJECT_ROOT / "logs"

# Friendly UI certainty label thresholds & default model locations
DEFAULT_WORD_MODEL_DIR: Path = MODELS_DIR / "words_seed0"
DEFAULT_LETTER_MODEL_DIR: Path = MODELS_DIR / "letters" / "demo"
CERTAINTY_HIGH: float = 0.8
CERTAINTY_MED: float = 0.5

# Remote sources
ASL_CITIZEN_URL: str = (
    "https://download.microsoft.com/download/b/8/8/"
    "b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
)
HAND_MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
POSE_MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
HAND_MODEL_FILE: str = "hand_landmarker.task"
POSE_MODEL_FILE: str = "pose_landmarker_lite.task"

# MediaPipe version pin (Tasks API only)
MEDIAPIPE_VERSION: str = "0.10.35"

# Sequence extraction settings
T: int = 32
STRIDE: int = 2
MAX_WIDTH: int = 640
NUM_HANDS: int = 2
DEFAULT_DET_CONFIDENCE: float = 0.5
DEFAULT_PRES_CONFIDENCE: float = 0.5
SWAP_HANDS: bool = False
MIN_VIDEOS_WARN: int = 20
LOW_HAND_FRAC_THRESHOLD: float = 0.3

# Upper-body pose indices: nose, mouth L/R, shoulders, elbows, wrists
POSE_IDX: tuple[int, ...] = (0, 9, 10, 11, 12, 13, 14, 15, 16)
LEFT_SHOULDER_POS: int = 3   # index of pose landmark 11 inside POSE_IDX
RIGHT_SHOULDER_POS: int = 4  # index of pose landmark 12 inside POSE_IDX

# Feature layout per frame (F = 146)
HAND_FEATURE_DIM: int = 63
POSE_FEATURE_DIM: int = len(POSE_IDX) * 2
HAND_FLAG_DIM: int = 2
FEATURE_DIM: int = HAND_FEATURE_DIM * 2 + POSE_FEATURE_DIM + HAND_FLAG_DIM

HAND0_SLICE: slice = slice(0, 63)
HAND1_SLICE: slice = slice(63, 126)
POSE_SLICE: slice = slice(126, 144)
FLAGS_SLICE: slice = slice(144, 146)

FEATURE_LAYOUT: str = (
    "[0:63] hand slot 0 (MediaPipe 'Left'), [63:126] hand slot 1 ('Right'), "
    "[126:144] pose xy x9, [144:146] hand flags"
)
NORMALIZATION_SPEC: str = (
    "centre = shoulder midpoint (pose 11, 12), "
    "scale = shoulder distance (pixels); hand z scaled by image width"
)


def load_vocab_config(path: Path = DEFAULT_VOCAB_PATH) -> dict[str, Any]:
    """Load vocabulary and search hints from YAML."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_vocab(path: Path = DEFAULT_VOCAB_PATH) -> dict[str, list[str]]:
    """Return the word -> lowercase gloss aliases mapping."""
    cfg = load_vocab_config(path)
    return {str(word): [str(g) for g in glosses] for word, glosses in cfg["vocab"].items()}
