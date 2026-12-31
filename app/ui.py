"""Shared UI helpers, theme loader, and safe metrics readers for the Sanket app."""

import json
from pathlib import Path
from typing import Any

from sanket.config import (
    CERTAINTY_HIGH,
    CERTAINTY_MED,
    DEFAULT_LETTER_MODEL_DIR,
    DEFAULT_WORD_MODEL_DIR,
    LOGS_DIR,
    MODELS_DIR,
)

THEME_CSS_PATH: Path = Path(__file__).resolve().parent / "theme.css"

NAV_PAGES: tuple[str, ...] = (
    "Home",
    "Sign to Text",
    "Text to Sign",
    "Team Intro",
    "Help & About",
)


def inject_theme() -> None:
    """Inject the custom Sanket dark/teal CSS extracted from the Stitch design."""
    import streamlit as st

    if THEME_CSS_PATH.exists():
        css = THEME_CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def certainty_label(prob: float) -> str:
    """Map a probability in `[0, 1]` to a friendly certainty phrase."""
    if prob >= CERTAINTY_HIGH:
        return "very sure"
    if prob >= CERTAINTY_MED:
        return "fairly sure"
    return "not sure"


def navigate_to(page: str) -> None:
    """Switch the active sidebar page, releasing the camera if leaving Sign to Text."""
    import streamlit as st

    if page != "Sign to Text":
        try:
            from runtime import stop_camera_worker

            stop_camera_worker()
        except Exception:
            pass
    st.session_state["page"] = page
    st.rerun()


def render_chip(text: str, variant: str = "default") -> str:
    """Return HTML for a small rounded status or word chip."""
    cls = "sanket-chip"
    if variant in ("teal", "amber", "coral"):
        cls = f"sanket-chip sanket-chip-{variant}"
    return f'<span class="{cls}">{text}</span>'


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return None


def load_metrics_summary() -> dict[str, Any]:
    """Read word, letter, and latest live-eval metrics JSONs with graceful placeholders."""
    word_metrics = _read_json(DEFAULT_WORD_MODEL_DIR / "metrics.json") or _read_json(
        MODELS_DIR / "run" / "metrics.json"
    )
    letter_metrics = _read_json(DEFAULT_LETTER_MODEL_DIR / "metrics.json")
    letter_spec = _read_json(DEFAULT_LETTER_MODEL_DIR / "feature_spec.json")

    live_eval: dict[str, Any] | None = None
    live_eval_dir = LOGS_DIR / "live_eval"
    if live_eval_dir.is_dir():
        summaries = sorted(live_eval_dir.glob("eval_summary_*.json"))
        if summaries:
            live_eval = _read_json(summaries[-1])

    return {
        "words": word_metrics,
        "letters": letter_metrics,
        "letter_spec": letter_spec,
        "live_eval": live_eval,
    }
