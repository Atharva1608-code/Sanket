"""Tests for the M1 Streamlit app shell, theme config, and safe metrics loading."""

import json
import sys
import tomllib
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = PROJECT_ROOT / "app"


def test_app_config_and_requirements_files_exist() -> None:
    """Checks requirements-app.txt, .streamlit/config.toml, and app/theme.css."""
    req = (PROJECT_ROOT / "requirements-app.txt").read_text(encoding="utf-8").lower()
    for pkg in ("streamlit", "pyttsx3", "pillow"):
        assert pkg in req

    cfg_path = PROJECT_ROOT / ".streamlit" / "config.toml"
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["theme"]["primaryColor"] == "#4FDBC8"
    assert cfg["theme"]["backgroundColor"] == "#0C1321"
    assert cfg["theme"]["secondaryBackgroundColor"] == "#151B2A"

    css = (APP_DIR / "theme.css").read_text(encoding="utf-8")
    assert "#4FDBC8" in css and "#0C1321" in css


def test_load_metrics_summary_handles_missing_and_present_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """load_metrics_summary returns None placeholders when missing and reads valid JSON."""
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    import ui

    monkeypatch.setattr(ui, "DEFAULT_WORD_MODEL_DIR", tmp_path / "missing_words")
    monkeypatch.setattr(ui, "MODELS_DIR", tmp_path / "missing_models")
    monkeypatch.setattr(ui, "DEFAULT_LETTER_MODEL_DIR", tmp_path / "missing_letters")
    monkeypatch.setattr(ui, "LOGS_DIR", tmp_path / "missing_logs")
    empty = ui.load_metrics_summary()
    assert empty["words"] is None
    assert empty["letters"] is None
    assert empty["live_eval"] is None

    wdir = tmp_path / "words"
    wdir.mkdir()
    (wdir / "metrics.json").write_text(json.dumps({"test_acc": 0.91}), encoding="utf-8")
    monkeypatch.setattr(ui, "DEFAULT_WORD_MODEL_DIR", wdir)
    present = ui.load_metrics_summary()
    assert present["words"]["test_acc"] == 0.91

    assert ui.certainty_label(0.85) == "very sure"
    assert ui.certainty_label(0.6) == "fairly sure"
    assert ui.certainty_label(0.3) == "not sure"


def test_streamlit_apptest_renders_all_pages() -> None:
    """Renders every sidebar navigation page with Streamlit AppTest without exceptions."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    for page_name in ("Home", "Sign to Text", "Text to Sign", "Team Intro", "Help & About"):
        at = AppTest.from_file(str(APP_DIR / "main.py"), default_timeout=15)
        at.session_state["page"] = page_name
        at.run()
        assert not at.exception, f"Page {page_name} raised: {at.exception}"
