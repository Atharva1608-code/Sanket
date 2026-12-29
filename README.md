# Sanket

Webcam ASL translator built on MediaPipe hand and body landmarks (Tasks API, `mediapipe==0.10.35`).
See [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md) for the full project specification.

## Layout

- `configs/` — YAML configuration (`vocab.yaml`)
- `src/sanket/` — reusable library package (`config.py`)
- `scripts/`, `jobs/`, `notebooks/`, `tests/` — entrypoints, Slurm jobs, exploration, tests
- `docs/` — project specification and documentation
- `legacy/` — archived original notebook (`Parsing_ASL_citizen.ipynb`)
- `mp_models/` — MediaPipe `.task` files (git-ignored)
- `data/` — local datasets and processed features (git-ignored)

## Setup (Windows, Python 3.12)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
python -c "import sanket; import mediapipe; print(mediapipe.__version__)"
```

## Training Environment (Cluster, no MediaPipe)

```bash
pip install -r requirements-train.txt
pip install -e . --no-deps
```
