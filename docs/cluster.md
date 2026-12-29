# Running Sanket Training on the Slurm Cluster

All commands below are meant to be run by you on the cluster login node (except the final hash check, which runs in PowerShell on your PC). Never commit secrets, hostnames, usernames, tokens, or keys to this repository.

## a. First-day checks

Run these once on the login node to confirm quota, partitions, QoS limits, GPUs, and available modules:

```bash
quota -s
sinfo -o "%P %l %G"
sacctmgr show qos format=name,maxwall,maxsubmitpu,maxjobspu
nvidia-smi
module avail
```

## b. Clone the repository and create folders

```bash
git clone <YOUR_HTTPS_REPO_URL>
cd Sanket
mkdir -p logs models data/sanket_data
```

## c. Upload the processed dataset

Using the **MobaXterm file panel**, upload these files from `D:\Sanket\data\sanket_data\` into `data/sanket_data/` on the cluster (about 10 MB total):

- `sanket_words.npz`
- `labels.json`
- `feature_spec.json`
- `meta.csv`

*(You do not need `clips/`, `meta/`, `ASL Alphabet`, or `mp_models/` on the cluster. Training only reads `sanket_words.npz` and `labels.json`.)*

## d. Set up the Python environment

```bash
python3 --version
```

If Python is older than `3.10`, try:

```bash
module load miniforge3
```

Then create the virtual environment, install training-only dependencies (no MediaPipe/OpenCV), install `sanket` with `--no-deps`, and verify imports:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir -r requirements-train.txt
pip install -e . --no-deps
python -c "import torch, numpy, sklearn, sanket; print('ok')"
```

## e. Submit and monitor jobs

Submit the 5-epoch smoke test first:

```bash
sbatch jobs/smoke_test.sbatch
squeue -u $USER
tail -f logs/<name>_<number>.out
```

Inspect the actual `val_acc`, `test_acc`, and per-class report in the log — do **not** check only for `ALL DONE`. Confirm zero shared signers across splits.

Once the smoke test looks healthy, submit the full multi-seed run (seeds 0–4, all clips and `--exclude-low-hand`):

```bash
sbatch jobs/train.sbatch
squeue -u $USER
tail -f logs/<name>_<number>.out
```

## f. Troubleshooting

- **`QOSMaxWallDurationPerJobLimit`:** `--time` exceeds the QoS wall-time limit. Lower `#SBATCH --time=...` in the `.sbatch` file to fit within the allowed limit shown by `sacctmgr`.
- **`QOSMaxSubmitJobPerUserLimit`:** Too many submitted/running jobs. Put multiple seeds/settings inside a single `.sbatch` script instead of submitting many separate jobs.
- **`ModuleNotFoundError`:** Either `.venv` was not activated (`source .venv/bin/activate`) or a package from `requirements-train.txt` was not installed.
- **CUDA `"no kernel image is available"` or `torch.cuda.is_available()` is `False` on newer GPUs:** Upgrade `torch` inside `.venv` to a build matching a newer CUDA version, or let the script fall back to CPU (this WordGRU model is small and runs quickly on CPU too).
- **`sanket` not found (`ModuleNotFoundError: No module named 'sanket'`):** Forgot to run `pip install -e . --no-deps` from the repository root inside `.venv`.

## g. Bringing results back

On the cluster:

```bash
tar -czf results.tar.gz models logs
ls -lh results.tar.gz
sha256sum results.tar.gz
```

Download `results.tar.gz` through the **MobaXterm file panel**, then verify the SHA-256 hash on your PC in PowerShell:

```powershell
Get-FileHash .\results.tar.gz -Algorithm SHA256
```

Confirm the hash matches `sha256sum` output, and keep a second backup copy before deleting anything on the cluster.

## h. Pre-run checklist

- [ ] Storage quota has enough free space (`quota -s`)
- [ ] `git pull` is up to date on the cluster
- [ ] No old conflicting job is still running (`squeue -u $USER`)
- [ ] `python -c "import torch, numpy, sklearn, sanket; print('ok')"` succeeds inside `.venv`
- [ ] `logs/` folder exists (`mkdir -p logs`)
- [ ] `#SBATCH --time` is within limit (`<= 12:00:00`)
- [ ] Smoke test job finished cleanly
- [ ] Smoke test scores and signer-disjoint check were reviewed (not just `ALL DONE`)
