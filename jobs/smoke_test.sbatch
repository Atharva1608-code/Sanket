#!/usr/bin/env bash
#SBATCH --job-name=sanket_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONUNBUFFERED=1

python -c "import torch; print('torch:', torch.__version__); print('cuda_available:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

python scripts/train.py --data data/sanket_data --out models/smoke --epochs 5 --seed 0

echo "ALL DONE"
