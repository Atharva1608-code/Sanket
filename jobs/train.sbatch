#!/usr/bin/env bash
#SBATCH --job-name=sanket_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONUNBUFFERED=1

python -c "import torch; print('torch:', torch.__version__); print('cuda_available:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

for SEED in 0 1 2 3 4; do
  echo "=== Training all clips (seed=${SEED}) ==="
  python scripts/train.py --data data/sanket_data --out "models/all_seed${SEED}" --seed "${SEED}"

  echo "=== Training excluding low-hand (seed=${SEED}) ==="
  python scripts/train.py --data data/sanket_data --out "models/nolow_seed${SEED}" --seed "${SEED}" --exclude-low-hand
done

echo "=== Summary Table ==="
python - <<'PY'
import json
import statistics
from pathlib import Path

print(f"{'run':<16} {'val_acc':>9} {'test_acc':>9}")
print("-" * 36)
for setting, prefix in [("all", "all_seed"), ("nolow", "nolow_seed")]:
    test_scores = []
    for seed in range(5):
        run_name = f"{prefix}{seed}"
        metrics_path = Path("models") / run_name / "metrics.json"
        with metrics_path.open("r", encoding="utf-8") as fh:
            m = json.load(fh)
        val_acc = float(m["val_acc"])
        test_acc = float(m["test_acc"])
        test_scores.append(test_acc)
        print(f"{run_name:<16} {val_acc:9.4f} {test_acc:9.4f}")
    mean = statistics.mean(test_scores)
    std = statistics.stdev(test_scores) if len(test_scores) > 1 else 0.0
    print(f"{setting + ' test mean':<16} {'':>9} {mean:9.4f} (std={std:.4f})")
    print("-" * 36)
PY

echo "ALL DONE"
