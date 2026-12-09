#!/bin/bash
#SBATCH --job-name=sd-drm-diag
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --output=jobs/logs/dreamon_diag_%j.out
#SBATCH --error=jobs/logs/dreamon_diag_%j.err

# DreamOn edit-trajectory & seed_masks in {2, 4} diagnostic on os_dev (n=200).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"
CKPT="experiments/phase4_dynamic_length/output/dreamon_ft/checkpoint-final"
OUT="outputs/dreamon_diag"
mkdir -p "$OUT"

echo "=== DreamOn trajectory & seed_masks={2,4} diagnostic on os_dev (n=200) ==="
echo "Started: $(date)"

for SM in 2 4; do
    $PYTHON experiments/phase4_dynamic_length/diag_dreamon.py \
        --model "$CKPT" --data data/fsp/os_dev.pkl \
        --seed-masks "$SM" --limit 200 --sample-seed 0 \
        --output "$OUT/dev_n200_seed${SM}.json"
done

echo "Finished: $(date)"
