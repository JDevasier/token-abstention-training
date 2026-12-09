#!/bin/bash
#SBATCH --job-name=sd-tr-dreamon
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=8:00:00
#SBATCH --output=jobs/logs/train_dreamon_%j.out
#SBATCH --error=jobs/logs/train_dreamon_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"

echo "=== Train DreamOn-v0-7B (<delete>-to-empty + <expand>, LoRA) ==="
echo "Started: $(date)"

$PYTHON experiments/phase4_dynamic_length/train_dreamon.py \
    --model Dream-org/DreamOn-v0-7B \
    --data data/fsp/os_train.pkl \
    --key-set all --max-absent-per-example 2 \
    --epochs 2 --batch-size 4 --grad-accum 4 --lr 1e-4 \
    --output-dir experiments/phase4_dynamic_length/output/dreamon_ft

echo "Finished: $(date)"
