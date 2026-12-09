#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=8:00:00
#SBATCH --output=jobs/logs/seed_dreamon_%x_%j.out
#SBATCH --error=jobs/logs/seed_dreamon_%x_%j.err

# Usage: sbatch --job-name=sd-drm-s43 jobs/train_eval_dreamon_seed.sh 43
set -euo pipefail
SEED="$1"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"

CKPT_DIR="experiments/phase4_dynamic_length/output/dreamon_ft_s${SEED}"
CKPT="${CKPT_DIR}/checkpoint-final"
OUT="outputs/ft_dreamon_s${SEED}"

echo "=== Multi-seed DreamOn train+eval: seed=${SEED} ==="
echo "Started: $(date)"

$PYTHON experiments/phase4_dynamic_length/train_dreamon.py \
    --model Dream-org/DreamOn-v0-7B \
    --data data/fsp/os_train.pkl \
    --key-set all --max-absent-per-example 2 \
    --epochs 2 --batch-size 4 --grad-accum 4 --lr 1e-4 --seed "$SEED" \
    --output-dir "$CKPT_DIR"

echo "=== Training done ($(date)); starting os_test n=200 eval ==="

$PYTHON experiments/phase4_dynamic_length/run_dreamon.py \
    --model "$CKPT" --data data/fsp/os_test.pkl \
    --key-set gold --seed-masks 2 --max-new-tokens 32 --limit 200 \
    --output "$OUT/gold.jsonl"

$PYTHON experiments/phase4_dynamic_length/run_dreamon.py \
    --model "$CKPT" --data data/fsp/os_test.pkl \
    --key-set all --seed-masks 2 --max-new-tokens 32 --limit 200 \
    --output "$OUT/all.jsonl"

echo "Finished: $(date)"
