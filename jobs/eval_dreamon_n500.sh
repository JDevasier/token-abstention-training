#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --exclude=b200-8s-01
#SBATCH --time=2:00:00
#SBATCH --output=jobs/logs/eval_dreamon_n500_%x_%j.out
#SBATCH --error=jobs/logs/eval_dreamon_n500_%x_%j.err

# Usage: sbatch --job-name=sd-drm500-zs jobs/eval_dreamon_n500.sh Dream-org/DreamOn-v0-7B outputs/zs_dreamon
set -euo pipefail
MODEL="$1"
OUT="$2"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"
DATA="data/fsp/os_test.pkl"

mkdir -p "$OUT"
echo "=== DreamOn n=500 eval ==="
echo "Host: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
echo "Model: $MODEL"
echo "Output: $OUT"
echo "Started: $(date)"

$PYTHON experiments/phase4_dynamic_length/run_dreamon.py \
    --model "$MODEL" --data "$DATA" \
    --key-set gold --seed-masks 2 --max-new-tokens 32 --limit 500 \
    --output "$OUT/gold.jsonl.tmp"
mv "$OUT/gold.jsonl.tmp" "$OUT/gold.jsonl"

$PYTHON experiments/phase4_dynamic_length/run_dreamon.py \
    --model "$MODEL" --data "$DATA" \
    --key-set all --seed-masks 2 --max-new-tokens 32 --limit 500 \
    --output "$OUT/all.jsonl.tmp"
mv "$OUT/all.jsonl.tmp" "$OUT/all.jsonl"

echo "Finished: $(date)"
