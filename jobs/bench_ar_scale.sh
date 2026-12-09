#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100-80G-HBM3:1
#SBATCH --time=02:00:00
#SBATCH --output=jobs/logs/bench_ar_%x_%j.out
#SBATCH --error=jobs/logs/bench_ar_%x_%j.err

# Inference-only H100 batch-8 throughput & zero-shot accuracy benchmark for Qwen2.5-Instruct sizes.
# Usage: sbatch --job-name=ar-bench-3b jobs/bench_ar_scale.sh 3B
set -euo pipefail
SIZE="$1"
MODEL="Qwen/Qwen2.5-${SIZE}-Instruct"
TAG="$(echo "$SIZE" | tr '[:upper:]' '[:lower:]')"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HOME="$HOME/.cache/huggingface"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"

OUTDIR="outputs/ar_scaling"
mkdir -p "$OUTDIR"

echo "=== AR Inference-Only H100 Benchmark: ${MODEL} ==="
echo "Host: $(hostname) | Started: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

$PYTHON scripts/bench_ar_throughput.py \
    --model "$MODEL" \
    --limit 500 \
    --sample-seed 0 \
    --eval-batch-size 8 \
    --output "${OUTDIR}/qwen25_${TAG}_summary.json" \
    --zs-jsonl "${OUTDIR}/qwen25_${TAG}_zs.jsonl"

echo "Finished: $(date)"
