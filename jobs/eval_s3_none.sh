#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100-80G-HBM3:1
#SBATCH --time=02:00:00
#SBATCH --output=jobs/logs/eval_s3_none_%j.out
#SBATCH --error=jobs/logs/eval_s3_none_%j.err

# Reproduce Eric2i/dLLM-CtrlGen (S3, <none> scaffolding) on FrameNet 1.7 with iLLaDA-8B-Instruct
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HOME="$HOME/.cache/huggingface"
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"

echo "=== S3 (dLLM-CtrlGen, <none>) on iLLaDA-8B-Instruct ==="
echo "Host: $(hostname) | Started: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

$PYTHON scripts/eval_s3_none.py \
    --model GSAI-ML/iLLaDA-8B-Instruct \
    --data data/fsp/os_test.pkl \
    --limit 500 \
    --sample-seed 0 \
    --batch-size 8 \
    --out-dir outputs/s3_ctrlgen_illada

echo "Finished: $(date)"
