#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100-80G-HBM3:1
#SBATCH --time=02:00:00
#SBATCH --output=jobs/logs/eval_s3_llada15_%j.out
#SBATCH --error=jobs/logs/eval_s3_llada15_%j.err

# Exact Eric2i/dLLM-CtrlGen code + default model (GSAI-ML/LLaDA-1.5) on FrameNet 1.7
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HOME="$HOME/.cache/huggingface"
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"

echo "=== Exact dLLM-CtrlGen (S3) on GSAI-ML/LLaDA-1.5 ==="
echo "Host: $(hostname) | Started: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

$PYTHON scripts/eval_s3_exact_repo.py \
    --model GSAI-ML/LLaDA-1.5 \
    --data data/fsp/os_test.pkl \
    --limit 500 \
    --verbatim-limit 100 \
    --sample-seed 0 \
    --budget 16 \
    --steps 16 \
    --out-dir outputs/s3_ctrlgen_llada15

echo "Finished: $(date)"
