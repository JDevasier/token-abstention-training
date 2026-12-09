#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100-80G-HBM3:1
#SBATCH --time=02:00:00
#SBATCH --output=jobs/logs/eval_s3_transfer_%x_%j.out
#SBATCH --error=jobs/logs/eval_s3_transfer_%x_%j.err

# Run S3 (dLLM-CtrlGen, <none>, N=16, 16 steps) on WikiEvents (full 365) & SQuAD 2.0 (stratified 500)
# Usage: sbatch --job-name=s3-tr-llada15 jobs/eval_s3_transfer.sh llada15_repo
#        sbatch --job-name=s3-tr-illada  jobs/eval_s3_transfer.sh illada
set -euo pipefail
RUNNER="$1"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HOME="$HOME/.cache/huggingface"
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"

echo "=== S3 Transfer Eval (${RUNNER}): WikiEvents (full 365) & SQuAD 2.0 (stratified 500) ==="
echo "Host: $(hostname) | Started: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

$PYTHON -u scripts/eval_s3_transfer.py \
    --runner "$RUNNER" \
    --squad-limit 500 \
    --budget 16 \
    --steps 16 \
    --batch-size 8

echo "Finished: $(date)"
