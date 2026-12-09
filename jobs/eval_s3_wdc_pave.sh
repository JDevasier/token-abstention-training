#!/bin/bash
#SBATCH --job-name=s3-wdc-pave
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100-80G-HBM3:1
#SBATCH --time=02:00:00
#SBATCH --output=jobs/logs/s3_wdc_pave_%j.out
#SBATCH --error=jobs/logs/s3_wdc_pave_%j.err

# Run S3 (dLLM-CtrlGen, <none>, N=16, 16 steps) on WDC-PAVE (354 products)
# for both iLLaDA-8B-Instruct (batched) and official LLaDA-1.5 repo runner.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"

echo "=== S3 WDC-PAVE Eval (illada + llada15_repo) ==="
echo "Host: $(hostname) | Started: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$PYTHON" -u scripts/eval_s3_transfer.py \
    --runner illada \
    --tasks wdc_pave \
    --budget 16 \
    --steps 16 \
    --batch-size 8

"$PYTHON" -u scripts/eval_s3_transfer.py \
    --runner llada15_repo \
    --tasks wdc_pave \
    --budget 16 \
    --steps 16 \
    --batch-size 1

echo "Finished: $(date)"
