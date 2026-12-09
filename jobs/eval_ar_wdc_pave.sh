#!/bin/bash
#SBATCH --job-name=ar-wdc-pave
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100-80G-HBM3:1
#SBATCH --exclude=h100-4s-02
#SBATCH --time=00:45:00
#SBATCH --output=jobs/logs/ar_wdc_pave_%j.out
#SBATCH --error=jobs/logs/ar_wdc_pave_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
PYTHON="${PYTHON:-python}"
OUT="outputs/null_transfer/ar/wdc_pave"

echo "=== Qwen2.5-7B Forward Transfer on WDC-PAVE (base + 3 SFT seeds) ==="
echo "Host: $(hostname) | Started: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$PYTHON" -u scripts/eval_ar_transfer.py \
    --task wdc_pave \
    --model Qwen/Qwen2.5-7B-Instruct \
    --model-kind base \
    --seed 42 \
    --batch-size 8 \
    --max-new-tokens 512 \
    --output "$OUT/base_free.jsonl"

for seed in 42 43 44; do
    "$PYTHON" -u scripts/eval_ar_transfer.py \
        --task wdc_pave \
        --model "experiments/phase2_architecture/output/ar_qwen25_7b_jc_s${seed}/checkpoint-final" \
        --model-kind sft \
        --seed "$seed" \
        --batch-size 8 \
        --max-new-tokens 512 \
        --output "$OUT/sft_s${seed}_free.jsonl"
done

echo "Finished: $(date)"
