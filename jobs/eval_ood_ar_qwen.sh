#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=jobs/logs/ood_ar_qwen_%j.out
#SBATCH --error=jobs/logs/ood_ar_qwen_%j.err

# OOD Matched Qwen2.5-7B AR SFT (3 seeds) + Zero-Shot Qwen2.5-7B-Instruct on full Arslan-2020 (n=2,774)
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"
DATA="data/ood_factcheck/arslan_all.pkl"
FRAMES="data/ood_factcheck/custom_frames"
OUT="outputs/ood_factcheck"

echo "=== OOD Qwen2.5-7B AR (3-seed SFT + Zero-Shot) started: $(date) ==="

for SEED in 42 43 44; do
    CKPT="experiments/phase2_architecture/output/ar_qwen25_7b_jc_s${SEED}/checkpoint-final"
    echo "--- Matched Qwen2.5-7B AR SFT s${SEED} ($(date)) ---"
    $PYTHON experiments/phase2_architecture/train_eval_ar.py \
        --model "$CKPT" --test-data "$DATA" --extra-frames-dir "$FRAMES" \
        --format json_complete --limit 0 --eval-batch-size 8 --seed "$SEED" --eval-only \
        --output-dir "$OUT/ar_qwen_s${SEED}" \
        --eval-output "$OUT/ar_qwen_s${SEED}/all_ar.jsonl"
done

echo "--- Zero-Shot Qwen2.5-7B-Instruct ($(date)) ---"
$PYTHON experiments/phase2_architecture/train_eval_ar.py \
    --model "Qwen/Qwen2.5-7B-Instruct" --test-data "$DATA" --extra-frames-dir "$FRAMES" \
    --format json_complete --limit 0 --eval-batch-size 8 --seed 42 --eval-only \
    --output-dir "$OUT/ar_qwen_zs" \
    --eval-output "$OUT/ar_qwen_zs/all_ar.jsonl"

echo "=== OOD Qwen2.5-7B AR finished: $(date) ==="
