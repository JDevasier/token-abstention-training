#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=8:00:00
#SBATCH --output=jobs/logs/ar_qwen_%x_%j.out
#SBATCH --error=jobs/logs/ar_qwen_%x_%j.err

# Matched Autoregressive LoRA SFT (Qwen2.5-7B-Instruct, JSON-Complete)
# trained on os_train.pkl and evaluated on the EXACT SAME 500 os_test IDs + evaluate.py scorer.
# Usage: sbatch --job-name=sd-ar-s42 jobs/train_eval_ar_qwen_seed.sh 42
set -euo pipefail
SEED="$1"
MODEL="Qwen/Qwen2.5-7B-Instruct"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"

CKPT_DIR="experiments/phase2_architecture/output/ar_qwen25_7b_jc_s${SEED}"
OUT="outputs/ar_qwen25_7b/jc_s${SEED}.jsonl"
mkdir -p outputs/ar_qwen25_7b

echo "=== Matched AR LoRA SFT (Qwen2.5-7B-Instruct, JSON-Complete, seed=${SEED}) ==="
echo "Started: $(date)"

if [ "$SEED" = "42" ] && [ ! -f outputs/ar_qwen25_7b/zs_jc.jsonl ]; then
    $PYTHON experiments/phase2_architecture/train_eval_ar.py \
        --model "$MODEL" --format json_complete --limit 500 --sample-seed 0 \
        --eval-only --output-dir "$CKPT_DIR" --eval-output outputs/ar_qwen25_7b/zs_jc.jsonl
fi

$PYTHON experiments/phase2_architecture/train_eval_ar.py \
    --model "$MODEL" --format json_complete --limit 500 --sample-seed 0 \
    --epochs 3 --lr 2e-4 --batch-size 2 --grad-accum 8 --eval-batch-size 8 --seed "$SEED" \
    --output-dir "$CKPT_DIR" --eval-output "$OUT"

echo "Finished: $(date)"
