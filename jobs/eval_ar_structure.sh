#!/bin/bash
#SBATCH --job-name=ar-structure
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100-80G-HBM3:1
#SBATCH --array=0-3
#SBATCH --time=02:00:00
#SBATCH --output=jobs/logs/ar_structure_%A_%a.out
#SBATCH --error=jobs/logs/ar_structure_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID}"
PYTHON="${PYTHON:-python}"
OUT="outputs/structure_adherence/ar"
LIMIT=500
if [[ "${SMOKE:-0}" == 1 ]]; then
    OUT="$OUT/smoke"
    LIMIT=4
fi

if [[ "$SLURM_ARRAY_TASK_ID" == 0 ]]; then
    MODEL="Qwen/Qwen2.5-7B-Instruct"
    LABEL=ar_zs
    NAME=zero_shot_schema
    SEED=42
else
    SEED=$((41 + SLURM_ARRAY_TASK_ID))
    MODEL="experiments/phase2_architecture/output/ar_qwen25_7b_jc_s${SEED}/checkpoint-final"
    LABEL=ar_sft
    NAME="sft_s${SEED}_schema"
fi

"$PYTHON" -u experiments/phase2_architecture/train_eval_ar.py \
    --model "$MODEL" --eval-only --method-label "$LABEL" \
    --format json_complete --constrain-schema --limit "$LIMIT" --sample-seed 0 \
    --eval-batch-size 8 --max-new-tokens 384 --seed "$SEED" \
    --output-dir experiments/phase2_architecture/output \
    --eval-output "$OUT/$NAME.jsonl"
