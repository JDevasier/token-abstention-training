#!/bin/bash
#SBATCH --job-name=ar-transfer
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100-80G-HBM3:1
#SBATCH --array=0-7%2
#SBATCH --time=06:00:00
#SBATCH --output=jobs/logs/ar_transfer_%A_%a.out
#SBATCH --error=jobs/logs/ar_transfer_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID}"
PYTHON="${PYTHON:-python}"
OUT="outputs/null_transfer/ar"
MODEL_INDEX=$((SLURM_ARRAY_TASK_ID % 4))
DECODE=free
EXTRA_ARGS=()
if (( SLURM_ARRAY_TASK_ID >= 4 )); then
    DECODE=schema
    EXTRA_ARGS+=(--constrain-schema)
fi
if [[ "${SMOKE:-0}" == 1 ]]; then
    OUT="$OUT/smoke"
    EXTRA_ARGS+=(--limit 4)
fi
if (( MODEL_INDEX == 0 )); then
    MODEL="Qwen/Qwen2.5-7B-Instruct"
    KIND=base
    NAME=base
    SEED=42
else
    SEED=$((41 + MODEL_INDEX))
    MODEL="experiments/phase2_architecture/output/ar_qwen25_7b_jc_s${SEED}/checkpoint-final"
    KIND=sft
    NAME="sft_s${SEED}"
fi

for TASK in wikievents squad; do
    "$PYTHON" -u scripts/eval_ar_transfer.py \
        --task "$TASK" --model "$MODEL" --model-kind "$KIND" --seed "$SEED" \
        --batch-size 8 --max-batch-tokens 8192 --max-new-tokens 384 \
        "${EXTRA_ARGS[@]}" --output "$OUT/$TASK/${NAME}_${DECODE}.jsonl"
done
