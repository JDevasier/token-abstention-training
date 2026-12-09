#!/bin/bash
#SBATCH --job-name=unquoted-capacity
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:H100-80G-HBM3:1
#SBATCH --array=0-2
#SBATCH --time=12:00:00
#SBATCH --output=jobs/logs/unquoted_capacity_%A_%a.out
#SBATCH --error=jobs/logs/unquoted_capacity_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID}"
PYTHON="${PYTHON:-python}"
SEED=$((42 + SLURM_ARRAY_TASK_ID))
CKPT_DIR="experiments/phase4_dynamic_length/output/illada_unquoted_capacity_s${SEED}"
OUT="outputs/ft_illada_unquoted_capacity_s${SEED}"
LIMIT=500
TRAIN_ARGS=(--epochs 3)
SCHEDULES=(all eight 1)
if [[ "${SMOKE:-0}" == 1 ]]; then
    CKPT_DIR="${CKPT_DIR}_smoke"
    OUT="${OUT}_smoke"
    LIMIT=4
    TRAIN_ARGS=(--epochs 1 --max-examples 4)
    SCHEDULES=(all)
fi

# Two generated quote positions leave ten content positions, matching quoted N=10.
if [[ ! -f "$CKPT_DIR/checkpoint-final/config.json" ]]; then
    "$PYTHON" -u experiments/phase4_dynamic_length/train_null_token.py \
        --model GSAI-ML/iLLaDA-8B-Instruct --data data/fsp/os_train.pkl \
        --key-set all --budget 12 --mode whitespace --loss-scope slots \
        --lora "${TRAIN_ARGS[@]}" --lr 2e-4 --batch-size 2 --grad-accum 8 \
        --seed "$SEED" --output-dir "$CKPT_DIR"
fi

for N in 12 22; do
    for SCHEDULE in "${SCHEDULES[@]}"; do
        DECODE_ARGS=(--tokens-per-step "$SCHEDULE")
        if [[ "$SCHEDULE" == eight ]]; then
            DECODE_ARGS=(--steps 8)
        fi
        "$PYTHON" -u experiments/phase2_architecture/run_infill_fe.py \
            --model "$CKPT_DIR/checkpoint-final" --data data/fsp/os_test.pkl \
            --key-set all --budget "$N" "${DECODE_ARGS[@]}" \
            --limit "$LIMIT" --sample-seed 0 --seed "$SEED" --batch-size 8 \
            --null-fix whitespace --output "$OUT/b${N}_${SCHEDULE}.jsonl"
    done
done
