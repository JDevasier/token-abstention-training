#!/bin/bash
#SBATCH --job-name=structure-adherence
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --array=0-3
#SBATCH --time=02:00:00
#SBATCH --output=jobs/logs/structure_adherence_%A_%a.out
#SBATCH --error=jobs/logs/structure_adherence_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HUB_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID}"
PYTHON="${PYTHON:-python}"
DATA="data/fsp/os_test.pkl"
OUT="${1:-outputs/structure_adherence}"
LIMIT="${2:-500}"

if [[ "$SLURM_ARRAY_TASK_ID" == 0 ]]; then
    "$PYTHON" -u experiments/phase2_architecture/run_infill_fe.py \
        --model GSAI-ML/iLLaDA-8B-Instruct --data "$DATA" --key-set all \
        --budget 20 --steps 1 --limit "$LIMIT" --null-fix pad --output "$OUT/zero_shot.jsonl"
else
    seed=$((41 + SLURM_ARRAY_TASK_ID))
    variant="dreamon_ft_s$seed"
    if [[ "$seed" == 42 ]]; then
        variant="dreamon_ft"
    fi
    "$PYTHON" -u experiments/phase4_dynamic_length/run_dreamon.py \
        --model "experiments/phase4_dynamic_length/output/$variant/checkpoint-final" \
        --data "$DATA" --key-set all --seed-masks 2 --max-new-tokens 32 --limit "$LIMIT" \
        --seed "$seed" --record-raw-slots --output "$OUT/dreamon_s$seed.jsonl"
fi
