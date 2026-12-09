#!/bin/bash
#SBATCH --job-name=sd-zs-llada
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --output=jobs/logs/zs_llada_%j.out
#SBATCH --error=jobs/logs/zs_llada_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
PYTHON="${PYTHON:-python}"
DATA="data/fsp/os_test.pkl"

echo "=== Zero-shot LLaDA-8B-Instruct (sorted keys, n=500) ==="
echo "Started: $(date)"

$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model GSAI-ML/LLaDA-8B-Instruct --data "$DATA" \
    --key-set gold --budget oracle --steps 8 --limit 500 --null-fix pad \
    --output outputs/zs_llada/gold_oracle.jsonl

$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model GSAI-ML/LLaDA-8B-Instruct --data "$DATA" \
    --key-set all --budget 10 --steps 8 --limit 500 --null-fix pad \
    --output outputs/zs_llada/all_b10_pad.jsonl

$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model GSAI-ML/LLaDA-8B-Instruct --data "$DATA" \
    --key-set all --budget 10 --steps 8 --limit 500 --null-fix pad --constrain-to-sentence \
    --output outputs/zs_llada/all_b10_pad_constrained.jsonl

echo "Finished: $(date)"
