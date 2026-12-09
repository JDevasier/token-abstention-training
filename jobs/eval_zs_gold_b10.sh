#!/bin/bash
#SBATCH --job-name=sd-zs-gold10
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#SBATCH --output=jobs/logs/zs_gold_b10_%j.out
#SBATCH --error=jobs/logs/zs_gold_b10_%j.err

# Control: Zero-shot Gold FEs + fixed N=10 on iLLaDA-8B and LLaDA-8B
# (n=500, 8 steps) to cleanly separate within-slot length stopping from absent-FE abstention.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"
DATA="data/fsp/os_test.pkl"

echo "=== Control: Gold FEs + fixed N=10 (n=500, 8 steps) ==="
echo "Started: $(date)"

$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model GSAI-ML/iLLaDA-8B-Instruct --data "$DATA" \
    --key-set gold --budget 10 --steps 8 --limit 500 --null-fix pad \
    --output outputs/zs_illada/gold_b10_pad.jsonl

$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model GSAI-ML/iLLaDA-8B-Instruct --data "$DATA" \
    --key-set gold --budget 10 --steps 8 --limit 500 --null-fix pad --constrain-to-sentence \
    --output outputs/zs_illada/gold_b10_pad_constrained.jsonl

$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model GSAI-ML/LLaDA-8B-Instruct --data "$DATA" \
    --key-set gold --budget 10 --steps 8 --limit 500 --null-fix pad \
    --output outputs/zs_llada/gold_b10_pad.jsonl

$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model GSAI-ML/LLaDA-8B-Instruct --data "$DATA" \
    --key-set gold --budget 10 --steps 8 --limit 500 --null-fix pad --constrain-to-sentence \
    --output outputs/zs_llada/gold_b10_pad_constrained.jsonl

echo "Finished: $(date)"
