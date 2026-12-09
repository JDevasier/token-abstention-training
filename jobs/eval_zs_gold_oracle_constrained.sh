#!/bin/bash
#SBATCH --job-name=sd-zsg-orac
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#SBATCH --output=jobs/logs/zs_gold_oracle_constrained_%j.out
#SBATCH --error=jobs/logs/zs_gold_oracle_constrained_%j.err

# Apples-to-apples oracle-length comparison (Gold roles, oracle length, 8 steps, os_test n=500):
#   1. Zero-shot iLLaDA-8B: +token copy, +span (joint), +span (mean_tok)
#   2. TAT iLLaDA-8B (s42): +token copy, +span (joint)
#   3. Zero-shot LLaDA-8B:  +token copy, +span (joint), +span (mean_tok)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"
DATA="data/fsp/os_test.pkl"

echo "=== Apples-to-Apples Gold-Oracle Constrained Evaluation ==="
echo "Started: $(date)"

# 1. Zero-shot iLLaDA-8B
$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model GSAI-ML/iLLaDA-8B-Instruct --data "$DATA" \
    --key-set gold --budget oracle --steps 8 --limit 500 --null-fix pad \
    --constrain-to-sentence \
    --output outputs/zs_illada/gold_oracle_copy.jsonl

$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model GSAI-ML/iLLaDA-8B-Instruct --data "$DATA" \
    --key-set gold --budget oracle --steps 8 --limit 500 --null-fix pad \
    --constrain-to-span --span-score joint \
    --output outputs/zs_illada/gold_oracle_span_joint.jsonl

$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model GSAI-ML/iLLaDA-8B-Instruct --data "$DATA" \
    --key-set gold --budget oracle --steps 8 --limit 500 --null-fix pad \
    --constrain-to-span --span-score mean_tok \
    --output outputs/zs_illada/gold_oracle_span_meantok.jsonl

# 2. TAT iLLaDA-8B (s42)
CKPT="experiments/phase4_dynamic_length/output/illada_null_trail_s42/checkpoint-final"
OUT="outputs/ft_illada_null_trail_s42"

$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "$CKPT" --data "$DATA" \
    --key-set gold --budget oracle --steps 8 --limit 500 --null-fix null_token \
    --constrain-to-sentence \
    --output "${OUT}/gold_oracle_s8_copy.jsonl"

$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "$CKPT" --data "$DATA" \
    --key-set gold --budget oracle --steps 8 --limit 500 --null-fix null_token \
    --constrain-to-span --span-score joint \
    --output "${OUT}/gold_oracle_s8_span.jsonl"

# 3. Zero-shot LLaDA-8B
$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model GSAI-ML/LLaDA-8B-Instruct --data "$DATA" \
    --key-set gold --budget oracle --steps 8 --limit 500 --null-fix pad \
    --constrain-to-sentence \
    --output outputs/zs_llada/gold_oracle_copy.jsonl

$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model GSAI-ML/LLaDA-8B-Instruct --data "$DATA" \
    --key-set gold --budget oracle --steps 8 --limit 500 --null-fix pad \
    --constrain-to-span --span-score joint \
    --output outputs/zs_llada/gold_oracle_span_joint.jsonl

$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model GSAI-ML/LLaDA-8B-Instruct --data "$DATA" \
    --key-set gold --budget oracle --steps 8 --limit 500 --null-fix pad \
    --constrain-to-span --span-score mean_tok \
    --output outputs/zs_llada/gold_oracle_span_meantok.jsonl

echo "Finished: $(date)"
