#!/bin/bash
#SBATCH --job-name=sd-tat-gold
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#SBATCH --output=jobs/logs/tat_gold_oracle_%j.out
#SBATCH --error=jobs/logs/tat_gold_oracle_%j.err

# Sanity check: evaluate TAT (iLLaDA-8B 3 seeds + LLaDA-8B s42) on Gold roles
# (oracle exact length, fixed N=10 8-step & 1-step, and N=20 1-step + span) on os_test (n=500)
# to verify TAT does not degrade best-case span localization vs. zero-shot oracle (0.804 / 0.763).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"
DATA="data/fsp/os_test.pkl"

echo "=== TAT Gold-Role / Oracle-Length Sanity Check ==="
echo "Started: $(date)"

for S in 42 43 44; do
    CKPT="experiments/phase4_dynamic_length/output/illada_null_trail_s${S}/checkpoint-final"
    OUT="outputs/ft_illada_null_trail_s${S}"

    # 1. Gold roles, oracle exact span lengths (8 steps) — direct match to Table 1 zero-shot (0.804)
    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$CKPT" --data "$DATA" --key-set gold --budget oracle --steps 8 \
        --limit 500 --null-fix null_token \
        --output "${OUT}/gold_oracle_s8.jsonl"

    # 2. Gold roles, fixed N=10 (8 steps & 1 step) — direct match to Table 1 Gold N=10 & DreamOn Gold
    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$CKPT" --data "$DATA" --key-set gold --budget 10 --steps 8 \
        --limit 500 --null-fix null_token \
        --output "${OUT}/gold_b10_s8.jsonl"

    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$CKPT" --data "$DATA" --key-set gold --budget 10 --tokens-per-step all \
        --limit 500 --null-fix null_token \
        --output "${OUT}/gold_b10_1step.jsonl"

    # 3. Gold roles, N=20 (1 step + contiguous-span decoding)
    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$CKPT" --data "$DATA" --key-set gold --budget 20 --tokens-per-step all \
        --limit 500 --null-fix null_token --constrain-to-span \
        --output "${OUT}/gold_b20_1step_span.jsonl"
done

# 4. LLaDA-8B TAT (s42) Gold roles, oracle exact length (8 steps) — match to Table 1 zero-shot (0.763)
$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model experiments/phase4_dynamic_length/output/llada_null_trail_s42/checkpoint-final \
    --data "$DATA" --key-set gold --budget oracle --steps 8 \
    --limit 500 --null-fix null_token \
    --output outputs/ft_llada_null_trail/gold_oracle_s8.jsonl

echo "Finished: $(date)"
