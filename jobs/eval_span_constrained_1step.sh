#!/bin/bash
#SBATCH --job-name=sd-span-1st
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#SBATCH --output=jobs/logs/span_1step_%j.out
#SBATCH --error=jobs/logs/span_1step_%j.err

# Contiguous input-substring constrained decoding (exact span MAP):
#   1. Zero-shot iLLaDA-8B (Gold N=10 joint & mean_tok; All N=10 joint)
#   2. TAT iLLaDA-8B 3 seeds (1-step N=10 span; 1-step N=20 unconst + span)
#   3. TAT LLaDA-8B 3 seeds (1-step N=10 span)
#   4. 25% Interior-padding iLLaDA-8B 3 seeds (1-step N=10 span)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"
DATA="data/fsp/os_test.pkl"

echo "=== Contiguous-Span MAP Decoding: Zero-Shot + 1-Step Multi-Seed ==="
echo "Started: $(date)"

# --- 1. Zero-shot iLLaDA-8B (8 steps, n=500) ---
$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model GSAI-ML/iLLaDA-8B-Instruct --data "$DATA" \
    --key-set gold --budget 10 --steps 8 --limit 500 --null-fix pad \
    --constrain-to-span --span-score joint \
    --output outputs/zs_illada/gold_b10_span_joint.jsonl

$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model GSAI-ML/iLLaDA-8B-Instruct --data "$DATA" \
    --key-set gold --budget 10 --steps 8 --limit 500 --null-fix pad \
    --constrain-to-span --span-score mean_tok \
    --output outputs/zs_illada/gold_b10_span_meantok.jsonl

$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model GSAI-ML/iLLaDA-8B-Instruct --data "$DATA" \
    --key-set all --budget 10 --steps 8 --limit 500 --null-fix pad \
    --constrain-to-span --span-score joint \
    --output outputs/zs_illada/all_b10_span_joint.jsonl

# --- 2. TAT iLLaDA-8B (3 seeds, 1-step N=10 span + 1-step N=20 unconst/span) ---
for S in 42 43 44; do
    CKPT="experiments/phase4_dynamic_length/output/illada_null_trail_s${S}/checkpoint-final"
    OUT="outputs/ft_illada_null_trail_s${S}"
    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$CKPT" --data "$DATA" --key-set all --budget 10 --tokens-per-step all \
        --limit 500 --null-fix null_token --constrain-to-span \
        --output "${OUT}/tps_b10/tps_all_span.jsonl"
    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$CKPT" --data "$DATA" --key-set all --budget 20 --tokens-per-step all \
        --limit 500 --null-fix null_token \
        --output "${OUT}/all_b20_1step.jsonl"
    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$CKPT" --data "$DATA" --key-set all --budget 20 --tokens-per-step all \
        --limit 500 --null-fix null_token --constrain-to-span \
        --output "${OUT}/all_b20_1step_span.jsonl"
done

# --- 3. TAT LLaDA-8B (3 seeds, 1-step N=10 span) ---
for pair in \
    "experiments/phase4_dynamic_length/output/llada_null_trail_s42/checkpoint-final:outputs/ft_llada_null_trail" \
    "experiments/phase4_dynamic_length/output/llada_null_trail_s43/checkpoint-final:outputs/ft_llada_null_trail_s43" \
    "experiments/phase4_dynamic_length/output/llada_null_trail_s44/checkpoint-final:outputs/ft_llada_null_trail_s44"; do
    CKPT="${pair%%:*}"
    OUT="${pair#*:}"
    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$CKPT" --data "$DATA" --key-set all --budget 10 --tokens-per-step all \
        --limit 500 --null-fix null_token --constrain-to-span \
        --output "${OUT}/tps_b10/tps_all_span.jsonl"
done

# --- 4. 25% Interior-Padding iLLaDA-8B (3 seeds, 1-step N=10 span) ---
for pair in \
    "experiments/phase4_dynamic_length/output/illada_null_int25_s42/checkpoint-final:outputs/ft_illada_null_int25" \
    "experiments/phase4_dynamic_length/output/illada_null_int25_s43/checkpoint-final:outputs/ft_illada_null_int25_s43" \
    "experiments/phase4_dynamic_length/output/illada_null_int25_s44/checkpoint-final:outputs/ft_illada_null_int25_s44"; do
    CKPT="${pair%%:*}"
    OUT="${pair#*:}"
    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$CKPT" --data "$DATA" --key-set all --budget 10 --tokens-per-step all \
        --limit 500 --null-fix null_token --constrain-to-span \
        --output "${OUT}/tps_b10/tps_all_span.jsonl"
done

echo "Finished: $(date)"
