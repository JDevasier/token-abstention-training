#!/bin/bash
#SBATCH --job-name=sd-full-span
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#SBATCH --output=jobs/logs/tat_full_test_span_%j.out
#SBATCH --error=jobs/logs/tat_full_test_span_%j.err

# Full os_test (n=6,223) evaluation of 1-step TAT (iLLaDA-8B, s42) + exact contiguous-span MAP
# at N=10 and zero-shot N=20 (~15-18 min total on 1x H100).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"
CKPT="experiments/phase4_dynamic_length/output/illada_null_trail_s42/checkpoint-final"
OUT="outputs/ft_illada_null_trail_s42/full_os_test"
mkdir -p "$OUT"

echo "=== Full os_test (n=6,223) 1-step TAT + Contiguous-Span MAP ==="
echo "Started: $(date)"

# 1 step N=10 + span MAP (~7-8 min)
$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "$CKPT" --data data/fsp/os_test.pkl \
    --key-set all --budget 10 --tokens-per-step all --seed 42 \
    --null-fix null_token --null-token "<|null|>" --constrain-to-span \
    --output "$OUT/all_b10_1step_span.jsonl"

# 1 step N=20 zero-shot + span MAP (~8-9 min)
$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "$CKPT" --data data/fsp/os_test.pkl \
    --key-set all --budget 20 --tokens-per-step all --seed 42 \
    --null-fix null_token --null-token "<|null|>" --constrain-to-span \
    --output "$OUT/all_b20_1step_span.jsonl"

echo "Finished: $(date)"
