#!/bin/bash
#SBATCH --job-name=sd-tat-full
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=6:00:00
#SBATCH --output=jobs/logs/tat_full_test_%j.out
#SBATCH --error=jobs/logs/tat_full_test_%j.err

# Evaluate TAT (iLLaDA-8B, s42) on ALL 6,223 os_test examples (1 step,
# 8 steps N=10, and 8 steps N=20) to confirm n=500 subset parity and enable direct comparison
# against full-test-set published parsers.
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

echo "=== Full os_test (n=6,223) TAT (iLLaDA-8B, s42) evaluation ==="
echo "Started: $(date)"

# 1 step parallel (~8 min)
$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "$CKPT" --data data/fsp/os_test.pkl \
    --key-set all --budget 10 --tokens-per-step all --seed 42 \
    --null-fix null_token --null-token "<|null|>" \
    --output "$OUT/all_b10_1step.jsonl"

# 8 steps N=10 (~55 min)
$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "$CKPT" --data data/fsp/os_test.pkl \
    --key-set all --budget 10 --steps 8 --seed 42 \
    --null-fix null_token --null-token "<|null|>" \
    --output "$OUT/all_b10_s8.jsonl"

# 8 steps N=20 zero-shot (~60 min)
$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "$CKPT" --data data/fsp/os_test.pkl \
    --key-set all --budget 20 --steps 8 --seed 42 \
    --null-fix null_token --null-token "<|null|>" \
    --output "$OUT/all_b20_s8.jsonl"

echo "Finished: $(date)"
