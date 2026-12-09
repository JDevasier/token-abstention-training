#!/bin/bash
#SBATCH --job-name=sd-span-8st
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#SBATCH --output=jobs/logs/span_8step_%j.out
#SBATCH --error=jobs/logs/span_8step_%j.err

# Contiguous input-substring constrained decoding for 8-step TAT (iLLaDA-8B, 3 seeds, N=10 & N=20).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"
DATA="data/fsp/os_test.pkl"

echo "=== Contiguous-Span Constrained Decoding: 8-Step TAT iLLaDA-8B (3 seeds) ==="
echo "Started: $(date)"

for S in 42 43 44; do
    CKPT="experiments/phase4_dynamic_length/output/illada_null_trail_s${S}/checkpoint-final"
    OUT="outputs/ft_illada_null_trail_s${S}"
    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$CKPT" --data "$DATA" --key-set all --budget 10 --steps 8 \
        --limit 500 --null-fix null_token --constrain-to-span \
        --output "${OUT}/all_b10_span.jsonl"
    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$CKPT" --data "$DATA" --key-set all --budget 20 --steps 8 \
        --limit 500 --null-fix null_token --constrain-to-span \
        --output "${OUT}/all_b20_span.jsonl"
done

echo "Finished: $(date)"
