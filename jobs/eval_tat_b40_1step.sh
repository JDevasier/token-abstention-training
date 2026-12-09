#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:H100-80G-HBM3:1
#SBATCH --time=00:20:00
#SBATCH --output=jobs/logs/tat_b40_1step_%j.out
#SBATCH --error=jobs/logs/tat_b40_1step_%j.err

# Zero-shot slot expansion to N=40 (1-step greedy & span-constrained) on FrameNet 1.7 os_test (n=500)
# across all 3 TAT iLLaDA-8B seeds (42, 43, 44).
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HOME="$HOME/.cache/huggingface"
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"
DATA="data/fsp/os_test.pkl"

echo "=== TAT iLLaDA-8B N=40 1-step (seeds 42, 43, 44), host=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "Started: $(date)"

for SEED in 42 43 44; do
    CKPT="experiments/phase4_dynamic_length/output/illada_null_trail_s${SEED}/checkpoint-final"
    OUT="outputs/ft_illada_null_trail_s${SEED}"
    mkdir -p "$OUT"
    echo "--- Seed ${SEED}: N=40 1-step greedy ---"
    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$CKPT" --data "$DATA" --key-set all --budget 40 \
        --tokens-per-step all --limit 500 --seed "$SEED" \
        --null-fix null_token --null-token "<|null|>" \
        --output "${OUT}/all_b40_1step.jsonl"
    echo "--- Seed ${SEED}: N=40 1-step + span ---"
    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$CKPT" --data "$DATA" --key-set all --budget 40 \
        --tokens-per-step all --limit 500 --seed "$SEED" \
        --null-fix null_token --null-token "<|null|>" --constrain-to-span \
        --output "${OUT}/all_b40_1step_span.jsonl"
done

echo "Finished: $(date)"
