#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=jobs/logs/ood_8step_%j.out
#SBATCH --error=jobs/logs/ood_8step_%j.err

# OOD 3-seed TAT iLLaDA-8B 8 steps (N=20 + span) on full Arslan-2020 (n=2,774)
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"
DATA="data/ood_factcheck/arslan_all.pkl"
FRAMES="data/ood_factcheck/custom_frames"
OUT="outputs/ood_factcheck"

echo "=== OOD 8-step TAT iLLaDA (3 seeds, full n=2,774) started: $(date) ==="
for SEED in 42 43 44; do
    CKPT="experiments/phase4_dynamic_length/output/illada_null_trail_s${SEED}/checkpoint-final"
    S_OUT="$OUT/tat_illada_s${SEED}"
    mkdir -p "$S_OUT"
    echo "--- TAT iLLaDA s${SEED}: 8 steps N=20 + span ($(date)) ---"
    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$CKPT" --data "$DATA" --extra-frames-dir "$FRAMES" \
        --key-set all --budget 20 --steps 8 --seed "$SEED" \
        --null-fix null_token --null-token "<|null|>" \
        --constrain-to-span --span-score joint \
        --output "$S_OUT/all_b20_8step_span.jsonl"
done
echo "=== OOD 8-step TAT iLLaDA finished: $(date) ==="
