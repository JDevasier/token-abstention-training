#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=jobs/logs/ood_did_tat_%j.out
#SBATCH --error=jobs/logs/ood_did_tat_%j.err

# OOD Paired DiD (1 tok/step, N=10, n=500 stratified, 3 seeds): TAT iLLaDA-8B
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

echo "=== OOD DiD TAT 1 tok/step (3 seeds, n=500) started: $(date) ==="
for SEED in 42 43 44; do
    TAT_CKPT="experiments/phase4_dynamic_length/output/illada_null_trail_s${SEED}/checkpoint-final"
    mkdir -p "$OUT/tat_illada_s${SEED}"
    echo "--- TAT s${SEED} 1 tok/step ($(date)) ---"
    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$TAT_CKPT" --data "$DATA" --extra-frames-dir "$FRAMES" \
        --key-set all --budget 10 --tokens-per-step 1 --limit 500 --sample-seed 0 --seed "$SEED" \
        --null-fix null_token --null-token "<|null|>" \
        --output "$OUT/tat_illada_s${SEED}/sub500_b10_tps1.jsonl"
done
echo "=== OOD DiD TAT finished: $(date) ==="
