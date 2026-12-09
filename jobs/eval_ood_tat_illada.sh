#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=jobs/logs/ood_tat_illada_%j.out
#SBATCH --error=jobs/logs/ood_tat_illada_%j.err

# Out-of-domain evaluation on full Arslan et al. (2020) fact-checking frames (n=2,774):
#   - Zero-shot base iLLaDA-8B sanity baseline
#   - 3-seed TAT iLLaDA-8B (1 step, N=10 and N=20, unconstrained + contiguous span)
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
mkdir -p "$OUT/zs_illada"

echo "=== OOD TAT iLLaDA + Zero-Shot started: $(date) ==="

echo "--- Zero-Shot iLLaDA-8B: 1 step N=10 (unconst + span) ---"
$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "GSAI-ML/iLLaDA-8B-Instruct" --data "$DATA" --extra-frames-dir "$FRAMES" \
    --key-set all --budget 10 --steps 1 --seed 42 --null-fix pad \
    --output "$OUT/zs_illada/all_b10_1step.jsonl"

$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "GSAI-ML/iLLaDA-8B-Instruct" --data "$DATA" --extra-frames-dir "$FRAMES" \
    --key-set all --budget 10 --steps 1 --seed 42 --null-fix pad \
    --constrain-to-span --span-score joint \
    --output "$OUT/zs_illada/all_b10_1step_span.jsonl"

for SEED in 42 43 44; do
    CKPT="experiments/phase4_dynamic_length/output/illada_null_trail_s${SEED}/checkpoint-final"
    S_OUT="$OUT/tat_illada_s${SEED}"
    mkdir -p "$S_OUT"
    echo "--- TAT iLLaDA s${SEED} ($(date)) ---"
    for N in 10 20; do
        $PYTHON experiments/phase2_architecture/run_infill_fe.py \
            --model "$CKPT" --data "$DATA" --extra-frames-dir "$FRAMES" \
            --key-set all --budget $N --steps 1 --seed "$SEED" \
            --null-fix null_token --null-token "<|null|>" \
            --output "$S_OUT/all_b${N}_1step.jsonl"

        $PYTHON experiments/phase2_architecture/run_infill_fe.py \
            --model "$CKPT" --data "$DATA" --extra-frames-dir "$FRAMES" \
            --key-set all --budget $N --steps 1 --seed "$SEED" \
            --null-fix null_token --null-token "<|null|>" \
            --constrain-to-span --span-score joint \
            --output "$S_OUT/all_b${N}_1step_span.jsonl"
    done
done

echo "=== OOD TAT iLLaDA finished: $(date) ==="
