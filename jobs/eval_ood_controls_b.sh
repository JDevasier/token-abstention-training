#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=jobs/logs/ood_controls_b_%j.out
#SBATCH --error=jobs/logs/ood_controls_b_%j.err

# OOD iLLaDA controls (n=2,774, 3 seeds):
#   - Full-Sequence SFT (1 step, N=10/20, unconst + N=20 span)
#   - Unquoted SFT (1 step, N=10/20, whitespace mode)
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

echo "=== OOD Controls B (Full-Seq + Unquoted) started: $(date) ==="

for SEED in 42 43 44; do
    CKPT="experiments/phase4_dynamic_length/output/illada_fullseq_s${SEED}/checkpoint-final"
    S_OUT="$OUT/fullseq_illada_s${SEED}"
    mkdir -p "$S_OUT"
    echo "--- Full-Seq SFT iLLaDA s${SEED} ($(date)) ---"
    for N in 10 20; do
        $PYTHON experiments/phase2_architecture/run_infill_fe.py \
            --model "$CKPT" --data "$DATA" --extra-frames-dir "$FRAMES" \
            --key-set all --budget $N --steps 1 --seed "$SEED" \
            --null-fix null_token --null-token "<|null|>" \
            --output "$S_OUT/all_b${N}_1step.jsonl"
    done
    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$CKPT" --data "$DATA" --extra-frames-dir "$FRAMES" \
        --key-set all --budget 20 --steps 1 --seed "$SEED" \
        --null-fix null_token --null-token "<|null|>" \
        --constrain-to-span --span-score joint \
        --output "$S_OUT/all_b20_1step_span.jsonl"
done

for SEED in 42 43 44; do
    CKPT="experiments/phase4_dynamic_length/output/illada_unquoted_s${SEED}/checkpoint-final"
    S_OUT="$OUT/unquoted_illada_s${SEED}"
    mkdir -p "$S_OUT"
    echo "--- Unquoted SFT iLLaDA s${SEED} ($(date)) ---"
    for N in 10 20; do
        $PYTHON experiments/phase2_architecture/run_infill_fe.py \
            --model "$CKPT" --data "$DATA" --extra-frames-dir "$FRAMES" \
            --key-set all --budget $N --steps 1 --seed "$SEED" \
            --null-fix whitespace \
            --output "$S_OUT/all_b${N}_1step.jsonl"
    done
done

echo "=== OOD Controls B finished: $(date) ==="
