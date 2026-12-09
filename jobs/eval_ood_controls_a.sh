#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=jobs/logs/ood_controls_a_%j.out
#SBATCH --error=jobs/logs/ood_controls_a_%j.err

# OOD iLLaDA controls (n=2,774, 3 seeds):
#   - 25% Interior Padding (1 step, N=10/20, unconst + span)
#   - Native EOS Control (1 step, N=10/20, unconst + N=20 span)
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

echo "=== OOD Controls A (Interior + Native EOS) started: $(date) ==="

for SEED in 42 43 44; do
    if [ "$SEED" -eq 42 ]; then
        CKPT="experiments/phase4_dynamic_length/output/illada_null_int25_s42/checkpoint-final"
    else
        CKPT="experiments/phase4_dynamic_length/output/illada_null_int25_s${SEED}/checkpoint-final"
    fi
    S_OUT="$OUT/int25_illada_s${SEED}"
    mkdir -p "$S_OUT"
    echo "--- 25% Interior iLLaDA s${SEED} ($(date)) ---"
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

for SEED in 42 43 44; do
    CKPT="experiments/phase4_dynamic_length/output/illada_eos_s${SEED}/checkpoint-final"
    S_OUT="$OUT/eos_illada_s${SEED}"
    mkdir -p "$S_OUT"
    echo "--- Native EOS iLLaDA s${SEED} ($(date)) ---"
    for N in 10 20; do
        $PYTHON experiments/phase2_architecture/run_infill_fe.py \
            --model "$CKPT" --data "$DATA" --extra-frames-dir "$FRAMES" \
            --key-set all --budget $N --steps 1 --seed "$SEED" \
            --null-fix null_token --null-token "<[EOS]>" \
            --output "$S_OUT/all_b${N}_1step.jsonl"
    done
    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$CKPT" --data "$DATA" --extra-frames-dir "$FRAMES" \
        --key-set all --budget 20 --steps 1 --seed "$SEED" \
        --null-fix null_token --null-token "<[EOS]>" \
        --constrain-to-span --span-score joint \
        --output "$S_OUT/all_b20_1step_span.jsonl"
done

echo "=== OOD Controls A finished: $(date) ==="
