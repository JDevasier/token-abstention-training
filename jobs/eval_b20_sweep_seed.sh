#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:H100-80G-HBM3:1
#SBATCH --time=05:00:00
#SBATCH --output=jobs/logs/b20_sweep_%x_%j.out
#SBATCH --error=jobs/logs/b20_sweep_%x_%j.err

# Matched N=20 schedule sweep on FrameNet 1.7 os_test (n=500, batch size 8, 1x H100-80G).
# Usage: sbatch --job-name=b20-tat-s42 jobs/eval_b20_sweep_seed.sh tat 42
# Variants: tat | tat_span | fullseq
set -euo pipefail

VARIANT="$1"
SEED="$2"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"
DATA="data/fsp/os_test.pkl"

echo "=== N=20 sweep: variant=${VARIANT}, seed=${SEED}, host=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "Started: $(date)"

if [ "$VARIANT" = "tat" ]; then
    CKPT="experiments/phase4_dynamic_length/output/illada_null_trail_s${SEED}/checkpoint-final"
    OUT="outputs/ft_illada_null_trail_s${SEED}/tps_b20"
    mkdir -p "$OUT"
    for K in 4 1; do
        $PYTHON experiments/phase2_architecture/run_infill_fe.py \
            --model "$CKPT" --data "$DATA" --key-set all --budget 20 \
            --tokens-per-step "$K" --limit 500 --seed "$SEED" \
            --null-fix null_token --null-token "<|null|>" \
            --output "${OUT}/tps_${K}.jsonl"
    done
elif [ "$VARIANT" = "tat_span" ]; then
    CKPT="experiments/phase4_dynamic_length/output/illada_null_trail_s${SEED}/checkpoint-final"
    OUT="outputs/ft_illada_null_trail_s${SEED}/tps_b20"
    mkdir -p "$OUT"
    for K in 4 1; do
        $PYTHON experiments/phase2_architecture/run_infill_fe.py \
            --model "$CKPT" --data "$DATA" --key-set all --budget 20 \
            --tokens-per-step "$K" --limit 500 --seed "$SEED" \
            --null-fix null_token --null-token "<|null|>" --constrain-to-span \
            --output "${OUT}/tps_${K}_span.jsonl"
    done
elif [ "$VARIANT" = "fullseq" ]; then
    CKPT="experiments/phase4_dynamic_length/output/illada_fullseq_s${SEED}/checkpoint-final"
    OUT_BASE="outputs/ft_illada_fullseq_s${SEED}"
    OUT_TPS="${OUT_BASE}/tps_b20"
    mkdir -p "$OUT_TPS"
    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$CKPT" --data "$DATA" --key-set all --budget 20 \
        --tokens-per-step all --limit 500 --seed "$SEED" \
        --null-fix null_token --null-token "<|null|>" \
        --output "${OUT_BASE}/all_b20_1step.jsonl"
    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$CKPT" --data "$DATA" --key-set all --budget 20 \
        --tokens-per-step all --limit 500 --seed "$SEED" \
        --null-fix null_token --null-token "<|null|>" --constrain-to-span \
        --output "${OUT_BASE}/all_b20_1step_span.jsonl"
    for K in 4 1; do
        $PYTHON experiments/phase2_architecture/run_infill_fe.py \
            --model "$CKPT" --data "$DATA" --key-set all --budget 20 \
            --tokens-per-step "$K" --limit 500 --seed "$SEED" \
            --null-fix null_token --null-token "<|null|>" \
            --output "${OUT_TPS}/tps_${K}.jsonl"
    done
else
    echo "Unknown variant: $VARIANT" >&2
    exit 1
fi

echo "Finished: $(date)"
