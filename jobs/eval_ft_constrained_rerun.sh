#!/bin/bash
#SBATCH --job-name=sd-ev-const-fix
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --output=jobs/logs/eval_ft_constrained_fix_%j.out
#SBATCH --error=jobs/logs/eval_ft_constrained_fix_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
PYTHON="${PYTHON:-python}"
DATA="data/fsp/os_test.pkl"

echo "=== Re-run fine-tuned constrained evals (after bare-word BPE + empty-dict fixes) ==="
echo "Started: $(date)"

for PAIR in \
    "experiments/phase4_dynamic_length/output/illada_null_int25_s42/checkpoint-final outputs/ft_illada_null_int25" \
    "experiments/phase4_dynamic_length/output/llada_null_int25_s42/checkpoint-final outputs/ft_llada_null_int25" \
    "experiments/phase4_dynamic_length/output/llada_null_trail_s42/checkpoint-final outputs/ft_llada_null_trail"
do
    set -- $PAIR
    CKPT="$1"
    OUT="$2"
    echo ">>> $CKPT -> $OUT"
    for N in 10 20; do
        $PYTHON experiments/phase2_architecture/run_infill_fe.py \
            --model "$CKPT" --data "$DATA" \
            --key-set all --budget $N --steps 8 --limit 500 \
            --null-fix null_token --null-token "<|null|>" --constrain-to-sentence \
            --output "$OUT/all_b${N}_constrained.jsonl"
    done
    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$CKPT" --data "$DATA" \
        --key-set all --budget 10 --tokens-per-step all --limit 500 \
        --null-fix null_token --null-token "<|null|>" --constrain-to-sentence \
        --output "$OUT/tps_b10_constrained/tps_all.jsonl"
done

echo "Finished: $(date)"
