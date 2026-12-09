#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=jobs/logs/seed_fullseq_%x_%j.out
#SBATCH --error=jobs/logs/seed_fullseq_%x_%j.err

# Baseline C: Standard Full-Sequence Conditional MDLM SFT on iLLaDA-8B (loss over entire
# assistant JSON response: keys, punctuation, AND value slots, instead of TAT's slot-only loss).
# Usage: sbatch --job-name=sd-fseq-s42 jobs/train_eval_fullseq_seed.sh 42
set -euo pipefail
SEED="$1"
MODEL="GSAI-ML/iLLaDA-8B-Instruct"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"

CKPT_DIR="experiments/phase4_dynamic_length/output/illada_fullseq_s${SEED}"
CKPT="${CKPT_DIR}/checkpoint-final"
OUT="outputs/ft_illada_fullseq_s${SEED}"

echo "=== Baseline C (Full-Sequence MDLM SFT) train+eval: model=${MODEL} seed=${SEED} ==="
echo "Started: $(date)"

$PYTHON experiments/phase4_dynamic_length/train_null_token.py \
    --model "$MODEL" \
    --data data/fsp/os_train.pkl \
    --key-set all --budget 10 \
    --mode quote --loss-scope assistant \
    --null-token "<|null|>" \
    --interior-null-prob 0.0 --contiguous-null-prob 0.5 \
    --lora --epochs 3 --lr 2e-4 --batch-size 2 --grad-accum 8 --seed "$SEED" \
    --output-dir "$CKPT_DIR"

echo "=== Training done ($(date)); starting os_test n=500 eval ==="

for N in 10 20; do
    $PYTHON experiments/phase2_architecture/run_infill_fe.py \
        --model "$CKPT" --data data/fsp/os_test.pkl \
        --key-set all --budget $N --steps 8 --limit 500 --seed "$SEED" \
        --null-fix null_token --null-token "<|null|>" \
        --output "$OUT/all_b${N}.jsonl"
done

$PYTHON experiments/phase3_decoding/tps_sweep.py \
    --model "$CKPT" --data data/fsp/os_test.pkl \
    --key-set all --budget 10 --tps 1,4,all --limit 500 --seed "$SEED" \
    --null-fix null_token --null-token "<|null|>" \
    --outdir "$OUT/tps_b10"

echo "Finished: $(date)"
