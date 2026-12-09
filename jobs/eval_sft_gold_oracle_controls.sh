#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=jobs/logs/sft_gold_oracle_controls_%j.out
#SBATCH --error=jobs/logs/sft_gold_oracle_controls_%j.err

# Eval-only SFT controls on Gold-Role / Oracle-Length (no new training):
#   Part A: Existing Full-Sequence SFT (illada_fullseq_s42) on gold_oracle (unconst, forbid-null, span)
#   Part B: Existing TAT (illada_null_trail_s42) on gold_oracle with --forbid-null (unconst, span)
#   Part C: Existing Native-EOS SFT (illada_eos_s42) on gold_oracle (unconst)
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"

echo "=== Eval-Only SFT Gold-Oracle Controls started: $(date) ==="

# -----------------------------------------------------------------------------
# Part A: Existing Full-Sequence SFT (illada_fullseq_s42) on gold_oracle
# -----------------------------------------------------------------------------
FSEQ_CKPT="experiments/phase4_dynamic_length/output/illada_fullseq_s42/checkpoint-final"
FSEQ_OUT="outputs/ft_illada_fullseq_s42"
mkdir -p "$FSEQ_OUT"

echo "--- [A1] Full-Sequence SFT s42: gold_oracle (unconstrained, 8 steps) ---"
$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "$FSEQ_CKPT" --data data/fsp/os_test.pkl \
    --key-set gold --budget oracle --steps 8 --limit 500 --seed 42 \
    --null-fix null_token --null-token "<|null|>" \
    --output "$FSEQ_OUT/gold_oracle_s8.jsonl"

echo "--- [A2] Full-Sequence SFT s42: gold_oracle (--forbid-null, 8 steps) ---"
$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "$FSEQ_CKPT" --data data/fsp/os_test.pkl \
    --key-set gold --budget oracle --steps 8 --limit 500 --seed 42 \
    --null-fix null_token --null-token "<|null|>" --forbid-null \
    --output "$FSEQ_OUT/gold_oracle_s8_nonull.jsonl"

echo "--- [A3] Full-Sequence SFT s42: gold_oracle (+ contiguous span, 8 steps) ---"
$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "$FSEQ_CKPT" --data data/fsp/os_test.pkl \
    --key-set gold --budget oracle --steps 8 --limit 500 --seed 42 \
    --null-fix null_token --null-token "<|null|>" \
    --constrain-to-span --span-score joint \
    --output "$FSEQ_OUT/gold_oracle_s8_span.jsonl"

# -----------------------------------------------------------------------------
# Part B: Existing TAT (illada_null_trail_s42) on gold_oracle with --forbid-null
# -----------------------------------------------------------------------------
TAT_CKPT="experiments/phase4_dynamic_length/output/illada_null_trail_s42/checkpoint-final"
TAT_OUT="outputs/ft_illada_null_trail_s42"

echo "--- [B1] TAT s42: gold_oracle (--forbid-null, unconstrained, 8 steps) ---"
$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "$TAT_CKPT" --data data/fsp/os_test.pkl \
    --key-set gold --budget oracle --steps 8 --limit 500 --seed 42 \
    --null-fix null_token --null-token "<|null|>" --forbid-null \
    --output "$TAT_OUT/gold_oracle_s8_nonull.jsonl"

echo "--- [B2] TAT s42: gold_oracle (--forbid-null + contiguous span, 8 steps) ---"
$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "$TAT_CKPT" --data data/fsp/os_test.pkl \
    --key-set gold --budget oracle --steps 8 --limit 500 --seed 42 \
    --null-fix null_token --null-token "<|null|>" --forbid-null \
    --constrain-to-span --span-score joint \
    --output "$TAT_OUT/gold_oracle_s8_span_nonull.jsonl"

# -----------------------------------------------------------------------------
# Part C: Existing Native-EOS SFT (illada_eos_s42) on gold_oracle
# -----------------------------------------------------------------------------
EOS_CKPT="experiments/phase4_dynamic_length/output/illada_eos_s42/checkpoint-final"
EOS_OUT="outputs/ft_illada_eos_s42"
mkdir -p "$EOS_OUT"

echo "--- [C1] Native-EOS SFT s42: gold_oracle (unconstrained, 8 steps) ---"
$PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "$EOS_CKPT" --data data/fsp/os_test.pkl \
    --key-set gold --budget oracle --steps 8 --limit 500 --seed 42 \
    --null-fix null_token --null-token "<[EOS]>" \
    --output "$EOS_OUT/gold_oracle_s8.jsonl"

echo "=== Eval-Only SFT Gold-Oracle Controls finished: $(date) ==="
