#!/bin/bash
#SBATCH --job-name=sd-zs-prior-ws
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --output=jobs/logs/zs_prior_ws_%j.out
#SBATCH --error=jobs/logs/zs_prior_ws_%j.err

# Variant 1 (empirical per-FE training-prior budgets) + zero-shot unquoted (whitespace) baseline
# on GSAI-ML/iLLaDA-8B-Instruct, unified os_test n=500 split.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"
MODEL="GSAI-ML/iLLaDA-8B-Instruct"
TRAIN="data/fsp/os_train.pkl"
TEST="data/fsp/os_test.pkl"
OUT="outputs/zs_illada_baselines"
mkdir -p "$OUT"

echo "=== Zero-shot comparable baselines on iLLaDA-8B (os_test n=500) ==="
echo "Started: $(date)"

# 1a. Empirical per-FE median token budget (all candidate FEs, unconstrained)
[ -f "$OUT/prior_all_pad.jsonl" ] || $PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "$MODEL" --data "$TEST" \
    --key-set all --budget prior --prior-data "$TRAIN" --prior-min-freq 0.0 \
    --steps 8 --limit 500 --null-fix pad \
    --output "$OUT/prior_all_pad.jsonl"

# 1b. Empirical per-FE median token budget (all candidate FEs, +copy constraint)
[ -f "$OUT/prior_all_pad_constrained.jsonl" ] || $PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "$MODEL" --data "$TEST" \
    --key-set all --budget prior --prior-data "$TRAIN" --prior-min-freq 0.0 \
    --steps 8 --limit 500 --null-fix pad --constrain-to-sentence \
    --output "$OUT/prior_all_pad_constrained.jsonl"

# 1c. Empirical per-FE majority-presence pruning (freq >= 0.5) + median token budget (unconstrained)
[ -f "$OUT/prior_prune50_pad.jsonl" ] || $PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "$MODEL" --data "$TEST" \
    --key-set all --budget prior --prior-data "$TRAIN" --prior-min-freq 0.5 \
    --steps 8 --limit 500 --null-fix pad \
    --output "$OUT/prior_prune50_pad.jsonl"

# 1d. Empirical per-FE majority-presence pruning (freq >= 0.5) + median token budget (+copy)
[ -f "$OUT/prior_prune50_pad_constrained.jsonl" ] || $PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "$MODEL" --data "$TEST" \
    --key-set all --budget prior --prior-data "$TRAIN" --prior-min-freq 0.5 \
    --steps 8 --limit 500 --null-fix pad --constrain-to-sentence \
    --output "$OUT/prior_prune50_pad_constrained.jsonl"

# 2a. Zero-shot unquoted (whitespace mode, N=10, unconstrained)
[ -f "$OUT/ws_all_b10.jsonl" ] || $PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "$MODEL" --data "$TEST" \
    --key-set all --budget 10 --steps 8 --limit 500 --null-fix whitespace \
    --output "$OUT/ws_all_b10.jsonl"

# 2b. Zero-shot unquoted (whitespace mode, N=10, +copy constraint)
[ -f "$OUT/ws_all_b10_constrained.jsonl" ] || $PYTHON experiments/phase2_architecture/run_infill_fe.py \
    --model "$MODEL" --data "$TEST" \
    --key-set all --budget 10 --steps 8 --limit 500 --null-fix whitespace --constrain-to-sentence \
    --output "$OUT/ws_all_b10_constrained.jsonl"

echo "Finished: $(date)"
