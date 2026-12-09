#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=jobs/logs/seed_noinfill_%x_%j.out
#SBATCH --error=jobs/logs/seed_noinfill_%x_%j.err

# Non-infilling MDLM SFT baseline on iLLaDA-8B-Instruct (free JSON generation from a
# 256-token [MASK] canvas, matched 1:1 with Qwen2.5-7B AR SFT and Full-Sequence Infilling SFT).
# Usage: sbatch --job-name=sd-noinfill-s42 jobs/train_eval_noinfill_seed.sh 42
set -euo pipefail
SEED="$1"
MODEL="GSAI-ML/iLLaDA-8B-Instruct"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p jobs/logs
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"

CKPT_DIR="experiments/phase4_dynamic_length/output/illada_noinfill_s${SEED}"
OUT_DIR="outputs/ft_illada_noinfill_s${SEED}"

echo "=== Non-Infilling MDLM SFT train+eval: model=${MODEL} seed=${SEED} ==="
echo "Started: $(date)"

$PYTHON experiments/phase4_dynamic_length/train_eval_mdlm_noinfill.py \
    --model "$MODEL" \
    --train-data data/fsp/os_train.pkl \
    --test-data data/fsp/os_test.pkl \
    --format json_complete \
    --max-new-tokens 256 \
    --limit 500 --sample-seed 0 \
    --lora --epochs 3 --lr 2e-4 --batch-size 2 --grad-accum 8 --eval-batch-size 8 \
    --seed "$SEED" \
    --schedules "1step:1:256,8step:8:256,8step_b32:8:32,4tps:64:32,1tps:256:32" \
    --output-dir "$CKPT_DIR" \
    --eval-outdir "$OUT_DIR"

echo "Finished: $(date)"
