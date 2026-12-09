#!/bin/bash
#SBATCH --job-name=null-tr-fullseq
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100-80G-HBM3:1
#SBATCH --time=01:00:00
#SBATCH --array=0-2
#SBATCH --output=jobs/logs/null_transfer_fullseq_%A_%a.out
#SBATCH --error=jobs/logs/null_transfer_fullseq_%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"
OUT="outputs/null_transfer"

SEEDS=(42 43 44)
seed="${SEEDS[${SLURM_ARRAY_TASK_ID:-0}]}"
arm="fullseq_s${seed}"
model="experiments/phase4_dynamic_length/output/illada_fullseq_s${seed}/checkpoint-final"

echo "Checkpoint $model, arm $arm, abstention token <|null|>"
echo "Host: $(hostname) | Started: $(date)"
for task in wikievents squad; do
    "$PYTHON" -u scripts/eval_null_transfer.py --task "$task" --model "$model" \
        --null-token '<|null|>' --width 20 --batch-size 8 \
        --output "$OUT/$task/$arm.jsonl"
done
echo "Finished: $(date)"
