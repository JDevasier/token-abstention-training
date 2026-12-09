#!/bin/bash
#SBATCH --job-name=null-transfer
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=02:30:00
#SBATCH --array=0-9%4
#SBATCH --output=jobs/logs/null_transfer_%A_%a.out
#SBATCH --error=jobs/logs/null_transfer_%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"
OUT="${1:-outputs/null_transfer}"
LIMIT=()
if [[ -n "${2:-}" ]]; then
    LIMIT=(--limit "$2")
fi

ARM=(base tat_s42 tat_s43 tat_s44 eos_s42 eos_s43 eos_s44 int25_s42 int25_s43 int25_s44)
arm="${ARM[${SLURM_ARRAY_TASK_ID:-0}]}"
seed="${arm##*_s}"
null_token='<|null|>'
case "$arm" in
    base) model='GSAI-ML/iLLaDA-8B-Instruct'; null_token=eos ;;
    tat_*) model="illada_null_trail_s$seed" ;;
    eos_*) model="illada_eos_s$seed"; null_token=eos ;;
    int25_*) model="illada_null_int25_s$seed" ;;
esac
if [[ "$arm" != base ]]; then
    model="experiments/phase4_dynamic_length/output/$model/checkpoint-final"
fi

echo "Checkpoint $model, arm $arm, abstention token $null_token"
for task in wikievents squad; do
    "$PYTHON" -u scripts/eval_null_transfer.py --task "$task" --model "$model" \
        --null-token "$null_token" --width 20 --batch-size 8 \
        --output "$OUT/$task/$arm.jsonl" "${LIMIT[@]}"
done
