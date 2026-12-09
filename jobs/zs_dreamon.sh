#!/bin/bash
#SBATCH --job-name=sd-zs-dreamon
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=6:00:00
#SBATCH --output=jobs/logs/zs_dreamon_%j.out
#SBATCH --error=jobs/logs/zs_dreamon_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
PYTHON="${PYTHON:-python}"
DATA="data/fsp/os_test.pkl"

echo "=== Zero-shot DreamOn-v0-7B (sorted keys, n=200) ==="
echo "Started: $(date)"

$PYTHON experiments/phase4_dynamic_length/run_dreamon.py \
    --model Dream-org/DreamOn-v0-7B --data "$DATA" \
    --key-set gold --seed-masks 2 --max-new-tokens 32 --limit 200 \
    --output outputs/zs_dreamon/gold.jsonl

$PYTHON experiments/phase4_dynamic_length/run_dreamon.py \
    --model Dream-org/DreamOn-v0-7B --data "$DATA" \
    --key-set all --seed-masks 2 --max-new-tokens 32 --limit 200 \
    --output outputs/zs_dreamon/all.jsonl

echo "Finished: $(date)"
