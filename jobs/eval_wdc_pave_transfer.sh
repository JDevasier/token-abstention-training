#!/bin/bash
#SBATCH --job-name=wdc-pave-fwd
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100-80G-HBM3:1
#SBATCH --time=01:30:00
#SBATCH --output=jobs/logs/wdc_pave_fwd_%j.out
#SBATCH --error=jobs/logs/wdc_pave_fwd_%j.err

# Forward cross-task abstention transfer on WDC-PAVE (354 products, 5,465 slots):
# Evaluates base iLLaDA-8B + 3 seeds each of TAT, Full-Seq, EOS, and 25% Interior.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"
OUT="outputs/null_transfer"

echo "=== WDC-PAVE Forward Transfer (all 13 arms) ==="
echo "Host: $(hostname) | Started: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

ARMS=(
    base
    tat_s42 tat_s43 tat_s44
    fullseq_s42 fullseq_s43 fullseq_s44
    eos_s42 eos_s43 eos_s44
    int25_s42 int25_s43 int25_s44
)

for arm in "${ARMS[@]}"; do
    seed="${arm##*_s}"
    null_token='<|null|>'
    case "$arm" in
        base) model='GSAI-ML/iLLaDA-8B-Instruct'; null_token=eos ;;
        tat_*) model="illada_null_trail_s$seed" ;;
        fullseq_*) model="illada_fullseq_s$seed" ;;
        eos_*) model="illada_eos_s$seed"; null_token=eos ;;
        int25_*) model="illada_null_int25_s$seed" ;;
    esac
    if [[ "$arm" != base ]]; then
        model="experiments/phase4_dynamic_length/output/$model/checkpoint-final"
    fi
    echo "--- arm=$arm | model=$model | null=$null_token ---"
    "$PYTHON" -u scripts/eval_null_transfer.py \
        --task wdc_pave \
        --model "$model" \
        --null-token "$null_token" \
        --width 20 \
        --batch-size 8 \
        --output "$OUT/wdc_pave/$arm.jsonl"
done

echo "=== Analyzing squad + wikievents + wdc_pave ==="
"$PYTHON" -u scripts/analyze_null_transfer.py --tasks squad wikievents wdc_pave

echo "Finished: $(date)"
