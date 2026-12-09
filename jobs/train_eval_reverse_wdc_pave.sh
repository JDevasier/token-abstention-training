#!/bin/bash
#SBATCH --job-name=tat-rev-sq10k-wdc5x
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:H100-80G-HBM3:1
#SBATCH --time=06:00:00
#SBATCH --output=jobs/logs/rev_transfer_%x_%j.out
#SBATCH --error=jobs/logs/rev_transfer_%x_%j.err

# Non-Event Reverse Cross-Task Abstention Transfer:
# Train iLLaDA-8B with TAT on 10k SQuAD 2.0 + 5x WDC-PAVE (zero FrameNet, zero WikiEvents),
# then evaluate zero-shot on FrameNet 1.7 os_test (n=500), zero-shot on WikiEvents test (365),
# and in-domain sanity check on WDC-PAVE test (354).
set -euo pipefail
SEED="${1:-42}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"

CKPT_DIR="experiments/phase4_dynamic_length/output/rev_sq10k_wdc5x_s${SEED}"
CKPT="${CKPT_DIR}/checkpoint-final"
OUT="outputs/null_transfer/reverse_sq10k_wdc5x_s${SEED}"
mkdir -p "$OUT"

echo "=== Reverse Transfer TAT (10k SQuAD + 5x WDC-PAVE, seed=${SEED}) ==="
echo "Host: $(hostname) | Started: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$PYTHON" -u scripts/train_null_reverse_transfer.py \
    --model GSAI-ML/iLLaDA-8B-Instruct \
    --squad-n 10000 \
    --wikievents-repeat 0 \
    --wdc-pave-repeat 5 \
    --budget 10 \
    --null-token "<|null|>" \
    --interior-null-prob 0.0 \
    --epochs 3 \
    --lr 2e-4 \
    --batch-size 2 \
    --grad-accum 8 \
    --seed "$SEED" \
    --output-dir "$CKPT_DIR"

echo "=== Training finished ($(date)); evaluating zero-shot on FrameNet 1.7 os_test (n=500) ==="

for N in 10 20; do
    for S in 1 8; do
        echo "--- FrameNet os_test: N=${N}, steps=${S}, unconstrained ---"
        "$PYTHON" -u experiments/phase2_architecture/run_infill_fe.py \
            --model "$CKPT" --data data/fsp/os_test.pkl \
            --key-set all --budget "$N" --steps "$S" --limit 500 --seed "$SEED" \
            --null-fix null_token --null-token "<|null|>" \
            --output "$OUT/fn_all_b${N}_s${S}.jsonl"

        echo "--- FrameNet os_test: N=${N}, steps=${S}, span-constrained ---"
        "$PYTHON" -u experiments/phase2_architecture/run_infill_fe.py \
            --model "$CKPT" --data data/fsp/os_test.pkl \
            --key-set all --budget "$N" --steps "$S" --limit 500 --seed "$SEED" \
            --null-fix null_token --null-token "<|null|>" --constrain-to-span \
            --output "$OUT/fn_all_b${N}_s${S}_span.jsonl"
    done
done

echo "=== Zero-shot non-event -> event transfer on WikiEvents test (365 events, 1-step N=20) ==="
"$PYTHON" -u scripts/eval_null_transfer.py \
    --task wikievents \
    --model "$CKPT" \
    --null-token "<|null|>" \
    --output "$OUT/wikievents_test_zeroshot.jsonl"

echo "=== In-domain sanity check on WDC-PAVE test (354 products, 1-step N=20) ==="
"$PYTHON" -u scripts/eval_null_transfer.py \
    --task wdc_pave \
    --model "$CKPT" \
    --null-token "<|null|>" \
    --output "$OUT/wdc_pave_test_in_domain.jsonl"

echo "Finished: $(date)"
