#!/bin/bash
#SBATCH --job-name=sd-ev-dreamon
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=6:00:00
#SBATCH --output=jobs/logs/eval_dreamon_ft_%j.out
#SBATCH --error=jobs/logs/eval_dreamon_ft_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${HF_HOME:-}" ] && ! mkdir -p "$HF_HOME" 2>/dev/null; then
    export HF_HOME="$HOME/.cache/huggingface"
fi
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python}"
DATA="data/fsp/os_test.pkl"
BASE="Dream-org/DreamOn-v0-7B"
ADAPTER="experiments/phase4_dynamic_length/output/dreamon_ft/adapter-epoch2"
CKPT="experiments/phase4_dynamic_length/output/dreamon_ft/checkpoint-final"
OUT="outputs/ft_dreamon"

# If training saved adapter-epoch2 before merging, merge once into checkpoint-final now.
if [ ! -f "$CKPT/model.safetensors.index.json" ] && [ ! -f "$CKPT/model.safetensors" ] && [ -d "$ADAPTER" ]; then
    echo "=== Merging $ADAPTER -> $CKPT ==="
    $PYTHON - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "src")
import accelerate.utils.imports as _acc_imp
import accelerate.utils.other as _acc_other
_acc_imp._deepspeed_available = False
_acc_imp.is_deepspeed_available = lambda *a, **kw: False
_acc_other.is_deepspeed_available = lambda *a, **kw: False

import torch
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer
from span_diffusion.models import copy_remote_code_files

base = "Dream-org/DreamOn-v0-7B"
adapter = "experiments/phase4_dynamic_length/output/dreamon_ft/adapter-epoch2"
dest = "experiments/phase4_dynamic_length/output/dreamon_ft/checkpoint-final"

tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
model = AutoModel.from_pretrained(base, torch_dtype=torch.bfloat16, trust_remote_code=True)
model = PeftModel.from_pretrained(model, adapter)
merged = model.merge_and_unload()
gen_cfg = getattr(merged, "generation_config", None)
if gen_cfg is not None:
    type(gen_cfg).validate = lambda self, *a, **kw: None
Path(dest).mkdir(parents=True, exist_ok=True)
merged.save_pretrained(dest)
tok.save_pretrained(dest)
copy_remote_code_files(merged, dest)
print("Merged standalone DreamOn checkpoint to", dest)
PY
fi

echo "=== Eval fine-tuned DreamOn-v0-7B (<delete>-to-empty, n=200) ==="
echo "Checkpoint: $CKPT"
echo "Started: $(date)"

$PYTHON experiments/phase4_dynamic_length/run_dreamon.py \
    --model "$CKPT" --data "$DATA" \
    --key-set gold --seed-masks 2 --max-new-tokens 32 --limit 200 \
    --output "$OUT/gold.jsonl"

$PYTHON experiments/phase4_dynamic_length/run_dreamon.py \
    --model "$CKPT" --data "$DATA" \
    --key-set all --seed-masks 2 --max-new-tokens 32 --limit 200 \
    --output "$OUT/all.jsonl"

echo "Finished: $(date)"
