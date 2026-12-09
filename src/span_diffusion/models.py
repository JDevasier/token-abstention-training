"""Model and tokenizer loading for LLaDA, iLLaDA, and fine-tuned checkpoints.

`dllm.utils.get_model` / `get_tokenizer` handle standard LLaDA checkpoints (and fix LLaDA's
chat template), but do not pass `trust_remote_code=True` and crash on `GSAI-ML/iLLaDA-8B-Instruct`
(whose `ILLaDAConfig` is a remote-code model with `mask_token = "<[MASK]>"` at id 5). This module
dispatches cleanly between both families and exposes architecture-aware LoRA targets.
"""

from __future__ import annotations

import shutil
from pathlib import Path


def _is_illada(model_name_or_path: str) -> bool:
    """Detect iLLaDA without invoking AutoConfig(trust_remote_code=True), which would
    clobber dllm's registered LLaDAConfig for standard LLaDA checkpoints."""
    import json

    p = Path(model_name_or_path)
    cfg_file = p / "config.json"
    if cfg_file.is_file():
        data = json.loads(cfg_file.read_text(encoding="utf-8"))
        return data.get("model_type") == "illada"
    return "illada" in model_name_or_path.lower()


def load_model_and_tokenizer(
    model_name_or_path: str,
    *,
    load_in_4bit: bool = False,
    dtype: str = "bfloat16",
):
    """Load (model, tokenizer) for either LLaDA or iLLaDA (base or fine-tuned)."""
    import torch
    import transformers

    if _is_illada(model_name_or_path):
        torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        quant_config = None
        if load_in_4bit:
            quant_config = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        device_map = {"": 0} if torch.cuda.is_available() else None
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            device_map=device_map,
            quantization_config=quant_config,
        )
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            padding_side="right",
        )
        if tokenizer.mask_token is None:
            tokenizer.add_special_tokens({"mask_token": "<[MASK]>"})
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return model, tokenizer

    import dllm

    model = dllm.utils.get_model(
        model_name_or_path=model_name_or_path,
        load_in_4bit=load_in_4bit,
        dtype=dtype,
    )
    tokenizer = dllm.utils.get_tokenizer(model_name_or_path=model_name_or_path)
    return model, tokenizer


def lora_target_modules(model) -> list[str]:
    """Return attention projection names present in `model` (LLaDA uses `attn_out`, others `o_proj`)."""
    names = {n.rsplit(".", 1)[-1] for n, _ in model.named_modules()}
    out_proj = "attn_out" if "attn_out" in names else "o_proj"
    return ["q_proj", "k_proj", "v_proj", out_proj]


def copy_remote_code_files(model, dest_dir: str | Path) -> None:
    """Copy custom HF remote-code .py files next to a locally saved checkpoint so offline
    `from_pretrained(dest_dir, trust_remote_code=True)` works reliably."""
    import inspect

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    seen: set[Path] = set()
    for obj in (model, getattr(model, "config", None)):
        if obj is None:
            continue
        try:
            src = Path(inspect.getfile(type(obj)))
        except TypeError:
            continue
        if "transformers_modules" in src.parts or "huggingface" in str(src):
            for py_file in src.parent.glob("*.py"):
                if py_file not in seen:
                    seen.add(py_file)
                    shutil.copy2(py_file, dest / py_file.name)
