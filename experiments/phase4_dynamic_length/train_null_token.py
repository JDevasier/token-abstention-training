"""TAT — fine-tune LLaDA to emit a learned `<null>` token at unused slot positions.

Recipe:
  1. Register `<null>` as a special token; resize embeddings; init its row from the pad/EOS
     embedding (already "filler/nothing", so it converges fast).
  2. Build fixed-N infilling targets from os_train.pkl: each value slot = the gold span tokens
     left-aligned, then `<null>` to fill the budget; absent-FE slots = all `<null>`.
  3. MDLM-SFT with dllm's MDLMTrainer, loss on the assistant (JSON) tokens only. The diffusion
     objective masks random subsets of the assistant span each step, so the model learns to fill
     the value positions — and to predict `<null>` where the span has ended.

GPU/training code — mirrors references/dllm/examples/llada/sft.py. Not run in the CPU test suite.

    accelerate launch --num_processes 1 experiments/phase4_dynamic_length/train_null_token.py \
        --model GSAI-ML/LLaDA-8B-Instruct \
        --data data/fsp/os_train.pkl \
        --budget 10 --lora --output-dir experiments/phase4_dynamic_length/output/null_token_b10
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from span_diffusion.data import load_examples
from span_diffusion.framenet import FrameInfoProvider
from span_diffusion.templates import (
    PROMPT_TEMPLATE,
    build_mask_plan,
    build_training_target,
    build_whitespace_training_target,
    select_keys,
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="GSAI-ML/LLaDA-8B-Instruct")
    ap.add_argument("--data", required=True, help="os_train.pkl")
    ap.add_argument("--key-set", choices=["gold", "core", "all"], default="all",
                    help="all/core teaches FE-presence (absent FE -> all-<null> slot); "
                         "gold teaches only within-slot padding")
    ap.add_argument("--budget", default="10",
                    help="Int mask budget per value slot (e.g. 10), or 'oracle' for exact gold span length")
    ap.add_argument("--mode", choices=["quote", "whitespace"], default="quote",
                    help="quote=TAT quoted slots with <|null|>; whitespace=Baseline B unquoted "
                         "JSON slots ('\"span\"' / 'null' + trailing spaces, no new token)")
    ap.add_argument("--loss-scope", choices=["slots", "assistant"], default="slots",
                    help="slots=TAT slot-only diffusion loss (prompt & schema unmasked); "
                         "assistant=Baseline C standard conditional MDLM SFT over full JSON turn")
    ap.add_argument("--null-token", default="<|null|>")
    ap.add_argument("--interior-null-prob", type=float, default=0.25,
                    help="Fraction of multi-token present slots with surplus masks that place "
                         "some <null>s inside the span (plus trailing <null>s when surplus >= 2). "
                         "Set 0.0 for strict right-aligned trailing <null>s only.")
    ap.add_argument("--contiguous-null-prob", type=float, default=0.5,
                    help="Among interior-null slots, fraction using one contiguous interior "
                         "<null> block vs. randomly scattered interior <null>s.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--frame-descriptions-csv", default=None)
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-examples", type=int, default=None,
                    help="Optional cap on training examples (for smoke tests)")
    ap.add_argument("--output-dir", required=True)
    return ap.parse_args()


def build_rows(tokenizer, args, null_id):
    """Token-level {input_ids, labels}: input_ids = fully-filled sequence (span + <null> pad);
    labels = -100 everywhere except the value-slot mask positions, so MDLMTrainer keeps the prompt
    AND fixed JSON schema (keys, quotes, braces) permanently unmasked — matching infilling 1:1."""
    examples = load_examples(args.data)
    if args.max_examples is not None:
        examples = examples[: args.max_examples]
    provider = FrameInfoProvider(args.frame_descriptions_csv)
    mask_id = tokenizer.mask_token_id
    rng = random.Random(args.seed)
    rows = []
    for ex in examples:
        gold = {fe.name: fe.text for fe in ex.fes}
        if args.key_set == "gold":
            keys = select_keys("gold", gold)
            full_gold = gold
        else:
            inv = provider.fe_names(ex.frame, core_only=(args.key_set == "core"))
            keys = select_keys(args.key_set, gold, inv)
            full_gold = {k: gold.get(k, "") for k in keys}  # absent -> "" -> all-<null>
        prompt = PROMPT_TEMPLATE.format(
            frame_info=provider.description(ex.frame), input_sentence=ex.highlighted()
        )
        budget_arg = "oracle" if str(args.budget) == "oracle" else int(args.budget)
        plan = build_mask_plan(tokenizer, full_gold, keys, budget_arg, ex.text, mode=args.mode)
        if plan.total_masks == 0:
            continue

        masked = tokenizer(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt},
                 {"role": "assistant", "content": plan.skeleton}],
                add_generation_prompt=False, tokenize=False,
            ),
            add_special_tokens=False,
        )["input_ids"]
        if masked.count(mask_id) != plan.total_masks:
            continue  # tokenization misaligned; skip
        if args.mode == "whitespace":
            filled = build_whitespace_training_target(tokenizer, plan, masked)
        else:
            filled = build_training_target(
                tokenizer,
                plan,
                masked,
                null_id,
                interior_null_prob=args.interior_null_prob,
                contiguous_prob=args.contiguous_null_prob,
                rng=rng,
            )

        if args.loss_scope == "assistant":
            # Standard conditional MDLM SFT (Baseline C): user prompt unmasked (-100);
            # entire assistant JSON turn (keys, quotes, braces, AND value slots) masked & scored.
            pref_ids = tokenizer(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    add_generation_prompt=True, tokenize=False,
                ),
                add_special_tokens=False,
            )["input_ids"]
            if filled[: len(pref_ids)] != pref_ids:
                continue
            labels = [-100] * len(pref_ids) + filled[len(pref_ids) :]
        else:
            # TAT slot-only loss: keep prompt + fixed JSON syntax unmasked (-100).
            labels = [tok if orig == mask_id else -100 for orig, tok in zip(masked, filled)]
        rows.append({"input_ids": filled, "labels": labels})
    return rows


def main():
    args = parse_args()
    import os
    import datasets
    import torch
    import transformers
    import accelerate.utils.imports as _acc_imp
    import accelerate.utils.other as _acc_other

    # We train on 1 GPU without DeepSpeed; disable accelerate's eager `from deepspeed import ...`
    # probe in extract_model_from_parallel(), which crashes on compute nodes lacking CUDA_HOME.
    _acc_imp._deepspeed_available = False
    _acc_imp.is_deepspeed_available = lambda *a, **kw: False
    _acc_other.is_deepspeed_available = lambda *a, **kw: False

    import dllm
    from span_diffusion.models import (
        copy_remote_code_files,
        load_model_and_tokenizer,
        lora_target_modules,
    )

    model, tokenizer = load_model_and_tokenizer(
        args.model, load_in_4bit=args.load_in_4bit
    )

    null_id = None
    if args.mode == "quote" and args.null_token:
        # 1) Register <null> and init its embedding from the pad/EOS row.
        # Only resize if the new token exceeds the existing embedding table (both LLaDA's 126464
        # and iLLaDA's 155136 tables already have spare reserved rows, so never shrink them).
        n_added = tokenizer.add_special_tokens({"additional_special_tokens": [args.null_token]})
        null_id = tokenizer.convert_tokens_to_ids(args.null_token)
        init_from = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        emb_mod = model.get_input_embeddings()
        if len(tokenizer) > emb_mod.weight.shape[0]:
            model.resize_token_embeddings(len(tokenizer))
            emb_mod = model.get_input_embeddings()
        if n_added:
            with torch.no_grad():
                emb_mod.weight[null_id] = emb_mod.weight[init_from].clone()
                out_mod = model.get_output_embeddings()
                if out_mod is not None and out_mod.weight is not emb_mod.weight:
                    out_mod.weight[null_id] = out_mod.weight[init_from].clone()
        print(f"<null> id = {null_id} (added={bool(n_added)}, emb_rows={emb_mod.weight.shape[0]})")
    else:
        print("mode=whitespace: skipping <null> registration (no vocabulary/embedding changes)")

    if args.lora:
        from peft import LoraConfig, get_peft_model

        targets = lora_target_modules(model)
        print(f"LoRA target_modules = {targets}")
        # Omit task_type="CAUSAL_LM" (matching dllm's load_peft): ILLaDAForCausalLM does not
        # define prepare_inputs_for_generation, which PeftModelForCausalLM looks up in __init__.
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=targets,
        ))
        if null_id is not None:
            # Unfreeze input/output embeddings and mask grads to ONLY the <null> row so the
            # new token trains cleanly without drifting existing vocab or touching block MLP layers.
            def _only_null_row(grad):
                out = torch.zeros_like(grad)
                out[null_id] = grad[null_id]
                return out

            in_w = model.get_input_embeddings().weight
            in_w.requires_grad_(True)
            in_w.register_hook(_only_null_row)
            out_mod = model.get_output_embeddings()
            if out_mod is not None and out_mod.weight is not in_w:
                out_mod.weight.requires_grad_(True)
                out_mod.weight.register_hook(_only_null_row)
        model.print_trainable_parameters()

    rows = build_rows(tokenizer, args, null_id)
    print(f"built {len(rows)} training rows (mode={args.mode}, loss_scope={args.loss_scope}, "
          f"budget={args.budget}, key_set={args.key_set}, "
          f"interior_null_prob={args.interior_null_prob}, contiguous_null_prob={args.contiguous_null_prob})")
    train_ds = datasets.Dataset.from_list(rows)

    targs = dllm.core.trainers.MDLMConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        bf16=torch.cuda.is_available(),
        group_by_length=True,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        logging_steps=50,
        seed=args.seed,
    )
    trainer = dllm.core.trainers.MDLMTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        args=targs,
        data_collator=dllm.utils.NoAttentionMaskWrapper(
            transformers.DataCollatorForSeq2Seq(
                tokenizer, return_tensors="pt", padding=True,
                label_pad_token_id=-100,
            )
        ),
    )
    trainer.train()

    final = str(Path(args.output_dir) / "checkpoint-final")
    # Merge LoRA + updated <null> embedding rows into a standalone HF checkpoint so
    # run_infill_fe.py loads it directly with zero PEFT/vocab-size friction.
    to_save = model.merge_and_unload() if args.lora else model
    to_save.save_pretrained(final)
    tokenizer.save_pretrained(final)
    copy_remote_code_files(to_save, final)
    print(f"saved standalone checkpoint to {final}")


if __name__ == "__main__":
    main()
