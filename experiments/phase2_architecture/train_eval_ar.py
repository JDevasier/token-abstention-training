"""Matched autoregressive LoRA SFT + evaluation baseline (e.g. Qwen2.5-7B-Instruct)
on the exact same FrameNet 1.7 os_train / os_test (n=500, sample-seed 0) split,
prompt template, LoRA config, and evaluate.py scorer as TAT.

Supports both JSON-Complete (all candidate FEs with "" for absent roles, matching TAT's
All-FE schema) and JSON-Existing (only present FEs, matching Devasier et al. 2025).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from span_diffusion import evaluate as ev
from span_diffusion.data import load_examples, subsample
from span_diffusion.framenet import FrameInfoProvider
from span_diffusion.templates import PROMPT_TEMPLATE, parse_filled, select_keys


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--train-data", default="data/fsp/os_train.pkl")
    ap.add_argument("--test-data", default="data/fsp/os_test.pkl")
    ap.add_argument("--format", choices=["json_complete", "json_existing"], default="json_complete")
    ap.add_argument("--extra-frames-dir", default=None,
                    help="Optional directory of custom FrameNet-format XML frame definitions")
    ap.add_argument("--limit", type=int, default=500,
                    help="Max eval examples (0 or negative = full dataset)")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--constrain-schema", action="store_true",
                    help="Require every frame role exactly once with string values during decoding")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gradient-checkpointing", action="store_true",
                    help="Enable gradient checkpointing during training (recommended for 14B/32B)")
    ap.add_argument("--train-only", action="store_true",
                    help="Train and save merged checkpoint, then exit without running evaluation")
    ap.add_argument("--eval-only", action="store_true", help="Skip training (zero-shot or saved ckpt)")
    ap.add_argument("--method-label", default=None,
                    help="Override summary 'method' label (e.g. ar_sft when evaluating a saved ckpt)")
    ap.add_argument("--model-label", default=None,
                    help="Override summary 'model' label (e.g. Qwen/Qwen2.5-32B-Instruct)")
    ap.add_argument("--output-dir", required=True, help="Checkpoint output dir (ignored if --eval-only)")
    ap.add_argument("--eval-output", required=True, help="JSONL predictions output path")
    return ap.parse_args()


def _format_target(ex, provider, fmt: str) -> str:
    gold = {fe.name: fe.text for fe in ex.fes}
    if fmt == "json_complete":
        keys = select_keys("all", gold, provider.fe_names(ex.frame, core_only=False))
        obj = {k: gold.get(k, "") for k in keys}
    else:
        keys = select_keys("gold", gold)
        obj = {k: gold[k] for k in keys}
    return f"```json\n{json.dumps(obj, ensure_ascii=False)}\n```"


def build_train_rows(tokenizer, examples, provider, fmt: str):
    rows = []
    for ex in examples:
        prompt = PROMPT_TEMPLATE.format(
            frame_info=provider.description(ex.frame),
            input_sentence=ex.highlighted(),
        )
        target = _format_target(ex, provider, fmt)
        pref_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
        )
        full_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": target}],
            add_generation_prompt=False,
            tokenize=False,
        )
        pref_ids = tokenizer(pref_str, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"]
        if full_ids[: len(pref_ids)] != pref_ids:
            continue
        labels = [-100] * len(pref_ids) + full_ids[len(pref_ids) :]
        rows.append({"input_ids": full_ids, "labels": labels})
    return rows


def evaluate_model(model, tokenizer, test_examples, provider, args):
    import torch

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    items = []
    for ex in test_examples:
        gold = {fe.name: fe.text for fe in ex.fes}
        inv = set(provider.fe_names(ex.frame, core_only=False))
        prompt = PROMPT_TEMPLATE.format(
            frame_info=provider.description(ex.frame),
            input_sentence=ex.highlighted(),
        )
        pref = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
        )
        items.append({"ex": ex, "gold": gold, "inv": inv, "pref": pref})

    model.eval()
    if getattr(model, "config", None) is not None:
        model.config.use_cache = True
    if getattr(model, "is_gradient_checkpointing", False):
        model.gradient_checkpointing_disable()
    preds, raw_texts, gen_tok_counts, prompt_tok_counts = [], [], [], []
    n_strict_valid = 0
    schema_compiler = None
    constraint_backend = None
    if args.constrain_schema:
        from span_diffusion.ar_constraints import (
            build_schema_compiler,
            constraint_backend_label,
        )
        vocab_size = getattr(getattr(model, "config", None), "vocab_size", None)
        schema_compiler = build_schema_compiler(tokenizer, vocab_size=vocab_size)
        constraint_backend = constraint_backend_label()
    t0 = time.time()
    for start in range(0, len(items), args.eval_batch_size):
        batch = items[start : start + args.eval_batch_size]
        enc = tokenizer(
            [it["pref"] for it in batch],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(model.device)
        in_len = enc["input_ids"].shape[1]
        generation_kwargs = {}
        if args.constrain_schema:
            generation_kwargs["logits_processor"] = [
                schema_compiler.build_logits_processor([it["inv"] for it in batch])
            ]
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                **generation_kwargs,
            )
        for idx_b, seq in enumerate(out):
            gen_ids = seq[in_len:].tolist()
            # trim after first eos
            if tokenizer.eos_token_id in gen_ids:
                gen_ids = gen_ids[: gen_ids.index(tokenizer.eos_token_id)]
            gen_tok_counts.append(len(gen_ids))
            prompt_tok_counts.append(int(enc["attention_mask"][idx_b].sum().item()))
            txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
            raw_texts.append(txt)
            # Check strict JSON parse validity (inside ```json block if present)
            import re
            blocks = re.findall(r"```json\s*(.*?)\s*```", txt, re.DOTALL)
            raw_json = blocks[-1] if blocks else txt.strip()
            try:
                parsed = json.loads(raw_json)
                if isinstance(parsed, dict):
                    n_strict_valid += 1
            except Exception:
                pass
            preds.append(parse_filled(txt, tokenizer))
        done = min(len(items), start + len(batch))
        if done % 80 == 0 or done == len(items):
            print(f"  AR eval {done}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)

    elapsed = time.time() - t0
    res = ev.score(preds, [it["gold"] for it in items], [it["inv"] for it in items])
    summary = {
        "model": args.model_label or args.model,
        "method": args.method_label or ("ar_sft" if not args.eval_only else "ar_zs"),
        "format": args.format,
        "constrain_schema": args.constrain_schema,
        "constraint_backend": constraint_backend,
        "sample_seed": args.sample_seed,
        "seed": args.seed,
        "n": res.n_examples,
        "exact": res.exact,
        "partial": res.partial,
        "valid_json_rate": res.valid_json_rate,
        "strict_valid_json_rate": round(n_strict_valid / max(1, len(items)), 4),
        "hallucinated_fe_rate": res.hallucinated_fe_rate,
        "mean_prompt_tokens": round(sum(prompt_tok_counts) / len(prompt_tok_counts), 1),
        "mean_gen_tokens": round(sum(gen_tok_counts) / len(gen_tok_counts), 1),
        "eval_batch_size": args.eval_batch_size,
        "seconds": round(elapsed, 1),
        "ms_per_ex": round(1000.0 * elapsed / len(items), 1),
    }
    print("\n=== AR RESULT ===")
    print(json.dumps(summary, indent=2))
    os.makedirs(os.path.dirname(args.eval_output) or ".", exist_ok=True)
    with open(args.eval_output, "w", encoding="utf-8") as f:
        f.write(json.dumps({"__summary__": summary}) + "\n")
        for it, pred, raw, gtok, ptok in zip(items, preds, raw_texts, gen_tok_counts, prompt_tok_counts):
            f.write(
                json.dumps(
                    {
                        "idx": it["ex"].idx,
                        "frame": it["ex"].frame,
                        "gold": it["gold"],
                        "pred": pred,
                        "prompt_tokens": ptok,
                        "gen_tokens": gtok,
                        "raw": raw,
                    }
                )
                + "\n"
            )
    print(f"Wrote {args.eval_output}")


def main():
    args = parse_args()
    if args.constrain_schema and args.format != "json_complete":
        raise ValueError("Schema constraints require --format json_complete")
    import datasets
    import torch
    import transformers
    import accelerate.utils.imports as _acc_imp
    import accelerate.utils.other as _acc_other

    _acc_imp._deepspeed_available = False
    _acc_imp.is_deepspeed_available = lambda *a, **kw: False
    _acc_other.is_deepspeed_available = lambda *a, **kw: False

    transformers.set_seed(args.seed)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="auto"
    )
    provider = FrameInfoProvider(None, extra_frames_dir=args.extra_frames_dir)

    if not args.eval_only:
        from peft import LoraConfig, get_peft_model

        if args.gradient_checkpointing:
            model.config.use_cache = False
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()

        model = get_peft_model(
            model,
            LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                task_type="CAUSAL_LM",
            ),
        )
        model.print_trainable_parameters()
        train_ex = load_examples(args.train_data)
        rows = build_train_rows(tokenizer, train_ex, provider, args.format)
        print(f"Built {len(rows)} AR training rows (format={args.format})", flush=True)
        train_ds = datasets.Dataset.from_list(rows)

        targs = transformers.TrainingArguments(
            output_dir=args.output_dir,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            weight_decay=0.0,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            gradient_checkpointing=args.gradient_checkpointing,
            bf16=True,
            group_by_length=True,
            eval_strategy="no",
            save_strategy="no",
            report_to="none",
            logging_steps=100,
            seed=args.seed,
        )
        trainer = transformers.Trainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=train_ds,
            args=targs,
            data_collator=transformers.DataCollatorForSeq2Seq(
                tokenizer, return_tensors="pt", padding=True, label_pad_token_id=-100
            ),
        )
        trainer.train()
        model = model.merge_and_unload()
        final = str(Path(args.output_dir) / "checkpoint-final")
        model.save_pretrained(final)
        tokenizer.save_pretrained(final)
        print(f"Saved merged AR checkpoint to {final}", flush=True)
        if args.train_only:
            return

    limit = args.limit if (args.limit is not None and args.limit > 0) else None
    test_ex = subsample(load_examples(args.test_data), limit, args.sample_seed)
    evaluate_model(model, tokenizer, test_ex, provider, args)


if __name__ == "__main__":
    main()
