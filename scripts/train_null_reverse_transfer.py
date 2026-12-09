"""Train iLLaDA-8B with Token Abstention Training (TAT) on SQuAD 2.0 + WikiEvents
(zero FrameNet supervision) for reverse cross-task abstention transfer to FrameNet 1.7.

Mirrors experiments/phase4_dynamic_length/train_null_token.py 1:1 (strict trailing <|null|>,
slot-only diffusion loss, LoRA r=16 alpha=32, trainable <|null|> embedding row, bf16,
epochs=3, lr=2e-4, effective batch size=16).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(1, str(ROOT / "scripts"))

from eval_null_transfer import read_squad, read_wdc_pave
from span_diffusion.templates import build_mask_plan, build_training_target


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="GSAI-ML/iLLaDA-8B-Instruct")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data/null_transfer")
    ap.add_argument("--squad-n", type=int, default=10000,
                    help="Seeded uniform random sample size from SQuAD 2.0 train (0 to disable)")
    ap.add_argument("--wikievents-repeat", type=int, default=3,
                    help="Upsampling factor for WikiEvents train (0 to disable)")
    ap.add_argument("--wdc-pave-repeat", type=int, default=0,
                    help="Upsampling factor for WDC-PAVE train_large (0 to disable)")
    ap.add_argument("--we-max-words", type=int, default=1200,
                    help="Center-window WikiEvents docs exceeding this word count around the trigger")
    ap.add_argument("--budget", type=int, default=10)
    ap.add_argument("--null-token", default="<|null|>")
    ap.add_argument("--interior-null-prob", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lora", action="store_true", default=True)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def read_wikievents_train(path: Path, ontology: Path, max_words: int = 1200):
    """Parse WikiEvents train split, falling back to Unspecified parent for the 4 missing
    Contact subtypes and adding the 2 out-of-ontology annotated roles. For documents longer
    than max_words, take a trigger-centered window of max_words (covers 100% of gold args)."""
    schema = json.loads(ontology.read_text())
    for sub in ("Contact.RequestCommand.Broadcast", "Contact.RequestCommand.Meet",
                "Contact.RequestCommand.Correspondence"):
        schema[sub] = schema["Contact.RequestCommand.Unspecified"]
    for sub in ("Contact.ThreatenCoerce.Broadcast", "Contact.ThreatenCoerce.Correspondence"):
        schema[sub] = schema["Contact.ThreatenCoerce.Unspecified"]

    examples = []
    half = max_words // 2
    with path.open() as f:
        for line in f:
            doc = json.loads(line)
            tokens = doc["tokens"]
            entities = {e["id"]: e for e in doc["entity_mentions"]}
            for ev in doc["event_mentions"]:
                et = ev["event_type"]
                roles = set(schema[et]["roles"])
                for arg in ev["arguments"]:
                    roles.add(arg["role"])
                roles_sorted = sorted(roles)

                tr = ev["trigger"]
                ts, te = tr["start"], tr["end"]
                if len(tokens) > max_words:
                    center = (ts + te) // 2
                    w_start = max(0, center - half)
                    w_end = min(len(tokens), w_start + max_words)
                    w_start = max(0, w_end - max_words)
                else:
                    w_start, w_end = 0, len(tokens)

                win_tokens = tokens[w_start:w_end]
                ts_rel, te_rel = ts - w_start, te - w_start
                marked = " ".join([
                    *win_tokens[:ts_rel], "[TRIGGER]", *win_tokens[ts_rel:te_rel],
                    "[/TRIGGER]", *win_tokens[te_rel:],
                ])
                source = " ".join(win_tokens)

                # For multi-filler roles, keep the span closest to the trigger.
                role_cands: dict[str, list[tuple[int, str]]] = {r: [] for r in roles_sorted}
                for arg in ev["arguments"]:
                    ent = entities[arg["entity_id"]]
                    span = " ".join(tokens[ent["start"]:ent["end"]])
                    dist = min(abs(ent["start"] - ts), abs(ent["end"] - te))
                    role_cands[arg["role"]].append((dist, span))

                gold = {}
                for r in roles_sorted:
                    if role_cands[r]:
                        role_cands[r].sort(key=lambda x: x[0])
                        gold[r] = role_cands[r][0][1]
                    else:
                        gold[r] = ""

                prompt = (
                    "Fill the listed roles for the event at the marked trigger. "
                    "Use exact text spans from the document. If more than one span fills a role, "
                    "give one. Leave a role empty when the document does not provide a filler. "
                    "Return the result in a JSON code block.\n\n"
                    f"Event type: {et}\nRoles: {', '.join(roles_sorted)}\n\nDocument:\n{marked}"
                )
                examples.append({
                    "id": ev["id"],
                    "task": "wikievents",
                    "source": source,
                    "prompt": prompt,
                    "keys": roles_sorted,
                    "gold": gold,
                })
    return examples


def read_wdc_pave_train(path: Path):
    """Parse WDC-PAVE train_large into single-span-per-slot training examples."""
    examples = []
    for r in read_wdc_pave(path):
        keys = sorted(r.gold.keys())
        gold = {}
        for k in keys:
            vals = r.gold[k]
            if not vals:
                gold[k] = ""
            else:
                # Prefer an exact verbatim substring of the product text.
                chosen = next((v for v in vals if v in r.source), vals[0])
                gold[k] = chosen
        examples.append({
            "id": r.id,
            "task": "wdc_pave",
            "source": r.source,
            "prompt": r.prompt,
            "keys": keys,
            "gold": gold,
        })
    return examples


def build_mixed_examples(args):
    rng = random.Random(args.seed)
    mixed = []

    if args.squad_n > 0:
        sq_all = list(read_squad(args.data_dir / "squad-train-v2.0.json"))
        chosen = rng.sample(sq_all, min(args.squad_n, len(sq_all)))
        n_pos = sum(1 for r in chosen if bool(r.gold["answer"]))
        print(f"Sampled {len(chosen)} SQuAD 2.0 train examples "
              f"(pos={n_pos}, neg={len(chosen)-n_pos}, seed={args.seed})", flush=True)
        for r in chosen:
            ans = r.gold["answer"][0] if r.gold["answer"] else ""
            mixed.append({
                "id": r.id,
                "task": "squad",
                "source": r.source,
                "prompt": r.prompt,
                "keys": ["answer"],
                "gold": {"answer": ans},
            })

    if args.wikievents_repeat > 0:
        we_all = read_wikievents_train(
            args.data_dir / "wikievents-train.jsonl",
            args.data_dir / "wikievents-roles.json",
            max_words=args.we_max_words,
        )
        emp = sum(1 for ex in we_all for v in ex["gold"].values() if not v)
        pos = sum(1 for ex in we_all for v in ex["gold"].values() if v)
        print(f"Loaded {len(we_all)} WikiEvents train events x{args.wikievents_repeat} = "
              f"{len(we_all)*args.wikievents_repeat} "
              f"(unique empty={emp} [{100*emp/(emp+pos):.1f}%], present={pos})", flush=True)
        for _ in range(args.wikievents_repeat):
            mixed.extend(we_all)

    if args.wdc_pave_repeat > 0:
        wdc_all = read_wdc_pave_train(args.data_dir / "wdc_pave-train.jsonl")
        emp = sum(1 for ex in wdc_all for v in ex["gold"].values() if not v)
        pos = sum(1 for ex in wdc_all for v in ex["gold"].values() if v)
        print(f"Loaded {len(wdc_all)} WDC-PAVE train products x{args.wdc_pave_repeat} = "
              f"{len(wdc_all)*args.wdc_pave_repeat} "
              f"(unique empty={emp} [{100*emp/(emp+pos):.1f}%], present={pos})", flush=True)
        for _ in range(args.wdc_pave_repeat):
            mixed.extend(wdc_all)

    rng.shuffle(mixed)
    print(f"Total mixed examples: {len(mixed)}", flush=True)
    return mixed


def build_rows(tokenizer, mixed, args, null_id):
    mask_id = tokenizer.mask_token_id
    rng = random.Random(args.seed)
    rows = []
    skipped = 0
    for ex in mixed:
        plan = build_mask_plan(tokenizer, ex["gold"], ex["keys"], args.budget, ex["source"], mode="quote")
        if plan.total_masks == 0:
            skipped += 1
            continue
        masked = tokenizer(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": ex["prompt"]},
                 {"role": "assistant", "content": plan.skeleton}],
                add_generation_prompt=False, tokenize=False,
            ),
            add_special_tokens=False,
        )["input_ids"]
        if masked.count(mask_id) != plan.total_masks:
            skipped += 1
            continue
        filled = build_training_target(
            tokenizer, plan, masked, null_id,
            interior_null_prob=args.interior_null_prob,
            contiguous_prob=0.5,
            rng=rng,
        )
        labels = [tok if orig == mask_id else -100 for orig, tok in zip(masked, filled)]
        rows.append({"input_ids": filled, "labels": labels})

    lens = [len(r["input_ids"]) for r in rows]
    print(f"Built {len(rows)} token-level training rows (skipped={skipped}, "
          f"max_len={max(lens)}, p95={sorted(lens)[int(0.95*len(lens))]}, "
          f"median={sorted(lens)[len(lens)//2]})", flush=True)
    return rows


def main():
    args = parse_args()
    mixed = build_mixed_examples(args)
    if args.dry_run:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        if tok.mask_token is None:
            tok.add_special_tokens({"mask_token": "<[MASK]>"})
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.add_special_tokens({"additional_special_tokens": [args.null_token]})
        null_id = tok.convert_tokens_to_ids(args.null_token)
        build_rows(tok, mixed[:1000], args, null_id)
        return

    import datasets
    import torch
    import transformers
    import accelerate.utils.imports as _acc_imp
    import accelerate.utils.other as _acc_other

    _acc_imp._deepspeed_available = False
    _acc_imp.is_deepspeed_available = lambda *a, **kw: False
    _acc_other.is_deepspeed_available = lambda *a, **kw: False

    import dllm
    from span_diffusion.models import (
        copy_remote_code_files,
        load_model_and_tokenizer,
        lora_target_modules,
    )

    model, tokenizer = load_model_and_tokenizer(args.model)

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
    print(f"<null> id = {null_id} (added={bool(n_added)}, emb_rows={emb_mod.weight.shape[0]})", flush=True)

    if args.lora:
        from peft import LoraConfig, get_peft_model

        targets = lora_target_modules(model)
        print(f"LoRA target_modules = {targets}", flush=True)
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=targets,
        ))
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

    rows = build_rows(tokenizer, mixed, args, null_id)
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
    to_save = model.merge_and_unload() if args.lora else model
    to_save.save_pretrained(final)
    tokenizer.save_pretrained(final)
    copy_remote_code_files(to_save, final)
    print(f"Saved standalone checkpoint to {final}", flush=True)


if __name__ == "__main__":
    main()
