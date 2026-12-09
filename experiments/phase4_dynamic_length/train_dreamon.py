"""DreamOn baseline (fine-tuned) — 1-GPU LoRA SFT of DreamOn (`<delete>`-to-empty + `<expand>`).

Teaches DreamOn (Dream-org/DreamOn-v0-7B) both:
  1. Present FEs: fill the gold span using DreamOn's native `<expand>` (151667) and
     trailing `<delete>` (`eos_token_id`) masking/merging corruption.
  2. Absent FEs: delete all seed `[MASK]` tokens (`label = eos_token_id`) so the slot
     collapses to empty `""`, directly testing whether fine-tuned `<delete>` solves the
     abstention problem alongside fine-tuned `<null>` (TAT).

Mirrors `references/DreamOn/src/trainer/{sft_expand_dataset,fsdp_sft_expand_trainer}.py`
without requiring `verl` or 8-GPU FSDP, and saves a merged standalone HF checkpoint that
plugs straight into `experiments/phase4_dynamic_length/run_dreamon.py --model <ckpt>`.

    python experiments/phase4_dynamic_length/train_dreamon.py \
        --model Dream-org/DreamOn-v0-7B \
        --data data/fsp/os_train.pkl \
        --epochs 2 --batch-size 4 --grad-accum 4 --lr 1e-4 \
        --output-dir experiments/phase4_dynamic_length/output/dreamon_ft
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from span_diffusion.data import load_examples
from span_diffusion.framenet import FrameInfoProvider
from span_diffusion.models import copy_remote_code_files, lora_target_modules
from span_diffusion.templates import PROMPT_TEMPLATE, select_keys


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Dream-org/DreamOn-v0-7B")
    ap.add_argument("--data", required=True, help="os_train.pkl")
    ap.add_argument("--key-set", choices=["gold", "core", "all"], default="all")
    ap.add_argument("--frame-descriptions-csv", default=None)
    ap.add_argument("--max-absent-per-example", type=int, default=2,
                    help="Cap absent FE slots sampled per example to keep present:absent balanced")
    ap.add_argument("--max-delete", type=int, default=4,
                    help="Max trailing <delete> (EOS) masks appended to present spans")
    ap.add_argument("--max-absent-masks", type=int, default=3,
                    help="Absent slots get 1..max_absent_masks <delete> masks (covers seed_masks=2)")
    ap.add_argument("--merge-prob", type=float, default=0.5)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-examples", type=int, default=None,
                    help="Optional cap on FrameNet examples (for smoke tests)")
    ap.add_argument("--output-dir", required=True)
    return ap.parse_args()


def build_slot_records(tokenizer, args) -> list[dict]:
    """Pre-tokenize per-slot (prefix_ids, span_ids, suffix_ids) matching run_dreamon.py."""
    examples = load_examples(args.data)
    if args.max_examples is not None:
        examples = examples[: args.max_examples]
    provider = FrameInfoProvider(args.frame_descriptions_csv)
    rng = random.Random(args.seed)
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)

    records: list[dict] = []
    for ex in examples:
        gold = {fe.name: fe.text for fe in ex.fes}
        if args.key_set == "gold":
            keys = select_keys("gold", gold)
        else:
            invnames = provider.fe_names(ex.frame, core_only=(args.key_set == "core"))
            keys = select_keys(args.key_set, gold, invnames)

        prompt = PROMPT_TEMPLATE.format(
            frame_info=provider.description(ex.frame), input_sentence=ex.highlighted()
        )
        header = (
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )
            if tokenizer.chat_template
            else prompt + "\n"
        )

        # Keep all present slots; subsample absent slots per example for ~1:1 balance.
        present_idx = [i for i, k in enumerate(keys) if k in gold]
        absent_idx = [i for i, k in enumerate(keys) if k not in gold]
        if len(absent_idx) > args.max_absent_per_example:
            absent_idx = rng.sample(absent_idx, args.max_absent_per_example)
        chosen = sorted(present_idx + absent_idx)

        suffix_ids = enc('\"}\n```') + [tokenizer.eos_token_id]
        for i in chosen:
            k = keys[i]
            done = ", ".join(
                f'{json.dumps(kk)}: "{gold[kk]}"' for kk in keys[:i] if kk in gold
            )
            prefix_text = (
                f'{header}```json\n{{{done}{", " if done else ""}{json.dumps(k)}: "'
            )
            prefix_ids = [tokenizer.bos_token_id] + enc(prefix_text)
            span_ids = enc(gold[k]) if k in gold else []
            if len(prefix_ids) + len(span_ids) + args.max_delete + len(suffix_ids) > args.max_length:
                continue
            records.append(
                {"prefix": prefix_ids, "span": span_ids, "suffix": suffix_ids}
            )
    return records


def corrupt_slot(
    rec: dict,
    mask_id: int,
    eos_id: int,
    expand_id: int,
    *,
    max_delete: int,
    max_absent_masks: int,
    merge_prob: float,
    rng: random.Random,
):
    """Apply DreamOn's mask + merge (<expand>) + EOS (<delete>) corruption to one slot."""
    span = rec["span"]
    if not span:
        # Absent FE: all seed masks must predict <delete> (eos_token_id).
        k_del = rng.randint(1, max_absent_masks)
        mid_in = [mask_id] * k_del
        mid_lbl = [eos_id] * k_del
        mid_attn = [1] * k_del
        t = 0.5
    else:
        n_eos = rng.randint(0, max_delete) if max_delete > 0 else 0
        raw = list(span) + [eos_id] * n_eos
        t = rng.uniform(0.05, 1.0)
        mid_in = []
        for tok in raw:
            if tok == eos_id or rng.random() < t:
                mid_in.append(mask_id)
            else:
                mid_in.append(tok)
        # Ensure at least one masked position so every sample contributes loss.
        if mask_id not in mid_in:
            mid_in[rng.randrange(len(mid_in))] = mask_id

        mid_lbl = list(raw)
        mid_attn = [1] * len(raw)
        # Merge adjacent [MASK] pairs within the non-EOS span into <expand> (attention_mask[i+1]=0).
        eff_merge = merge_prob if rng.random() < 0.5 else merge_prob * (1.0 - t)
        i = 0
        while i < len(span) - 1:
            if mid_in[i] == mask_id and mid_in[i + 1] == mask_id and rng.random() < eff_merge:
                mid_lbl[i] = expand_id
                mid_attn[i + 1] = 0
                i += 2
            else:
                i += 1

    input_ids = rec["prefix"] + mid_in + rec["suffix"]
    labels = rec["prefix"] + mid_lbl + rec["suffix"]
    attn = [1] * len(rec["prefix"]) + mid_attn + [1] * len(rec["suffix"])
    return input_ids, labels, attn, t


def main():
    args = parse_args()
    import torch
    import torch.nn as nn
    import accelerate.utils.imports as _acc_imp
    import accelerate.utils.other as _acc_other
    _acc_imp._deepspeed_available = False
    _acc_imp.is_deepspeed_available = lambda *a, **kw: False
    _acc_other.is_deepspeed_available = lambda *a, **kw: False
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    expand_id = tokenizer.convert_tokens_to_ids("<|expand|>")
    if expand_id is None or expand_id == tokenizer.unk_token_id:
        expand_id = 151667
    mask_id = tokenizer.mask_token_id
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    print(f"DreamOn tokens: mask={mask_id}, eos/delete={eos_id}, expand={expand_id}, pad={pad_id}")

    records = build_slot_records(tokenizer, args)
    n_present = sum(1 for r in records if r["span"])
    print(f"Built {len(records)} slot training records (present={n_present}, absent={len(records)-n_present})")

    model = AutoModel.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to("cuda")
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    targets = lora_target_modules(model)
    print(f"LoRA target_modules = {targets}")
    model = get_peft_model(
        model,
        LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, target_modules=targets,
        ),
    )
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01
    )
    steps_per_epoch = math.ceil(len(records) / (args.batch_size * args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.05 * total_steps)), num_training_steps=total_steps
    )
    loss_fct = nn.CrossEntropyLoss(reduction="none")

    rng = random.Random(args.seed)
    model.train()
    global_step = 0
    t0 = time.time()

    for epoch in range(args.epochs):
        order = list(range(len(records)))
        rng.shuffle(order)
        optimizer.zero_grad()
        running_loss = 0.0
        micro = 0

        for start in range(0, len(order), args.batch_size):
            batch_idx = order[start : start + args.batch_size]
            seqs_in, seqs_lbl, seqs_attn, ts = [], [], [], []
            for idx in batch_idx:
                ii, ll, aa, t = corrupt_slot(
                    records[idx], mask_id, eos_id, expand_id,
                    max_delete=args.max_delete,
                    max_absent_masks=args.max_absent_masks,
                    merge_prob=args.merge_prob,
                    rng=rng,
                )
                seqs_in.append(ii)
                seqs_lbl.append(ll)
                seqs_attn.append(aa)
                ts.append(t)

            max_l = max(len(s) for s in seqs_in)
            B = len(seqs_in)
            input_ids = torch.full((B, max_l), pad_id, dtype=torch.long, device="cuda")
            labels = torch.full((B, max_l), pad_id, dtype=torch.long, device="cuda")
            attn_1d = torch.zeros((B, max_l), dtype=torch.bool, device="cuda")
            for b in range(B):
                n = len(seqs_in[b])
                input_ids[b, :n] = torch.tensor(seqs_in[b], dtype=torch.long)
                labels[b, :n] = torch.tensor(seqs_lbl[b], dtype=torch.long)
                attn_1d[b, :n] = torch.tensor(seqs_attn[b], dtype=torch.bool)

            # 4D pairwise attention mask (merged-out <expand> positions + batch pads are masked out)
            attn_4d = attn_1d[:, None, :, None] & attn_1d[:, None, None, :]
            position_ids = (attn_1d.long().cumsum(-1) - 1).clamp_min(0)
            loss_mask = (input_ids == mask_id) & attn_1d
            t_vec = torch.tensor(ts, dtype=torch.float32, device="cuda").unsqueeze(1)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attn_4d,
                    position_ids=position_ids,
                    use_cache=False,
                ).logits
                # Dream right-shifts logits by 1 (matching fsdp_sft_expand_trainer.py)
                shift_logits = torch.cat([logits[:, 0:1], logits[:, :-1]], dim=1).contiguous()
                tok_loss = loss_fct(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    labels.view(-1),
                ).view(B, max_l)
                tok_loss = tok_loss * (1.0 - t_vec) * loss_mask.float()
                denom = loss_mask.sum().clamp_min(1).float()
                loss = tok_loss.sum() / denom

            (loss / args.grad_accum).backward()
            running_loss += loss.item()
            micro += 1

            if micro == args.grad_accum or (start + args.batch_size >= len(order)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                if global_step % 50 == 0 or global_step == 1:
                    avg = running_loss / micro
                    print(
                        f"epoch {epoch+1}/{args.epochs} step {global_step}/{total_steps} "
                        f"loss={avg:.4f} lr={scheduler.get_last_lr()[0]:.2e} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )
                running_loss = 0.0
                micro = 0

        # Save LoRA adapter after each epoch as a safety checkpoint
        ep_dir = str(Path(args.output_dir) / f"adapter-epoch{epoch+1}")
        model.save_pretrained(ep_dir)
        print(f"Saved adapter safety checkpoint to {ep_dir}", flush=True)

    def _save_merged(dest_dir: str):
        """Merge LoRA and save standalone checkpoint safely across transformers 4.57+.

        DreamGenerationConfig.validate() does not accept transformers 4.57's `strict=True`
        kwarg inside save_pretrained(), so bypass validate() on the instance before saving.
        """
        Path(dest_dir).mkdir(parents=True, exist_ok=True)
        gen_cfg = getattr(to_save, "generation_config", None)
        if gen_cfg is not None:
            # Patch on the class (not instance) so `validate` doesn't enter __dict__/JSON
            type(gen_cfg).validate = lambda self, *a, **kw: None
        to_save.save_pretrained(dest_dir)
        tokenizer.save_pretrained(dest_dir)
        copy_remote_code_files(to_save, dest_dir)

    final = str(Path(args.output_dir) / "checkpoint-final")
    to_save = model.merge_and_unload()
    _save_merged(final)
    print(f"Saved standalone DreamOn checkpoint to {final} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
