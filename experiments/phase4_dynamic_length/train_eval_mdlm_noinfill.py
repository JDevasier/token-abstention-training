"""Non-infilling MDLM SFT + multi-schedule evaluation baseline (iLLaDA-8B).

Matched 1:1 with Full-Sequence Infilling SFT (train_null_token.py) and Autoregressive SFT
(train_eval_ar.py):
  - Same model (GSAI-ML/iLLaDA-8B-Instruct), os_train.pkl, PROMPT_TEMPLATE, json_complete
    assistant target, LoRA config (r=16, alpha=32, dropout=0.05), 3 epochs, lr=2e-4, batch 2x8.
  - NO infilling skeleton: during training, the entire assistant JSON turn + trailing <|eos|>
    padding up to `max_new_tokens` (256) is masked & supervised with MDLMTrainer.
  - At inference, generates freely from `[prompt] + [MASK] * max_new_tokens` using standard
    MDLM low-confidence remasking across multiple schedules (1 step, 8 steps, 4 tok/step,
    1 tok/step), reporting Exact/Partial F1, strict SV/FC/SC structural adherence, schema
    hallucination/omission diagnostics, and batch-8 latency (ms/ex).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from span_diffusion import evaluate as ev
from span_diffusion.data import load_examples, subsample
from span_diffusion.framenet import FrameInfoProvider
from span_diffusion.templates import PROMPT_TEMPLATE, parse_filled, select_keys


DEFAULT_SCHEDULES = "1step:1:256,8step:8:256,8step_b32:8:32,4tps:64:32,1tps:256:32"
_JSON_FENCE_RE = re.compile(r"```json\s*(.*?)\s*```", re.DOTALL)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="GSAI-ML/iLLaDA-8B-Instruct")
    ap.add_argument("--train-data", default="data/fsp/os_train.pkl")
    ap.add_argument("--test-data", default="data/fsp/os_test.pkl")
    ap.add_argument("--format", choices=["json_complete", "json_existing"], default="json_complete")
    ap.add_argument("--max-new-tokens", type=int, default=256,
                    help="Fixed generation canvas length (also right-pads training targets with EOS)")
    ap.add_argument("--limit", type=int, default=500,
                    help="Max eval examples (0 or negative = full dataset)")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lora", action="store_true", default=True)
    ap.add_argument("--no-lora", action="store_false", dest="lora")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--max-examples", type=int, default=None,
                    help="Optional cap on training examples (smoke tests)")
    ap.add_argument("--schedules", default=DEFAULT_SCHEDULES,
                    help="Comma-separated name:steps:block_size specs")
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--output-dir", required=True, help="Checkpoint output directory")
    ap.add_argument("--eval-outdir", required=True, help="Directory for per-schedule JSONL outputs")
    return ap.parse_args()


def parse_schedule_specs(spec_str: str) -> list[tuple[str, int, int]]:
    out = []
    for item in spec_str.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 3:
            raise ValueError(f"Expected name:steps:block_size, got {item!r}")
        out.append((parts[0], int(parts[1]), int(parts[2])))
    if not out:
        raise ValueError("No valid schedules specified")
    return out


def format_target(ex, provider: FrameInfoProvider, fmt: str) -> str:
    gold = {fe.name: fe.text for fe in ex.fes}
    if fmt == "json_complete":
        keys = select_keys("all", gold, provider.fe_names(ex.frame, core_only=False))
        obj = {k: gold.get(k, "") for k in keys}
    else:
        keys = select_keys("gold", gold)
        obj = {k: gold[k] for k in keys}
    return f"```json\n{json.dumps(obj, ensure_ascii=False)}\n```"


def build_train_rows(
    tokenizer,
    examples,
    provider: FrameInfoProvider,
    fmt: str,
    max_new_tokens: int,
) -> tuple[list[dict[str, list[int]]], dict[str, int]]:
    """Build non-infilling MDLM SFT rows with EOS right-padding to `max_new_tokens`."""
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer must define eos_token_id for EOS canvas padding")

    rows = []
    n_skipped_prefix = 0
    n_exceeds_canvas = 0
    max_resp_len = 0

    for ex in examples:
        prompt = PROMPT_TEMPLATE.format(
            frame_info=provider.description(ex.frame),
            input_sentence=ex.highlighted(),
        )
        target = format_target(ex, provider, fmt)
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
            n_skipped_prefix += 1
            continue

        resp_ids = full_ids[len(pref_ids) :]
        max_resp_len = max(max_resp_len, len(resp_ids))
        if len(resp_ids) > max_new_tokens:
            n_exceeds_canvas += 1
            resp_padded = resp_ids
        else:
            resp_padded = resp_ids + [eos_id] * (max_new_tokens - len(resp_ids))

        input_ids = pref_ids + resp_padded
        labels = [-100] * len(pref_ids) + resp_padded
        rows.append({"input_ids": input_ids, "labels": labels})

    stats = {
        "n_rows": len(rows),
        "n_skipped_prefix": n_skipped_prefix,
        "n_exceeds_canvas": n_exceeds_canvas,
        "max_resp_len": max_resp_len,
    }
    return rows, stats


def _reject_constant(value):
    raise ValueError(f"Non-JSON constant {value}")


def score_strict_structure(raw_text: str, required_keys: frozenset[str]) -> dict:
    """Strict structural adherence matching scripts/analyze_structure_adherence.py."""
    blocks = _JSON_FENCE_RE.findall(raw_text)
    candidate = blocks[-1] if blocks else raw_text.strip()
    try:
        value = json.loads(candidate, object_pairs_hook=tuple, parse_constant=_reject_constant)
    except ValueError:
        return {
            "sv": False,
            "fc_num": 0,
            "sc": False,
            "has_hallucinated_key": False,
            "has_missing_key": False,
            "has_duplicate_key": False,
            "strict_pred": None,
        }
    if not isinstance(value, tuple):
        return {
            "sv": True,
            "fc_num": 0,
            "sc": False,
            "has_hallucinated_key": False,
            "has_missing_key": True,
            "has_duplicate_key": False,
            "strict_pred": None,
        }

    counts = Counter(k for k, _ in value)
    complete = sum(
        k in required_keys and counts[k] == 1 and isinstance(v, str)
        for k, v in value
    )
    sc = complete == len(required_keys) == len(value)
    has_halluc = any(k not in required_keys for k in counts)
    has_missing = any(k not in counts for k in required_keys)
    has_dup = any(c > 1 for c in counts.values())

    strict_pred = {}
    for k, v in value:
        if isinstance(v, str):
            val = v.strip()
            if val:
                strict_pred[k] = val

    return {
        "sv": True,
        "fc_num": complete,
        "sc": sc,
        "has_hallucinated_key": has_halluc,
        "has_missing_key": has_missing,
        "has_duplicate_key": has_dup,
        "strict_pred": strict_pred,
    }


def free_generate(
    model,
    tokenizer,
    prompt_ids_list: list[list[int]],
    max_new_tokens: int,
    steps: int,
    block_size: int,
    temperature: float = 0.0,
    remasking: str = "low_confidence",
) -> tuple[list[list[int]], int]:
    """Non-infilling MDLM generation matching dllm's MDLMSampler.sample(), computing
    softmax/argmax only over currently masked positions in float32 to avoid OOM on
    large-vocab models (e.g., iLLaDA 155k vocab) at batch size 8.

    Returns (list of generated token-id lists of length `max_new_tokens`, n_forward_passes).
    """
    import torch
    import torch.nn.functional as F
    from dllm.core.samplers.utils import get_num_transfer_tokens
    from dllm.core.schedulers import LinearAlphaScheduler

    assert 1 <= block_size <= max_new_tokens
    assert 1 <= steps

    device = model.device
    mask_id = tokenizer.mask_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    seqs = [torch.as_tensor(p, dtype=torch.long) for p in prompt_ids_list]
    B = len(seqs)
    prompt_lens = [s.numel() for s in seqs]
    T = max(prompt_lens) + max_new_tokens

    x = torch.full((B, T), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((B, T), dtype=torch.long, device=device)
    for j, s in enumerate(seqs):
        pl = prompt_lens[j]
        x[j, :pl] = s.to(device)
        x[j, pl : pl + max_new_tokens] = mask_id
        attn[j, : pl + max_new_tokens] = 1

    scheduler = LinearAlphaScheduler()
    num_blocks = math.ceil(max_new_tokens / block_size)
    steps_per_block = math.ceil(steps / num_blocks)
    n_forwards = 0

    with torch.no_grad():
        for b in range(num_blocks):
            block_mask = torch.zeros((B, block_size), dtype=torch.bool, device=device)
            block_ranges: list[tuple[int, int]] = []
            for j in range(B):
                start = prompt_lens[j] + b * block_size
                end = min(start + block_size, prompt_lens[j] + max_new_tokens, T)
                block_ranges.append((start, end))
                if start < end:
                    block_mask[j, : end - start] = x[j, start:end] == mask_id

            num_transfer = get_num_transfer_tokens(
                mask_index=block_mask,
                steps=steps_per_block,
                scheduler=scheduler,
                stochastic=False,
            )
            eff_steps = num_transfer.size(1)

            for s_idx in range(eff_steps):
                # Only unmask positions inside the current block that are still masked.
                active_mask = torch.zeros((B, T), dtype=torch.bool, device=device)
                for j, (start, end) in enumerate(block_ranges):
                    if start < end:
                        active_mask[j, start:end] = x[j, start:end] == mask_id
                if not active_mask.any():
                    break

                logits = model(x, attention_mask=attn).logits
                n_forwards += 1

                # Compute argmax + confidence ONLY on currently active masked positions (float32).
                m_logits = logits[active_mask].float()
                del logits
                if temperature > 0.0:
                    noise = torch.rand_like(m_logits).clamp_(min=1e-12)
                    gumbel = (-torch.log(noise)) ** temperature
                    m_x0 = torch.argmax(m_logits.exp() / gumbel, dim=-1)
                else:
                    m_x0 = torch.argmax(m_logits, dim=-1)

                if remasking == "low_confidence":
                    m_probs = F.softmax(m_logits, dim=-1)
                    m_conf = torch.gather(m_probs, dim=-1, index=m_x0.unsqueeze(-1)).squeeze(-1)
                    del m_probs
                elif remasking == "random":
                    m_conf = torch.rand_like(m_x0, dtype=torch.float32)
                else:
                    raise NotImplementedError(f"Unknown remasking: {remasking}")
                del m_logits

                x0 = x.clone()
                x0[active_mask] = m_x0
                conf = torch.full((B, T), float("-inf"), dtype=torch.float32, device=device)
                conf[active_mask] = m_conf

                transfer = torch.zeros((B, T), dtype=torch.bool, device=device)
                for j in range(B):
                    k = int(num_transfer[j, s_idx].item())
                    avail = int(active_mask[j].sum().item())
                    k = min(k, avail)
                    if k > 0:
                        _, idx = torch.topk(conf[j], k=k)
                        transfer[j, idx] = True

                x[transfer] = x0[transfer]

    gen_lists = [
        x[j, prompt_lens[j] : prompt_lens[j] + max_new_tokens].tolist()
        for j in range(B)
    ]
    return gen_lists, n_forwards


def trim_at_eos(token_ids: list[int], eos_id: int | None) -> list[int]:
    if eos_id is not None and eos_id in token_ids:
        return token_ids[: token_ids.index(eos_id)]
    return token_ids


def evaluate_schedule(
    model,
    tokenizer,
    items: list[dict],
    sched_name: str,
    steps: int,
    block_size: int,
    args,
    out_path: Path,
) -> dict:
    model.eval()
    eos_id = tokenizer.eos_token_id
    preds_lenient, preds_strict, raw_texts = [], [], []
    gen_tok_counts, prompt_tok_counts = [], []
    struct_rows = []
    total_forwards = 0

    t0 = time.time()
    for start in range(0, len(items), args.eval_batch_size):
        batch = items[start : start + args.eval_batch_size]
        gen_batch, n_fwd = free_generate(
            model=model,
            tokenizer=tokenizer,
            prompt_ids_list=[it["pref_ids"] for it in batch],
            max_new_tokens=args.max_new_tokens,
            steps=steps,
            block_size=block_size,
        )
        total_forwards += n_fwd
        for it, gen_ids in zip(batch, gen_batch):
            trimmed = trim_at_eos(gen_ids, eos_id)
            gen_tok_counts.append(len(trimmed))
            prompt_tok_counts.append(len(it["pref_ids"]))
            txt = tokenizer.decode(trimmed, skip_special_tokens=True)
            raw_texts.append(txt)

            st = score_strict_structure(txt, it["required_keys"])
            struct_rows.append(st)
            preds_strict.append(st["strict_pred"])
            preds_lenient.append(parse_filled(txt, tokenizer))

        done = min(len(items), start + len(batch))
        if done % 80 == 0 or done == len(items):
            print(f"  [{sched_name}] {done}/{len(items)} ({time.time() - t0:.1f}s)", flush=True)

    elapsed = time.time() - t0
    golds = [it["gold"] for it in items]
    invs = [it["inv"] for it in items]
    res_lenient = ev.score(preds_lenient, golds, invs)
    res_strict = ev.score(preds_strict, golds, invs)

    n = len(items)
    total_req_fields = sum(len(it["required_keys"]) for it in items)
    sv = 100.0 * sum(r["sv"] for r in struct_rows) / n
    fc = 100.0 * sum(r["fc_num"] for r in struct_rows) / max(1, total_req_fields)
    sc = 100.0 * sum(r["sc"] for r in struct_rows) / n
    halluc_key_ex = 100.0 * sum(r["has_hallucinated_key"] for r in struct_rows) / n
    missing_key_ex = 100.0 * sum(r["has_missing_key"] for r in struct_rows) / n
    dup_key_ex = 100.0 * sum(r["has_duplicate_key"] for r in struct_rows) / n

    summary = {
        "model": args.model,
        "method": "mdlm_noinfill_sft",
        "format": args.format,
        "schedule": sched_name,
        "steps": steps,
        "block_size": block_size,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "n": n,
        "exact": res_lenient.exact,
        "partial": res_lenient.partial,
        "strict_exact": res_strict.exact,
        "strict_partial": res_strict.partial,
        "structure_validity": round(sv, 2),
        "field_completeness": round(fc, 2),
        "schema_compliance": round(sc, 2),
        "hallucinated_key_example_pct": round(halluc_key_ex, 2),
        "missing_key_example_pct": round(missing_key_ex, 2),
        "duplicate_key_example_pct": round(dup_key_ex, 2),
        "hallucinated_fe_rate": res_lenient.hallucinated_fe_rate,
        "strict_hallucinated_fe_rate": res_strict.hallucinated_fe_rate,
        "mean_prompt_tokens": round(sum(prompt_tok_counts) / n, 1),
        "mean_gen_tokens": round(sum(gen_tok_counts) / n, 1),
        "eval_batch_size": args.eval_batch_size,
        "total_forward_passes": total_forwards,
        "seconds": round(elapsed, 1),
        "ms_per_ex": round(1000.0 * elapsed / n, 1),
    }

    print(f"\n=== NO-INFILL RESULT [{sched_name}] ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"__summary__": summary}) + "\n")
        for it, pred_l, st, raw, gtok, ptok in zip(
            items, preds_lenient, struct_rows, raw_texts, gen_tok_counts, prompt_tok_counts
        ):
            f.write(
                json.dumps(
                    {
                        "idx": it["ex"].idx,
                        "frame": it["ex"].frame,
                        "gold": it["gold"],
                        "pred": pred_l,
                        "strict_pred": st["strict_pred"],
                        "sv": st["sv"],
                        "fc_num": st["fc_num"],
                        "sc": st["sc"],
                        "has_hallucinated_key": st["has_hallucinated_key"],
                        "has_missing_key": st["has_missing_key"],
                        "prompt_tokens": ptok,
                        "gen_tokens": gtok,
                        "raw": raw,
                    }
                )
                + "\n"
            )
    print(f"Wrote {out_path}", flush=True)
    return summary


def main():
    args = parse_args()
    import datasets
    import torch
    import transformers
    import accelerate.utils.imports as _acc_imp
    import accelerate.utils.other as _acc_other

    # Single-GPU run without DeepSpeed; prevent accelerate's eager deepspeed probe.
    _acc_imp._deepspeed_available = False
    _acc_imp.is_deepspeed_available = lambda *a, **kw: False
    _acc_other.is_deepspeed_available = lambda *a, **kw: False

    import dllm
    from span_diffusion.models import (
        copy_remote_code_files,
        load_model_and_tokenizer,
        lora_target_modules,
    )

    transformers.set_seed(args.seed)
    provider = FrameInfoProvider()

    model_path = args.model
    if args.eval_only:
        final_ckpt = Path(args.output_dir) / "checkpoint-final"
        if final_ckpt.is_dir():
            model_path = str(final_ckpt)

    model, tokenizer = load_model_and_tokenizer(model_path, load_in_4bit=args.load_in_4bit)

    if not args.eval_only:
        if args.lora:
            from peft import LoraConfig, get_peft_model

            targets = lora_target_modules(model)
            print(f"LoRA target_modules = {targets}", flush=True)
            model = get_peft_model(
                model,
                LoraConfig(
                    r=16,
                    lora_alpha=32,
                    lora_dropout=0.05,
                    target_modules=targets,
                ),
            )
            model.print_trainable_parameters()

        train_examples = load_examples(args.train_data)
        if args.max_examples is not None:
            train_examples = train_examples[: args.max_examples]

        rows, stats = build_train_rows(
            tokenizer=tokenizer,
            examples=train_examples,
            provider=provider,
            fmt=args.format,
            max_new_tokens=args.max_new_tokens,
        )
        print(f"Built non-infilling training rows: {json.dumps(stats)}", flush=True)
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
        # Keep attention_mask so inter-example batch PAD tokens are masked out while each
        # example's full [prompt + EOS-padded 256-token canvas] attends bidirectionally.
        trainer = dllm.core.trainers.MDLMTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=train_ds,
            args=targs,
            data_collator=transformers.DataCollatorForSeq2Seq(
                tokenizer,
                return_tensors="pt",
                padding=True,
                label_pad_token_id=-100,
            ),
        )
        trainer.train()

        final = str(Path(args.output_dir) / "checkpoint-final")
        to_save = model.merge_and_unload() if args.lora else model
        to_save.save_pretrained(final)
        tokenizer.save_pretrained(final)
        copy_remote_code_files(to_save, final)
        print(f"Saved standalone checkpoint to {final}", flush=True)
        model = to_save

    if args.train_only:
        return

    test_examples = load_examples(args.test_data)
    if args.limit > 0:
        test_examples = subsample(test_examples, args.limit, seed=args.sample_seed)

    items = []
    for ex in test_examples:
        gold = {fe.name: fe.text for fe in ex.fes}
        inv_list = provider.fe_names(ex.frame, core_only=False)
        req_keys = frozenset(inv_list) if args.format == "json_complete" else frozenset(gold)
        prompt = PROMPT_TEMPLATE.format(
            frame_info=provider.description(ex.frame),
            input_sentence=ex.highlighted(),
        )
        pref_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
        )
        pref_ids = tokenizer(pref_str, add_special_tokens=False)["input_ids"]
        items.append(
            {
                "ex": ex,
                "gold": gold,
                "inv": set(inv_list),
                "required_keys": req_keys,
                "pref_ids": pref_ids,
            }
        )

    schedules = parse_schedule_specs(args.schedules)
    outdir = Path(args.eval_outdir)
    for sched_name, steps, block_size in schedules:
        evaluate_schedule(
            model=model,
            tokenizer=tokenizer,
            items=items,
            sched_name=sched_name,
            steps=steps,
            block_size=block_size,
            args=args,
            out_path=outdir / f"{sched_name}.jsonl",
        )


if __name__ == "__main__":
    main()
