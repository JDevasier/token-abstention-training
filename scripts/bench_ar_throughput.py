"""Inference-only H100 batch-8 throughput & zero-shot accuracy benchmark across
Qwen2.5-Instruct sizes (0.5B, 1.5B, 3B, 7B, 14B, 32B) on the exact 500-example
FrameNet 1.7 os_test subset (sample_seed=0).

For each model, runs three strictly timed passes on 1x H100-80G (batch size 8):
  1. zero_shot   : free greedy generation on our JSON-Complete prompt (Exact/Overlap F1 + ms/ex)
  2. match_jc    : exact matched-length generation using per-batch max gold JSON-Complete length
                   (hardware-exact H100 throughput of a merged LoRA JSON-Complete model)
  3. match_je    : exact matched-length generation using per-batch max gold JSON-Existing length
                   (hardware-exact H100 throughput of a merged LoRA JSON-Existing model,
                    matching Devasier et al., 2025)

Because merged LoRA adapters add zero inference parameters or FLOPs, matching the exact
prompt and per-batch decode step count reproduces merged-SFT latency to within ~1-2%
(directly validated on Qwen2.5-7B-Instruct vs. our measured 322 ms/ex SFT run).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from span_diffusion import evaluate as ev
from span_diffusion.data import load_examples, subsample
from span_diffusion.framenet import FrameInfoProvider
from span_diffusion.templates import PROMPT_TEMPLATE, parse_filled, select_keys


def _gold_target_str(ex, provider, fmt: str) -> str:
    gold = {fe.name: fe.text for fe in ex.fes}
    if fmt == "json_complete":
        keys = select_keys("all", gold, provider.fe_names(ex.frame, core_only=False))
        obj = {k: gold.get(k, "") for k in keys}
    else:
        keys = select_keys("gold", gold)
        obj = {k: gold[k] for k in keys}
    return f"```json\n{json.dumps(obj, ensure_ascii=False)}\n```"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HuggingFace model ID (e.g. Qwen/Qwen2.5-3B-Instruct)")
    ap.add_argument("--test-data", default="data/fsp/os_test.pkl")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--output", required=True, help="Output JSON summary path")
    ap.add_argument("--zs-jsonl", default=None, help="Optional JSONL path for full zero-shot predictions")
    return ap.parse_args()


def main():
    args = parse_args()
    import torch
    import transformers

    print(f"=== Benchmarking {args.model} (batch_size={args.eval_batch_size}, limit={args.limit}) ===", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)", flush=True)

    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map={"": 0},
    )
    model.eval()
    if getattr(model, "config", None) is not None:
        model.config.use_cache = True
    n_params = sum(p.numel() for p in model.parameters())
    n_layers = getattr(model.config, "num_hidden_layers", None)
    print(f"Loaded {n_params/1e9:.2f}B params ({n_layers} layers) on cuda:0 | alloc={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    provider = FrameInfoProvider(None)
    test_ex = subsample(load_examples(args.test_data), args.limit, args.sample_seed)

    items = []
    for ex in test_ex:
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
        jc_toks = len(tokenizer(_gold_target_str(ex, provider, "json_complete"), add_special_tokens=False)["input_ids"]) + 1
        je_toks = len(tokenizer(_gold_target_str(ex, provider, "json_existing"), add_special_tokens=False)["input_ids"]) + 1
        items.append({
            "ex": ex, "gold": gold, "inv": inv, "pref": pref,
            "jc_toks": jc_toks, "je_toks": je_toks,
        })

    bs = args.eval_batch_size

    # Warmup 1 tiny batch so CUDA kernels / allocator are hot
    with torch.no_grad():
        w_enc = tokenizer([it["pref"] for it in items[:bs]], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
        _ = model.generate(**w_enc, max_new_tokens=8, min_new_tokens=8, do_sample=False,
                           pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    torch.cuda.synchronize()

    # 1. Free zero-shot greedy generation (matches train_eval_ar.py --eval-only exactly)
    preds, raw_texts, gen_tok_counts, prompt_tok_counts = [], [], [], []
    n_strict_valid = 0
    torch.cuda.synchronize()
    t0 = time.time()
    for start in range(0, len(items), bs):
        batch = items[start : start + bs]
        enc = tokenizer([it["pref"] for it in batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for idx_b, seq in enumerate(out):
            gen_ids = seq[in_len:].tolist()
            if tokenizer.eos_token_id in gen_ids:
                gen_ids = gen_ids[: gen_ids.index(tokenizer.eos_token_id)]
            gen_tok_counts.append(len(gen_ids))
            prompt_tok_counts.append(int(enc["attention_mask"][idx_b].sum().item()))
            txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
            raw_texts.append(txt)
            blocks = re.findall(r"```json\s*(.*?)\s*```", txt, re.DOTALL)
            raw_json = blocks[-1] if blocks else txt.strip()
            try:
                if isinstance(json.loads(raw_json), dict):
                    n_strict_valid += 1
            except Exception:
                pass
            preds.append(parse_filled(txt, tokenizer))
        done = min(len(items), start + len(batch))
        if done % 160 == 0 or done == len(items):
            print(f"  [zero_shot] {done}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)
    torch.cuda.synchronize()
    zs_elapsed = time.time() - t0
    zs_res = ev.score(preds, [it["gold"] for it in items], [it["inv"] for it in items])

    # Helper for matched-length throughput passes (exact per-batch max gold decode steps)
    def run_matched_length(len_key: str, tag: str):
        batch_steps = []
        torch.cuda.synchronize()
        t_start = time.time()
        for start in range(0, len(items), bs):
            batch = items[start : start + bs]
            n_steps = max(it[len_key] for it in batch)
            batch_steps.append(n_steps)
            enc = tokenizer([it["pref"] for it in batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
            with torch.no_grad():
                _ = model.generate(
                    **enc,
                    min_new_tokens=n_steps,
                    max_new_tokens=n_steps,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=None,
                )
            done = min(len(items), start + len(batch))
            if done % 160 == 0 or done == len(items):
                print(f"  [{tag}] {done}/{len(items)} ({time.time()-t_start:.1f}s)", flush=True)
        torch.cuda.synchronize()
        el = time.time() - t_start
        return {
            "seconds": round(el, 2),
            "ms_per_ex": round(1000.0 * el / len(items), 1),
            "mean_gold_tokens": round(sum(it[len_key] for it in items) / len(items), 1),
            "mean_batch_max_steps": round(sum(batch_steps) / len(batch_steps), 1),
        }

    # 2. Matched JSON-Complete length throughput
    jc_timing = run_matched_length("jc_toks", "match_jc")
    # 3. Matched JSON-Existing length throughput
    je_timing = run_matched_length("je_toks", "match_je")

    summary = {
        "model": args.model,
        "gpu": torch.cuda.get_device_name(0),
        "n_params_b": round(n_params / 1e9, 3),
        "n_layers": n_layers,
        "n": zs_res.n_examples,
        "eval_batch_size": bs,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "zero_shot": {
            "exact": zs_res.exact,
            "partial": zs_res.partial,
            "valid_json_rate": zs_res.valid_json_rate,
            "strict_valid_json_rate": round(n_strict_valid / max(1, len(items)), 4),
            "hallucinated_fe_rate": zs_res.hallucinated_fe_rate,
            "mean_prompt_tokens": round(sum(prompt_tok_counts) / len(prompt_tok_counts), 1),
            "mean_gen_tokens": round(sum(gen_tok_counts) / len(gen_tok_counts), 1),
            "seconds": round(zs_elapsed, 2),
            "ms_per_ex": round(1000.0 * zs_elapsed / len(items), 1),
        },
        "matched_json_complete": jc_timing,
        "matched_json_existing": je_timing,
    }

    print("\n=== BENCHMARK SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if args.zs_jsonl:
        os.makedirs(os.path.dirname(args.zs_jsonl) or ".", exist_ok=True)
        with open(args.zs_jsonl, "w", encoding="utf-8") as f:
            f.write(json.dumps({"__summary__": summary}) + "\n")
            for it, pred, raw, gtok, ptok in zip(items, preds, raw_texts, gen_tok_counts, prompt_tok_counts):
                f.write(json.dumps({
                    "idx": it["ex"].idx,
                    "frame": it["ex"].frame,
                    "gold": it["gold"],
                    "pred": pred,
                    "prompt_tokens": ptok,
                    "gen_tokens": gtok,
                    "raw": raw,
                }) + "\n")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
