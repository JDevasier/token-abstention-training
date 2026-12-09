"""Faithful reproduction of dLLM-CtrlGen / S3 (Xiong et al., ICLR 2026,
https://github.com/Eric2i/dLLM-CtrlGen) on FrameNet 1.7 argument identification
using GSAI-ML/iLLaDA-8B-Instruct.

Reproduces S3's exact components:
  1. Prompt instruction telling the model to emit literal '<none>' (repeatable,
     e.g. '<none><none><none>') for unavailable fields / unused slot tokens.
  2. Pretty-printed JSON scaffold (build_schema_template from scaffolding/schema.py)
     with N mask tokens per field (default N=16, 16 steps; also tested at our
     Table 1 setting N=10, 8 steps, 1 step, and gold-roles-only).
  3. Top-K confidence remasking across remaining masked value positions
     (temperature=0.0, cfg_scale=0.0), batched at eval_batch_size=8 on 1x H100.

Evaluates with both strict S3 '<none>' stripping and generous best-effort cleanup
(matching Table 1's best-effort parser), plus slot-level diagnostics.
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
from span_diffusion.infill import constrained_infill
from span_diffusion.models import load_model_and_tokenizer
from span_diffusion.templates import select_keys

S3_PROMPT_TEMPLATE = """### Task:
You are given a sentence and a frame with its associated frame elements and sometimes examples. Your task is to label the frame elements in the sentence using JSON. Keys should only be one of the defined frame elements. Do not make up your own frame elements, and do not remove or change the input in any way. Identify the frame elements based on the highlighted target word.

### Frame Information:
{frame_info}

### Notes:
- Return the tagged sentence in a ```json ``` block.
- The keys in the JSON object should be the frame elements, and the values should be the exact text spans from the sentence that correspond to those frame elements.
- If a frame element is unavailable in the sentence, output the literal token '<none>' in place of its value. You may repeat '<none>' to indicate confidence (e.g., '<none><none><none>').
- Texts must not overlap.
- Do not add any other frame elements (json keys) to the output.

### Input:
{input_sentence}
"""

_NULL_WORDS = {
    "", "none", "null", "n/a", "na", "nil", "empty", "unavailable",
    "missing", "absent", "not present", "not applicable", "not mentioned",
    "<none>", "</none>", "<null>", "<|null|>",
}


def build_s3_template_ids(tokenizer, keys: list[str], budget: int) -> tuple[list[int], list[tuple[str, int, int]]]:
    """Exact port of Eric2i/dLLM-CtrlGen scaffolding/schema.py:build_schema_template."""
    mask_id = tokenizer.mask_token_id
    tokens: list[int] = []
    segments: list[tuple[str, int, int]] = []

    def _app(text: str):
        if text:
            tokens.extend(tokenizer.encode(text, add_special_tokens=False))

    _app("```json\n")
    _app("{\n")
    for idx, field in enumerate(keys):
        _app(f'  "{field}": "')
        start = len(tokens)
        tokens.extend([mask_id] * budget)
        end = len(tokens)
        segments.append((field, start, end))
        _app('"' + (",\n" if idx < len(keys) - 1 else "\n"))
    _app("}")
    _app("\n```")
    return tokens, segments


def strip_s3_raw(val: str) -> str:
    """Strict S3 post-processing: remove literal '<none>' occurrences and trim."""
    s = re.sub(r"(?i)<none>", "", val)
    return " ".join(s.split()).strip()


def strip_s3_best_effort(val: str) -> str:
    """Generous best-effort cleanup: cut at first JSON delimiter bleed, strip '<none>'
    (including partial boundary fragments like '<none' or 'none>') and null-like words."""
    s = re.split(r'["\}\n`]', val, maxsplit=1)[0]
    s = re.sub(r"(?i)<none>", " ", s)
    # Also clean partial trailing/leading fragments of repeated '<none>' cut by slot boundary
    s = re.sub(r"(?i)(?:</?none>?|<non\b|<no\b|<n\b|\bnone>|\bone>|\bne>|\be>|<|>)", " ", s)
    s = " ".join(s.split()).strip(" ,;:")
    if s.lower() in _NULL_WORDS:
        return ""
    return s


def compute_role_metrics(preds_list: list[dict[str, str]], golds_list: list[dict[str, str]], invs_list: list[set[str]]) -> dict:
    absent_total = absent_fp = 0
    present_total = present_detected = present_exact = 0
    for pred, gold, inv in zip(preds_list, golds_list, invs_list):
        for k in inv:
            p = pred.get(k, "").strip().lower()
            g = gold.get(k, "").strip().lower()
            if not g:
                absent_total += 1
                if p:
                    absent_fp += 1
            else:
                present_total += 1
                if p:
                    present_detected += 1
                    if " ".join(p.split()) == " ".join(g.split()):
                        present_exact += 1
    return {
        "absent_total": absent_total,
        "absent_fp": absent_fp,
        "absent_fe_fpr": round(absent_fp / max(1, absent_total), 4),
        "present_total": present_total,
        "present_fe_recall": round(present_detected / max(1, present_total), 4),
        "cond_exact_given_present": round(present_exact / max(1, present_detected), 4),
    }


def run_setting(model, tokenizer, items, *, key_set: str, budget: int, steps: int, batch_size: int, out_jsonl: str):
    import torch

    prepared = []
    for it in items:
        keys = select_keys(key_set, it["gold"], sorted(it["inv"]))
        pref_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": it["prompt"]}],
            add_generation_prompt=True,
            tokenize=True,
        )
        tmpl_ids, segs = build_s3_template_ids(tokenizer, keys, budget)
        full_ids = list(pref_ids) + tmpl_ids
        prompt_len = len(pref_ids)
        shifted_segs = [(name, prompt_len + s, prompt_len + e) for name, s, e in segs]
        prepared.append({
            "ex": it["ex"],
            "gold": it["gold"],
            "inv": it["inv"],
            "keys": keys,
            "full_ids": full_ids,
            "segs": shifted_segs,
            "total_masks": len(keys) * budget,
        })

    # Warmup 1 tiny batch
    with torch.no_grad():
        _ = constrained_infill(model, tokenizer, [p["full_ids"] for p in prepared[: min(2, len(prepared))]], steps=1)
    torch.cuda.synchronize()

    raw_slot_maps = []
    preds_raw = []
    preds_be = []
    none_in_absent = none_only_absent = absent_slots = 0
    none_in_present = present_slots = 0

    t0 = time.time()
    for start in range(0, len(prepared), batch_size):
        batch = prepared[start : start + batch_size]
        filled = constrained_infill(
            model,
            tokenizer,
            [b["full_ids"] for b in batch],
            steps=steps,
            allowed_ids=None,
            temperature=0.0,
            remasking="low_confidence",
        )
        for b, seq in zip(batch, filled):
            raw_slots = {}
            pr = {}
            pbe = {}
            for name, s, e in b["segs"]:
                slot_ids = seq[s:e]
                # Stop at eos/pad if emitted, matching our standard zero-shot decoding
                clean_ids = []
                for tid in slot_ids:
                    if tid in (tokenizer.eos_token_id, tokenizer.pad_token_id):
                        break
                    clean_ids.append(tid)
                txt = tokenizer.decode(clean_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                raw_slots[name] = txt
                is_present = name in b["gold"]
                has_none = "<none>" in txt.lower()
                r_val = strip_s3_raw(txt)
                be_val = strip_s3_best_effort(txt)
                if is_present:
                    present_slots += 1
                    if has_none:
                        none_in_present += 1
                else:
                    absent_slots += 1
                    if has_none:
                        none_in_absent += 1
                    if not r_val:
                        none_only_absent += 1
                if r_val:
                    pr[name] = r_val
                if be_val:
                    pbe[name] = be_val
            raw_slot_maps.append(raw_slots)
            preds_raw.append(pr)
            preds_be.append(pbe)
        done = min(len(prepared), start + len(batch))
        if done % 160 == 0 or done == len(prepared):
            print(f"  [S3 {key_set} N={budget} steps={steps}] {done}/{len(prepared)} ({time.time()-t0:.1f}s)", flush=True)

    torch.cuda.synchronize()
    elapsed = time.time() - t0

    golds = [p["gold"] for p in prepared]
    invs = [p["inv"] for p in prepared]
    res_raw = ev.score(preds_raw, golds, invs)
    res_be = ev.score(preds_be, golds, invs)
    rm_raw = compute_role_metrics(preds_raw, golds, invs)
    rm_be = compute_role_metrics(preds_be, golds, invs)

    summary = {
        "method": "s3_dllm_ctrlgen",
        "key_set": key_set,
        "budget": budget,
        "steps": steps,
        "batch_size": batch_size,
        "n": len(prepared),
        "seconds": round(elapsed, 2),
        "ms_per_ex": round(1000.0 * elapsed / len(prepared), 1),
        "raw_s3": {
            "exact": res_raw.exact,
            "partial": res_raw.partial,
            **rm_raw,
        },
        "best_effort_s3": {
            "exact": res_be.exact,
            "partial": res_be.partial,
            **rm_be,
        },
        "none_diagnostics": {
            "absent_slots": absent_slots,
            "none_in_absent_rate": round(none_in_absent / max(1, absent_slots), 4),
            "none_only_absent_rate": round(none_only_absent / max(1, absent_slots), 4),
            "present_slots": present_slots,
            "none_in_present_rate": round(none_in_present / max(1, present_slots), 4),
        },
    }

    os.makedirs(os.path.dirname(out_jsonl) or ".", exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        f.write(json.dumps({"__summary__": summary}) + "\n")
        for p, rslots, pr, pbe in zip(prepared, raw_slot_maps, preds_raw, preds_be):
            f.write(json.dumps({
                "idx": p["ex"].idx,
                "frame": p["ex"].frame,
                "gold": p["gold"],
                "pred_raw_s3": pr,
                "pred_be_s3": pbe,
                "raw_slots": rslots,
                "total_masks": p["total_masks"],
            }) + "\n")

    print(f"\n=== S3 RESULT ({key_set}, N={budget}, steps={steps}) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="GSAI-ML/iLLaDA-8B-Instruct")
    ap.add_argument("--data", default="data/fsp/os_test.pkl")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out-dir", default="outputs/s3_ctrlgen_illada")
    args = ap.parse_args()

    model, tokenizer = load_model_and_tokenizer(args.model, dtype="bfloat16")
    model.eval()
    provider = FrameInfoProvider(None)
    examples = subsample(load_examples(args.data), args.limit, args.sample_seed)
    items = []
    for ex in examples:
        gold = {fe.name: fe.text for fe in ex.fes}
        inv = set(provider.fe_names(ex.frame, core_only=False))
        prompt = S3_PROMPT_TEMPLATE.format(
            frame_info=provider.description(ex.frame),
            input_sentence=ex.highlighted(),
        )
        items.append({"ex": ex, "gold": gold, "inv": inv, "prompt": prompt})

    runs = [
        ("all",  16, 16, "s3_all_b16_s16.jsonl"),  # Faithful S3 default (N=16, 16 steps)
        ("all",  10,  8, "s3_all_b10_s8.jsonl"),   # Matched Table 1 setting (N=10, 8 steps)
        ("all",  10,  1, "s3_all_b10_s1.jsonl"),   # One-pass setting (N=10, 1 step)
        ("gold", 10,  8, "s3_gold_b10_s8.jsonl"),  # Gold roles only (N=10, 8 steps)
    ]
    all_summaries = {}
    for key_set, budget, steps, fname in runs:
        out_path = os.path.join(args.out_dir, fname)
        all_summaries[fname[:-6]] = run_setting(
            model, tokenizer, items,
            key_set=key_set, budget=budget, steps=steps,
            batch_size=args.batch_size, out_jsonl=out_path,
        )

    sum_path = os.path.join(args.out_dir, "s3_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\nWrote combined summary to {sum_path}", flush=True)


if __name__ == "__main__":
    main()
