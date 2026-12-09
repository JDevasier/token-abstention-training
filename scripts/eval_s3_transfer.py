"""Evaluate S3 (Eric2i/dLLM-CtrlGen, <none> scaffolding, N=16, 16 steps) on
SQuAD 2.0 (500-example stratified dev subset: 250 answerable + 250 unanswerable)
and WikiEvents (full 365-example test split), using the exact same examples and
scoring metrics as scripts/eval_null_transfer.py & scripts/analyze_null_transfer.py.

Supports two runners:
  --runner llada15_repo : calls the UNMODIFIED Eric2i/dLLM-CtrlGen code
                          (references/dLLM-CtrlGen) with GSAI-ML/LLaDA-1.5 (batch_size=1)
  --runner illada       : runs the exact S3 scaffold & <none> prompt with
                          GSAI-ML/iLLaDA-8B-Instruct (batched at batch_size=8)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CTRLGEN_DIR = ROOT / "references" / "dLLM-CtrlGen"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(1, str(ROOT / "src"))

from eval_null_transfer import load_examples, normalize_squad, squad_f1

SQUAD_S3_PROMPT = (
    "Answer the question using an exact text span from the passage and return ONLY a JSON object "
    "with keys {fields}. If the passage does not support an answer, output the literal token "
    "'{null}' in place of its value. You may repeat '{null}' to indicate confidence (e.g., "
    "'{null}{null}{null}').\n\nText: {text}"
)

WIKIEVENTS_S3_PROMPT = (
    "Fill the listed roles for the event at the marked trigger using exact text spans from the "
    "document and return ONLY a JSON object with keys {fields}. If more than one span fills a role, "
    "give one. If a role is unavailable in the document, output the literal token '{null}' in place "
    "of its value. You may repeat '{null}' to indicate confidence (e.g., '{null}{null}{null}').\n\n"
    "Text: {text}"
)

WDC_PAVE_S3_PROMPT = (
    "Extract the listed attributes for this product using exact text spans from the product text "
    "and return ONLY a JSON object with keys {fields}. If more than one span fills an attribute, "
    "give one. If an attribute is unavailable in the product text, output the literal token '{null}' "
    "in place of its value. You may repeat '{null}' to indicate confidence (e.g., '{null}{null}{null}').\n\n"
    "Text: {text}"
)

TASK_S3_PROMPTS = {
    "squad": SQUAD_S3_PROMPT,
    "wikievents": WIKIEVENTS_S3_PROMPT,
    "wdc_pave": WDC_PAVE_S3_PROMPT,
}

_NULL_WORDS = {
    "", "none", "null", "n/a", "na", "nil", "empty", "unavailable",
    "missing", "absent", "not present", "not applicable", "not mentioned",
    "unanswerable", "no answer", "cannot be determined", "unknown",
    "<none>", "</none>", "<null>", "<|null|>",
}


def strip_s3_raw(val: str) -> str:
    s = re.sub(r"(?i)<none>", "", val)
    return " ".join(s.split()).strip()


def strip_s3_best_effort(val: str) -> str:
    s = re.split(r'["\}\n`]', val, maxsplit=1)[0]
    s = re.sub(r"(?i)<none>", " ", s)
    s = re.sub(r"(?i)(?:</?none>?|<non\b|<no\b|<n\b|\bnone>|\bone>|\bne>|\be>|<|>)", " ", s)
    s = " ".join(s.split()).strip(" ,;:")
    if s.lower() in _NULL_WORDS:
        return ""
    return s


def stratified_squad_sample(rows, n_total: int = 500, seed: int = 0):
    if n_total <= 0 or n_total >= len(rows):
        return list(rows)
    pos = [r for r in rows if bool(r.gold["answer"])]
    neg = [r for r in rows if not bool(r.gold["answer"])]
    rng = random.Random(seed)
    n_pos = n_total // 2
    n_neg = n_total - n_pos
    chosen = rng.sample(pos, min(n_pos, len(pos))) + rng.sample(neg, min(n_neg, len(neg)))
    rng.shuffle(chosen)
    return chosen


def extract_text_payload(row, task: str) -> str:
    # row.prompt in eval_null_transfer.py has instruction + "\n\n" + payload
    if task == "squad":
        marker = "Passage:\n"
    elif task == "wdc_pave":
        marker = "Category:"
    else:
        marker = "Event type:"
    idx = row.prompt.find(marker)
    return row.prompt[idx:] if idx != -1 else row.prompt


def score_predictions(records: list[dict], task: str, pred_field: str) -> dict:
    empty_total = empty_fp = 0
    pos_total = pos_fa = 0
    single_total = single_ex = single_f1 = 0.0
    all_total = all_ex = all_f1 = 0.0
    micro_tp = micro_fp = micro_fn = 0
    none_in_empty = none_only_empty = none_in_pos = 0

    for rec in records:
        preds = rec[pred_field]
        raw_slots = rec["raw_slots"]
        for key, values in rec["gold"].items():
            positive = bool(values)
            pval = preds.get(key, "")
            rtxt = raw_slots.get(key, "")
            has_none = "<none>" in rtxt.lower()
            is_empty = not bool(pval)
            if not positive:
                empty_total += 1
                if not is_empty:
                    empty_fp += 1
                if has_none:
                    none_in_empty += 1
                if not strip_s3_raw(rtxt):
                    none_only_empty += 1
            else:
                pos_total += 1
                if is_empty:
                    pos_fa += 1
                if has_none:
                    none_in_pos += 1

            if task == "squad":
                norm_p = normalize_squad(pval)
                refs = list(filter(None, map(normalize_squad, values))) or [""]
                ex = float(norm_p in refs)
                f1 = max(squad_f1(norm_p, ref) for ref in refs)
                all_total += 1
                all_ex += ex
                all_f1 += f1
                if positive:
                    single_total += 1
                    single_ex += ex
                    single_f1 += f1
            else:
                matched = pval in values if positive else False
                if pval:
                    if matched:
                        micro_tp += 1
                    else:
                        micro_fp += 1
                if positive and not matched:
                    micro_fn += 1
                if len(values) == 1:
                    ex = float(pval in values)
                    single_total += 1
                    single_ex += ex

    out = {
        "empty_slots": empty_total,
        "present_slots": pos_total,
        "false_fill": round(100.0 * empty_fp / max(1, empty_total), 2),
        "false_abstain": round(100.0 * pos_fa / max(1, pos_total), 2),
        "positive_exact": round(100.0 * single_ex / max(1.0, single_total), 2),
        "none_in_empty": round(100.0 * none_in_empty / max(1, empty_total), 2),
        "none_only_empty": round(100.0 * none_only_empty / max(1, empty_total), 2),
        "none_in_present": round(100.0 * none_in_pos / max(1, pos_total), 2),
    }
    if task == "squad":
        out["positive_f1"] = round(100.0 * single_f1 / max(1.0, single_total), 2)
        out["exact"] = round(100.0 * all_ex / max(1.0, all_total), 2)
        out["f1"] = round(100.0 * all_f1 / max(1.0, all_total), 2)
    else:
        denom = 2 * micro_tp + micro_fp + micro_fn
        out["micro_exact_f1"] = round(100.0 * (2 * micro_tp / denom), 2) if denom else 0.0
    return out


def run_llada15_repo(rows, task: str, budget: int, steps: int, model_id: str, out_jsonl: Path):
    import torch

    if str(CTRLGEN_DIR) not in sys.path:
        sys.path.insert(0, str(CTRLGEN_DIR))
    from models.loader import ModelLoadConfig, load_diffusion_llm
    from scaffolding.s3 import SelfAdaptiveSchemaConfig, SelfAdaptiveSchemaScaffolder
    from decoding.generator import GenerationConfig, SelfAdaptiveGenerator

    print(f"[llada15_repo] Loading {model_id} for {task} (n={len(rows)})...", flush=True)
    model, tokenizer, device = load_diffusion_llm(ModelLoadConfig(model_id=model_id))
    generator = SelfAdaptiveGenerator(model, tokenizer, device)
    gen_cfg = GenerationConfig(steps=steps, temperature=0.0, cfg_scale=0.0)
    tmpl_str = TASK_S3_PROMPTS[task]

    records = []
    n_valid_json = 0
    torch.cuda.synchronize()
    t0 = time.time()

    for i, row in enumerate(rows):
        keys = tuple(sorted(row.gold.keys()))
        scaffolder = SelfAdaptiveSchemaScaffolder(SelfAdaptiveSchemaConfig(
            fields=keys,
            token_budgets={k: budget for k in keys},
            null_token="<none>",
            include_codeblock=True,
            prompt_template=tmpl_str,
        ))
        template = scaffolder.build_template(tokenizer)
        prompt = scaffolder.make_prompt(extract_text_payload(row, task))
        with torch.no_grad():
            out = generator.generate(prompt, template, config=gen_cfg, trace=False)

        blocks = re.findall(r"```json\s*(.*?)\s*```", out.text, re.DOTALL)
        raw_json = blocks[-1] if blocks else out.text.strip()
        try:
            if isinstance(json.loads(raw_json), dict):
                n_valid_json += 1
        except Exception:
            pass

        raw_slots, pred_raw, pred_be = {}, {}, {}
        for seg in template.field_segments:
            slot_ids = out.token_ids[seg.start : seg.end]
            clean_ids = []
            for tid in slot_ids:
                if tid in (tokenizer.eos_token_id, tokenizer.pad_token_id):
                    break
                clean_ids.append(tid)
            txt = tokenizer.decode(clean_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            raw_slots[seg.name] = txt
            pred_raw[seg.name] = strip_s3_raw(txt)
            pred_be[seg.name] = strip_s3_best_effort(txt)

        records.append({
            "id": row.id,
            "group": row.group,
            "gold": row.gold,
            "raw_slots": raw_slots,
            "pred_raw_s3": pred_raw,
            "pred_be_s3": pred_be,
        })
        if (i + 1) % 50 == 0 or (i + 1) == len(rows):
            el = time.time() - t0
            print(f"  [llada15_repo {task}] {i+1}/{len(rows)} ({el:.1f}s, {1000*el/(i+1):.0f} ms/ex)", flush=True)

    torch.cuda.synchronize()
    elapsed = time.time() - t0
    return finalize(records, task, "llada15_repo", model_id, budget, steps, 1, elapsed, n_valid_json, out_jsonl)


def build_s3_template_ids(tokenizer, keys: list[str], budget: int):
    mask_id = tokenizer.mask_token_id
    tokens: list[int] = []
    segments: list[tuple[str, int, int]] = []

    def _app(text: str):
        if text:
            tokens.extend(tokenizer.encode(text, add_special_tokens=False))

    _app("```json\n{\n")
    for idx, field in enumerate(keys):
        _app(f'  "{field}": "')
        s = len(tokens)
        tokens.extend([mask_id] * budget)
        e = len(tokens)
        segments.append((field, s, e))
        _app('"' + (",\n" if idx < len(keys) - 1 else "\n"))
    _app("}\n```")
    return tokens, segments


def run_illada(rows, task: str, budget: int, steps: int, batch_size: int, model_id: str, out_jsonl: Path):
    import torch
    from span_diffusion.infill import constrained_infill
    from span_diffusion.models import load_model_and_tokenizer

    print(f"[illada] Loading {model_id} for {task} (n={len(rows)}, bs={batch_size})...", flush=True)
    model, tokenizer = load_model_and_tokenizer(model_id, dtype="bfloat16")
    model.eval()
    tmpl_str = TASK_S3_PROMPTS[task]

    prepared = []
    for row in rows:
        keys = sorted(row.gold.keys())
        prompt = tmpl_str.format(fields=", ".join(keys), null="<none>", text=extract_text_payload(row, task))
        pref_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=True,
        )
        tmpl_ids, segs = build_s3_template_ids(tokenizer, keys, budget)
        full_ids = list(pref_ids) + tmpl_ids
        plen = len(pref_ids)
        shifted = [(name, plen + s, plen + e) for name, s, e in segs]
        prepared.append({"row": row, "full_ids": full_ids, "segs": shifted, "plen": plen})

    # Warmup
    with torch.no_grad():
        _ = constrained_infill(model, tokenizer, [p["full_ids"] for p in prepared[:2]], steps=1)
    torch.cuda.synchronize()

    records = []
    n_valid_json = 0
    t0 = time.time()
    for start in range(0, len(prepared), batch_size):
        batch = prepared[start : start + batch_size]
        filled = constrained_infill(
            model, tokenizer, [b["full_ids"] for b in batch],
            steps=steps, allowed_ids=None, temperature=0.0, remasking="low_confidence",
        )
        for b, seq in zip(batch, filled):
            resp_txt = tokenizer.decode(seq[b["plen"]:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            blocks = re.findall(r"```json\s*(.*?)\s*```", resp_txt, re.DOTALL)
            raw_json = blocks[-1] if blocks else resp_txt.strip()
            try:
                if isinstance(json.loads(raw_json), dict):
                    n_valid_json += 1
            except Exception:
                pass
            raw_slots, pred_raw, pred_be = {}, {}, {}
            for name, s, e in b["segs"]:
                clean_ids = []
                for tid in seq[s:e]:
                    if tid in (tokenizer.eos_token_id, tokenizer.pad_token_id):
                        break
                    clean_ids.append(tid)
                txt = tokenizer.decode(clean_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                raw_slots[name] = txt
                pred_raw[name] = strip_s3_raw(txt)
                pred_be[name] = strip_s3_best_effort(txt)
            records.append({
                "id": b["row"].id,
                "group": b["row"].group,
                "gold": b["row"].gold,
                "raw_slots": raw_slots,
                "pred_raw_s3": pred_raw,
                "pred_be_s3": pred_be,
            })
        done = min(len(prepared), start + len(batch))
        if done % 80 == 0 or done == len(prepared):
            el = time.time() - t0
            print(f"  [illada {task}] {done}/{len(prepared)} ({el:.1f}s, {1000*el/done:.0f} ms/ex)", flush=True)

    torch.cuda.synchronize()
    elapsed = time.time() - t0
    return finalize(records, task, "illada", model_id, budget, steps, batch_size, elapsed, n_valid_json, out_jsonl)


def finalize(records, task, runner, model_id, budget, steps, batch_size, elapsed, n_valid_json, out_jsonl: Path):
    summary = {
        "task": task,
        "runner": runner,
        "model": model_id,
        "budget": budget,
        "steps": steps,
        "batch_size": batch_size,
        "n": len(records),
        "seconds": round(elapsed, 2),
        "ms_per_ex": round(1000.0 * elapsed / max(1, len(records)), 1),
        "strict_valid_json_rate": round(100.0 * n_valid_json / max(1, len(records)), 2),
        "raw_s3": score_predictions(records, task, "pred_raw_s3"),
        "best_effort_s3": score_predictions(records, task, "pred_be_s3"),
    }
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"__summary__": summary}, ensure_ascii=False) + "\n")
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"\n=== S3 {runner} on {task} ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runner", choices=("llada15_repo", "illada"), required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "data/null_transfer")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/null_transfer/s3")
    ap.add_argument("--squad-limit", type=int, default=500)
    ap.add_argument("--budget", type=int, default=16)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--tasks", nargs="+", choices=("squad", "wikievents", "wdc_pave"),
                    default=["wikievents", "squad"])
    args = ap.parse_args()

    task_rows = []
    for task in args.tasks:
        rows = load_examples(args.data, task)
        if task == "squad":
            rows = stratified_squad_sample(rows, args.squad_limit, seed=0)
        task_rows.append((task, rows))

    summaries = {}
    for task, rows in task_rows:
        out_jsonl = args.out_dir / f"{task}_{args.runner}_b{args.budget}_s{args.steps}.jsonl"
        if args.runner == "llada15_repo":
            summaries[task] = run_llada15_repo(rows, task, args.budget, args.steps, "GSAI-ML/LLaDA-1.5", out_jsonl)
        else:
            summaries[task] = run_illada(rows, task, args.budget, args.steps, args.batch_size, "GSAI-ML/iLLaDA-8B-Instruct", out_jsonl)

    tag = "_".join(args.tasks) if args.tasks != ["wikievents", "squad"] else ""
    sum_name = f"summary_{args.runner}_{tag}.json" if tag else f"summary_{args.runner}.json"
    sum_path = args.out_dir / sum_name
    sum_path.write_text(json.dumps(summaries, indent=2) + "\n")
    print(f"Wrote {sum_path}", flush=True)


if __name__ == "__main__":
    main()
