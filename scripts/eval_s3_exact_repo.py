"""Exact reproduction using the UNMODIFIED Eric2i/dLLM-CtrlGen codebase
(references/dLLM-CtrlGen) and its default model GSAI-ML/LLaDA-1.5 on
FrameNet 1.7 argument identification (os_test, sample_seed=0).

Directly imports and calls:
  - models.load_diffusion_llm (GSAI-ML/LLaDA-1.5)
  - scaffolding.SelfAdaptiveSchemaScaffolder / SelfAdaptiveSchemaConfig (N=16, <none>)
  - decoding.SelfAdaptiveGenerator / GenerationConfig (steps=16, temp=0.0, cfg=0.0)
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
CTRLGEN_DIR = ROOT / "references" / "dLLM-CtrlGen"
sys.path.insert(0, str(CTRLGEN_DIR))
sys.path.insert(1, str(ROOT / "src"))

from models.loader import ModelLoadConfig, load_diffusion_llm
from scaffolding.s3 import SelfAdaptiveSchemaConfig, SelfAdaptiveSchemaScaffolder
from decoding.generator import GenerationConfig, SelfAdaptiveGenerator

from span_diffusion import evaluate as ev
from span_diffusion.data import load_examples, subsample
from span_diffusion.framenet import FrameInfoProvider
from span_diffusion.templates import select_keys

S3_FRAMENET_PROMPT = (
    "Extract the frame elements for the highlighted target word from the text and return ONLY "
    "a JSON object with keys {fields}. Values must be exact text spans from the sentence. "
    "If a field is unavailable in the text, output the literal token '{null}' in place of its "
    "value. You may repeat '{null}' to indicate confidence (e.g., '{null}{null}{null}').\n\n"
    "Text: {text}"
)

_NULL_WORDS = {
    "", "none", "null", "n/a", "na", "nil", "empty", "unavailable",
    "missing", "absent", "not present", "not applicable", "not mentioned",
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


def compute_role_metrics(preds_list, golds_list, invs_list) -> dict:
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


def run_eval(generator, tokenizer, examples, provider, *, prompt_mode: str, budget: int, steps: int, out_jsonl: str):
    import torch

    golds = []
    invs = []
    preds_raw = []
    preds_be = []
    raw_records = []
    n_valid_json = 0
    none_in_absent = none_only_absent = absent_slots = 0
    none_in_present = present_slots = 0

    gen_cfg = GenerationConfig(steps=steps, temperature=0.0, cfg_scale=0.0)
    torch.cuda.synchronize()
    t0 = time.time()

    for i, ex in enumerate(examples):
        gold = {fe.name: fe.text for fe in ex.fes}
        inv = set(provider.fe_names(ex.frame, core_only=False))
        keys = select_keys("all", gold, sorted(inv))

        cfg_kwargs = dict(
            fields=tuple(keys),
            token_budgets={k: budget for k in keys},
            null_token="<none>",
            include_codeblock=True,
        )
        if prompt_mode == "s3_framenet":
            cfg_kwargs["prompt_template"] = S3_FRAMENET_PROMPT
        # else: use Eric2i/dLLM-CtrlGen's literally untouched default prompt_template!

        scaffolder = SelfAdaptiveSchemaScaffolder(SelfAdaptiveSchemaConfig(**cfg_kwargs))
        template = scaffolder.build_template(tokenizer)
        text_payload = (
            f"### Frame Information:\n{provider.description(ex.frame)}\n\n"
            f"### Sentence:\n{ex.highlighted()}"
        )
        prompt = scaffolder.make_prompt(text_payload)

        with torch.no_grad():
            out = generator.generate(prompt, template, config=gen_cfg, trace=False)

        # Check strict JSON validity of out.text
        blocks = re.findall(r"```json\s*(.*?)\s*```", out.text, re.DOTALL)
        raw_json = blocks[-1] if blocks else out.text.strip()
        try:
            if isinstance(json.loads(raw_json), dict):
                n_valid_json += 1
        except Exception:
            pass

        # Decode each field segment directly using S3's own template.field_segments
        raw_slots = {}
        pr = {}
        pbe = {}
        for seg in template.field_segments:
            slot_ids = out.token_ids[seg.start : seg.end]
            clean_ids = []
            for tid in slot_ids:
                if tid in (tokenizer.eos_token_id, tokenizer.pad_token_id):
                    break
                clean_ids.append(tid)
            txt = tokenizer.decode(clean_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            raw_slots[seg.name] = txt
            is_present = seg.name in gold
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
                pr[seg.name] = r_val
            if be_val:
                pbe[seg.name] = be_val

        golds.append(gold)
        invs.append(inv)
        preds_raw.append(pr)
        preds_be.append(pbe)
        raw_records.append({
            "idx": ex.idx,
            "frame": ex.frame,
            "gold": gold,
            "pred_raw_s3": pr,
            "pred_be_s3": pbe,
            "raw_slots": raw_slots,
            "steps_executed": out.steps_executed,
        })

        if (i + 1) % 25 == 0 or (i + 1) == len(examples):
            el = time.time() - t0
            print(f"  [{prompt_mode} N={budget} s={steps}] {i+1}/{len(examples)} ({el:.1f}s, {1000*el/(i+1):.0f} ms/ex)", flush=True)

    torch.cuda.synchronize()
    elapsed = time.time() - t0
    res_raw = ev.score(preds_raw, golds, invs)
    res_be = ev.score(preds_be, golds, invs)
    rm_raw = compute_role_metrics(preds_raw, golds, invs)
    rm_be = compute_role_metrics(preds_be, golds, invs)

    summary = {
        "repo": "Eric2i/dLLM-CtrlGen (exact unmodified code)",
        "prompt_mode": prompt_mode,
        "budget": budget,
        "steps": steps,
        "batch_size": 1,
        "n": len(examples),
        "seconds": round(elapsed, 2),
        "ms_per_ex": round(1000.0 * elapsed / len(examples), 1),
        "strict_valid_json_rate": round(n_valid_json / max(1, len(examples)), 4),
        "raw_s3": {"exact": res_raw.exact, "partial": res_raw.partial, **rm_raw},
        "best_effort_s3": {"exact": res_be.exact, "partial": res_be.partial, **rm_be},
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
        for rec in raw_records:
            f.write(json.dumps(rec) + "\n")

    print(f"\n=== EXACT S3 RESULT ({prompt_mode}, n={len(examples)}) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="GSAI-ML/LLaDA-1.5")
    ap.add_argument("--data", default="data/fsp/os_test.pkl")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--verbatim-limit", type=int, default=100)
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=16)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--out-dir", default="outputs/s3_ctrlgen_llada15")
    args = ap.parse_args()

    print(f"Loading exact dLLM-CtrlGen default model: {args.model}", flush=True)
    model, tokenizer, device = load_diffusion_llm(ModelLoadConfig(model_id=args.model))
    generator = SelfAdaptiveGenerator(model, tokenizer, device)
    provider = FrameInfoProvider(None)

    examples = subsample(load_examples(args.data), args.limit, args.sample_seed)
    summaries = {}
    summaries["s3_framenet_500"] = run_eval(
        generator, tokenizer, examples, provider,
        prompt_mode="s3_framenet", budget=args.budget, steps=args.steps,
        out_jsonl=os.path.join(args.out_dir, "s3_llada15_framenet_b16_s16.jsonl"),
    )
    if args.verbatim_limit > 0:
        summaries["s3_verbatim_100"] = run_eval(
            generator, tokenizer, examples[: args.verbatim_limit], provider,
            prompt_mode="s3_verbatim", budget=args.budget, steps=args.steps,
            out_jsonl=os.path.join(args.out_dir, "s3_llada15_verbatim_b16_s16_n100.jsonl"),
        )

    sum_path = os.path.join(args.out_dir, "s3_llada15_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    print(f"Wrote {sum_path}", flush=True)


if __name__ == "__main__":
    main()
